#!/usr/bin/env python
"""Isochrones from MIST EEP tracks: validation and a dense-age EEP grid.

Subcommands (each skips outputs that already exist and writes each output
in one step, so jobs can be requeued):

  cache    read every *.track.eep set -> one npz per [Fe/H]
  bc       MIST v1 BC tables -> bc npz
  compare  track-built isochrones vs the published MIST isochrones (same ages)
  build    dense EEP grid from the tracks (any age spacing)
  holdout  grid interpolation error vs training age spacing, on the dense grid

See docs/isochrone_representation.md ("Isochrones from MIST tracks").
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iso_compare import atomic_json, atomic_savez, node_summary, perp_dist, phase_groups  # noqa: E402

AGE_BINS_FINE = {"7.0-8.0": (7.0, 8.0), "8.0-8.9": (8.0, 8.9), "8.9-9.35": (8.9, 9.35), "9.35-10.2": (9.35, 10.25)}


def _cache_name(cachedir, feh):
    return os.path.join(cachedir, f"tracks_feh{feh:+.2f}.npz")


def load_tracksets(cachedir):
    from popjax.tracks import TrackSet
    return [TrackSet.load(f) for f in sorted(glob.glob(os.path.join(cachedir, "tracks_feh*.npz")))]


# ------------------------------------------------------------------ cache
def _cache_one(args):
    d, cachedir = args
    from popjax.tracks import TrackSet
    t0 = time.time()
    ts = TrackSet.from_dir(d)
    fn = _cache_name(cachedir, ts.feh)
    if not os.path.exists(fn):
        ts.save(fn)
    return os.path.basename(d), len(ts.mass), ts.maxeep, time.time() - t0


def cmd_cache(a):
    from multiprocessing import Pool
    os.makedirs(a.cachedir, exist_ok=True)
    dirs = sorted(glob.glob(os.path.join(a.trackroot, "MIST_*_EEPS")))
    todo = []
    for d in dirs:
        tag = d.split("feh_")[1][:5]
        feh = (-1 if tag[0] == "m" else 1) * float(tag[1:])
        if not os.path.exists(_cache_name(a.cachedir, feh)):
            todo.append((d, a.cachedir))
    with Pool(min(a.nproc, max(len(todo), 1))) as p:
        for r in p.imap_unordered(_cache_one, todo):
            print("cached", *r, flush=True)


def cmd_bc(a):
    from popjax.bc import BCTable
    if os.path.exists(a.out):
        return
    t = BCTable.from_dir(a.bcdir)
    tmp = a.out + ".tmp.npz"
    t.save(tmp)
    os.replace(tmp, a.out)
    print("BC table", t.bc.shape, t.nbytes, "bytes")


# ------------------------------------------------------------------ compare
def _stat(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()), n=int(len(x)))


def cmd_compare(a):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from popjax.bc import BCTable
    from popjax.mist import read_iso_cmd, mist_labels
    from popjax.tracks import make_isochrones, iso_columns

    if os.path.exists(a.out):
        print("exists", a.out)
        return
    bct = BCTable.load(a.bc, dtype=jnp.float64)
    _bcj = jax.jit(lambda te, l, g, f: bct.mags(te, l, g, f))

    def bcmags(te, l, g, f, npad=2048):
        """Pad to a fixed length so jit compiles once."""
        n = len(te)
        pad = lambda x, v: np.concatenate([np.asarray(x, float), np.full(npad - n, v)])
        return np.asarray(_bcj(pad(te, 3.7), pad(l, 0.0), pad(g, 4.0), pad(f, 0.0)))[:n]
    tss = {round(t.feh, 2): t for t in load_tracksets(a.cachedir)}
    rows = []   # one per isochrone
    examples = {}
    for fn in sorted(glob.glob(os.path.join(a.isodir, "*.iso.cmd"))):
        hdr, blocks = read_iso_cmd(fn)
        ts = tss[round(hdr["feh"], 2)]
        blocks = [b for b in blocks if a.min_logage - 1e-6 <= b["log10_isochrone_age_yr"][0] <= a.max_logage + 1e-6]
        ages = np.array([b["log10_isochrone_age_yr"][0] for b in blocks])
        t0 = time.time()
        iso = make_isochrones(ts, ages, method=a.method)
        tmake = time.time() - t0
        for i, b in enumerate(blocks):
            c = iso_columns(iso, i)
            pe = b["EEP"].astype(int)
            common, ip, im = np.intersect1d(pe, c["eep"], return_indices=True)
            sel = common <= (808 if a.hb else 605)
            ip, im, common = ip[sel], im[sel], common[sel]
            ms, post = common < 454, (common >= 454) & (common <= 605)
            cheb, eagb = (common >= 631) & (common < 707), (common >= 707) & (common <= 808)
            dte = c["log_Teff"][im] - b["log_Teff"][ip]
            dll = c["log_L"][im] - b["log_L"][ip]
            dm = np.log10(c["initial_mass"][im] / b["initial_mass"][ip])
            dfe = c["feh_surf"][im] - b["Fe_H"][ip]
            # BC table on the published physical quantities (isolates the BCs)
            pub_mag = np.column_stack([b[n] for n in bct.bands])
            bcm = bcmags(b["log_Teff"], b["log_L"], b["log_g"], b["Fe_H"])
            dbc = bcm - pub_mag
            # full chain: tracks -> isochrone -> BC table, vs published photometry
            mym = bcmags(c["log_Teff"], c["log_L"], c["log_g"], c["feh_surf"])
            dch = mym[im] - pub_mag[ip]
            gi_pub = pub_mag[:, 0] - pub_mag[:, 2]
            gi_my = mym[:, 0] - mym[:, 2]
            labp = mist_labels(b["EEP"], b["log_Teff"], b["log_L"], b["phase"], hb=a.hb)
            labm = mist_labels(c["eep"], c["log_Teff"], c["log_L"], c["phase"], hb=a.hb)
            sp, sm = labp <= 3, labm <= 3
            perp = perp_dist(np.column_stack([gi_my[sm], mym[sm, 2]]), np.column_stack([gi_pub[sp], pub_mag[sp, 2]]))
            hb_extra = {}
            if a.hb:   # core He burning and early AGB: my points vs the published polyline of the same phase
                for nm, L in [("cheb", 5), ("eagb", 6)]:
                    sp2, sm2 = labp == L, labm == L
                    if sp2.sum() >= 2 and sm2.any():
                        pp = perp_dist(np.column_stack([gi_my[sm2], mym[sm2, 2]]),
                                       np.column_stack([gi_pub[sp2], pub_mag[sp2, 2]]))
                        hb_extra[f"perp_{nm}"] = float(pp.max())
                        hb_extra[f"perp_{nm}_median"] = float(np.median(pp))
            r = dict(logage=float(ages[i]), feh=float(hdr["feh"]), n_pub=int(len(pe)), n_my=int(len(c["eep"])),
                     eep_lo_pub=int(pe.min()), eep_lo_my=int(c["eep"].min()),
                     eep_hi_pub=int(pe.max()), eep_hi_my=int(c["eep"].max()))
            r.update(hb_extra)
            for nm, s in [("ms", ms), ("post", post), ("cheb", cheb), ("eagb", eagb)]:
                if s.any():
                    r[f"dlogTe_{nm}"] = float(np.abs(dte[s]).max())
                    r[f"dlogL_{nm}"] = float(np.abs(dll[s]).max())
                    r[f"dlogM_{nm}"] = float(np.abs(dm[s]).max())
                    r[f"dfeh_{nm}"] = float(np.abs(dfe[s]).max())
                    r[f"dgi_chain_{nm}"] = float(np.abs(dch[s, 0] - dch[s, 2]).max())
                    r[f"di_chain_{nm}"] = float(np.abs(dch[s, 2]).max())
            s605 = pe <= 605
            r["dgi_bc"] = float(np.abs(dbc[s605, 0] - dbc[s605, 2]).max())
            r["di_bc"] = float(np.abs(dbc[s605, 2]).max())
            r["di_bc_median"] = float(np.median(dbc[s605, 2]))
            r["perp_chain"] = float(perp.max()) if len(perp) else np.nan
            r["perp_chain_median"] = float(np.median(perp)) if len(perp) else np.nan
            rows.append(r)
            key = (round(float(ages[i]), 2), round(float(hdr["feh"]), 2))
            if key in {(9.0, -1.0), (9.15, -1.0), (10.0, -1.0), (8.5, 0.0), (10.1, -2.0), (9.75, -3.5)}:
                sp3, sm3 = (labp <= 6, labm <= 6) if a.hb else (sp, sm)
                examples[f"{key[0]}_{key[1]}"] = dict(pub_gi=gi_pub[sp3].tolist(), pub_i=pub_mag[sp3, 2].tolist(),
                                                      my_gi=gi_my[sm3].tolist(), my_i=mym[sm3, 2].tolist(),
                                                      pub_lab=labp[sp3].tolist(), my_lab=labm[sm3].tolist())
        print(f"feh {hdr['feh']:+.2f}: {len(blocks)} isochrones in {tmake:.1f}s", flush=True)
    keys = sorted(set(k for r in rows for k in r if k.startswith(("d", "perp")) and k != "di_bc_median"))
    summ = {}
    for bname, (lo, hi) in AGE_BINS_FINE.items():
        rs = [r for r in rows if lo <= r["logage"] < hi]
        summ[bname] = {k: _stat([r.get(k, np.nan) for r in rs]) for k in keys}
    wk = ["dlogTe_post", "dlogL_post", "perp_chain", "dgi_bc", "dgi_chain_post"] + \
        (["perp_cheb", "perp_eagb", "dgi_chain_cheb"] if a.hb else [])
    worst = {k: max(rows, key=lambda r: r.get(k, -1) if np.isfinite(r.get(k, -1)) else -1) for k in wk}
    atomic_json(a.out, dict(summary=summ, worst=worst, rows=rows, examples=examples,
                            bc_mbol_offset_median=float(np.median([r["di_bc_median"] for r in rows]))))
    print(json.dumps(summ, indent=1))
    print("worst", json.dumps(worst, indent=1))


# ------------------------------------------------------------------ build
def _build_one(args):
    fn, logages, hb = args
    from popjax.eep import MIST_HB_SEGMENTS, PARSEC_SEGMENTS
    from popjax.tracks import TrackSet, build_eep_grid_tracks
    t0 = time.time()
    d = build_eep_grid_tracks([TrackSet.load(fn)], logages, segments=MIST_HB_SEGMENTS if hb else PARSEC_SEGMENTS)
    return d, time.time() - t0


def cmd_build(a):
    from multiprocessing import Pool
    if os.path.exists(a.out):
        print("exists", a.out)
        return
    la = np.round(np.arange(a.min_logage, a.max_logage + 1e-9, a.dlogage), 4)
    files = sorted(glob.glob(os.path.join(a.cachedir, "tracks_feh*.npz")))
    t0 = time.time()
    with Pool(min(a.nproc, len(files))) as p:
        parts = p.map(_build_one, [(f, la, a.hb) for f in files])
    parts.sort(key=lambda x: x[0]["mh"][0])
    d0 = parts[0][0]
    values = np.concatenate([p[0]["values"] for p in parts], 1)
    ok = np.concatenate([p[0]["ok"] for p in parts], 1)
    mh = np.concatenate([p[0]["mh"] for p in parts])
    notes = sum((p[0]["notes"] for p in parts), [])
    repaired = {k: v for p in parts for k, v in p[0]["repaired"].items() if v}
    atomic_savez(a.out, logage=la, mh=mh, values=values, ok=ok, quantities=np.array(d0["quantities"]),
                 segments=np.array(d0["segments"]))
    info = dict(shape=list(values.shape), repaired_tracks=repaired, nok=int(ok.sum()), nfail=int((~ok).sum()), notes=notes[:200],
                per_feh_seconds=[float(p[1]) for p in parts], wall_seconds=time.time() - t0,
                values_bytes_f32=int(values.size * 4))
    atomic_json(a.out.replace(".npz", ".json"), info)
    print(json.dumps({k: v for k, v in info.items() if k != "notes"}, indent=1), "\nfirst notes:", notes[:10])


# ------------------------------------------------------------------ holdout
def cmd_holdout(a):
    import jax
    import jax.numpy as jnp
    from popjax.bc import BCTable
    from popjax.isogrid import EEPGrid

    if os.path.exists(a.out):
        print("exists", a.out)
        return
    with np.load(a.grid) as f:
        d = {k: f[k] for k in f.files}
    jm = np.where(d["mh"] >= a.min_feh - 1e-6)[0]
    d["mh"], d["values"], d["ok"] = d["mh"][jm], d["values"][:, jm], d["ok"][:, jm]
    ok = d["ok"]
    la, mh = d["logage"], d["mh"]
    if not ok.all():
        bad = np.argwhere(~ok)
        print("nodes that failed resampling:", [(float(la[i]), float(mh[j])) for i, j in bad][:20])
        # fill failed nodes by linear interpolation in age so the grid stays rectangular (flagged in output)
        for i, j in bad:
            good = np.where(ok[:, j])[0]
            lo, hi = good[good < i], good[good > i]
            if len(lo) and len(hi):
                w = (la[i] - la[lo[-1]]) / (la[hi[0]] - la[lo[-1]])
                d["values"][i, j] = (1 - w) * d["values"][lo[-1], j] + w * d["values"][hi[0], j]
    full = EEPGrid(la, mh, d["values"], quantities=[str(q) for q in d["quantities"]],
                   segments=[int(s) for s in d["segments"]], dtype=jnp.float32)
    bct = BCTable.load(a.bc)
    groups = phase_groups(tuple(int(s) for s in d["segments"]))
    iq = {str(q): k for k, q in enumerate(d["quantities"])}

    @jax.jit
    def phot(vals, mhv):
        m = bct.mags(vals[..., iq["logTe"]], vals[..., iq["logL"]], vals[..., iq["logg"]],
                     mhv[:, None] + vals[..., iq["dFeH"]])
        return m[..., 0] - m[..., 2], m[..., 2]

    na, nm = len(la), len(mh)
    step0 = float(np.round(np.median(np.diff(la)), 4))
    results = dict(grid=a.grid, step=step0, shape=list(d["values"].shape), failed_nodes=int((~ok).sum()), splits={})
    splits = [(f"age_x{s}", np.arange(0, na, s), np.arange(nm)) for s in a.strides]
    splits.append(("feh_x2_age_full", np.arange(na), np.arange(0, nm, 2)))
    for name, tra, trm in splits:
        if tra[-1] != na - 1 and name.startswith("age"):
            tra = tra[tra <= na - 1]
        test = [(i, j) for i in range(na) for j in range(nm)
                if not (i in set(tra) and j in set(trm)) and tra.min() <= i <= tra.max() and trm.min() <= j <= trm.max()
                and ok[i, j]]
        sub = full.subset(tra, trm)
        truth = np.stack([d["values"][i, j] for i, j in test])
        tla = jnp.array([la[i] for i, _ in test], jnp.float32)
        tmh = jnp.array([mh[j] for _, j in test], jnp.float32)
        tgi, ti = (np.asarray(x) for x in phot(jnp.asarray(truth, jnp.float32), tmh))
        nages = np.array([la[i] for i, _ in test])
        sres = dict(train_age_step=float(step0 * (tra[1] - tra[0])) if len(tra) > 1 else None,
                    train_feh=[float(x) for x in mh[trm]], ntest=len(test), methods={})
        for meth in ["linear", "cubic"]:
            p = np.asarray(jax.jit(jax.vmap(lambda x, y, m=meth: sub(x, y, m)))(tla, tmh))
            pgi, pi = (np.asarray(x) for x in phot(jnp.asarray(p, jnp.float32), tmh))
            perp = np.stack([perp_dist(np.column_stack([pgi[k], pi[k]]), np.column_stack([tgi[k], ti[k]]))
                             for k in range(len(test))])
            # phase-summed initial-mass intervals (star counts per phase for a flat IMF in mass)
            cnt = {}
            for g, idx in groups.items():
                if g == "tip":
                    continue
                ct = (10 ** truth[:, idx, 5]).sum(1)
                cp = (10 ** p[:, idx, 5]).sum(1)
                rel = np.abs(cp / ct - 1)
                cnt[g] = {b: dict(median=float(np.median(rel[(nages >= lo) & (nages < hi)])),
                                  p90=float(np.percentile(rel[(nages >= lo) & (nages < hi)], 90)))
                          for b, (lo, hi) in AGE_BINS_FINE.items() if ((nages >= lo) & (nages < hi)).any()}
            sres.setdefault("count_rel", {})[meth] = cnt
            sres["methods"][meth] = dict(
                color=node_summary(pgi - tgi, groups, nages), mag=node_summary(pi - ti, groups, nages),
                perp=node_summary(perp, groups, nages),
                dmini_rel=node_summary(10 ** (p[..., 5] - truth[..., 5]) - 1, groups, nages))
            for bname, bv in sres["methods"][meth]["color"].items():
                print(name, meth, bname, "median worst |d(g-i)| mmag:",
                      {g: round(1000 * v["median"], 1) for g, v in bv.items()}, flush=True)
        results["splits"][name] = sres
        atomic_json(a.out + ".partial", results)
    atomic_json(a.out, results)


# ------------------------------------------------------------------ fehinterp
def _feh_case(args):
    """Build truth, track-interpolated and (for reference) nothing else for one held-out [Fe/H]."""
    fe, train_fehs, cachedir, logages = args
    from popjax.tracks import TrackSet, build_eep_grid_tracks, interpolate_tracksets
    tss = {round(t.feh, 2): t for t in load_tracksets(cachedir)}
    out = {"truth": build_eep_grid_tracks([tss[fe]], logages)}   # (bad tracks repaired)
    train = [tss[f] for f in train_fehs]
    for meth in ("linear", "cubic"):
        out[f"tracks_{meth}"] = build_eep_grid_tracks([interpolate_tracksets(train, fe, meth)], logages)
    return fe, out


def cmd_fehinterp(a):
    """Held-out [Fe/H]: interpolate tracks in [Fe/H] vs interpolate isochrones in [Fe/H]."""
    from multiprocessing import Pool
    import jax
    import jax.numpy as jnp
    from popjax.bc import BCTable
    from popjax.isogrid import EEPGrid

    if os.path.exists(a.out):
        print("exists", a.out)
        return
    with np.load(a.grid) as f:
        d = {k: f[k] for k in f.files}
    ia = np.arange(0, len(d["logage"]), a.stride)
    la = d["logage"][ia]
    mh_all = np.round(d["mh"], 2)
    train = [f for f in mh_all if f in a.train]
    test = [f for f in mh_all if f not in train and min(train) < f < max(train)]
    print("train", train, "test", test, flush=True)
    full = EEPGrid(la, mh_all, d["values"][ia], quantities=[str(q) for q in d["quantities"]],
                   segments=[int(s) for s in d["segments"]])
    jt = [int(np.where(mh_all == f)[0][0]) for f in train]
    sub = full.subset(None, jt)
    with Pool(min(a.nproc, len(test))) as p:
        built = dict(p.map(_feh_case, [(f, train, a.cachedir, la) for f in test]))
    bct = BCTable.load(a.bc)
    groups = phase_groups(tuple(int(s) for s in d["segments"]))
    iq = {str(q): k for k, q in enumerate(d["quantities"])}

    @jax.jit
    def phot(vals, mhv):
        m = bct.mags(vals[..., iq["logTe"]], vals[..., iq["logL"]], vals[..., iq["logg"]],
                     mhv[:, None] + vals[..., iq["dFeH"]])
        return m[..., 0] - m[..., 2], m[..., 2]

    res = dict(train=[float(x) for x in train], test=[float(x) for x in test], age_step=float(la[1] - la[0]),
               methods={})
    preds = {"isochrones_linear": {}, "isochrones_cubic": {}, "tracks_linear": {}, "tracks_cubic": {}}
    truth, okall = {}, {}
    for fe in test:
        tv = built[fe]["truth"]
        truth[fe] = tv["values"][:, 0]
        ok = tv["ok"][:, 0].copy()
        for meth in ("linear", "cubic"):
            g = built[fe][f"tracks_{meth}"]
            preds[f"tracks_{meth}"][fe] = g["values"][:, 0]
            ok &= g["ok"][:, 0]
            f = jax.jit(jax.vmap(lambda x, y, m=meth: sub(x, y, m)))
            preds[f"isochrones_{meth}"][fe] = np.asarray(f(jnp.asarray(la, jnp.float32),
                                                           jnp.full(len(la), fe, jnp.float32)))
        okall[fe] = ok
        res.setdefault("failed", {})[str(fe)] = int((~ok).sum())
    for name, pr in preds.items():
        T = np.concatenate([truth[f][okall[f]] for f in test])
        P = np.concatenate([pr[f][okall[f]] for f in test])
        M = np.concatenate([np.full(okall[f].sum(), f) for f in test])
        A = np.concatenate([la[okall[f]] for f in test])
        tgi, ti = (np.asarray(x) for x in phot(jnp.asarray(T, jnp.float32), jnp.asarray(M, jnp.float32)))
        pgi, pi = (np.asarray(x) for x in phot(jnp.asarray(P, jnp.float32), jnp.asarray(M, jnp.float32)))
        perp = np.stack([perp_dist(np.column_stack([pgi[k], pi[k]]), np.column_stack([tgi[k], ti[k]]))
                         for k in range(len(T))])
        cnt = {}
        for g, idx in groups.items():
            if g == "tip":
                continue
            rel = np.abs((10 ** P[:, idx, 5]).sum(1) / (10 ** T[:, idx, 5]).sum(1) - 1)
            cnt[g] = {b: dict(median=float(np.median(rel[(A >= lo) & (A < hi)])),
                              p90=float(np.percentile(rel[(A >= lo) & (A < hi)], 90)))
                      for b, (lo, hi) in AGE_BINS_FINE.items() if ((A >= lo) & (A < hi)).any()}
        res["methods"][name] = dict(color=node_summary(pgi - tgi, groups, A), perp=node_summary(perp, groups, A),
                                    mag=node_summary(pi - ti, groups, A), count_rel=cnt,
                                    perp_by_feh={str(f): node_summary(perp[M == f], groups, A[M == f]) for f in test})
        for bname, bv in res["methods"][name]["perp"].items():
            print(name, bname, "perp median/p90 mmag:",
                  {g: f"{1000*v['median']:.1f}/{1000*v['p90']:.0f}" for g, v in bv.items()}, flush=True)
    atomic_json(a.out, res)


def cmd_export(a):
    """Write the production EEPGrid (float32 npz) at every ``stride``-th age of the dense grid."""
    from popjax.isogrid import EEPGrid
    with np.load(a.grid) as f:
        d = {k: f[k] for k in f.files}
    jm = np.where(d["mh"] >= a.min_feh - 1e-6)[0]
    if not d["ok"][:, jm].all():
        raise SystemExit("grid has failed nodes; fix before export")
    ia = np.arange(0, len(d["logage"]), a.stride)
    g = EEPGrid(d["logage"][ia], d["mh"][jm], d["values"][ia][:, jm], quantities=[str(q) for q in d["quantities"]],
                segments=[int(s) for s in d["segments"]])
    tmp = a.out + ".tmp.npz"
    g.save(tmp)
    os.replace(tmp, a.out)
    print("exported", g.values.shape, "in-memory", g.nbytes, "bytes; file", os.path.getsize(a.out), "bytes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("cache"); p.add_argument("--trackroot", required=True); p.add_argument("--cachedir", required=True)
    p.add_argument("--nproc", type=int, default=8)
    p = sp.add_parser("bc"); p.add_argument("--bcdir", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("compare"); p.add_argument("--cachedir", required=True); p.add_argument("--isodir", required=True)
    p.add_argument("--bc", required=True); p.add_argument("--out", required=True)
    p.add_argument("--min-logage", type=float, default=7.0); p.add_argument("--max-logage", type=float, default=10.2)
    p.add_argument("--method", default="linear"); p.add_argument("--hb", action="store_true")
    p = sp.add_parser("build"); p.add_argument("--hb", action="store_true"); p.add_argument("--cachedir", required=True); p.add_argument("--out", required=True)
    p.add_argument("--min-logage", type=float, default=7.0); p.add_argument("--max-logage", type=float, default=10.2)
    p.add_argument("--dlogage", type=float, default=0.01); p.add_argument("--nproc", type=int, default=15)
    p = sp.add_parser("holdout"); p.add_argument("--grid", required=True); p.add_argument("--bc", required=True)
    p.add_argument("--out", required=True); p.add_argument("--strides", type=int, nargs="+", default=[2, 4, 5, 10])
    p.add_argument("--min-feh", type=float, default=-99.0)
    p = sp.add_parser("export"); p.add_argument("--grid", required=True); p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--min-feh", type=float, default=-99.0, help="drop [Fe/H] sets below this")
    p = sp.add_parser("fehinterp"); p.add_argument("--grid", required=True); p.add_argument("--bc", required=True)
    p.add_argument("--cachedir", required=True); p.add_argument("--out", required=True)
    p.add_argument("--train", type=float, nargs="+", required=True)
    p.add_argument("--stride", type=int, default=2); p.add_argument("--nproc", type=int, default=15)
    a = ap.parse_args()
    {"cache": cmd_cache, "bc": cmd_bc, "compare": cmd_compare, "build": cmd_build, "holdout": cmd_holdout,
     "export": cmd_export, "fehinterp": cmd_fehinterp}[a.cmd](a)


if __name__ == "__main__":
    main()
