#!/usr/bin/env python
"""Grid interpolation vs MLP emulator for EEP isochrones (popjax design study).

Subcommands (each skips work whose output already exists, and writes each
output in one step, so it can be requeued):

  build     PARSEC table (chronos) -> EEP grid npz + resampling-fidelity stats
  train     train one MLP emulator config on one held-out split
  trainbc   train the bolometric-correction MLP
  evaluate  metrics by phase, speed, gradient smoothness, figures

See docs/isochrone_representation.md for the write-up.
"""

import argparse
import json
import os
import time

import numpy as np

QNAMES = ("logTe", "logL", "logg", "logMcur", "logMini", "logdMini")
MBOL_SUN = 4.77

MLP_CONFIGS = {
    "c0": dict(width=128, depth=4, nfourier=0),
    "c1": dict(width=256, depth=4, nfourier=8),
    "c2": dict(width=512, depth=5, nfourier=16),
}


def atomic_savez(fn, **kw):
    tmp = fn + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, fn)


def atomic_json(fn, obj):
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, fn)


# ------------------------------------------------------------------ splits
def split_indices(name, na, nm):
    """(train_age_idx, train_mh_idx, test_nodes[(ia, im)])."""
    ia_all, im_all = np.arange(na), np.arange(nm)
    if name == "A":    # hold out every other age (training spacing 0.24 dex)
        tra, trm = ia_all[::2], im_all
    elif name == "A3":  # every third age (0.36 dex), grid only
        tra, trm = np.unique(np.r_[ia_all[::3], na - 1]), im_all
    elif name == "B":  # hold out every other [M/H] (training spacing ~0.5 dex)
        tra, trm = ia_all, im_all[::2]
    elif name == "full":
        tra, trm = ia_all, im_all
    else:
        raise ValueError(name)
    # held-out nodes strictly inside the training grid (interpolation only)
    test = [(i, j) for i in ia_all for j in im_all
            if not (i in tra and j in trm)
            and tra.min() <= i <= tra.max() and trm.min() <= j <= trm.max()]
    return tra, trm, test


def phase_groups(segments=(200, 80, 200)):
    n0, n1, n2 = segments[:3]
    s1, s2 = n0, n0 + n1
    end = s2 + n2
    if len(segments) > 3:           # He flash, core He burning, early AGB
        n3, n4, n5 = segments[3:6]
        return {
            "lowMS": np.arange(0, int(0.6 * n0)),
            "upMS": np.arange(int(0.6 * n0), n0 - 20),
            "TO": np.arange(n0 - 20, s1 + 20),
            "SGB": np.arange(s1 + 20, s2),
            "lowRGB": np.arange(s2, s2 + int(0.7 * n2)),
            "upRGB": np.arange(s2 + int(0.7 * n2), end),
            "tip": np.array([end]),
            "CHeB": np.arange(end + n3, end + n3 + n4),
            "EAGB": np.arange(end + n3 + n4, end + n3 + n4 + n5 + 1),
        }
    return {
        "lowMS": np.arange(0, int(0.6 * n0)),
        "upMS": np.arange(int(0.6 * n0), n0 - 20),
        "TO": np.arange(n0 - 20, s1 + 20),
        "SGB": np.arange(s1 + 20, s2),
        "lowRGB": np.arange(s2, s2 + int(0.7 * n2)),
        "upRGB": np.arange(s2 + int(0.7 * n2), end),
        "tip": np.array([end]),
    }


# ------------------------------------------------------------------ build
def cmd_build(a):
    out = os.path.join(a.workdir, "eepgrid.npz")
    if os.path.exists(out) and not a.force:
        print("exists", out)
        return
    t0 = time.time()
    raw = []  # (iage, imh, raw g-i, raw i) for the resampling-fidelity check
    if a.source == "parsec":
        from astropy.table import Table
        from popjax.eep import build_eep_grid_parsec
        tab = Table.read(a.parsec)
        d = build_eep_grid_parsec(tab, min_logage=7.05)
        tla, tmh, lab = np.asarray(tab["LOGAGE"]), np.asarray(tab["MH"]), np.asarray(tab["LABEL"])
        gi = np.asarray(tab["DECAM_GMAG"]) - np.asarray(tab["DECAM_IMAG"])
        ii = np.asarray(tab["DECAM_IMAG"])
        for i, la in enumerate(d["logage"]):
            for j, mh in enumerate(d["mh"]):
                s = (tla == la) & (tmh == mh) & (lab <= 3)
                raw.append((i, j, gi[s], ii[s]))
        src_bytes = dict(source_file=a.parsec, source_file_bytes=os.path.getsize(a.parsec),
                         source_table_inmem=int(sum(np.asarray(tab[c]).nbytes for c in tab.colnames)),
                         nraw_rows=len(tab))
    else:
        import glob
        from popjax.mist import build_eep_grid_mist, read_iso_cmd, mist_labels
        d = build_eep_grid_mist(a.isodir, min_logage=7.0, max_logage=10.2)
        files = sorted(glob.glob(os.path.join(a.isodir, "*.iso.cmd")))
        nrows, nbytes = 0, 0
        for fn in files:
            hdr, blocks = read_iso_cmd(fn)
            j = int(np.argmin(np.abs(d["mh"] - hdr["feh"])))
            for b in blocks:
                nrows += len(b)
                nbytes += b.nbytes
                la = round(float(b["log10_isochrone_age_yr"][0]), 4)
                k = np.where(np.isclose(d["logage"], la))[0]
                if len(k) == 0:
                    continue
                lab = mist_labels(b["EEP"], b["log_Teff"], b["log_L"], b["phase"])
                s = lab <= 3
                raw.append((int(k[0]), j, (b["DECam_g"] - b["DECam_i"])[s], b["DECam_i"][s]))
        src_bytes = dict(source_dir=a.isodir, source_file_bytes=int(sum(os.path.getsize(f) for f in files)),
                         source_table_inmem=nbytes, nraw_rows=nrows)
    print(f"built EEP grid {d['values'].shape} in {time.time()-t0:.1f}s")
    dist = []
    for i, j, gi, ii in raw:
        m = d["mags"][i, j]
        P = np.column_stack([m[:, 0] - m[:, 2], m[:, 2]])
        dist.append(perp_dist(np.column_stack([gi, ii]), P))
    dist = np.concatenate(dist)
    fid = dict(n=int(len(dist)), median=float(np.median(dist)), p95=float(np.percentile(dist, 95)),
               p99=float(np.percentile(dist, 99)), max=float(dist.max()))
    print("EEP resampling fidelity (mag):", fid)
    atomic_savez(out, logage=d["logage"], mh=d["mh"], values=d["values"], mags=d["mags"], mbol=d["mbol"],
                 magnames=np.array(d["magnames"]), quantities=np.array(d["quantities"]),
                 segments=np.array(d["segments"]))
    from popjax.isogrid import EEPGrid
    g = EEPGrid.from_dict(d)
    g.save(os.path.join(a.workdir, "eepgrid_f32.npz"))
    gq = EEPGrid(d["logage"], d["mh"], d["values"])
    gq.save(os.path.join(a.workdir, "eepgrid_f32_nomags.npz"))
    sizes = dict(src_bytes, eep_f32=os.path.getsize(os.path.join(a.workdir, "eepgrid_f32.npz")),
                 eep_f32_nomags=os.path.getsize(os.path.join(a.workdir, "eepgrid_f32_nomags.npz")),
                 eep_values_inmem_f32=int(d["values"].size * 4), eep_mags_inmem_f32=int(d["mags"].size * 4),
                 shape=list(d["values"].shape), logage=[float(x) for x in d["logage"]],
                 mh=[float(x) for x in d["mh"]])
    atomic_json(os.path.join(a.workdir, "build.json"), dict(source=a.source, fidelity=fid, sizes=sizes))


def perp_dist(Q, P):
    """min distance of each point Q[k] to polyline P (n,2)."""
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-30)
    AQ = Q[:, None, :] - A[None]
    t = np.clip((AQ * AB[None]).sum(-1) / L2[None], 0, 1)
    C = A[None] + t[..., None] * AB[None]
    return np.sqrt(((Q[:, None, :] - C) ** 2).sum(-1)).min(1)


def load_grid(workdir):
    with np.load(os.path.join(workdir, "eepgrid.npz")) as f:
        return {k: f[k] for k in f.files}


def node_xy(d, nodes):
    ne = d["values"].shape[2]
    eep = np.arange(ne, dtype=float)
    X = np.concatenate([np.column_stack([eep, np.full(ne, d["logage"][i]), np.full(ne, d["mh"][j])]) for i, j in nodes])
    Y = np.concatenate([d["values"][i, j] for i, j in nodes])
    return X, Y


# ------------------------------------------------------------------ train
def cmd_train(a):
    from popjax.emulator import train_mlp
    out = os.path.join(a.workdir, f"mlp_{a.split}_{a.config}.npz")
    if os.path.exists(out) and not a.force:
        print("exists", out)
        return
    d = load_grid(a.workdir)
    na, nm = d["values"].shape[:2]
    tra, trm, test = split_indices(a.split, na, nm)
    X, Y = node_xy(d, [(i, j) for i in tra for j in trm])
    Xv, Yv = node_xy(d, test) if test else (None, None)
    cfg = MLP_CONFIGS[a.config]
    print(a.split, a.config, cfg, "ntrain", len(X), flush=True)
    emu = train_mlp(X, Y, steps=a.steps, batch=a.batch, lr=a.lr, Xval=Xv, Yval=Yv, **cfg)
    tmp = out + ".tmp.npz"
    emu.save(tmp)
    os.replace(tmp, out)


def cmd_trainbc(a):
    from popjax.emulator import train_mlp
    out = os.path.join(a.workdir, "bc.npz")
    if os.path.exists(out) and not a.force:
        print("exists", out)
        return
    d = load_grid(a.workdir)
    na, nm = d["values"].shape[:2]
    tra, trm, test = split_indices("A", na, nm)

    def xy(nodes):
        X = np.concatenate([np.column_stack([d["values"][i, j][:, 0], d["values"][i, j][:, 2],
                                             np.full(d["values"].shape[2], d["mh"][j])]) for i, j in nodes])
        Y = np.concatenate([(d["mbol"][i, j][:, None] - d["mags"][i, j]) for i, j in nodes])
        return X, Y
    X, Y = xy([(i, j) for i in tra for j in trm])
    Xv, Yv = xy(test)
    emu = train_mlp(X, Y, width=128, depth=4, nfourier=0, steps=a.steps, batch=a.batch, lr=a.lr, Xval=Xv, Yval=Yv)
    tmp = out + ".tmp.npz"
    emu.save(tmp)
    os.replace(tmp, out)


# ------------------------------------------------------------------ evaluate
def summarize(err, groups):
    out = {}
    for g, idx in groups.items():
        e = np.abs(err[:, idx]).ravel()
        out[g] = dict(median=float(np.median(e)), p95=float(np.percentile(e, 95)), max=float(e.max()))
    e = np.abs(err).ravel()
    out["all"] = dict(median=float(np.median(e)), p95=float(np.percentile(e, 95)), max=float(e.max()))
    return out


AGE_BINS = {"7.0-8.0": (7.0, 8.0), "8.0-8.9": (8.0, 8.9), "8.9-9.35 (RGB transition)": (8.9, 9.35),
            "9.35-10.2 (old)": (9.35, 10.25)}


def node_summary(err, groups, node_ages):
    """Worst |error| per isochrone and phase, then median / max over isochrones, by age bin."""
    nm = np.stack([np.abs(err[:, idx]).max(1) for idx in groups.values()], 1)  # (nnode, ngroup)
    out = {}
    for bname, (lo, hi) in AGE_BINS.items():
        sel = (node_ages >= lo) & (node_ages < hi)
        if not sel.any():
            continue
        out[bname] = {g: dict(median=float(np.median(nm[sel, k])), p90=float(np.percentile(nm[sel, k], 90)),
                              max=float(nm[sel, k].max()), n=int(sel.sum()))
                      for k, g in enumerate(groups)}
    return out


def cmd_evaluate(a):
    import jax
    import jax.numpy as jnp
    from popjax.isogrid import EEPGrid
    from popjax.emulator import MLPEmulator

    d = load_grid(a.workdir)
    build = json.load(open(os.path.join(a.workdir, "build.json")))
    full = EEPGrid.from_dict(d, dtype=jnp.float64 if a.x64 else jnp.float32)
    na, nm, ne, nq = d["values"].shape
    groups = phase_groups(tuple(int(s) for s in d["segments"]))
    bc = MLPEmulator.load(os.path.join(a.workdir, "bc.npz"))
    bcf = jax.jit(lambda x: bc(x))

    def phot(vals, mh):
        """(n, ne, nq) -> g-i, i via the BC network."""
        x = jnp.stack([vals[..., 0], vals[..., 2], jnp.broadcast_to(mh[:, None], vals.shape[:2])], -1)
        bcv = bcf(x)
        mbol = MBOL_SUN - 2.5 * vals[..., 1]
        mags = mbol[..., None] - bcv
        return np.asarray(mags[..., 0] - mags[..., 2]), np.asarray(mags[..., 2])

    results = dict(build=build, splits={})
    for split in ["A", "B", "A3"]:
        tra, trm, test = split_indices(split, na, nm)
        sub = full.subset(tra, trm)
        truth = np.stack([d["values"][i, j] for i, j in test])
        tmags = np.stack([d["mags"][i, j] for i, j in test])
        la = jnp.array([d["logage"][i] for i, j in test])
        mh = jnp.array([d["mh"][j] for i, j in test])
        preds = {}
        for meth in ["linear", "cubic"]:
            f = jax.jit(jax.vmap(lambda x, y, m=meth: sub(x, y, m)))
            preds[f"grid_{meth}"] = np.asarray(f(la, mh))
        if split != "A3":
            for c in MLP_CONFIGS:
                fn = os.path.join(a.workdir, f"mlp_{split}_{c}.npz")
                if not os.path.exists(fn):
                    continue
                emu = MLPEmulator.load(fn)
                X, _ = node_xy(d, test)
                preds[f"mlp_{c}"] = np.asarray(jax.jit(lambda x, emu=emu: emu(x))(jnp.asarray(X, jnp.float32))).reshape(len(test), ne, nq)
                # training-node fit error (capacity vs generalisation)
                Xt, Yt = node_xy(d, [(i, j) for i in tra for j in trm])
                rt = np.asarray(jax.jit(lambda x, emu=emu: emu(x))(jnp.asarray(Xt, jnp.float32))) - Yt
                results.setdefault("mlp_trainfit", {}).setdefault(split, {})[c] = dict(
                    nparams=emu.nparams,
                    dlogTe_max=float(np.abs(rt[:, 0]).max()), dlogL_max=float(np.abs(rt[:, 1]).max()),
                    dlogTe_p95=float(np.percentile(np.abs(rt[:, 0]), 95)), dlogL_p95=float(np.percentile(np.abs(rt[:, 1]), 95)),
                    history=emu.history[-1] if emu.history else None)
        tgi, ti = phot(jnp.asarray(truth), mh)
        sres = dict(test_nodes=[[float(d["logage"][i]), float(d["mh"][j])] for i, j in test], methods={})
        for name, p in preds.items():
            pgi, pi = phot(jnp.asarray(p), mh)
            perp = np.stack([perp_dist(np.column_stack([pgi[k], pi[k]]), np.column_stack([tgi[k], ti[k]]))
                             for k in range(len(test))])
            nages = np.array([t[0] for t in sres["test_nodes"]])
            r = dict(
                bynode=dict(color=node_summary(pgi - tgi, groups, nages), mag=node_summary(pi - ti, groups, nages),
                            perp=node_summary(perp, groups, nages),
                            dmini_rel=node_summary(10 ** (p[..., 5] - truth[..., 5]) - 1, groups, nages)),
                color=summarize(pgi - tgi, groups), mag=summarize(pi - ti, groups), perp=summarize(perp, groups),
                logTe=summarize(p[..., 0] - truth[..., 0], groups), logL=summarize(p[..., 1] - truth[..., 1], groups),
                dmini_rel=summarize(10 ** (p[..., 5] - truth[..., 5]) - 1, groups),
                mini_rel=summarize(10 ** (p[..., 4] - truth[..., 4]) - 1, groups))
            # worst node for colour on upper RGB / TO
            for g in ["TO", "upRGB", "tip"]:
                e = np.abs(pgi - tgi)[:, groups[g]].max(1)
                k = int(np.argmax(e))
                r.setdefault("worst_color_node", {})[g] = sres["test_nodes"][k] + [float(e[k])]
            if name.startswith("grid"):
                pm = np.asarray(jax.vmap(lambda x, y, m=name[5:]: sub.interp_mags(x, y, m))(la, mh))
                r["direct_mags"] = dict(color=summarize((pm[..., 0] - pm[..., 2]) - (tmags[..., 0] - tmags[..., 2]), groups),
                                        mag=summarize(pm[..., 2] - tmags[..., 2], groups))
            sres["methods"][name] = r
            for bname, bv in r["bynode"]["color"].items():
                print(split, name, bname, "colour: median-over-isochrones of worst |d(g-i)| by phase:",
                      {g: round(v["median"], 4) for g, v in bv.items()}, flush=True)
        if split == "A":
            # BC network accuracy vs PARSEC magnitudes at held-out nodes
            results["bc_accuracy"] = dict(color=summarize(tgi - (tmags[..., 0] - tmags[..., 2]), groups),
                                          mag=summarize(ti - tmags[..., 2], groups))
            np.savez(os.path.join(a.workdir, "eval_A_preds.npz"), truth=truth, tgi=tgi, ti=ti,
                     nodes=np.array(sres["test_nodes"]), **{k: v for k, v in preds.items()})
        results["splits"][split] = sres
        atomic_json(os.path.join(a.workdir, "results_partial.json"), results)

    # ---------------------------------------------------------- speed
    results["speed"] = speed_bench(full, d, a.workdir)
    # ---------------------------------------------------------- smoothness
    results["smooth"] = smooth_bench(full, d, a.workdir, bc)
    results["memory"] = dict(grid_values_bytes_f32=int(full.values.size * 4))
    for c in MLP_CONFIGS:
        fn = os.path.join(a.workdir, f"mlp_A_{c}.npz")
        if os.path.exists(fn):
            results["memory"][f"mlp_{c}_params_bytes_f32"] = MLPEmulator.load(fn).nparams * 4
    results["memory"]["bc_params_bytes_f32"] = bc.nparams * 4
    atomic_json(os.path.join(a.workdir, "results.json"), results)
    print(json.dumps(results["speed"], indent=1))


def timeit(f, *args, n=20):
    import jax
    jax.block_until_ready(f(*args))
    t0 = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(f(*args))
    return (time.perf_counter() - t0) / n


def speed_bench(full, d, workdir):
    import jax
    import jax.numpy as jnp
    from popjax.emulator import MLPEmulator
    out = {"device": str(jax.devices()[0]), "ncpu_visible": os.cpu_count()}
    rng = np.random.default_rng(1)
    for nb in [1, 100]:
        la = jnp.asarray(rng.uniform(7.2, 10.1, nb), jnp.float32)
        mh = jnp.asarray(rng.uniform(-2.1, 0.25, nb), jnp.float32)
        for meth in ["linear", "cubic"]:
            f = jax.jit(jax.vmap(lambda x, y, m=meth: full(x, y, m)))
            g = jax.jit(jax.vmap(jax.jacfwd(lambda x, y, m=meth: full(x, y, m), argnums=(0, 1))))
            out[f"grid_{meth}_n{nb}_s"] = timeit(f, la, mh)
            out[f"grid_{meth}_jac_n{nb}_s"] = timeit(g, la, mh)
        ne = full.neep
        eep = jnp.arange(ne, dtype=jnp.float32)
        for c in MLP_CONFIGS:
            fn = os.path.join(workdir, f"mlp_A_{c}.npz")
            if not os.path.exists(fn):
                continue
            emu = MLPEmulator.load(fn)

            def one(x, y, emu=emu):
                X = jnp.stack([eep, jnp.full(ne, x), jnp.full(ne, y)], -1)
                return emu(X)
            f = jax.jit(jax.vmap(one))
            g = jax.jit(jax.vmap(jax.jacfwd(one, argnums=(0, 1))))
            out[f"mlp_{c}_n{nb}_s"] = timeit(f, la, mh)
            out[f"mlp_{c}_jac_n{nb}_s"] = timeit(g, la, mh)
    return out


def smooth_bench(full, d, workdir, bc):
    """Sweep log age at fixed [M/H]; colour and d colour / d log age at fixed EEPs."""
    import jax
    import jax.numpy as jnp
    from popjax.emulator import MLPEmulator
    na, nm = d["values"].shape[:2]
    tra, trm, _ = split_indices("A", na, nm)
    sub = full.subset(tra, trm)
    jm = int(np.argmin(np.abs(d["mh"] + 0.7)))  # [M/H] closest to -0.7
    mh0 = float(d["mh"][jm])
    eeps = {"TO": 195, "lowRGB": 330, "upRGB": 470}
    ages = jnp.linspace(8.0, 10.15, 1500)

    def color_of(vals, e):
        x = jnp.stack([vals[e, 0], vals[e, 2], mh0])
        b = bc(x[None])[0]
        return (b[2] - b[0])  # g - i = BC_i - BC_g (Mbol cancels)

    funcs = {"grid_linear": lambda x, e: color_of(sub(x, mh0, "linear"), e),
             "grid_cubic": lambda x, e: color_of(sub(x, mh0, "cubic"), e)}
    best = None
    for c in ["c2", "c1", "c0"]:
        fn = os.path.join(workdir, f"mlp_A_{c}.npz")
        if os.path.exists(fn):
            best = c
            emu = MLPEmulator.load(fn)
            ne = full.neep

            def fm(x, e, emu=emu):
                X = jnp.stack([jnp.arange(ne, dtype=jnp.float32), jnp.full(ne, x), jnp.full(ne, mh0)], -1)
                return color_of(emu(X), e)
            funcs[f"mlp_{c}"] = fm
            break
    out = {"mh": mh0, "eeps": eeps, "mlp": best}
    curves = {}
    for name, f in funcs.items():
        for g, e in eeps.items():
            v = np.asarray(jax.jit(jax.vmap(lambda x: f(x, e)))(ages))
            dv = np.asarray(jax.jit(jax.vmap(jax.grad(lambda x: f(x, e))))(ages))
            curves[f"{name}_{g}"] = v
            curves[f"{name}_{g}_d"] = dv
            # roughness: total variation of the derivative per dex of age
            out.setdefault(name, {})[g] = dict(deriv_tv=float(np.abs(np.diff(dv)).sum() / (ages[-1] - ages[0])),
                                               deriv_maxjump=float(np.abs(np.diff(dv)).max()))
    # truth at all nodes (incl. held-out) at that [M/H]
    for g, e in eeps.items():
        curves[f"truth_{g}"] = np.array([float(color_of(jnp.asarray(d["values"][i, jm]), e)) for i in range(na)])
    np.savez(os.path.join(workdir, "smooth_curves.npz"), ages=np.asarray(ages), node_ages=d["logage"],
             train_ages=d["logage"][tra], **curves)
    return out


def cmd_figures(a):
    """Figures for the docs (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open(os.path.join(a.workdir, "results.json")))
    os.makedirs(a.figdir, exist_ok=True)
    # 1. smoothness
    s = np.load(os.path.join(a.workdir, "smooth_curves.npz"))
    names = [k[:-3] for k in s.files if k.endswith("_TO") and not k.startswith("truth")]
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for j, g in enumerate(["TO", "lowRGB", "upRGB"]):
        for n in names:
            ax[0, j].plot(s["ages"], s[f"{n}_{g}"], label=n, lw=1)
            ax[1, j].plot(s["ages"], s[f"{n}_{g}_d"], lw=1)
        held = ~np.isin(s["node_ages"], s["train_ages"])
        ax[0, j].plot(s["node_ages"][~held], s[f"truth_{g}"][~held], "ko", ms=4, label="training node")
        ax[0, j].plot(s["node_ages"][held], s[f"truth_{g}"][held], "rx", ms=6, label="held-out node")
        ax[0, j].set_xlim(8.0, 10.15)
        ax[0, j].set_title(f"{g} (EEP {res['smooth']['eeps'][g]}), [M/H]={res['smooth']['mh']:.2f}")
        ax[1, j].set_xlabel("log age")
    ax[0, 0].set_ylabel("g - i")
    ax[1, 0].set_ylabel("d(g-i)/d log age")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figdir, "smoothness_age_sweep.png"), dpi=110)
    # 2. CMDs of the worst held-out nodes (split A)
    p = np.load(os.path.join(a.workdir, "eval_A_preds.npz"))
    meths = [k for k in p.files if k.startswith(("grid", "mlp"))]
    nodes = p["nodes"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 6))
    # choose nodes: worst upRGB colour for best MLP, an old one, a young one
    mlps = [m for m in meths if m.startswith("mlp")]
    best = sorted(mlps)[-1] if mlps else "grid_cubic"
    w = res["splits"]["A"]["methods"][best]["worst_color_node"]["upRGB"]
    picks = [int(np.argmin(np.hypot(nodes[:, 0] - w[0], nodes[:, 1] - w[1]))),
             int(np.argmin(np.hypot(nodes[:, 0] - 10.08, nodes[:, 1] + 1.45))),
             int(np.argmin(np.hypot(nodes[:, 0] - 9.24, nodes[:, 1] + 0.45)))]
    import jax.numpy as jnp
    from popjax.emulator import MLPEmulator
    bc = MLPEmulator.load(os.path.join(a.workdir, "bc.npz"))
    for ax_, k in zip(ax, picks):
        mh = nodes[k, 1]

        def ph(v):
            x = np.column_stack([v[:, 0], v[:, 2], np.full(len(v), mh)])
            b = np.asarray(bc(jnp.asarray(x, jnp.float32)))
            mb = MBOL_SUN - 2.5 * v[:, 1]
            return (b[:, 2] - b[:, 0]), mb - b[:, 2]
        ax_.plot(p["tgi"][k], p["ti"][k], "k-", lw=3, alpha=0.3, label="truth (held out)")
        for m in ["grid_linear", "grid_cubic", best]:
            c, i = ph(p[m][k])
            ax_.plot(c, i, lw=1, label=m)
        ax_.invert_yaxis()
        ax_.set_title(f"log age {nodes[k,0]:.2f}, [M/H] {mh:.2f}")
        ax_.set_xlabel("g - i")
    ax[0].set_ylabel("M_i")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figdir, "heldout_cmds.png"), dpi=110)
    # 3. error along EEP (split A): median and 90th percentile over held-out nodes with log age >= 8
    groups = phase_groups()
    sel = nodes[:, 0] >= 8.0
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    cols = {"grid_linear": "C0", "grid_cubic": "C1", best: "C2"}
    for m in ["grid_linear", "grid_cubic", best]:
        pv = p[m]
        x = [np.column_stack([pv[k][:, 0], pv[k][:, 2], np.full(pv.shape[1], nodes[k, 1])]) for k in range(len(nodes))]
        bb = np.asarray(bc(jnp.asarray(np.concatenate(x), jnp.float32))).reshape(len(nodes), pv.shape[1], -1)
        mb = MBOL_SUN - 2.5 * pv[..., 1]
        gi = bb[..., 2] - bb[..., 0]
        ii = mb - bb[..., 2]
        for a_, e in zip(ax, [np.abs(gi - p["tgi"])[sel], np.abs(ii - p["ti"])[sel]]):
            a_.semilogy(np.median(e, 0) + 1e-6, color=cols[m], lw=1.2, label=f"{m} median")
            a_.semilogy(np.percentile(e, 90, axis=0) + 1e-6, color=cols[m], lw=0.8, ls="--", label=f"{m} 90%")
    for a_ in ax:
        a_.axhline(0.01, color="k", ls=":", lw=0.8)
        a_.axhline(0.005, color="k", ls=":", lw=0.8)
        for g, idx in groups.items():
            a_.axvline(idx[0], color="0.8", lw=0.5)
    ylim = ax[0].get_ylim()
    for g, idx in groups.items():
        ax[0].text(idx.mean(), ylim[1] * 0.6, g, ha="center", fontsize=8)
    ax[0].set_ylabel("|d(g-i)| at fixed EEP")
    ax[1].set_ylabel("|d M_i| at fixed EEP")
    ax[1].set_xlabel("EEP")
    ax[0].legend(fontsize=7, ncol=3)
    ax[0].set_title(f"Split A (every other age held out), {sel.sum()} held-out isochrones with log age >= 8")
    fig.tight_layout()
    fig.savefig(os.path.join(a.figdir, "error_vs_eep_splitA.png"), dpi=110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "train", "trainbc", "evaluate", "figures"])
    p.add_argument("--workdir", default="work")
    p.add_argument("--parsec", default=os.path.expanduser("~/projects/chronos/chronos/data/parsec_grid.fits.gz"))
    p.add_argument("--source", default="parsec", choices=["parsec", "mist"])
    p.add_argument("--isodir", default="")
    p.add_argument("--split", default="A")
    p.add_argument("--config", default="c1")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--figdir", default="docs/figures")
    p.add_argument("--x64", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    {"build": cmd_build, "train": cmd_train, "trainbc": cmd_trainbc,
     "evaluate": cmd_evaluate, "figures": cmd_figures}[a.cmd](a)


if __name__ == "__main__":
    main()
