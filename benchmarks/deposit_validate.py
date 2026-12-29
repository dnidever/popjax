#!/usr/bin/env python
"""Validate the deposition engine against an independent Monte Carlo simulation.

Subcommands:

  mc      one SSP box: analytic model Hess diagram vs. a Monte Carlo
          population drawn independently.  The Monte Carlo differs from the
          engine on purpose: continuous ages, isochrones built straight from
          the MIST tracks (not the interpolated EEP grid), exact BC(A_V)
          extinction (not linearized), random binaries, random errors and
          completeness.  Also checks gradients against finite differences.
  timing  speed of hess() and value_and_grad for a realistic SFH basis.

Outputs JSON (and figures for ``mc``) in --outdir.
"""

import argparse
import json
import os
import time

import numpy as np


def sigma_fn(m):
    """Photometric error model (mag): 0.01 floor, rising to ~0.1 at 25.5."""
    return np.minimum(0.01 + 0.09 * 10 ** (0.4 * (np.asarray(m) - 25.5)), 0.6)


def comp_fn(m):
    """Completeness: logistic, 50% at 25.8."""
    return 1.0 / (1.0 + np.exp((np.asarray(m) - 25.8) / 0.25))


def setup(a, components):
    import jax.numpy as jnp
    from popjax.bc import BCTable
    from popjax.hess import HessGrid, Response
    from popjax.isogrid import EEPGrid
    from popjax.model import CMDModel
    grid = EEPGrid.load(a.grid)
    bct = BCTable.load(a.bc)
    hg = HessGrid(color_range=(-0.5, 2.0), dcolor=0.05, mag_range=(16.0, 26.5), dmag=0.1,
                  blue="DECam_g", red="DECam_i", step=a.step, pad=1.0)
    R = Response.gaussian(hg, sigma_fn, sigma_fn, comp_blue=comp_fn, comp_red=comp_fn)
    t0 = time.time()
    sub = None if a.subdl is None else np.round(np.arange(7.0, 10.2 + 1e-9, a.subdl), 4)
    model = CMDModel(grid, bct, R, components, nsub=a.nsub, nq=a.nq, sub_logage=sub)
    return grid, bct, hg, R, model, time.time() - t0


def cmd_mc(a):
    import jax
    import jax.numpy as jnp
    from popjax.bc import BCTable
    from popjax.hess import poisson_lr
    from popjax.imf import kroupa
    from popjax.tracks import TrackSet, make_isochrones, iso_columns

    os.makedirs(a.outdir, exist_ok=True)
    lo, hi, feh = a.box
    comps = [(lo, hi, feh)]
    grid, bct, hg, R, model, tbuild = setup(a, comps)
    p = dict(mass=jnp.array([a.mass]), dmod=a.dmod, av=a.av, alpha=jnp.array([1.3, 2.3]), fb=a.fb)
    hmod = np.asarray(jax.jit(model.hess)(p))

    # ---------------- Monte Carlo
    rng = np.random.default_rng(a.seed)
    imf = kroupa()
    mg = np.geomspace(imf.mnorm[0], imf.mnorm[1], 40001)
    cdf = np.concatenate([[0.0], np.cumsum(np.asarray(imf.number(mg[:-1], np.diff(mg))))])
    cdf /= cdf[-1]
    mean_m = float(imf.mass(imf.mnorm[0], imf.mnorm[1] - imf.mnorm[0]) / imf.number(imf.mnorm[0], imf.mnorm[1] - imf.mnorm[0]))
    qmean = (1 + 0.1) / 2
    nsys = int(a.mass / (mean_m * (1 + a.fb * qmean)))
    M1 = np.interp(rng.random(nsys), cdf, mg)
    isbin = rng.random(nsys) < a.fb
    q = rng.uniform(0.1, 1.0, nsys)
    mass_formed = M1.sum() + (q * M1)[isbin].sum()
    # ages uniform in linear time over the box; 400 isochrones straight from the tracks
    ts = TrackSet.load(os.path.join(a.cachedir, f"tracks_feh{feh:+.2f}.npz")).repaired()
    nage = 400
    tl = np.linspace(10 ** lo, 10 ** hi, nage + 1)
    tl = np.log10(0.5 * (tl[1:] + tl[:-1]))
    iso = make_isochrones(ts, tl)
    iage = rng.integers(0, nage, nsys)
    A = np.full(nsys, np.inf)
    B = np.full(nsys, np.inf)
    bcj = jax.jit(lambda te, l, g, f: bct.mags(te, l, g, f, a.av))
    for k in range(nage):
        s = np.where(iage == k)[0]
        c = iso_columns(iso, k)
        keep = c["eep"] <= a.maxeep                     # same phases as the engine's grid
        mi = c["initial_mass"][keep]
        cols = {n: c[n][keep] for n in ("log_Teff", "log_L", "log_g", "feh_surf")}

        def mags_at(m):
            ok = (m >= mi[0]) & (m <= mi[-1])
            out = np.full((len(m), 2), np.inf)
            if ok.any():
                v = {n: np.interp(m[ok], mi, cols[n]) for n in cols}
                mm = np.asarray(bcj(v["log_Teff"], v["log_L"], v["log_g"], v["feh_surf"]))
                out[ok] = mm[:, [bct.bands.index("DECam_g"), bct.bands.index("DECam_i")]]
            return out

        m1 = mags_at(M1[s])
        sb = s[isbin[s]]
        m2 = mags_at(q[sb] * M1[sb])
        f = 10 ** (-0.4 * m1)
        jb = np.searchsorted(s, sb)
        f[jb] += 10 ** (-0.4 * m2)
        with np.errstate(divide="ignore"):
            mm = -2.5 * np.log10(f) + a.dmod
        A[s], B[s] = mm[:, 0], mm[:, 1]
    vis = np.isfinite(A)
    det = vis & (rng.random(nsys) < comp_fn(A) * comp_fn(B))
    Ao = A[det] + rng.normal(0, 1, det.sum()) * sigma_fn(A[det])
    Bo = B[det] + rng.normal(0, 1, det.sum()) * sigma_fn(B[det])
    hmc = hg.bin_data(Ao, Bo)
    scale = mass_formed / a.mass
    hm = hmod * scale
    plr = float(poisson_lr(jnp.asarray(hm), jnp.asarray(hmc)))
    nb = int((hm > 0.5).sum())
    # per-region summaries: magnitude slices
    me = hg.mag_edges
    rows = []
    for m0 in np.arange(16, 26.5, 1.0):
        j = (me[:-1] >= m0) & (me[:-1] < m0 + 1)
        rows.append(dict(mag=float(m0), model=float(hm[:, j].sum()), mc=float(hmc[:, j].sum())))
    res = dict(box=a.box, mass_formed_mc=float(mass_formed), nsys=nsys, n_detected=int(det.sum()),
               model_total=float(hm.sum()), mc_total=float(hmc.sum()),
               plr=plr, nbins_model_gt_half=nb, plr_per_bin=plr / max(nb, 1), lf_by_mag=rows,
               build_seconds=tbuild)

    # ---------------- gradients vs finite differences
    data = jnp.asarray(hmc)

    def lnl(v):
        q_ = dict(mass=jnp.array([a.mass * scale * jnp.exp(v[0])]), dmod=a.dmod + v[1], av=a.av + v[2],
                  alpha=jnp.array([1.3 + v[3], 2.3 + v[4]]), fb=a.fb + v[5])
        # a small flat background, as any real fit has, keeps empty-model bins finite
        return -0.5 * poisson_lr(model.hess(q_) + a.bkg, data)

    f = jax.jit(lnl)
    g = np.asarray(jax.jit(jax.grad(lnl))(jnp.zeros(6)))
    fd, fd_small = [], []
    for k, h in enumerate([1e-3, 2e-3, 2e-3, 2e-3, 2e-3, 2e-3]):
        e = np.zeros(6); e[k] = h
        fd.append((float(f(jnp.asarray(e))) - float(f(jnp.asarray(-e)))) / (2 * h))
        e[k] = h / 10
        fd_small.append((float(f(jnp.asarray(e))) - float(f(jnp.asarray(-e)))) / (2 * h / 10))
    res["grad"] = dict(names=["lnmass", "dmod", "av", "alpha1", "alpha2", "fb"], jax=g.tolist(), fd=fd, fd_small_step=fd_small)
    print(json.dumps({k: v for k, v in res.items() if k != "lf_by_mag"}, indent=1))
    for r in rows:
        print(r)
    with open(os.path.join(a.outdir, "mc.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    np.savez(os.path.join(a.outdir, "mc_hess.npz"), model=hm, mc=hmc, color_edges=hg.color_edges, mag_edges=hg.mag_edges)
    figures(a.outdir, hm, hmc, hg)


def figures(outdir, hm, hmc, hg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [hg.color_edges[0], hg.color_edges[-1], hg.mag_edges[-1], hg.mag_edges[0]]
    fig, ax = plt.subplots(1, 4, figsize=(17, 6), constrained_layout=True)
    vmax = np.log10(max(hm.max(), 1))
    for k, (h, t) in enumerate([(hmc, "Monte Carlo (counts)"), (hm, "popjax model (expected)")]):
        ax[k].imshow(np.log10(np.maximum(h.T, 0.1)), extent=ext, aspect="auto", vmin=-1, vmax=vmax, cmap="viridis")
        ax[k].set_title(t)
    z = (hmc - hm) / np.sqrt(np.maximum(hm, 1.0))
    im = ax[2].imshow(z.T, extent=ext, aspect="auto", vmin=-4, vmax=4, cmap="RdBu_r")
    ax[2].set_title("(MC - model) / sqrt(model)")
    fig.colorbar(im, ax=ax[2])
    mc_lf, mo_lf = hmc.sum(0), hm.sum(0)
    mc_ = 0.5 * (hg.mag_edges[1:] + hg.mag_edges[:-1])
    ax[3].semilogy(mc_, mc_lf, "k.", label="Monte Carlo")
    ax[3].semilogy(mc_, mo_lf, "r-", label="model")
    ax[3].set_xlabel("i"); ax[3].set_title("luminosity function"); ax[3].legend()
    for k in range(3):
        ax[k].set_xlabel("g - i"); ax[k].set_ylabel("i")
    fig.savefig(os.path.join(outdir, "mc_vs_model.png"), dpi=110)


def cmd_timing(a):
    import jax
    import jax.numpy as jnp
    from popjax.hess import poisson_lr
    from popjax.model import components_grid
    os.makedirs(a.outdir, exist_ok=True)
    edges = np.round(np.arange(8.0, 10.11, 0.1), 2)
    comps = components_grid(edges, a.fehs)
    grid, bct, hg, R, model, tbuild = setup(a, comps)
    nc = len(comps)
    p = dict(mass=jnp.full(nc, 1e4), dmod=18.5, av=0.1, alpha=jnp.array([1.3, 2.3]), fb=0.3)
    hj = jax.jit(model.hess)
    data = jnp.asarray(np.random.default_rng(1).poisson(np.asarray(hj(p)) + 0.01))

    def lnl(p):
        return -0.5 * poisson_lr(model.hess(p), data)

    vg = jax.jit(jax.value_and_grad(lnl))
    bj = jax.jit(model.basis)
    out = dict(ncomp=nc, sub_ages=int(model.tw.shape[1]), npoints=int(model.points.M0.size // 2 * (1 + model.points.q.shape[0])),
               fine_grid=[hg.na, hg.nb], hess_shape=list(hg.shape), build_seconds=tbuild)
    for name, fn in [("hess", lambda: hj(p)), ("value_and_grad", lambda: vg(p)), ("basis", lambda: bj(p))]:
        t0 = time.time(); jax.block_until_ready(fn()); tc = time.time() - t0
        ts = []
        for _ in range(5):
            t0 = time.time(); jax.block_until_ready(fn()); ts.append(time.time() - t0)
        out[name] = dict(first_call_s=tc, median_s=float(np.median(ts)))
    print(json.dumps(out, indent=1))
    with open(os.path.join(a.outdir, f"timing_nf{len(a.fehs)}.json"), "w") as fo:
        json.dump(out, fo, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["mc", "timing"])
    ap.add_argument("--grid", required=True)
    ap.add_argument("--bc", required=True)
    ap.add_argument("--cachedir")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--box", type=float, nargs=3, default=[9.6, 9.7, -1.0])
    ap.add_argument("--mass", type=float, default=2e5)
    ap.add_argument("--dmod", type=float, default=18.5)
    ap.add_argument("--av", type=float, default=0.15)
    ap.add_argument("--fb", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bkg", type=float, default=0.01, help="background per Hess bin in the gradient check")
    ap.add_argument("--nsub", type=int, default=4)
    ap.add_argument("--maxeep", type=int, default=605, help="last MIST EEP in the Monte Carlo: 605 (RGB tip) or 808 (HB grid)")
    ap.add_argument("--nq", type=int, default=10)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--subdl", type=float, default=None, help="sub-age spacing (dex) inside each SFH box; default: grid nodes")
    ap.add_argument("--fehs", type=float, nargs="+", default=[-1.5, -1.0, -0.5])
    a = ap.parse_args()
    {"mc": cmd_mc, "timing": cmd_timing}[a.cmd](a)


if __name__ == "__main__":
    main()
