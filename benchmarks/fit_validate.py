#!/usr/bin/env python
"""Mock-recovery tests of the popjax NUTS fitter.

Each mock is a Poisson draw of CMDModel.hess at a known truth (plus a flat
background), with the same Hess grid, errors and completeness as
deposit_validate.py.  The fit starts from offset values, finds the MAP and
runs NUTS; we record the posterior summaries, where the truth falls in each
marginal (its quantile), diagnostics and timing.

  python fit_validate.py run --seed 3 --outdir ...      one mock -> fit_seed003.json
  python fit_validate.py collect --outdir ...           coverage over all mocks

Configuration: --ages (log age box edges) x --fehs components.
"""

import argparse
import glob
import json
import os
import time

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I drops the script dir
from deposit_validate import comp_fn, sigma_fn  # noqa: E402


def make_model(a):
    from popjax.bc import BCTable
    from popjax.hess import HessGrid, Response
    from popjax.isogrid import EEPGrid
    from popjax.model import CMDModel, components_grid
    grid = EEPGrid.load(a.grid)
    bct = BCTable.load(a.bc)
    hg = HessGrid(color_range=(-0.5, 2.0), dcolor=0.05, mag_range=(16.0, 26.5), dmag=0.1,
                  blue="DECam_g", red="DECam_i", step=a.step, pad=1.0)
    R = Response.gaussian(hg, sigma_fn, sigma_fn, comp_blue=comp_fn, comp_red=comp_fn)
    edges = np.round(np.arange(a.ages[0], a.ages[1] + 1e-9, a.ages[2]), 3)
    comps = components_grid(edges, a.fehs)
    return CMDModel(grid, bct, R, comps, nsub=a.nsub, nq=a.nq), comps, hg


def truth_sfh(comps, total, rng):
    """A smooth, realistic SFH: two age bursts on a declining background,
    with an age-metallicity relation (older = more metal-poor)."""
    la = np.array([0.5 * (lo + hi) for lo, hi, _ in comps])
    fe = np.array([f for *_, f in comps])
    t = 10 ** la / 1e9
    sfr = 0.4 + np.exp(-0.5 * ((la - 9.9) / 0.12) ** 2) + 0.5 * np.exp(-0.5 * ((la - 9.3) / 0.1) ** 2)
    feh_age = -0.4 - 0.12 * t                                  # AMR: -0.5 at 1 Gyr, -1.6 at 10 Gyr
    wz = np.exp(-0.5 * ((fe - feh_age) / 0.35) ** 2)
    dt = np.array([10 ** hi - 10 ** lo for lo, hi, _ in comps])
    m = sfr * wz * dt * rng.uniform(0.8, 1.25, len(comps))
    return m / m.sum() * total


def bursty_sfh(comps, total, rng):
    """A bursty SFH: three single-bin bursts (log age 8.45, 9.15, 9.75; 2-4x
    the mean SFR of the surrounding background) on a low constant SFR, with
    the same age-metallicity relation as truth_sfh."""
    la = np.array([0.5 * (lo + hi) for lo, hi, _ in comps])
    fe = np.array([f for *_, f in comps])
    t = 10 ** la / 1e9
    sfr = np.full(len(comps), 0.2)
    for c, amp in zip((8.45, 9.15, 9.75), (3.0, 4.0, 2.0)):
        sfr = sfr + amp * rng.uniform(0.7, 1.4) * (np.abs(la - c) < 0.04)
    feh_age = -0.4 - 0.12 * t
    wz = np.exp(-0.5 * ((fe - feh_age) / 0.35) ** 2)
    dt = np.array([10 ** hi - 10 ** lo for lo, hi, _ in comps])
    m = sfr * wz * dt * rng.uniform(0.8, 1.25, len(comps))
    return m / m.sum() * total


def sfh_prior_args(a):
    sp = {}
    if a.rw_order:
        sp["order"] = a.rw_order
        if a.rw_sigma_scale:
            sp["sigma_scale"] = a.rw_sigma_scale
        else:
            sp["sigma"] = a.rw_sigma
        if a.rw_nu:
            sp["nu"] = a.rw_nu
    if a.feh_sigma:
        sp["feh_sigma"] = a.feh_sigma
    if a.dirichlet_a:
        sp["dirichlet_a"] = a.dirichlet_a
    return sp or None


def cmd_run(a):
    import jax
    import jax.numpy as jnp
    from popjax.fit import Posterior, map_fit, nuts
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, f"fit_seed{a.seed:03d}.json")
    if os.path.exists(out) and not a.force:
        print("exists", out); return
    print("devices", jax.devices(), flush=True)
    t0 = time.time()
    model, comps, hg = make_model(a)
    tbuild = time.time() - t0
    rng = np.random.default_rng(a.seed)
    sfh_fn = bursty_sfh if a.sfh == "bursty" else truth_sfh
    truth = dict(mass=jnp.asarray(sfh_fn(comps, a.total, rng), jnp.float32), dmod=a.dmod, av=a.av,
                 alpha=jnp.array([1.3, 2.3]), fb=a.fb)
    if a.random_nonlin:
        truth.update(dmod=a.dmod + rng.uniform(-0.1, 0.1), av=a.av * rng.uniform(0.5, 1.5),
                     alpha=jnp.array([1.3 + 0.3 * rng.normal(), 2.3 + rng.uniform(-0.3, 0.3)]),
                     fb=rng.uniform(0.2, 0.5))
    start = dict(dmod=float(truth["dmod"]) + 0.05, av=max(float(truth["av"]) - 0.05, 0.02),
                 alpha=jnp.array([1.3, 2.3]), fb=0.3)
    if a.zp_sigma or "zp" in a.fit:
        # per-band zero points: truth drawn N(0, zp_sigma) in the free bands, 0 elsewhere
        zt = np.zeros(2)
        zt[a.zp_free] = a.zp_sigma * rng.normal(size=len(a.zp_free))
        truth["zp"] = jnp.asarray(zt, jnp.float32)
        start["zp"] = jnp.zeros(2)
    if a.sfh == "prior":
        # SFH drawn from the fit's own mass prior: ln f_k ~ N(ln f0_k, sigma), f0 = equal share of
        # the counts (computed exactly as Posterior does, at the start parameters), total fixed
        B = jax.jit(model.basis)(dict(start, mass=jnp.ones(1)))
        lnf0 = -np.log(np.maximum(np.asarray(B).reshape(B.shape[0], -1).sum(1), 1e-30))
        lnf0 -= np.log(np.exp(lnf0 - lnf0.max()).sum()) + lnf0.max()
        lnf = lnf0 + a.lnmass_sigma * rng.normal(size=len(comps))
        truth["mass"] = jnp.asarray(a.total * np.exp(lnf - lnf.max()) / np.exp(lnf - lnf.max()).sum(), jnp.float32)
    hmod = np.asarray(jax.jit(model.hess)(truth))
    data = rng.poisson(hmod + a.bkg)
    priors = dict(av=(float(truth["av"]), a.av_prior_sigma)) if a.av_prior_sigma else None
    post = Posterior(model, data, start, bkg=a.bkg, fit=tuple(a.fit), mass_prior=a.mass_prior, priors=priors,
                     lnmass_sigma=a.lnmass_sigma, mass_param=a.mass_param,
                     soft_stars=a.soft_stars, sfh_prior=sfh_prior_args(a), components=comps,
                     zp_free=a.zp_free)
    tfit0 = time.time()
    if a.fast:
        from popjax.fit import fast_fit
        res, finfo = fast_fit(post, nchains=a.nchains, nwarmup=a.nwarmup, ndraws=a.ndraws, seed=a.seed,
                              max_tree_depth=a.max_tree_depth,
                              second_order=() if a.second_order == ["none"] else tuple(a.second_order),
                              ncheck=a.ncheck, dense_mass=a.dense_mass, precondition=a.precondition,
                              h={k: float(v) for k, v in (x.split("=") for x in a.h)} if a.h else None,
                              target_accept=a.target_accept,
                              pilot=a.pilot)
        th_map = jnp.asarray(finfo["theta_map"], post.data.dtype)
        minfo = dict(seconds=finfo["map_seconds"], niter=[r["map_iter"] for r in finfo["rounds"]])
        gpost = finfo["post"]
    else:
        th_map, minfo = map_fit(post, verbose=True)
        gpost = post
    pmap = post.physical(np.asarray(th_map)[None])
    print(f"MAP in {minfo['seconds']:.1f}s, {minfo['niter']} iters", {k: np.round(v[0], 4).tolist() for k, v in pmap.items() if k != "mass"}, flush=True)
    if not a.fast:
        res = nuts(post, th_map, nchains=a.nchains, nwarmup=a.nwarmup, ndraws=a.ndraws, seed=a.seed,
                   dense_mass=a.dense_mass, max_tree_depth=a.max_tree_depth,
                   precondition=None if a.no_laplace else a.precondition, chain_method=a.chain_method,
                   pilot=a.pilot)
    tfit = time.time() - tfit0
    vg = jax.jit(jax.value_and_grad(gpost.logdensity))
    jax.block_until_ready(vg(th_map)); t1 = time.time()
    for _ in range(5):
        jax.block_until_ready(vg(th_map))
    tgrad = (time.time() - t1) / 5
    # where the truth falls in each marginal
    th_true = post.to_theta({k: np.asarray(v) for k, v in truth.items()})   # sfh_sigma (if free): its start value
    flat = res.theta.reshape(-1, post.ndim)
    qtrue = (flat < th_true[None]).mean(0)
    # SFH summaries: total mass, and mass in coarse age groups (sums over feh)
    la = np.array([0.5 * (lo + hi) for lo, hi, _ in comps])
    groups = {"<9.0": la < 9.0, "9.0-9.5": (la >= 9.0) & (la < 9.5), "9.5-9.8": (la >= 9.5) & (la < 9.8), ">9.8": la >= 9.8}
    ms = res.samples["mass"].reshape(-1, len(comps))
    tm = np.asarray(truth["mass"])
    derived = {"total": (ms.sum(1), tm.sum())}
    for g, sel in groups.items():
        derived["mass" + g] = (ms[:, sel].sum(1), tm[sel].sum())
    feh = np.array([c[2] for c in comps])
    derived["mean_feh"] = ((ms * feh).sum(1) / ms.sum(1), (tm * feh).sum() / tm.sum())
    dsum = {k: dict(q16_50_84=np.quantile(v, [0.16, 0.5, 0.84]).tolist(), truth=float(t), qtrue=float((v < t).mean()))
            for k, (v, t) in derived.items()}
    # age-marginal SFH (mass summed over [Fe/H] per age bin): the SFH bias test
    ages = np.unique(la)
    am = np.stack([ms[:, la == x].sum(1) for x in ages], 1)
    at = np.array([tm[la == x].sum() for x in ages])
    age_sfh = dict(log_age=ages.tolist(), truth=at.tolist(), q16_50_84=np.quantile(am, [0.16, 0.5, 0.84], axis=0).tolist(),
                   qtrue=(am < at[None]).mean(0).tolist())
    if "sfh_sigma" in res.samples:
        dsum["sfh_sigma"] = dict(q16_50_84=np.quantile(res.samples["sfh_sigma"], [0.16, 0.5, 0.84]).tolist(), truth=float("nan"), qtrue=float("nan"))
    d = res.diagnostics
    rec = dict(seed=a.seed, ncomp=len(comps), comps=comps, ndata=int(data.sum()), ndim=post.ndim, names=post.names,
               truth={k: np.asarray(v).tolist() for k, v in truth.items()}, theta_true=th_true.tolist(),
               map=dict(theta=np.asarray(th_map).tolist(), seconds=minfo["seconds"], niter=minfo["niter"]),
               post_q16_50_84=np.quantile(flat, [0.16, 0.5, 0.84], axis=0).tolist(), qtrue=qtrue.tolist(),
               derived=dsum, age_sfh=age_sfh, build_seconds=tbuild, grad_seconds=tgrad, fit_seconds=tfit, device=str(jax.devices()[0]),
               diagnostics={k: v for k, v in d.items() if k != "logdensity"},
               config=dict(vars(a)))
    for k in ("dmod", "av", "fb"):
        if k in post.slices:
            j = post.slices[k].start
            print(f"{k}: truth {th_true[j]:.4f}  post {np.quantile(flat[:, j], [0.16, 0.5, 0.84]).round(4)}  q {qtrue[j]:.2f}")
    print({k: (round(v["truth"], 3), [round(x, 3) for x in v["q16_50_84"]]) for k, v in dsum.items()})
    print(f"rhat_max {d['rhat_max']:.3f} ess_min {d['ess_min']:.0f} div {d['divergences']} leapfrogs {d['mean_leapfrogs']:.1f} "
          f"grad {tgrad:.2e}s  ESS/s {d['ess_per_second']:.3f}  fit wall {tfit:.1f}s", flush=True)
    np.savez_compressed(os.path.join(a.outdir, f"samples_seed{a.seed:03d}.npz"), theta=res.theta.astype(np.float32),
                        data=data, model=hmod)
    with open(out + ".tmp", "w") as fo:
        json.dump(rec, fo, indent=1)
    os.replace(out + ".tmp", out)


def cmd_collect(a):
    fs = sorted(glob.glob(os.path.join(a.outdir, "fit_seed*.json")))
    R = [json.load(open(f)) for f in fs]
    bad = [r["seed"] for r in R if not np.all(np.isfinite(r["map"]["theta"]))]
    R = [r for r in R if r["seed"] not in bad]                 # failed fits are counted, not scored
    names = R[0]["names"]
    Q = np.array([r["qtrue"] for r in R])                       # (nmock, ndim)
    inside68 = (Q > 0.16) & (Q < 0.84)
    inside95 = (Q > 0.025) & (Q < 0.975)
    nonlin = [i for i, n in enumerate(names) if not n.startswith(("lnmass", "spmass"))]
    lnm = [i for i, n in enumerate(names) if n.startswith(("lnmass", "spmass"))]
    out = dict(nmock=len(R), failed_seeds=bad,
               per_param={names[i]: dict(cov68=float(inside68[:, i].mean()), cov95=float(inside95[:, i].mean()),
                                         qtrue=Q[:, i].round(3).tolist()) for i in nonlin},
               lnmass_cov68=float(inside68[:, lnm].mean()), lnmass_cov95=float(inside95[:, lnm].mean()))
    dk = R[0]["derived"].keys()
    out["derived"] = {}
    for k in dk:
        q = np.array([r["derived"][k]["qtrue"] for r in R])
        out["derived"][k] = dict(cov68=float(((q > 0.16) & (q < 0.84)).mean()), cov95=float(((q > 0.025) & (q < 0.975)).mean()),
                                 frac_err=[(r["derived"][k]["q16_50_84"][1] - r["derived"][k]["truth"]) / max(abs(r["derived"][k]["truth"]), 1e-9)
                                           for r in R] if k != "mean_feh" else None)
    dg = [r["diagnostics"] for r in R]
    out["diagnostics"] = dict(rhat_max=[d["rhat_max"] for d in dg], ess_min=[d["ess_min"] for d in dg],
                              divergences=[d["divergences"] for d in dg], mean_leapfrogs=[d["mean_leapfrogs"] for d in dg],
                              wall_seconds=[sum(d["warmup_seconds"]) + sum(d["sample_seconds"]) for d in dg],
                              ess_per_second=[d["ess_per_second"] for d in dg], grad_seconds=[r["grad_seconds"] for r in R])
    # 68% coverage over all lnmass with binomial error
    n = inside68[:, lnm].size
    out["lnmass_cov68_err"] = float(np.sqrt(0.68 * 0.32 / n))
    print(json.dumps({k: v for k, v in out.items()}, indent=1))
    with open(os.path.join(a.outdir, "coverage.json"), "w") as fo:
        json.dump(out, fo, indent=1)


def cmd_compare(a):
    """Side-by-side calibration of several run directories: coverage, and the
    z-scores (median - truth) / (half 16-84% width) per parameter."""
    for d in a.outdirs:
        fs = sorted(glob.glob(os.path.join(d, "fit_seed*.json")))
        R = [json.load(open(f)) for f in fs]
        R = [r for r in R if np.all(np.isfinite(r["map"]["theta"]))]
        if not R:
            print(f"=== {d}: no fits"); continue
        n = R[0]["names"]
        Z, C = {}, {}
        for r in R:
            q = np.array(r["post_q16_50_84"]); q = q.T if q.shape[0] == 3 else q
            tt = np.array(r["theta_true"]); sd = (q[:, 2] - q[:, 0]) / 2
            qt = np.array(r["qtrue"])
            for k in [x for x in n if not x.startswith(("lnmass", "spmass", "sfh_"))] + ["lnmass"]:
                idx = [i for i, x in enumerate(n) if x.startswith(("lnmass", "spmass"))] if k == "lnmass" else [n.index(k)]
                Z.setdefault(k, []).extend(((q[idx, 1] - tt[idx]) / sd[idx]).tolist())
                C.setdefault(k, []).extend(((qt[idx] > 0.16) & (qt[idx] < 0.84)).tolist())
        print(f"=== {d}: {len(R)} fits")
        for k in Z:
            z = np.array(Z[k])
            print(f"  {k:9s} cov68 {np.mean(C[k]):.2f}  z mean {z.mean():+.2f} rms {np.sqrt(np.mean(z ** 2)):.2f}")
        for k in R[0]["derived"]:
            if k == "sfh_sigma":
                print(f"  sfh_sigma    posterior median, min/med/max over mocks",
                      np.round(np.percentile([r["derived"][k]["q16_50_84"][1] for r in R], [0, 50, 100]), 3).tolist())
                continue
            q = np.array([r["derived"][k]["qtrue"] for r in R])
            fe = [(r["derived"][k]["q16_50_84"][1] - r["derived"][k]["truth"]) / abs(r["derived"][k]["truth"]) for r in R]
            print(f"  {k:12s} cov68 {((q > 0.16) & (q < 0.84)).mean():.2f}  frac err median {np.median(fe):+.3f} rms {np.sqrt(np.mean(np.square(fe))):.3f}")
        if "age_sfh" in R[0]:
            la = np.array(R[0]["age_sfh"]["log_age"])
            # ln(posterior median / truth) of the mass per age bin (summed over [Fe/H])
            lr = np.array([np.log(np.array(r["age_sfh"]["q16_50_84"])[1] / np.array(r["age_sfh"]["truth"])) for r in R])
            qa = np.array([r["age_sfh"]["qtrue"] for r in R])
            za = []
            for r in R:
                q3 = np.array(r["age_sfh"]["q16_50_84"]); t = np.array(r["age_sfh"]["truth"])
                za.append((np.log(q3[1]) - np.log(t)) / (0.5 * (np.log(q3[2]) - np.log(q3[0]))))
            za = np.array(za)
            bias = lr.mean(0)
            print(f"  age SFH: ln(med/truth) bias per bin, rms over bins {np.sqrt(np.mean(bias ** 2)):.3f}, max |bias| {np.abs(bias).max():.3f} "
                  f"at log age {la[np.argmax(np.abs(bias))]:.2f}; scatter rms {np.sqrt(np.mean(lr ** 2)):.3f}; cov68 {((qa > 0.16) & (qa < 0.84)).mean():.2f}; z rms {np.sqrt(np.mean(za ** 2)):.2f}")
            print("    bias per bin:", " ".join(f"{x:.2f}:{b:+.2f}" for x, b in zip(la, bias)))
        fo = [r["diagnostics"].get("fast", {}).get("ok") for r in R]
        if fo[0] is not None:
            print(f"  fast ok {sum(map(bool, fo))}/{len(fo)}" + ("" if all(fo) else f"  (not ok: {[r['seed'] for r, o in zip(R, fo) if not o]})"))
        dg = [r["diagnostics"] for r in R]
        stats = dict(rhat_max=[x["rhat_max"] for x in dg], ess_min=[x["ess_min"] for x in dg],
                     divergences=[x["divergences"] for x in dg], leapfrogs=[x["mean_leapfrogs"] for x in dg],
                     fit_seconds=[r.get("fit_seconds", np.nan) for r in R],
                     ess_per_s=[x["ess_per_second"] for x in dg])
        if dg[0].get("surrogate"):
            stats["sur_ess_frac"] = [x["surrogate"]["ess_frac"] for x in dg]
            stats["sur_max_pull"] = [x["surrogate"]["max_pull"] for x in dg]
        for k, v in stats.items():
            print(f"  {k:13s} min/med/max", np.round(np.nanpercentile(v, [0, 50, 100]), 3).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "collect", "compare"])
    ap.add_argument("--outdirs", nargs="+", help="run directories (compare)")
    ap.add_argument("--grid")
    ap.add_argument("--bc")
    ap.add_argument("--outdir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ages", type=float, nargs=3, default=[8.0, 10.1, 0.1], help="lo hi step of log-age box edges")
    ap.add_argument("--fehs", type=float, nargs="+", default=[-1.5, -1.0, -0.5])
    ap.add_argument("--total", type=float, default=1e6, help="total mass formed in the mock [Msun]")
    ap.add_argument("--dmod", type=float, default=18.5)
    ap.add_argument("--av", type=float, default=0.15)
    ap.add_argument("--fb", type=float, default=0.3)
    ap.add_argument("--bkg", type=float, default=0.02, help="flat background per Hess bin (counts)")
    ap.add_argument("--random-nonlin", action="store_true", help="draw dmod/av/alpha/fb truth per mock")
    ap.add_argument("--fit", nargs="+", default=["dmod", "av", "alpha", "fb"], help="add zp to fit zero points")
    ap.add_argument("--zp-free", type=int, nargs="+", default=[0], help="bands with a free zero point (0 = blue)")
    ap.add_argument("--av-prior-sigma", type=float, default=0.0, help="Gaussian A_V prior of this width around the truth (an external reddening map; 0 = flat)")
    ap.add_argument("--zp-sigma", type=float, default=0.0, help="mock zero-point offsets ~ N(0, this) in the free bands")
    ap.add_argument("--nchains", type=int, default=4)
    ap.add_argument("--nwarmup", type=int, default=500)
    ap.add_argument("--ndraws", type=int, default=500)
    ap.add_argument("--dense-mass", action="store_true", help="dense mass-matrix adaptation (on top of Laplace)")
    ap.add_argument("--no-laplace", action="store_true", help="sample theta without Laplace preconditioning")
    ap.add_argument("--max-tree-depth", type=int, default=10)
    ap.add_argument("--mass-prior", default="fraction", choices=["fraction", "absolute"])
    ap.add_argument("--mass-param", default="log", choices=["log", "softplus"])
    ap.add_argument("--soft-stars", type=float, default=1.0, help="softplus scale: mass giving this many expected stars")
    ap.add_argument("--lnmass-sigma", type=float, default=3.0, help="width of the ln mass-fraction prior")
    ap.add_argument("--sfh", default="realistic", choices=["realistic", "prior", "bursty"],
                    help="mock SFH: two broad bursts + AMR, drawn from the fit's own mass prior, or three single-bin bursts + AMR")
    ap.add_argument("--rw-order", type=int, default=0, help="random-walk SFH prior of this order (0 = none)")
    ap.add_argument("--rw-sigma", type=float, default=1.0, help="fixed random-walk step width in ln SFR")
    ap.add_argument("--rw-sigma-scale", type=float, default=0.0, help="sample the step width: half-normal scale (0 = fixed)")
    ap.add_argument("--rw-nu", type=float, default=0.0, help="Student-t random-walk steps with this nu (0 = Gaussian)")
    ap.add_argument("--feh-sigma", type=float, default=0.0, help="Gaussian step in ln SFR across neighbouring [Fe/H] (0 = none)")
    ap.add_argument("--dirichlet-a", type=float, default=0.0, help="Dirichlet(a) prior on the fractions instead of the ln-normal (0 = off)")
    ap.add_argument("--nsub", type=int, default=4)
    ap.add_argument("--nq", type=int, default=10)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--fast", action="store_true", help="fit with the BasisExpansion surrogate (popjax.fit.fast_fit)")
    ap.add_argument("--second-order", nargs="+", default=["dmod", "av", "alpha", "fb"],
                    help="parameters with second-order terms in the surrogate ('none' = linear)")
    ap.add_argument("--h", nargs="+", default=[], help="surrogate steps, e.g. zp=0.02 dmod=0.01")
    ap.add_argument("--ncheck", type=int, default=100, help="draws checked against the exact model")
    ap.add_argument("--target-accept", type=float, default=0.9)
    ap.add_argument("--precondition", default="laplace", choices=["laplace", "pilot"])
    ap.add_argument("--pilot", type=int, default=200, help="pilot warmup = draws per chain (precondition pilot)")
    ap.add_argument("--chain-method", default="sequential", choices=["sequential", "vmap"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "collect": cmd_collect, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
