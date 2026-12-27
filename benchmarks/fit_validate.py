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
    truth = dict(mass=jnp.asarray(truth_sfh(comps, a.total, rng), jnp.float32), dmod=a.dmod, av=a.av,
                 alpha=jnp.array([1.3, 2.3]), fb=a.fb)
    if a.random_nonlin:
        truth.update(dmod=a.dmod + rng.uniform(-0.1, 0.1), av=a.av * rng.uniform(0.5, 1.5),
                     alpha=jnp.array([1.3 + 0.3 * rng.normal(), 2.3 + rng.uniform(-0.3, 0.3)]),
                     fb=rng.uniform(0.2, 0.5))
    hmod = np.asarray(jax.jit(model.hess)(truth))
    data = rng.poisson(hmod + a.bkg)
    start = dict(dmod=float(truth["dmod"]) + 0.05, av=max(float(truth["av"]) - 0.05, 0.02),
                 alpha=jnp.array([1.3, 2.3]), fb=0.3)
    post = Posterior(model, data, start, bkg=a.bkg, fit=tuple(a.fit), mass_prior=a.mass_prior)
    th_map, minfo = map_fit(post, verbose=True)
    pmap = post.physical(np.asarray(th_map)[None])
    print(f"MAP in {minfo['seconds']:.1f}s, {minfo['niter']} iters, |grad| {minfo['grad_norm']:.3g}", {k: np.round(v[0], 4).tolist() for k, v in pmap.items() if k != "mass"}, flush=True)
    vg = jax.jit(jax.value_and_grad(post.logdensity))
    jax.block_until_ready(vg(th_map)); t1 = time.time()
    for _ in range(5):
        jax.block_until_ready(vg(th_map))
    tgrad = (time.time() - t1) / 5
    res = nuts(post, th_map, nchains=a.nchains, nwarmup=a.nwarmup, ndraws=a.ndraws, seed=a.seed,
               dense_mass=a.dense_mass, max_tree_depth=a.max_tree_depth,
               precondition=None if a.no_laplace else "laplace")
    # where the truth falls in each marginal
    th_true = post.to_theta({k: np.asarray(v) for k, v in truth.items()})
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
    d = res.diagnostics
    rec = dict(seed=a.seed, ncomp=len(comps), comps=comps, ndata=int(data.sum()), ndim=post.ndim, names=post.names,
               truth={k: np.asarray(v).tolist() for k, v in truth.items()}, theta_true=th_true.tolist(),
               map=dict(theta=np.asarray(th_map).tolist(), seconds=minfo["seconds"], niter=minfo["niter"]),
               post_q16_50_84=np.quantile(flat, [0.16, 0.5, 0.84], axis=0).tolist(), qtrue=qtrue.tolist(),
               derived=dsum, build_seconds=tbuild, grad_seconds=tgrad, device=str(jax.devices()[0]),
               diagnostics={k: v for k, v in d.items() if k != "logdensity"},
               config=dict(vars(a)))
    for k in ("dmod", "av", "fb"):
        if k in post.slices:
            j = post.slices[k].start
            print(f"{k}: truth {th_true[j]:.4f}  post {np.quantile(flat[:, j], [0.16, 0.5, 0.84]).round(4)}  q {qtrue[j]:.2f}")
    print({k: (round(v["truth"], 3), [round(x, 3) for x in v["q16_50_84"]]) for k, v in dsum.items()})
    print(f"rhat_max {d['rhat_max']:.3f} ess_min {d['ess_min']:.0f} div {d['divergences']} leapfrogs {d['mean_leapfrogs']:.1f} "
          f"grad {tgrad:.3f}s  ESS/s {d['ess_per_second']:.3f}", flush=True)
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
    nonlin = [i for i, n in enumerate(names) if not n.startswith("lnmass")]
    lnm = [i for i, n in enumerate(names) if n.startswith("lnmass")]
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "collect"])
    ap.add_argument("--grid")
    ap.add_argument("--bc")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ages", type=float, nargs=3, default=[8.0, 10.1, 0.1], help="lo hi step of log-age box edges")
    ap.add_argument("--fehs", type=float, nargs="+", default=[-1.5, -1.0, -0.5])
    ap.add_argument("--total", type=float, default=1e6, help="total mass formed in the mock [Msun]")
    ap.add_argument("--dmod", type=float, default=18.5)
    ap.add_argument("--av", type=float, default=0.15)
    ap.add_argument("--fb", type=float, default=0.3)
    ap.add_argument("--bkg", type=float, default=0.02, help="flat background per Hess bin (counts)")
    ap.add_argument("--random-nonlin", action="store_true", help="draw dmod/av/alpha/fb truth per mock")
    ap.add_argument("--fit", nargs="+", default=["dmod", "av", "alpha", "fb"])
    ap.add_argument("--nchains", type=int, default=4)
    ap.add_argument("--nwarmup", type=int, default=500)
    ap.add_argument("--ndraws", type=int, default=500)
    ap.add_argument("--dense-mass", action="store_true", help="dense mass-matrix adaptation (on top of Laplace)")
    ap.add_argument("--no-laplace", action="store_true", help="sample theta without Laplace preconditioning")
    ap.add_argument("--max-tree-depth", type=int, default=10)
    ap.add_argument("--mass-prior", default="fraction", choices=["fraction", "absolute"])
    ap.add_argument("--nsub", type=int, default=4)
    ap.add_argument("--nq", type=int, default=10)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
