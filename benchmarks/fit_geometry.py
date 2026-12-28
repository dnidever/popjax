"""Posterior geometry diagnostic for a finished fit_validate run.

Rebuilds the posterior and a BasisExpansion surrogate (at the posterior mean)
for one mock, then evaluates the Hessian of the log density at posterior
draws in coordinates whitened by the draws' covariance.  For a Gaussian
posterior every eigenvalue would be ~1 everywhere; NUTS's step size is set by
the largest ones (eps ~ 1/sqrt(lambda_max)).  Prints the spectrum at each
draw and which parameters the stiffest directions load on.

    python fit_geometry.py --rundir work_fit/fastdev_cpu_logpilot --seed 0 --grid ... --bc ...
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--bc", required=True)
    ap.add_argument("--ndraw", type=int, default=20)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from fit_validate import make_model
    from popjax.fit import Posterior, BasisExpansion, hessian

    r = json.load(open(os.path.join(a.rundir, f"fit_seed{a.seed:03d}.json")))
    cfg = argparse.Namespace(**r["config"])
    cfg.grid, cfg.bc = a.grid, a.bc
    S = np.load(os.path.join(a.rundir, f"samples_seed{a.seed:03d}.npz"))
    model, comps, _ = make_model(cfg)
    tr = r["truth"]
    start = dict(dmod=tr["dmod"] + 0.05, av=max(tr["av"] - 0.05, 0.02), alpha=jnp.array([1.3, 2.3]), fb=0.3)
    post = Posterior(model, S["data"], start, bkg=cfg.bkg, fit=tuple(cfg.fit), mass_prior=cfg.mass_prior,
                     lnmass_sigma=cfg.lnmass_sigma, mass_param=getattr(cfg, "mass_param", "log"),
                     soft_stars=getattr(cfg, "soft_stars", 1.0))
    th = S["theta"].reshape(-1, post.ndim).astype(np.float64)
    mean = th.mean(0)
    pm, _ = post.unpack(jnp.asarray(mean, jnp.float32))
    sur = BasisExpansion(model, pm, post.fit)
    ps = post.with_model(sur)
    cov = np.cov(th, rowvar=False)
    L = np.linalg.cholesky(cov + 1e-10 * np.diag(np.diag(cov)))
    rng = np.random.default_rng(1)
    idx = rng.choice(len(th), a.ndraw, replace=False)
    names = post.names
    tm = np.asarray(tr["mass"]); frac = tm / tm.sum()
    print(f"{post.ndim} dims; whitened Hessian eigenvalues of -log p at {a.ndraw} draws (Gaussian: all ~1)")
    lmax, load = [], np.zeros(post.ndim)
    H0 = -np.asarray(hessian(ps.logdensity, jnp.asarray(mean, jnp.float32)), np.float64)
    w0 = np.linalg.eigvalsh(L.T @ H0 @ L)
    print(f"  at mean: min {w0.min():.3g} median {np.median(w0):.3g} max {w0.max():.3g}")
    for i in idx:
        H = -np.asarray(hessian(ps.logdensity, jnp.asarray(th[i], jnp.float32)), np.float64)
        Hw = L.T @ H @ L
        w, V = np.linalg.eigh(0.5 * (Hw + Hw.T))
        lmax.append(w.max())
        # loading of the stiffest direction on the original parameters: theta direction = L v
        d = L @ V[:, -1]
        d = d / np.sqrt(np.diag(cov))           # in posterior-sd units per parameter
        load += (d / np.linalg.norm(d)) ** 2
        top = np.argsort(-np.abs(d))[:3]
        print(f"  draw {i}: min {w.min():.3g} median {np.median(w):.3g} max {w.max():.3g}  "
              f"top: " + ", ".join(f"{names[k]}({d[k] / np.linalg.norm(d):+.2f})" for k in top))
    print(f"lambda_max over draws: median {np.median(lmax):.3g}, max {np.max(lmax):.3g}  "
          f"-> NUTS step ~ {1 / np.sqrt(np.median(lmax)):.3f}")
    o = np.argsort(-load)[:10]
    print("parameters most loaded in the stiffest directions:")
    for k in o:
        extra = f" true frac {frac[k]:.1e} comp {comps[k]}" if k < len(frac) else ""
        x = th[:, k]
        sk = ((x - x.mean()) ** 3).mean() / x.std() ** 3
        print(f"  {names[k]:12s} load {load[k] / len(idx):.2f}  skew {sk:+.2f}{extra}")


if __name__ == "__main__":
    main()
