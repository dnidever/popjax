#!/usr/bin/env python
"""Fit the Milky Way structure to Field 55 with the LMC part held at a previous MAP.

The Milky Way model (:class:`popjax.milkyway.MilkyWayModel`) is
differentiable in its structural parameters, but :func:`popjax.fit.fast_fit`
treats foreground templates as fixed shapes with free amplitudes.  This
script fits the shapes: it takes a finished ``smash_field55.py fit`` run made
with ``--foreground mw``, holds its LMC model (the SFH components at their MAP
masses, the basis at the MAP distance, extinction and binary fraction) fixed,
rebuilds the same Milky Way model, and maximizes the Poisson likelihood over

* the local densities of the thin disk, thick disk and halo,
* the thin- and thick-disk scale heights,
* the halo power-law slope and flattening,
* the mean [Fe/H] of the thick disk and the halo,
* and the background-galaxy amplitude (if the run has ``--galaxies``),

with L-BFGS-B and JAX gradients.  The output JSON has the parameters in the
form ``smash_field55.py --mw-params`` takes, so the next fit rebuilds the
templates at the new values (exactly, with the new density inside each
shell) and refits everything.

python benchmarks/mw_structure.py work_smash/mwgal_nat --outdir work_smash/mwgal_nat_struct
"""

import argparse
import json
import os
import time

import numpy as np

# free parameters: (component, key, lower, upper)
FREE = [("thin", "rho0", 1e-4, 1.0), ("thin", "H", 100.0, 1000.0),
        ("thick", "rho0", 1e-5, 0.1), ("thick", "H", 300.0, 3000.0), ("thick", "feh0", -2.0, 0.0),
        ("halo", "rho0", 1e-6, 0.01), ("halo", "n", 1.5, 5.0), ("halo", "q", 0.3, 1.0),
        ("halo", "feh0", -2.5, -0.5)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fitdir", help="smash_field55.py fit output made with --foreground mw")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--fix", nargs="*", default=[], help="component.key entries to hold fixed, e.g. halo.q")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from smash_field55 import setup
    from mw_compare import plr_regions

    os.makedirs(a.outdir, exist_ok=True)
    rec = json.load(open(os.path.join(a.fitdir, "fit.json")))
    cfg = argparse.Namespace(**rec["config"])
    cfg.outdir = a.outdir
    if cfg.foreground != "mw":
        raise SystemExit("the fit must use --foreground mw")
    t0 = time.time()
    model, data, comps, hg, info = setup(cfg)
    mw = model.mw
    z = np.load(os.path.join(a.fitdir, "samples.npz"))
    mass = np.asarray(rec["map"]["mass"])
    nc = model.ncomp
    lmc = np.tensordot(mass[:nc], z["basis_map"][:nc], 1)                  # fixed LMC model at the MAP
    has_gal = bool(cfg.galaxies)
    gal = z["basis_map"][-1] if has_gal else np.zeros_like(lmc)
    amps = mass[nc:nc + len(mw.names)]                                      # MW template amplitudes (x default)
    p0 = mw.default_params()
    free = [f for f in FREE if f"{f[0]}.{f[1]}" not in a.fix]
    # start: the fitted amplitudes scale rho0
    x0 = []
    for cn, key, lo, hi in free:
        v = p0[cn][key] * (amps[mw.names.index(cn)] if key == "rho0" else 1.0)
        x0.append(float(np.clip(v, lo, hi)))
    x0 = np.array(x0 + ([float(mass[-1])] if has_gal else []))
    bounds = [(lo, hi) for _, _, lo, hi in free] + ([(0.0, 1e6)] if has_gal else [])
    # optimize log(x) for positive scale parameters (densities, galaxies), x itself otherwise
    logp = np.array([k in ("rho0",) for _, k, _, _ in free] + ([True] if has_gal else []))
    D = jnp.asarray(data, jnp.float32)
    L = jnp.asarray(lmc + cfg.bkg, jnp.float32)
    G = jnp.asarray(gal, jnp.float32)

    def unpack(u):
        # exp only on the log entries (a where() over exp(u) of all entries gives inf * 0 = NaN gradients)
        x = jnp.stack([jnp.exp(u[j]) if logp[j] else u[j] for j in range(len(logp))])
        p = {n: {} for n in mw.names}
        for j, (cn, key, _, _) in enumerate(free):
            p[cn][key] = x[j]
        return p, (x[-1] if has_gal else 0.0)

    def plr(u):
        p, ga = unpack(u)
        m = L + mw.hess(p) + ga * G
        return 2.0 * jnp.sum(m - D + jnp.where(D > 0, D * jnp.log(jnp.maximum(D, 1e-30) / m), 0.0))

    vg = jax.jit(jax.value_and_grad(plr))

    def f(u):
        v, g = vg(jnp.asarray(u, jnp.float32))
        return float(v), np.asarray(g, float)

    u0 = np.where(logp, np.log(np.maximum(x0, 1e-30)), x0)
    ub = [((np.log(max(lo, 1e-30)), np.log(hi)) if lp else (lo, hi)) for (lo, hi), lp in zip(bounds, logp)]
    plr0 = f(u0)[0]
    r = minimize(f, u0, jac=True, method="L-BFGS-B", bounds=ub, options=dict(maxiter=500))
    xb = np.array([np.exp(v) if lp else v for v, lp in zip(r.x, logp)])
    # curvature (Fisher / Hessian of PLR/2) for rough errors
    H = np.asarray(jax.jit(jax.hessian(plr))(jnp.asarray(r.x, jnp.float32)), float) / 2.0
    try:
        cov = np.linalg.inv(H)
        err_u = np.sqrt(np.maximum(np.diag(cov), 0))
    except np.linalg.LinAlgError:
        err_u = np.full(len(r.x), np.nan)
    err = np.where(logp, xb * err_u, err_u)
    params = {n: {} for n in mw.names}
    for j, (cn, key, _, _) in enumerate(free):
        params[cn][key] = float(xb[j])
    pb, ga = unpack(jnp.asarray(r.x, jnp.float32))
    mod_b = np.asarray(L + mw.hess(pb) + ga * G)
    mod_0 = np.asarray(L + jnp.tensordot(jnp.asarray(amps, jnp.float32), jnp.asarray(mw.templates()), 1) +
                       float(mass[-1] if has_gal else 0.0) * G)
    reg = {}
    for lab, mm in (("start", mod_0), ("best", mod_b)):
        fdict = dict(data=data, model=mm, cc=0.5 * (hg.color_edges[1:] + hg.color_edges[:-1]),
                     mm=0.5 * (hg.mag_edges[1:] + hg.mag_edges[:-1]))
        reg[lab] = plr_regions(fdict)[0]
    out = dict(fitdir=a.fitdir, params=params, galaxy_amp=float(ga) if has_gal else None,
               errors={f"{cn}.{key}": float(e) for (cn, key, _, _), e in zip(free, err[:len(free)])},
               plr_start=plr0, plr_best=float(r.fun), regions=reg, converged=bool(r.success), message=str(r.message),
               nit=int(r.nit), start={f"{cn}.{key}": float(v) for (cn, key, _, _), v in zip(free, x0)},
               mw_counts_best=np.asarray(mw.components(pb).sum((1, 2))).tolist(), seconds=time.time() - t0)
    with open(os.path.join(a.outdir, "mw_structure.json"), "w") as fo:
        json.dump(out, fo, indent=1)
    np.savez_compressed(os.path.join(a.outdir, "mw_structure.npz"), data=data, model_start=mod_0, model_best=mod_b,
                        mw_best=np.asarray(mw.components(pb)), lmc=lmc, color_edges=hg.color_edges,
                        mag_edges=hg.mag_edges)
    print(json.dumps({k: out[k] for k in ("params", "galaxy_amp", "errors", "plr_start", "plr_best", "converged",
                                          "mw_counts_best", "seconds")}, indent=1))
    print("regions start", {k: round(v) for k, v in reg["start"].items()})
    print("regions best ", {k: round(v) for k, v in reg["best"].items()})


if __name__ == "__main__":
    main()
