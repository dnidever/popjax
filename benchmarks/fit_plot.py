"""Example figure for one fit_validate mock: data, fitted model and residuals
in the Hess diagram, recovered SFH against the truth, and the non-linear
parameter posteriors.

    python fit_plot.py --rundir work_fit/mocks_fast --seed 0 --grid ... --bc ... --out fit_example.png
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--npred", type=int, default=20, help="draws averaged for the model Hess")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    import jax.numpy as jnp
    from fit_validate import make_model, sfh_prior_args
    from popjax.fit import Posterior

    r = json.load(open(os.path.join(a.rundir, f"fit_seed{a.seed:03d}.json")))
    cfg = argparse.Namespace(**dict(dict(rw_order=0, rw_sigma=1.0, rw_sigma_scale=0.0, rw_nu=0.0, feh_sigma=0.0,
                                         dirichlet_a=0.0), **r["config"]))
    cfg.grid, cfg.bc = a.grid, a.bc
    S = np.load(os.path.join(a.rundir, f"samples_seed{a.seed:03d}.npz"))
    model, comps, hg = make_model(cfg)
    tr = r["truth"]
    start = dict(dmod=tr["dmod"] + 0.05, av=max(tr["av"] - 0.05, 0.02), alpha=jnp.array([1.3, 2.3]), fb=0.3)
    post = Posterior(model, S["data"], start, bkg=cfg.bkg, fit=tuple(cfg.fit), mass_prior=cfg.mass_prior,
                     lnmass_sigma=cfg.lnmass_sigma, mass_param=getattr(cfg, "mass_param", "log"),
                     sfh_prior=sfh_prior_args(cfg), components=comps)
    th = S["theta"].reshape(-1, post.ndim)
    phys = post.physical(th)
    rng = np.random.default_rng(0)
    hess = jax.jit(lambda t: model.hess(post.unpack(t)[0]))
    pred = np.mean([np.asarray(hess(jnp.asarray(th[i], jnp.float32))) for i in rng.choice(len(th), a.npred, replace=False)], 0)
    pred = pred + cfg.bkg
    data = np.asarray(S["data"], float)
    resid = (data - pred) / np.sqrt(pred)
    chi2 = float(np.sum(np.where(data > 0, 2 * (pred - data + data * np.log(np.where(data > 0, data, 1) / pred)), 2 * pred)))

    ce = np.asarray(hg.color_edges) if hasattr(hg, "color_edges") else np.linspace(-0.5, 2.0, data.shape[0] + 1)
    me = np.asarray(hg.mag_edges) if hasattr(hg, "mag_edges") else np.linspace(16, 26.5, data.shape[1] + 1)
    ext = [ce[0], ce[-1], me[-1], me[0]]

    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25], hspace=0.32, wspace=0.32)
    vmax = np.percentile(data[data > 0], 99.5)
    for k, (img, title, kw) in enumerate([
            (data, f"mock data ({int(data.sum()):,} stars)", dict(cmap="magma", norm=matplotlib.colors.LogNorm(0.5, vmax))),
            (pred, "fitted model (posterior mean)", dict(cmap="magma", norm=matplotlib.colors.LogNorm(0.5, vmax))),
            (resid, f"residual (data - model)/sqrt(model)\nPLR = {chi2:.0f} for {data.size} bins", dict(cmap="RdBu_r", vmin=-4, vmax=4))]):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(img.T, origin="upper", extent=ext, aspect="auto", interpolation="nearest", **kw)
        ax.set_xlabel("g - i"); ax.set_ylabel("i"); ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)

    # SFH: mass per box vs log age, one line per [Fe/H]
    ax = fig.add_subplot(gs[1, :3])
    la = np.array([0.5 * (lo + hi) for lo, hi, _ in comps]); fe = np.array([f for *_, f in comps])
    dt = np.array([10 ** hi - 10 ** lo for lo, hi, _ in comps])
    tm = np.asarray(tr["mass"]); ms = phys["mass"].reshape(-1, len(comps))
    cols = {-1.5: "#3b6fb6", -1.0: "#2a9d8f", -0.5: "#d1495b"}
    for f0, c in cols.items():
        sel = np.isclose(fe, f0)
        o = np.argsort(la[sel])
        x = la[sel][o]
        q = np.quantile(ms[:, sel] / dt[sel], [0.16, 0.5, 0.84], axis=0)[:, o]
        ax.fill_between(x, q[0], q[2], color=c, alpha=0.25, step="mid", lw=0)
        ax.step(x, q[1], color=c, where="mid", lw=1.5, label=f"[Fe/H] = {f0:+.1f}  posterior median, 16-84%")
        ax.step(x, (tm[sel] / dt[sel])[o], color=c, where="mid", lw=1, ls="--")
    ax.plot([], [], "k--", lw=1, label="truth")
    ax.set_yscale("log"); ax.set_xlabel("log age (yr)"); ax.set_ylabel("SFR (Msun / yr)")
    ax.set_ylim(np.percentile(tm[tm > 0] / dt[tm > 0], 3) * 0.1, None)
    d = r["derived"]["total"]
    ax.set_title(f"recovered SFH: total mass {d['q16_50_84'][1] / 1e6:.3f} (+{(d['q16_50_84'][2] - d['q16_50_84'][1]) / 1e6:.3f}"
                 f" / -{(d['q16_50_84'][1] - d['q16_50_84'][0]) / 1e6:.3f}) x 1e6 Msun, truth {d['truth'] / 1e6:.3f}", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    # non-linear parameters
    sub = gs[:, 3].subgridspec(5, 1, hspace=0.9)
    items = [("dmod", phys["dmod"], tr["dmod"], "distance modulus"), ("av", phys["av"], tr["av"], "A_V"),
             ("alpha0", phys["alpha"][..., 0], tr["alpha"][0], "IMF slope < 0.5 Msun"),
             ("alpha1", phys["alpha"][..., 1], tr["alpha"][1], "IMF slope > 0.5 Msun"),
             ("fb", phys["fb"], tr["fb"], "binary fraction")]
    for k, (nm, v, t, lab) in enumerate(items):
        ax = fig.add_subplot(sub[k])
        v = np.asarray(v).ravel()
        ax.hist(v, 40, color="0.55", histtype="stepfilled")
        ax.axvline(t, color="k", ls="--", lw=1.2)
        q = np.quantile(v, [0.16, 0.5, 0.84])
        ax.set_title(f"{lab}: {q[1]:.4g} +{q[2] - q[1]:.2g}/-{q[1] - q[0]:.2g}  (truth {t:.4g})", fontsize=8.5)
        ax.set_yticks([]); ax.tick_params(labelsize=8)
    dg = r["diagnostics"]
    fig.suptitle(f"popjax fast fit of mock {a.seed}: 63 SFH boxes + 5 non-linear parameters, "
                 f"{r['fit_seconds']:.0f} s on {r['device']} ({cfg.nchains} chains x {cfg.ndraws} draws), "
                 f"max R-hat {dg['rhat_max']:.3f}, exact-model check ESS fraction {dg['surrogate']['ess_frac']:.2f}", fontsize=11)
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
