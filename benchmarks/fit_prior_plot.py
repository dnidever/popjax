"""SFH-prior comparison figure from fit_validate run records (no model needed).

Top row: the age-marginal SFH (mass per age bin summed over [Fe/H], as SFR)
of one mock per mock set, posterior median and 16-84% per prior, against
the truth.  Bottom row: the mean ln(posterior median / truth) per age bin
over all mocks of each set.

    python fit_prior_plot.py --root work_fit --sets realistic bursty --priors base rw1free rw1t dir03 --seed 0 --out sfh_priors.png
"""
import argparse
import glob
import json
import os

import numpy as np

LABEL = dict(base="default (ln-normal, sigma 3)", rw1s1="random walk, sigma 1", rw1free="random walk, free sigma",
             rw1t="random walk, Student-t (nu 2, sigma 0.7)", rw1cfree="random walk, Cauchy, free sigma",
             dir03="Dirichlet a = 0.3", rw1freefeh="random walk free sigma + [Fe/H] coupling")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sets", nargs="+", default=["realistic", "bursty"])
    ap.add_argument("--priors", nargs="+", default=["base", "rw1free", "rw1t", "dir03"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["0.25", "#3b6fb6", "#d1495b", "#2a9d8f", "#e9a03b", "#7b5ea7"]
    fig, axs = plt.subplots(2, len(a.sets), figsize=(6.5 * len(a.sets), 8.5), squeeze=False,
                            gridspec_kw=dict(height_ratios=[1.6, 1]))
    for j, st in enumerate(a.sets):
        ax, axb = axs[0, j], axs[1, j]
        for k, pr in enumerate(a.priors):
            d = os.path.join(a.root, f"sp_{st}_{pr}")
            fs = sorted(glob.glob(os.path.join(d, "fit_seed*.json")))
            if not fs:
                continue
            R = [json.load(open(f)) for f in fs]
            R = [r for r in R if "age_sfh" in r and r["seed"] < 20]       # the common 20 mocks
            one = [r for r in R if r["seed"] == a.seed][0]
            la = np.array(one["age_sfh"]["log_age"])
            half = 0.5 * np.diff(la).mean()
            dt = 10 ** (la + half) - 10 ** (la - half)
            q = np.array(one["age_sfh"]["q16_50_84"]) / dt
            off = (k - (len(a.priors) - 1) / 2) * 0.012
            if k == 0:
                ax.step(la, np.array(one["age_sfh"]["truth"]) / dt, where="mid", color="k", lw=2, alpha=0.35, label="truth")
            ax.errorbar(la + off, q[1], yerr=[q[1] - q[0], q[2] - q[1]], fmt="o", ms=3, lw=1, color=cols[k], label=LABEL.get(pr, pr))
            lr = np.array([np.log(np.array(r["age_sfh"]["q16_50_84"])[1] / np.array(r["age_sfh"]["truth"])) for r in R])
            b = lr.mean(0)
            axb.plot(la, b, "o-", ms=3, color=cols[k], label=f"{LABEL.get(pr, pr)}: rms {np.sqrt(np.mean(b ** 2)):.2f}")
        ax.set_yscale("log"); ax.set_ylabel("SFR (Msun/yr), summed over [Fe/H]")
        ax.set_title(f"{st} mock {a.seed}", fontsize=11)
        ax.legend(fontsize=7.5)
        axb.axhline(0, color="k", lw=0.8)
        axb.set_xlabel("log age (yr)"); axb.set_ylabel("mean ln(median / truth)")
        axb.set_title(f"bias over {len(R)} {st} mocks", fontsize=10)
        axb.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
