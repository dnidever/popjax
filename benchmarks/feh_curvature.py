#!/usr/bin/env python
"""How accurate is [Fe/H] interpolation at the native MIST spacing?

Nothing can be held out at the native spacing, so the error is estimated from
the grid itself:

* **shift**: how far an isochrone moves between neighbouring [Fe/H] nodes
  (perpendicular CMD distance, per EEP). Large shifts are fine if they are
  linear in [Fe/H].
* **curvature estimate**: at the midpoint of each [Fe/H] interval, the
  difference between cubic and linear interpolation, |C - L|. To leading
  order this is the error of linear interpolation (~ h^2 f''/8).
* **calibration**: the same estimate on a 2x coarser subset (every other MIST
  [Fe/H]), where the true values at the midpoints are known (they are the
  held-out MIST nodes). The ratio of the true cubic error to |C - L| there,
  per phase and age bin, converts the native-spacing |C - L| into a predicted
  cubic error. The scaling of |C - L| from 2x to 1x spacing (4x for a smooth
  function) shows where the grid is in the smooth, converged regime.

Usage: feh_curvature.py --grid mist_v12_eepgrid_d002.npz --bc bc.npz --out feh_curvature.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from iso_compare import AGE_BINS, atomic_json, node_summary, perp_dist, phase_groups  # noqa: E402


def hermite_weights(x_nodes, x, method):
    """numpy version of popjax.isogrid._weights_1d (same cubic)."""
    n = len(x_nodes)
    i = int(np.clip(np.searchsorted(x_nodes, x, side="right") - 1, 0, n - 2))
    h = x_nodes[i + 1] - x_nodes[i]
    t = (x - x_nodes[i]) / h
    im1, ip1, ip2 = max(i - 1, 0), i + 1, min(i + 2, n - 1)
    idx = [im1, i, ip1, ip2]
    if method == "linear":
        return idx, np.array([0, 1 - t, t, 0])
    t2, t3 = t * t, t ** 3
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
    ci = h10 * h / (x_nodes[ip1] - x_nodes[im1])
    cj = h11 * h / (x_nodes[ip2] - x_nodes[i])
    return idx, np.array([-ci, h00 - cj, h01 + ci, cj])


def interp_feh(V, fehs, x, method):
    """V (na, nfeh, neep, nq) -> (na, neep, nq) at [Fe/H] = x."""
    idx, w = hermite_weights(np.asarray(fehs), x, method)
    return np.einsum("k,akeq->aeq", w, V[:, idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--bc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--age-stride", type=int, default=2)
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    from popjax.bc import BCTable

    with np.load(a.grid) as f:
        d = {k: f[k] for k in f.files}
    ia = np.arange(0, len(d["logage"]), a.age_stride)
    la, mh, V = d["logage"][ia], np.round(d["mh"], 2), d["values"][ia].astype(np.float64)
    ok = d["ok"][ia] if "ok" in d else np.ones((len(ia), len(d["mh"])), bool)
    iq = {str(q): k for k, q in enumerate(d["quantities"])}
    groups = phase_groups(tuple(int(s) for s in d["segments"]))
    bct = BCTable.load(a.bc)

    @jax.jit
    def _phot(vals, feh):
        m = bct.mags(vals[..., iq["logTe"]], vals[..., iq["logL"]], vals[..., iq["logg"]],
                     feh + vals[..., iq["dFeH"]])
        return jnp.stack([m[..., 0] - m[..., 2], m[..., 2]], -1)

    def phot(vals, feh):  # (na, neep, nq) -> (na, neep, 2) [g-i, i]
        return np.asarray(_phot(jnp.asarray(vals, jnp.float32), jnp.float32(feh)), np.float64)

    def perp(Q, P):  # per isochrone: distance of each point of Q to the polyline P
        return np.stack([perp_dist(Q[k], P[k]) for k in range(len(Q))])

    def summ(err):
        return node_summary(err, groups, la)

    res = dict(grid=a.grid, logage=[float(x) for x in la], fehs=[float(x) for x in mh],
               age_bins=list(AGE_BINS), phases=list(groups), intervals={})

    # 1) native spacing: shift between neighbours and the curvature estimate at midpoints
    for j in range(len(mh) - 1):
        f0, f1 = mh[j], mh[j + 1]
        xm = 0.5 * (f0 + f1)
        good = ok[:, j] & ok[:, j + 1]
        P0, P1 = phot(V[:, j], f0), phot(V[:, j + 1], f1)
        L, C = interp_feh(V, mh, xm, "linear"), interp_feh(V, mh, xm, "cubic")
        PL, PC = phot(L, xm), phot(C, xm)
        sel = good
        res["intervals"][f"{f0:+.2f}..{f1:+.2f}"] = dict(
            h=float(f1 - f0), interior=bool(0 < j < len(mh) - 2),
            shift=node_summary(perp(P1[sel], P0[sel]), groups, la[sel]),
            cl=node_summary(perp(PC[sel], PL[sel]), groups, la[sel]))
        print("native", f0, f1, flush=True)

    # 2) calibration on the 2x coarser subset: every other MIST [Fe/H]; truth at the midpoints
    jt = np.arange(0, len(mh), 2)
    sub, Vs = mh[jt], V[:, jt]
    cal = {}
    for k in range(len(jt) - 1):
        jm = jt[k] + 1                       # held-out MIST node (the midpoint in index)
        xm = mh[jm]
        good = ok[:, jm] & ok[:, jt[k]] & ok[:, jt[k + 1]]
        T = phot(V[:, jm], xm)[good]
        PL = phot(interp_feh(Vs, sub, xm, "linear"), xm)[good]
        PC = phot(interp_feh(Vs, sub, xm, "cubic"), xm)[good]
        cal[f"{sub[k]:+.2f}..{sub[k + 1]:+.2f} -> {xm:+.2f}"] = dict(
            h=float(sub[k + 1] - sub[k]), interior=bool(0 < k < len(jt) - 2),
            cl=node_summary(perp(PC, PL), groups, la[good]),
            err_cubic=node_summary(perp(PC, T), groups, la[good]),
            err_linear=node_summary(perp(PL, T), groups, la[good]))
        print("calib", xm, flush=True)
    res["calibration_x2"] = cal
    atomic_json(a.out, res)


if __name__ == "__main__":
    main()
