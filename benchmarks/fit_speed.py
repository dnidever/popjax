"""Cost of one surrogate log-density gradient, per chain, vs number of vmapped
chains, bin trimming and second-order terms (one mock of a fit_validate run).

    python fit_speed.py --rundir work_fit/fastdev_cpu_logpilot --grid ... --bc ...
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--bc", required=True)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from fit_validate import make_model
    from popjax.fit import Posterior, BasisExpansion
    print("devices", jax.devices(), "cpu count", os.cpu_count(), "affinity", len(os.sched_getaffinity(0)), flush=True)
    r = json.load(open(os.path.join(a.rundir, f"fit_seed{a.seed:03d}.json")))
    cfg = argparse.Namespace(**r["config"]); cfg.grid, cfg.bc = a.grid, a.bc
    S = np.load(os.path.join(a.rundir, f"samples_seed{a.seed:03d}.npz"))
    model, comps, _ = make_model(cfg)
    tr = r["truth"]
    start = dict(dmod=tr["dmod"] + 0.05, av=max(tr["av"] - 0.05, 0.02), alpha=jnp.array([1.3, 2.3]), fb=0.3)
    post = Posterior(model, S["data"], start, bkg=cfg.bkg, fit=tuple(cfg.fit))
    th = jnp.asarray(S["theta"].reshape(-1, post.ndim)[:64], jnp.float32)
    pm, _ = post.unpack(th.mean(0))
    for trim, so in [(False, ("dmod", "av", "alpha", "fb")), (True, ("dmod", "av", "alpha", "fb")), (True, ("dmod", "av")), (True, ())]:
        t0 = time.time()
        sur = BasisExpansion(model, pm, post.fit, second_order=so, trim=trim)
        ps = post.with_model(sur)
        print(f"trim {trim} second_order {so}: {sur.nfeat} features, {sur.nactive}/{sur.nbins} bins, "
              f"table {sur.C2.size * 4 / 1e6:.1f} MB, build {time.time() - t0:.1f}s", flush=True)
        g = jax.value_and_grad(ps.logdensity)
        for nch in (1, 4, 8, 16, 32):
            f = jax.jit(jax.vmap(g))
            x = th[:nch]
            jax.block_until_ready(f(x))
            n = 50
            t0 = time.time()
            for _ in range(n):
                jax.block_until_ready(f(x))
            dt = (time.time() - t0) / n
            print(f"   {nch:2d} chains: {dt * 1e3:7.2f} ms per vmapped gradient, {dt / nch * 1e3:6.3f} ms per chain", flush=True)


if __name__ == "__main__":
    main()
