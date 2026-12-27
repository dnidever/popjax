"""Small pure-JAX MLP emulators (isochrone emulator and bolometric corrections).

Kept dependency-light (no flax): params are a list of (W, b) pairs.  Training
uses optax.  This module exists so the grid-vs-emulator comparison in
``docs/isochrone_representation.md`` can be reproduced; see that document for
the conclusion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp


def init_mlp(key, sizes):
    params = []
    for nin, nout in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        params.append((jax.random.normal(k, (nin, nout)) * jnp.sqrt(2.0 / (nin + nout)), jnp.zeros(nout)))
    return params


def mlp_apply(params, x, act=jax.nn.silu):
    for W, b in params[:-1]:
        x = act(x @ W + b)
    W, b = params[-1]
    return x @ W + b


@dataclass
class MLPEmulator:
    """y = MLP(features(x)) with input/output standardisation.

    ``nfourier`` > 0 adds sin/cos(pi k u0) features of the first input (EEP),
    which helps the network resolve sharp features along the isochrone.
    """

    params: list
    xmin: np.ndarray
    xmax: np.ndarray
    ymean: np.ndarray
    ystd: np.ndarray
    nfourier: int = 0
    history: list = field(default_factory=list)

    def features(self, x):
        u = 2 * (x - self.xmin) / (self.xmax - self.xmin) - 1
        if self.nfourier:
            k = jnp.arange(1, self.nfourier + 1)
            ph = jnp.pi * k * (u[..., :1] + 1) / 2
            u = jnp.concatenate([u, jnp.sin(ph), jnp.cos(ph)], axis=-1)
        return u

    def __call__(self, x):
        return mlp_apply(self.params, self.features(x)) * self.ystd + self.ymean

    @property
    def nparams(self):
        return int(sum(W.size + b.size for W, b in self.params))

    def save(self, filename):
        d = dict(xmin=self.xmin, xmax=self.xmax, ymean=self.ymean, ystd=self.ystd,
                 nfourier=self.nfourier, nlayers=len(self.params), history=np.array(self.history))
        for i, (W, b) in enumerate(self.params):
            d[f"W{i}"] = np.asarray(W)
            d[f"b{i}"] = np.asarray(b)
        np.savez(filename, **d)

    @classmethod
    def load(cls, filename):
        with np.load(filename) as f:
            n = int(f["nlayers"])
            params = [(jnp.asarray(f[f"W{i}"]), jnp.asarray(f[f"b{i}"])) for i in range(n)]
            return cls(params, f["xmin"], f["xmax"], f["ymean"], f["ystd"], int(f["nfourier"]),
                       list(map(tuple, f["history"])))


def train_mlp(X, Y, width=256, depth=4, nfourier=0, steps=60000, batch=4096, lr=3e-3,
              seed=0, weights=None, Xval=None, Yval=None, log_every=5000, verbose=True):
    """Train an MLPEmulator on (X, Y) with Adam + warmup-cosine schedule."""
    import optax

    X = np.asarray(X, np.float32)
    Y = np.asarray(Y, np.float32)
    xmin, xmax = X.min(0), X.max(0)
    xmax = np.where(xmax > xmin, xmax, xmin + 1)
    ymean, ystd = Y.mean(0), Y.std(0) + 1e-12
    nin = X.shape[1] + 2 * nfourier
    key = jax.random.PRNGKey(seed)
    key, k = jax.random.split(key)
    params = init_mlp(k, [nin] + [width] * depth + [Y.shape[1]])
    emu = MLPEmulator(params, xmin, xmax, ymean, ystd, nfourier)
    F = emu.features(jnp.asarray(X))
    Ys = jnp.asarray((Y - ymean) / ystd)
    w = jnp.ones(Y.shape[1]) if weights is None else jnp.asarray(weights, jnp.float32)
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, min(1000, steps // 10), steps, lr * 1e-3)
    opt = optax.adam(sched)
    state = opt.init(params)
    n = X.shape[0]

    def loss_fn(p, f, y):
        return jnp.mean(w * (mlp_apply(p, f) - y) ** 2)

    @jax.jit
    def chunk(p, s, key):
        def body(carry, k):
            p, s = carry
            idx = jax.random.randint(k, (batch,), 0, n)
            l, g = jax.value_and_grad(loss_fn)(p, F[idx], Ys[idx])
            upd, s = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), s), l
        (p, s), ls = jax.lax.scan(body, (p, s), jax.random.split(key, log_every))
        return p, s, ls.mean()

    if Xval is not None:
        Fv = emu.features(jnp.asarray(Xval, jnp.float32))
        Yv = jnp.asarray((np.asarray(Yval, np.float32) - ymean) / ystd)
    t0 = time.time()
    hist = []
    for it in range(steps // log_every):
        key, k = jax.random.split(key)
        params, state, l = chunk(params, state, k)
        vl = float(loss_fn(params, Fv, Yv)) if Xval is not None else np.nan
        hist.append(((it + 1) * log_every, float(l), vl, time.time() - t0))
        if verbose:
            print(f"step {(it+1)*log_every:7d} loss {float(l):.3e} val {vl:.3e} t={time.time()-t0:.0f}s", flush=True)
    emu.params = params
    emu.history = hist
    return emu
