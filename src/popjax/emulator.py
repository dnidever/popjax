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
    """Initialize the weights and biases of a fully connected network.

    Each layer gets a weight matrix drawn from a normal distribution with
    Glorot (Xavier) variance, ``2 / (nin + nout)``, and a zero bias vector.
    This keeps the scale of the activations roughly constant from layer to
    layer at the start of training.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key (for example from ``jax.random.PRNGKey(seed)``).  It is
        split once per layer.
    sizes : sequence of int
        Layer widths, from the input dimension to the output dimension, for
        example ``[nin, width, width, nout]``.  ``len(sizes) - 1`` layers are
        created.

    Returns
    -------
    params : list of tuple of (jax.Array, jax.Array)
        One ``(W, b)`` pair per layer, with ``W`` of shape ``(nin, nout)``
        and ``b`` of shape ``(nout,)``.

    See Also
    --------
    mlp_apply : Evaluate the network defined by these parameters.

    Examples
    --------
    >>> import jax
    >>> params = init_mlp(jax.random.PRNGKey(0), [3, 64, 64, 6])
    >>> len(params)
    3
    """
    params = []
    for nin, nout in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        params.append((jax.random.normal(k, (nin, nout)) * jnp.sqrt(2.0 / (nin + nout)), jnp.zeros(nout)))
    return params


def mlp_apply(params, x, act=jax.nn.silu):
    """Evaluate a fully connected network.

    Every hidden layer computes ``act(x @ W + b)``; the last layer is linear
    (no activation), so the outputs are unbounded.  The default SiLU
    activation is smooth, which keeps the network's derivatives continuous
    (useful when the emulator is differentiated with ``jax.grad``).

    Parameters
    ----------
    params : list of tuple of (jax.Array, jax.Array)
        ``(W, b)`` pairs, one per layer, as returned by :func:`init_mlp`.
    x : array_like, shape (..., nin)
        Input features.  Any leading batch dimensions are kept.
    act : callable, optional
        Activation function applied elementwise after each hidden layer.
        Default is ``jax.nn.silu``.

    Returns
    -------
    y : jax.Array, shape (..., nout)
        Network output.

    See Also
    --------
    init_mlp : Create the parameters.
    MLPEmulator : Wraps this with input scaling and output standardization.
    """
    for W, b in params[:-1]:
        x = act(x @ W + b)
    W, b = params[-1]
    return x @ W + b


@dataclass
class MLPEmulator:
    """A trained MLP with input scaling and output standardization.

    The emulator computes ``y = MLP(features(x)) * ystd + ymean``.  The
    inputs are first mapped linearly to [-1, 1] using the training range
    (``xmin``, ``xmax``), and the network predicts standardized outputs,
    which are converted back to physical units with ``ymean`` and ``ystd``.
    In popjax the inputs are (EEP, log age, [M/H]) and the outputs are the
    isochrone quantities, but the class itself is generic.

    ``nfourier`` > 0 adds sin/cos(pi k u0) features of the first input (EEP),
    which helps the network resolve sharp features along the isochrone.

    Instances are normally created by :func:`train_mlp` or
    :meth:`MLPEmulator.load` rather than by hand.

    Parameters
    ----------
    params : list of tuple of (jax.Array, jax.Array)
        Network weights and biases, one ``(W, b)`` pair per layer (see
        :func:`init_mlp`).
    xmin, xmax : numpy.ndarray, shape (nin,)
        Minimum and maximum of each input over the training set.  Inputs
        are scaled so that this range maps to [-1, 1].
    ymean, ystd : numpy.ndarray, shape (nout,)
        Mean and standard deviation of each output over the training set,
        used to undo the output standardization.
    nfourier : int, optional
        Number of Fourier frequencies ``k = 1 .. nfourier`` added for the
        first input.  Each adds one sine and one cosine feature, so the
        network input has ``nin + 2 * nfourier`` features.  Default 0 (no
        Fourier features).
    history : list of tuple, optional
        Training log, one ``(step, train_loss, val_loss, elapsed_s)`` tuple
        per logging interval (see :func:`train_mlp`).  Default empty.

    Attributes
    ----------
    params, xmin, xmax, ymean, ystd, nfourier, history
        The constructor fields above.
    nparams : int
        Total number of network parameters (read-only property).

    See Also
    --------
    train_mlp : Train an emulator.

    Examples
    --------
    >>> emu = MLPEmulator.load("emulator.npz")    # doctest: +SKIP
    >>> y = emu(x)                                # doctest: +SKIP
    """

    params: list
    xmin: np.ndarray
    xmax: np.ndarray
    ymean: np.ndarray
    ystd: np.ndarray
    nfourier: int = 0
    history: list = field(default_factory=list)

    def features(self, x):
        """Map physical inputs to the network's input features.

        Each input column is scaled linearly so that the training range
        [``xmin``, ``xmax``] maps to [-1, 1].  If ``nfourier`` > 0, the
        features ``sin(pi k (u0 + 1) / 2)`` and ``cos(pi k (u0 + 1) / 2)``
        for ``k = 1 .. nfourier`` are appended, where ``u0`` is the scaled
        first input.

        Parameters
        ----------
        x : array_like, shape (..., nin)
            Inputs in physical units (in popjax: EEP, log age [yr], [M/H]
            [dex]).

        Returns
        -------
        u : jax.Array, shape (..., nin + 2 * nfourier)
            Scaled (and optionally Fourier-augmented) features.
        """
        u = 2 * (x - self.xmin) / (self.xmax - self.xmin) - 1
        if self.nfourier:
            k = jnp.arange(1, self.nfourier + 1)
            ph = jnp.pi * k * (u[..., :1] + 1) / 2
            u = jnp.concatenate([u, jnp.sin(ph), jnp.cos(ph)], axis=-1)
        return u

    def __call__(self, x):
        """Predict outputs in physical units.

        Parameters
        ----------
        x : array_like, shape (..., nin)
            Inputs in physical units.

        Returns
        -------
        y : jax.Array, shape (..., nout)
            ``mlp_apply(params, features(x)) * ystd + ymean``.
        """
        return mlp_apply(self.params, self.features(x)) * self.ystd + self.ymean

    @property
    def nparams(self):
        """int: Total number of weights and biases in the network."""
        return int(sum(W.size + b.size for W, b in self.params))

    def save(self, filename):
        """Save the emulator to a NumPy ``.npz`` file.

        The file holds the scaling arrays, ``nfourier``, the number of
        layers ``nlayers``, the training ``history`` and the weights and
        biases as ``W0, b0, W1, b1, ...``.  It can be read back with
        :meth:`MLPEmulator.load`.

        Parameters
        ----------
        filename : str or path-like
            Output file name.  ``numpy.savez`` appends ``.npz`` if the name
            does not already end with it.
        """
        d = dict(xmin=self.xmin, xmax=self.xmax, ymean=self.ymean, ystd=self.ystd,
                 nfourier=self.nfourier, nlayers=len(self.params), history=np.array(self.history))
        for i, (W, b) in enumerate(self.params):
            d[f"W{i}"] = np.asarray(W)
            d[f"b{i}"] = np.asarray(b)
        np.savez(filename, **d)

    @classmethod
    def load(cls, filename):
        """Load an emulator saved with :meth:`MLPEmulator.save`.

        Parameters
        ----------
        filename : str or path-like
            Path to the ``.npz`` file.

        Returns
        -------
        emu : MLPEmulator
            The emulator, with weights as JAX arrays and the training
            history as a list of tuples.
        """
        with np.load(filename) as f:
            n = int(f["nlayers"])
            params = [(jnp.asarray(f[f"W{i}"]), jnp.asarray(f[f"b{i}"])) for i in range(n)]
            return cls(params, f["xmin"], f["xmax"], f["ymean"], f["ystd"], int(f["nfourier"]),
                       list(map(tuple, f["history"])))


def train_mlp(X, Y, width=256, depth=4, nfourier=0, steps=60000, batch=4096, lr=3e-3,
              seed=0, weights=None, Xval=None, Yval=None, log_every=5000, verbose=True):
    """Train an MLPEmulator on (X, Y) with Adam + warmup-cosine schedule.

    The inputs are scaled to [-1, 1] and the outputs standardized using the
    training set (an input column with zero range gets a range of 1 instead,
    to avoid dividing by zero).  The network has ``depth`` hidden layers of
    ``width`` units with SiLU activations and is trained to minimize the
    (optionally weighted) mean squared error of the standardized outputs on
    random mini-batches drawn with replacement.

    The learning rate rises linearly from 0 to ``lr`` over the first
    ``min(1000, steps // 10)`` steps and then decays along a cosine to
    ``lr * 1e-3`` at ``steps``.  The steps run in compiled chunks of
    ``log_every`` (with ``jax.lax.scan``); after each chunk the mean
    training loss, and the validation loss if a validation set is given,
    are recorded in the emulator's ``history``.

    Parameters
    ----------
    X : array_like, shape (n, nin)
        Training inputs (in popjax: EEP, log age [yr], [M/H] [dex]).
    Y : array_like, shape (n, nout)
        Training outputs (in popjax: the isochrone quantities).
    width : int, optional
        Units per hidden layer.  Default 256.
    depth : int, optional
        Number of hidden layers.  Default 4.
    nfourier : int, optional
        Number of Fourier frequencies added for the first input (see
        :class:`MLPEmulator`).  Default 0 (none).
    steps : int, optional
        Total number of optimizer steps.  Only ``steps // log_every``
        whole chunks are run, so use a multiple of ``log_every``.
        Default 60000.
    batch : int, optional
        Mini-batch size.  Default 4096.
    lr : float, optional
        Peak learning rate.  Default 3e-3.
    seed : int, optional
        Seed for the JAX PRNG (initialization and batch sampling).
        Default 0.
    weights : array_like, shape (nout,), optional
        Weight of each output in the loss.  Default None (all 1).
    Xval, Yval : array_like, optional
        Validation inputs and outputs, shapes ``(nval, nin)`` and
        ``(nval, nout)``.  If given, the validation loss is computed after
        each chunk.  Default None (validation loss is recorded as NaN).
    log_every : int, optional
        Steps per compiled chunk and logging interval.  Default 5000.
    verbose : bool, optional
        If True (default), print the step, losses and elapsed time after
        each chunk.

    Returns
    -------
    emu : MLPEmulator
        The trained emulator.  ``emu.history`` holds one
        ``(step, train_loss, val_loss, elapsed_s)`` tuple per chunk; the
        losses are mean squared errors in standardized units.

    Raises
    ------
    ImportError
        If ``optax`` is not installed (it is imported only here).

    Notes
    -----
    ``docs/isochrone_representation.md`` describes the configurations used
    in the grid-vs-emulator comparison and their training times.

    Examples
    --------
    >>> emu = train_mlp(X, Y, width=128, depth=4, steps=20000,
    ...                 Xval=Xv, Yval=Yv)              # doctest: +SKIP
    >>> emu.save("emulator.npz")                       # doctest: +SKIP
    """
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
