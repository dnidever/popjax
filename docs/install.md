# Installation

popjax needs Python ≥ 3.10, NumPy, SciPy, JAX and Astropy.
Install the released version from PyPI:

```bash
pip install popjax            # core engine
pip install "popjax[fit]"     # plus the fitters
```

or the development version from GitHub:

```bash
git clone https://github.com/dnidever/popjax.git
cd popjax
pip install -e .
```

Optional extras:

| extra | adds | needed for |
|---|---|---|
| `fit` | optax, blackjax | `map_fit`, `nuts`, `fast_fit` |
| `emulator` | optax | the MLP emulator in `popjax.emulator` |
| `dev` | pytest, optax, blackjax, matplotlib | tests and the benchmark scripts |
| `docs` | sphinx, myst-parser, furo, sphinx-copybutton | building this documentation |

```bash
pip install -e ".[dev]"
pytest
```

## GPUs

popjax runs on whatever device JAX uses. For NVIDIA GPUs install the CUDA
build of JAX (see the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)),
for example `pip install -U "jax[cuda12]"`. A full `fast_fit` of a
SMASH-size field takes about 2.5 minutes on a 32-core CPU node and about a
minute on a GPU. Building a model (`CMDModel`) can need tens of GB of memory
for thousands of isochrones; set `XLA_PYTHON_CLIENT_PREALLOCATE=false` on
GPUs.

## Data files

The model needs an EEP isochrone grid and, unless the grid carries its own
magnitudes, a bolometric-correction table. Both are built once from the
public model sets; see [](grids.md).

## Building the documentation

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```
