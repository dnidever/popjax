"""Shared pytest fixtures for the popjax tests."""

import jax
import pytest


@pytest.fixture
def x64():
    """Run one test with JAX 64-bit mode on, then restore the previous setting.

    Some tests check interpolation to ~1e-10, which needs float64. Setting
    ``jax_enable_x64`` at module import (or inside a test without resetting
    it) leaks into every later test in the same process; the fitting tests
    then fail with float32/float64 mismatches in ``lax.cond``/``lax.scan``.

    Yields
    ------
    None
        Control passes to the test while 64-bit mode is on.
    """
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)
