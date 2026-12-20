"""Gathers from small parameter tables with a GPU-friendly backward pass.

A per-pair lookup ``table[idx]`` (spline knots, prior parameters per type pair) differentiates to a scatter-add of
tens of thousands of pairs into a few entries. XLA:GPU serialises such scatters (about 0.2 s per frame for the
500-bead polystyrene melt, as m3md's one-segment ``segment_sum`` before m3md 0.1.4). :func:`take` keeps the gather
in the forward pass and makes the tangent a dense one-hot contraction, whose transpose is a dense reduction.
"""

from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero

__all__ = ["DENSE_TAKE_MAX", "take"]

# Tables up to this size use the dense backward on GPU. DIFFCG_DENSE_TAKE=1/0 forces it on/off (any backend).
DENSE_TAKE_MAX = 4096


def _use_dense(n: int) -> bool:
    flag = os.environ.get("DIFFCG_DENSE_TAKE")
    if flag is not None:
        return flag == "1" and n <= DENSE_TAKE_MAX
    return n <= DENSE_TAKE_MAX and jax.default_backend() == "gpu"


@functools.cache
def _dense_take(n: int):
    """``table[idx]`` whose tangent (and so its transpose, the backward pass) is a dense one-hot contraction."""

    @jax.custom_jvp
    def take(table, idx):
        return table[idx]

    def jvp(primals, tangents):
        table, idx = primals
        out = table[idx]
        t = tangents[0]
        if isinstance(t, SymbolicZero):  # table not differentiated (e.g. forces): no dense work
            return out, jnp.zeros_like(out)
        hit = idx[..., None] == jnp.arange(n, dtype=idx.dtype)
        return out, jnp.sum(jnp.where(hit, t, jnp.zeros((), t.dtype)), axis=-1)

    take.defjvp(jvp, symbolic_zeros=True)
    return take


def take(table, idx):
    """``table[idx]`` for a 1-D table; the backward pass avoids scatter-adds on GPU (see ``DENSE_TAKE_MAX``)."""
    n = table.shape[0]
    return _dense_take(n)(table, idx) if _use_dense(n) else table[idx]
