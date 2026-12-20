"""Gaussian-smoothed histograms on fixed bins (design section 8).

The kernel is chemtrain's (``jax_md_mod.custom_quantity.init_rdf``): a sample at ``x`` adds
``exp(-(x - c)^2 / (2 sigma^2)) * width / sqrt(2 pi sigma^2)`` to the bin centred at ``c``, so each sample
contributes about 1 in total. Only bins within ``half_window`` bins of the sample are evaluated (DiffCG v0.1
``windowed_gaussian_kde``); with the default window of ``ceil(6 sigma / width)`` bins the neglected kernel is
below ``exp(-21)`` of its peak, so the result equals the full evaluation.

Adding the windows into the bins is a scatter-add with heavy contention (an RDF puts 10^5 pairs x 13 window bins
into a few hundred bins per frame), which XLA:GPU serialises: 6.6 s for 500 frames of the 500-bead polystyrene
melt on an RTX 3090. On GPU the histogram is therefore a matrix product of the one-hot centre bins with the window
weights, followed by static shifts per window offset (``DIFFCG_DENSE_HIST=1/0`` forces either path).
"""

from __future__ import annotations

import dataclasses
import math
import os

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["Grid", "gaussian_histogram"]

DENSE_HIST_MAX = 1 << 26  # elements of the one-hot matrix [samples, rows x bins] (256 MB in float32)


@dataclasses.dataclass(frozen=True)
class Grid:
    """``nbins`` bins of equal width on ``[start, stop]``; centres at ``start + (k + 1/2) width``
    (chemtrain ``rdf_discretization``). ``periodic`` grids wrap samples and kernels around (dihedrals)."""

    start: float
    stop: float
    nbins: int
    periodic: bool = False

    def __post_init__(self):
        if not self.stop > self.start or self.nbins < 1:
            raise ValueError("need stop > start and nbins >= 1")

    @property
    def width(self) -> float:
        return (self.stop - self.start) / self.nbins

    @property
    def edges(self) -> np.ndarray:
        return np.linspace(self.start, self.stop, self.nbins + 1)

    @property
    def centres(self) -> np.ndarray:
        return self.start + self.width * (np.arange(self.nbins) + 0.5)


def gaussian_histogram(values, grid: Grid, *, rows=None, n_rows: int = 1, weights=None, sigma: float | None = None,
                       half_window: int | None = None):
    """Smoothed histogram ``[n_rows, nbins]`` of ``values`` ``[M]``.

    Args:
        rows: ``[M]`` output row of each sample (e.g. its type pair); negative rows are dropped. Default: row 0.
        weights: ``[M]`` sample weights (default 1).
        sigma: kernel width (default: the bin width, as chemtrain).
        half_window: bins evaluated on each side of the sample's bin (default ``ceil(6 sigma / width)``).
    """
    x = jnp.asarray(values)
    sigma = grid.width if sigma is None else float(sigma)
    hw = math.ceil(6.0 * sigma / grid.width) if half_window is None else int(half_window)
    if grid.periodic:
        hw = min(hw, (grid.nbins - 1) // 2)  # never wrap onto the same bin twice
        x = grid.start + jnp.mod(x - grid.start, grid.stop - grid.start)
    centre = jnp.floor((x - grid.start) / grid.width).astype(jnp.int32)
    offsets = jnp.arange(-hw, hw + 1, dtype=jnp.int32)
    idx = centre[:, None] + offsets[None, :]  # [M, W]
    c = grid.start + grid.width * (idx.astype(x.dtype) + 0.5)  # unwrapped bin centres
    k = jnp.exp(-0.5 * ((x[:, None] - c) / sigma) ** 2) * (grid.width / math.sqrt(2.0 * math.pi * sigma**2))
    if grid.periodic:
        idx = jnp.mod(idx, grid.nbins)
        valid = jnp.ones(idx.shape, bool)
    else:
        valid = (idx >= 0) & (idx < grid.nbins)
    if weights is not None:
        k = k * jnp.asarray(weights)[:, None]
    r = jnp.zeros(x.shape, jnp.int32) if rows is None else jnp.asarray(rows, jnp.int32)
    if _use_dense(x.shape[0], n_rows, grid.nbins + (0 if grid.periodic else 2 * hw)):
        return _windows_by_matmul(centre, jnp.where(valid, k, 0.0), r, grid, n_rows, hw)
    valid = valid & (r[:, None] >= 0)
    flat = jnp.where(valid, r[:, None] * grid.nbins + jnp.clip(idx, 0, grid.nbins - 1), 0)
    out = jnp.zeros(n_rows * grid.nbins, k.dtype).at[flat.ravel()].add(jnp.where(valid, k, 0.0).ravel())
    return out.reshape(n_rows, grid.nbins)


def _use_dense(n_samples: int, n_rows: int, n_cols: int) -> bool:
    flag = os.environ.get("DIFFCG_DENSE_HIST")
    small = n_samples * n_rows * n_cols <= DENSE_HIST_MAX
    if flag is not None:
        return flag == "1" and small
    return small and jax.default_backend() == "gpu"


def _windows_by_matmul(centre, k, r, grid: Grid, n_rows: int, hw: int):
    """Sum the window values ``k [M, W]`` of samples centred in bin ``centre [M]`` (row ``r``) without a scatter.

    ``H[row, c, w]``, the sum of ``k[:, w]`` over the samples centred in bin ``c``, is a matrix product with the
    one-hot of ``(row, c)``; bin ``c + w - hw`` then receives ``H[:, c, w]``. Off a periodic grid, ``c`` is
    shifted by ``hw`` so that samples centred up to ``hw`` bins outside the grid still reach its edge bins."""
    nb, W = grid.nbins, 2 * hw + 1
    if grid.periodic:
        c, ncol = jnp.mod(centre, nb), nb
        ok = r >= 0
    else:
        c, ncol = centre + hw, nb + 2 * hw
        ok = (r >= 0) & (c >= 0) & (c < ncol)
    col = jnp.where(ok, r * ncol + jnp.clip(c, 0, ncol - 1), -1)
    onehot = (col[:, None] == jnp.arange(n_rows * ncol, dtype=col.dtype)).astype(k.dtype)
    H = jnp.einsum("mc,mw->cw", onehot, k, precision=jax.lax.Precision.HIGHEST).reshape(n_rows, ncol, W)
    out = jnp.zeros((n_rows, nb), k.dtype)
    for w in range(W):
        if grid.periodic:
            out = out + jnp.roll(H[:, :, w], w - hw, axis=1)
        else:  # H[:, c_ext, w] goes to bin c_ext + w - 2 hw
            out = out + H[:, 2 * hw - w:2 * hw - w + nb, w]
    return out
