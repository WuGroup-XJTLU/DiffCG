"""Cubic interpolating splines that are linear in their knot values (design section 7).

A spline through the points ``(x_k, y_k)`` has second derivatives ``M = C y`` for a constant matrix ``C`` fixed
by the knots and the boundary condition, so the spline is ``U(x) = sum_k y_k phi_k(x)``. That linearity is what
makes force matching a linear least-squares problem and lets IBI update the knot values directly.

The knots are static (NumPy, part of the model spec); the values ``y`` are parameters passed at call time, so
``jax.grad`` with respect to ``y`` works everywhere.
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import numpy as np

from .gather import take as _take

__all__ = ["CubicSpline"]

Boundary = Literal["not-a-knot", "natural", "periodic"]

def _second_derivative_matrix(x: np.ndarray, bc: Boundary, period: float | None) -> np.ndarray:
    """``C`` with ``M = C @ y`` (float64)."""
    k = len(x)
    if bc == "periodic":
        h = np.diff(np.r_[x, x[0] + period])  # h[i] = x[i+1] - x[i], cyclic
        a = np.zeros((k, k))
        b = np.zeros((k, k))
        for i in range(k):
            im, ip = (i - 1) % k, (i + 1) % k
            a[i, im] += h[im]
            a[i, i] += 2.0 * (h[im] + h[i])
            a[i, ip] += h[i]
            b[i, ip] += 6.0 / h[i]
            b[i, i] -= 6.0 / h[i] + 6.0 / h[im]
            b[i, im] += 6.0 / h[im]
        return np.linalg.solve(a, b)

    h = np.diff(x)
    a = np.zeros((k, k))
    b = np.zeros((k, k))
    for i in range(1, k - 1):
        a[i, i - 1] = h[i - 1]
        a[i, i] = 2.0 * (h[i - 1] + h[i])
        a[i, i + 1] = h[i]
        b[i, i + 1] = 6.0 / h[i]
        b[i, i] = -6.0 / h[i] - 6.0 / h[i - 1]
        b[i, i - 1] = 6.0 / h[i - 1]
    if bc == "natural":
        a[0, 0] = a[-1, -1] = 1.0
    elif bc == "not-a-knot":  # third derivative continuous across x_1 and x_{k-2}
        a[0, :3] = [h[1], -(h[0] + h[1]), h[0]]
        a[-1, -3:] = [h[-1], -(h[-2] + h[-1]), h[-2]]
    else:
        raise ValueError(f"unknown boundary condition {bc!r}")
    return np.linalg.solve(a, b)


class CubicSpline:
    """Cubic spline on fixed knots, evaluated as ``spline(y, x)`` with the knot values ``y`` as parameters.

    Args:
        knots: strictly increasing knot positions ``[K]``.
        bc: ``"not-a-knot"`` (default; reproduces cubic polynomials exactly), ``"natural"`` (zero curvature at
            both ends) or ``"periodic"``.
        period: for ``bc="periodic"``, the period (default ``2 pi``); the knots must lie in one period and
            ``x`` is wrapped into ``[knots[0], knots[0] + period)``.

    Outside ``[knots[0], knots[-1]]`` a non-periodic spline continues linearly with its end slope, so values
    and forces stay continuous.
    """

    def __init__(self, knots, bc: Boundary = "not-a-knot", period: float | None = None):
        x = np.asarray(knots, dtype=np.float64)
        if x.ndim != 1 or np.any(np.diff(x) <= 0):
            raise ValueError("knots must be a strictly increasing 1-D array")
        if bc == "periodic":
            period = 2.0 * np.pi if period is None else float(period)
            if x[-1] - x[0] >= period:
                raise ValueError("periodic knots must span less than one period")
            if len(x) < 3:
                raise ValueError("a periodic spline needs at least 3 knots")
        elif len(x) < (4 if bc == "not-a-knot" else 3):
            raise ValueError(f"bc={bc!r} needs at least {4 if bc == 'not-a-knot' else 3} knots")
        self.bc = bc
        self.period = period
        self.knots = x
        self.n_knots = len(x)
        self._C = _second_derivative_matrix(x, bc, period)
        ext = np.r_[x, x[0] + period] if bc == "periodic" else x
        self._x = ext  # knots including the periodic closure

    # ------------------------------------------------------------- internals
    def _evaluate(self, Y, rows, x, derivative: bool):
        """Value (or derivative) of row ``rows`` of the stacked knot values ``Y [P, K]`` at ``x``."""
        Y = jnp.asarray(Y)
        dt = Y.dtype
        x = jnp.asarray(x, dtype=dt)
        rows = jnp.broadcast_to(jnp.asarray(rows, dtype=jnp.int32), x.shape)
        xk = jnp.asarray(self._x, dtype=dt)
        M = Y @ jnp.asarray(self._C.T, dtype=dt)  # second derivatives of every row, [P, K]
        if self.bc == "periodic":
            x = xk[0] + jnp.mod(x - xk[0], self.period)
            Y = jnp.concatenate([Y, Y[:, :1]], axis=1)
            M = jnp.concatenate([M, M[:, :1]], axis=1)
        i = jnp.clip(jnp.searchsorted(xk, x, side="right") - 1, 0, len(self._x) - 2)
        h = xk[i + 1] - xk[i]
        a = (xk[i + 1] - x) / h
        b = (x - xk[i]) / h
        K = Y.shape[1]
        Yf, Mf, base = Y.reshape(-1), M.reshape(-1), rows * K
        y0, y1, m0, m1 = _take(Yf, base + i), _take(Yf, base + i + 1), _take(Mf, base + i), _take(Mf, base + i + 1)
        if derivative:
            inside = (y1 - y0) / h + h * (-(3.0 * a**2 - 1.0) * m0 + (3.0 * b**2 - 1.0) * m1) / 6.0
        else:
            inside = y0 * a + y1 * b + ((a**3 - a) * m0 + (b**3 - b) * m1) * h**2 / 6.0
        if self.bc == "periodic":
            return inside
        x0, x1 = float(self._x[0]), float(self._x[-1])  # Python floats keep float32 inputs float32
        h0, h1 = float(self._x[1]) - x0, x1 - float(self._x[-2])
        # end slopes per row ([P], small), then one gather per bead pair
        S0 = (Y[:, 1] - Y[:, 0]) / h0 - h0 * (2.0 * M[:, 0] + M[:, 1]) / 6.0
        S1 = (Y[:, -1] - Y[:, -2]) / h1 + h1 * (M[:, -2] + 2.0 * M[:, -1]) / 6.0
        s0, s1 = _take(S0, rows), _take(S1, rows)
        if derivative:
            return jnp.where(x < x0, s0, jnp.where(x > x1, s1, inside))
        out = jnp.where(x < x0, _take(Y[:, 0], rows) + s0 * (x - x0), inside)
        return jnp.where(x > x1, _take(Y[:, -1], rows) + s1 * (x - x1), out)

    # ------------------------------------------------------------ evaluation
    def __call__(self, y, x):
        """Spline value at ``x`` (any shape) for knot values ``y`` ``[K]``."""
        return self._evaluate(jnp.asarray(y)[None, :], 0, x, derivative=False)

    def derivative(self, y, x):
        """dU/dx at ``x`` (the force on a coordinate is ``-derivative``)."""
        return self._evaluate(jnp.asarray(y)[None, :], 0, x, derivative=True)

    def rows(self, Y, rows, x):
        """Evaluate many splines on the same knots at once: point ``x[e]`` uses the knot values
        ``Y[rows[e]]``. ``Y`` is ``[P, K]``; ``rows`` broadcasts against ``x``. Used for one table per type pair."""
        return self._evaluate(Y, rows, x, derivative=False)

    def rows_derivative(self, Y, rows, x):
        """dU/dx for :meth:`rows`."""
        return self._evaluate(Y, rows, x, derivative=True)

    def basis(self, x) -> np.ndarray:
        """``[len(x), K]`` matrix ``Phi`` with ``spline(y, x) == Phi @ y`` (NumPy, float64)."""
        eye = np.eye(self.n_knots)
        x = np.asarray(x, dtype=np.float64).ravel()
        return np.stack([np.asarray(self(eye[k], x)) for k in range(self.n_knots)], axis=1)

    def fit(self, x, values, smoothing: float = 0.0) -> np.ndarray:
        """Knot values whose spline best fits ``values`` at points ``x`` (least squares, optional
        second-difference smoothing). With ``x == knots`` and no smoothing this returns ``values``."""
        phi = self.basis(x)
        v = np.asarray(values, dtype=np.float64).ravel()
        if smoothing > 0.0:
            d = np.diff(np.eye(self.n_knots), n=2, axis=0)
            phi = np.vstack([phi, np.sqrt(smoothing) * d])
            v = np.r_[v, np.zeros(len(d))]
        return np.linalg.lstsq(phi, v, rcond=None)[0]

    def __repr__(self) -> str:
        return f"CubicSpline(K={self.n_knots}, [{self.knots[0]:.4g}, {self.knots[-1]:.4g}], bc={self.bc!r})"
