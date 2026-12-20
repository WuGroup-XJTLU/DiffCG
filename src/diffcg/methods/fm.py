"""Force matching (multiscale coarse-graining, design section 11).

Minimises ``chi^2 = <|F_theta - f|^2>`` over mapped AA frames, where ``f`` are the mapped forces
(:meth:`diffcg.mapping.Mapping.forces`).

- :func:`force_match`: tabulated models are linear in their knot values, so the forces are
  ``F = F_0 + G y`` with ``y`` the trainable knots and ``F_0`` the forces of the fixed terms (priors). The normal
  equations ``(G^T G + lambda D^T D) y = G^T (f - F_0)`` are accumulated over frame batches (column ``k`` of
  ``G`` is ``F(e_k) - F_0``) and solved once; ``D`` takes second differences of every table (periodic for dihedrals), so
  knots the data never reach follow a smooth extrapolation.
- :func:`force_match_sgd`: any model (analytic priors with trainable parameters, NN terms), minibatch optax.
"""

from __future__ import annotations

import dataclasses
import logging

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from ..evaluate import FrameEvaluator
from ..models.model import Model
from ..topology import Topology

__all__ = ["FMResult", "force_match", "force_match_sgd"]

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class FMResult:
    """Fitted parameters and fit statistics.

    ``chi2``: mean squared force residual per component, (kJ mol^-1 nm^-1)^2. ``target_ms``: mean square of the
    target forces minus the fixed terms' forces, so ``1 - chi2 / target_ms`` is the fraction of the force
    variance explained by the trained terms. ``n_frames``: frames used.
    """

    params: dict
    chi2: float
    target_ms: float
    n_frames: int

    @property
    def explained(self) -> float:
        return 1.0 - self.chi2 / self.target_ms if self.target_ms > 0 else float("nan")


def _split(model: Model, params):
    """Trainable leaves as a flat vector, a function rebuilding the full parameters from such a vector, and the
    term name and size of every trainable leaf in vector order."""
    mask = model.trainable_mask(params)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    flags = jax.tree_util.tree_leaves(mask)
    leaves = [x for _, x in path_leaves]
    train = [jnp.asarray(x) for x, m in zip(leaves, flags, strict=True) if m]
    owners = [(path[0].key, int(np.size(x))) for (path, x), m in zip(path_leaves, flags, strict=True) if m]
    y0, unravel = ravel_pytree(train)

    def combine(y):
        it = iter(unravel(y))
        return jax.tree_util.tree_unflatten(treedef, [next(it) if m else x for x, m in zip(leaves, flags, strict=True)])

    return y0, combine, owners


def _smoothness_matrix(model: Model, owners) -> np.ndarray:
    """Second differences along every trainable table (periodic for periodic splines), block-diagonal over the
    flattened trainable vector; other trainable leaves get no rows."""
    n = sum(k for _, k in owners)
    rows = []
    c = 0
    for name, k in owners:
        spline = getattr(model.terms[name], "spline", None)
        if spline is not None and k >= 3:
            periodic = spline.bc == "periodic"
            for r in range(k if periodic else k - 2):
                row = np.zeros(n)
                row[[c + r % k, c + (r + 1) % k, c + (r + 2) % k]] = [1.0, -2.0, 1.0]
                rows.append(row)
        c += k
    return np.array(rows).reshape(-1, n)


def force_match(model: Model, topology: Topology, positions, boxes, forces, *, params=None,
                smoothness: float = 1e-4, batch_size: int = 4, candidates: str = "dense",
                check_linear: bool = True) -> FMResult:
    """Force matching by one linear solve; the trainable terms must be linear in their parameters (tables).

    Args:
        model: the CG model; its ``trainable_mask`` selects the parameters to fit, the other terms (priors) are
            subtracted from the target first.
        topology: CG topology of the frames.
        positions, boxes, forces: mapped frames ``[F, N, 3]``, ``[F, 3]`` (nm) and forces ``[F, N, 3]``.
        params: values of the fixed terms (and a starting point for the linearity check); default
            ``model.init_params()``.
        smoothness: weight of the second-difference regulariser relative to the mean diagonal of ``G^T G``.
        batch_size: frames per evaluation of ``G`` (memory ~ batch_size * N * 3 * n_parameters).
        candidates: neighbour candidate stage.
        check_linear: verify on the first frame that the forces are linear in the trainable parameters.
    """
    params = model.init_params() if params is None else params
    positions, boxes, forces = (np.asarray(x) for x in (positions, boxes, forces))
    if positions.shape != forces.shape or positions.ndim != 3 or boxes.shape != (len(positions), 3):
        raise ValueError("need positions and forces [F, N, 3] and boxes [F, 3]")
    y0, combine, owners = _split(model, params)
    n_par = y0.size
    if n_par == 0:
        raise ValueError("the model has no trainable parameters")
    ev = FrameEvaluator(model, topology, candidates=candidates).prepare(positions, boxes)

    def batch_forces(y, x, b):
        return ev.forces(combine(y), x, b).reshape(-1)

    # F is linear in y, so column k of G is F(e_k) - F(0) (m3md forces use custom_vjp, so no jacfwd)
    basis = jnp.eye(n_par, dtype=y0.dtype)

    @jax.jit
    def jac(y, x, b):
        f0 = batch_forces(y, x, b)
        return f0, (jax.lax.map(lambda e: batch_forces(e, x, b), basis) - f0).T

    zero = jnp.zeros_like(y0)
    a = np.zeros((n_par, n_par))
    rhs = np.zeros(n_par)
    sq = 0.0
    n_comp = 0
    for s in range(0, len(positions), batch_size):
        x, b, f = positions[s:s + batch_size], boxes[s:s + batch_size], forces[s:s + batch_size]
        f0, g = (np.asarray(v, dtype=np.float64) for v in jac(zero, x, b))
        t = f.reshape(-1) - f0
        a += g.T @ g
        rhs += g.T @ t
        sq += float(t @ t)
        n_comp += t.size
        if s == 0 and check_linear:
            y_test = np.random.default_rng(0).normal(size=n_par)
            f_test = np.asarray(batch_forces(jnp.asarray(y_test, y0.dtype), x, b), dtype=np.float64)
            scale = np.abs(g @ y_test).max() + np.abs(f0).max() + 1e-30
            err = np.abs(f_test - f0 - g @ y_test).max() / scale
            tol = 1e-6 if y0.dtype == jnp.float64 else 1e-3
            if err > tol:
                raise ValueError(f"the forces are not linear in the trainable parameters (relative error {err:.2g}); "
                                 "use force_match_sgd")
    mean_diag = np.trace(a) / n_par
    d = _smoothness_matrix(model, owners)
    lhs = a + smoothness * mean_diag * (d.T @ d) + 1e-10 * mean_diag * np.eye(n_par)
    y = np.linalg.solve(lhs, rhs)
    chi2 = (sq - 2.0 * y @ rhs + y @ a @ y) / n_comp
    fitted = combine(jnp.asarray(y, y0.dtype))
    _log.info("force matching: %d frames, %d parameters, chi2 %.4g of %.4g (kJ/mol/nm)^2", len(positions), n_par,
              chi2, sq / n_comp)
    return FMResult(fitted, float(chi2), float(sq / n_comp), len(positions))


def force_match_sgd(model: Model, topology: Topology, positions, boxes, forces, *, params=None,
                    optimizer: optax.GradientTransformation | None = None, epochs: int = 100, batch_size: int = 8,
                    seed: int = 0, candidates: str = "dense") -> FMResult:
    """Force matching by minibatch gradient descent on ``<|F_theta - f|^2>`` (any differentiable model)."""
    params = model.init_params() if params is None else params
    positions, boxes, forces = (np.asarray(x) for x in (positions, boxes, forces))
    optimizer = optax.adam(1e-2) if optimizer is None else optimizer
    mask = model.trainable_mask(params)
    ev = FrameEvaluator(model, topology, candidates=candidates).prepare(positions, boxes)

    def loss(p, x, b, f):
        return jnp.mean((ev.forces(model.stop_untrained(p), x, b) - f) ** 2)

    @jax.jit
    def step(p, state, x, b, f):
        value, g = jax.value_and_grad(loss)(p, x, b, f)
        g = jax.tree_util.tree_map(lambda v, m: v if m else jnp.zeros_like(v), g, mask)
        upd, state = optimizer.update(g, state, p)
        upd = jax.tree_util.tree_map(lambda u, m: u if m else jnp.zeros_like(u), upd, mask)
        return optax.apply_updates(p, upd), state, value

    state = optimizer.init(params)
    rng = np.random.default_rng(seed)
    n = len(positions)
    nb = max(1, n // batch_size)
    for _ in range(epochs):
        order = rng.permutation(n)[: nb * batch_size].reshape(nb, -1)
        for idx in order:
            params, state, _ = step(params, state, positions[idx], boxes[idx], forces[idx])
    chi2 = float(np.mean([float(loss(params, positions[s:s + batch_size], boxes[s:s + batch_size],
                                     forces[s:s + batch_size])) for s in range(0, n, batch_size)]))
    return FMResult(params, chi2, float(np.mean(forces**2)), n)
