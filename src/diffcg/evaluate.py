"""Evaluate a model on stored frames (design sections 5 and 8): energies and virials at parameters theta.

Frames are ``positions [F, N, 3]`` and orthorhombic ``boxes [F, 3]`` (nm). Each frame gets its own neighbour
list (cutoff = the model's largest pair cutoff, no skin), built inside the same jitted map, so the result is a
pure function of ``params`` and differentiable for DiffTRe, REM and pressure losses.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import m3md
import numpy as np

from .models.model import Model
from .topology import Topology

__all__ = ["FrameEvaluator", "FrameResult", "pressure"]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FrameResult:
    energy: jax.Array  # [F] kJ/mol
    virial: jax.Array | None  # [F, 3, 3] kJ/mol, W = sum d x F
    overflow: jax.Array  # [F] bool: the neighbour list was too small for this frame


def pressure(virial, kinetic, boxes):
    """Pressure ``(2 KE + Tr W) / (3 V)`` per frame in kJ mol^-1 nm^-3 (``diffcg.units.internal_to_bar`` converts).

    ``kinetic`` is the kinetic energy per frame ``[F]`` (e.g. ``1.5 N kT`` in NVT; DiffCG-water used the
    sampled one)."""
    vol = jnp.prod(jnp.asarray(boxes), axis=-1)
    return (2.0 * jnp.asarray(kinetic) + jnp.trace(virial, axis1=-2, axis2=-1)) / (3.0 * vol)


class FrameEvaluator:
    """Energies (and virials) of a model on frames of one topology.

    Args:
        model: the CG model.
        topology: bead types (m3md species), masses and bonded lists.
        candidates: neighbour candidate stage (``"dense"``, ``"cell"``); see :class:`m3md.NeighborListBuilder`.
        batch_size: frames evaluated together (``jax.lax.map`` batch size).
        capacity_margin: neighbour capacity over the largest pair count found by :meth:`prepare`.
        remat: recompute each frame in the backward pass (``jax.checkpoint``) instead of storing its intermediates;
            gradient memory then grows by a few numbers per frame rather than by the neighbour-list size (about
            14 MB per frame for 500 beads with a 2 nm cutoff in float32), at the cost of one extra forward pass.
    """

    def __init__(self, model: Model, topology: Topology, *, candidates: str = "dense", batch_size: int = 1,
                 capacity_margin: float = 1.1, remat: bool = True):
        self.model, self.topology = model, topology
        self.remat = bool(remat)
        self.potential = model.potential(topology)
        self.batch_size = int(batch_size)
        self.capacity_margin = float(capacity_margin)
        n = topology.n_particles
        self._template = m3md.from_system(
            np.zeros((n, 3)), mass=topology.masses, species=topology.types, cell=np.ones(3)
        )
        self.builder = model.neighbor_builder(topology, candidates=candidates)
        self._ready = self.builder is None
        self._fns: dict[tuple, object] = {}

    def state(self, positions, box) -> m3md.State:
        """m3md state of one frame."""
        t = self._template
        pos = jnp.asarray(positions, t.particles.position.dtype)
        return dataclasses.replace(
            t,
            particles=dataclasses.replace(t.particles, position=pos),
            systems=dataclasses.replace(t.systems, cell=jnp.asarray(box, pos.dtype).reshape(1, 3)),
        )

    def prepare(self, positions, boxes) -> FrameEvaluator:
        """Size the neighbour list from the frames (host-side).

        The capacity only grows: it is set to the largest pair count times the margin when the frames need more
        than the current capacity, and kept otherwise, so evaluations of new frames reuse compiled functions.
        """
        if self.builder is None:
            return self
        positions, boxes = np.asarray(positions), np.asarray(boxes)
        if self._ready:
            builder, cap = self.builder, self.builder.capacity
        else:
            first = self.state(positions[0], boxes[0])
            builder = self.builder.resolve(first)
            cap = builder.estimate_capacity(first)
        while True:
            n_edge, over = self._counts(builder.with_capacity(cap), positions, boxes)
            if not over.any():
                break
            cap = 2 * max(cap, int(n_edge.max()))
        need = int(n_edge.max()) if len(n_edge) else 0
        if not self._ready or need > self.builder.capacity:
            self.builder = builder.with_capacity(max(1, math.ceil(need * self.capacity_margin)))
        self._ready = True
        return self

    def _counts(self, builder, positions, boxes):
        key = ("count", builder.capacity)
        if key not in self._fns:
            self._fns[key] = jax.jit(
                lambda p, b: jax.lax.map(lambda a: _count(builder, self.state(a[0], a[1])), (p, b)))
        return tuple(np.asarray(x) for x in self._fns[key](jnp.asarray(positions), jnp.asarray(boxes)))

    def _frame(self, builder, params, pos, box, virial):
        s = self.state(pos, box)
        if builder is None:
            edges, over = None, jnp.zeros((), bool)
        else:
            edges = builder.build(s)
            over = edges.overflow
        out = self.potential(params, s, edges, virial=virial)
        return out.energy[0], (out.virial[0] if virial else None), over

    def _map_fn(self, virial: bool):
        """Jitted ``(params, positions, boxes) -> (energy, virial, overflow)`` for the current neighbour size."""
        builder = self.builder
        key = ("map", None if builder is None else builder.capacity, virial)
        if key not in self._fns:
            frame = lambda p, a: self._frame(builder, p, a[0], a[1], virial)
            if self.remat:
                frame = jax.checkpoint(frame)
            batch = self.batch_size if self.batch_size > 1 else None
            self._fns[key] = jax.jit(lambda p, x, b: jax.lax.map(lambda a: frame(p, a), (x, b), batch_size=batch))
        return self._fns[key]

    def __call__(self, params, positions, boxes, *, virial: bool = False) -> FrameResult:
        """Per-frame energies (and virials) at ``params``. Call :meth:`prepare` first."""
        if not self._ready:
            raise RuntimeError("call prepare(positions, boxes) before evaluating frames with pair terms")
        e, w, over = self._map_fn(virial)(params, jnp.asarray(positions), jnp.asarray(boxes))
        return FrameResult(energy=e, virial=w, overflow=over)

    def energies(self, params, positions, boxes):
        return self(params, positions, boxes).energy

    def forces(self, params, positions, boxes) -> jax.Array:
        """Per-frame forces ``[F, N, 3]`` (kJ mol^-1 nm^-1) at ``params``. Call :meth:`prepare` first."""
        if not self._ready:
            raise RuntimeError("call prepare(positions, boxes) before evaluating frames with pair terms")
        builder = self.builder
        key = ("forces", None if builder is None else builder.capacity)
        if key not in self._fns:
            def one(p, a):
                s = self.state(a[0], a[1])
                edges = None if builder is None else builder.build(s)
                return self.potential(p, s, edges).forces

            batch = self.batch_size if self.batch_size > 1 else None
            self._fns[key] = jax.jit(lambda p, x, b: jax.lax.map(lambda a: one(p, a), (x, b), batch_size=batch))
        return self._fns[key](params, jnp.asarray(positions), jnp.asarray(boxes))


def _count(builder, state):
    edges = builder.build(state)
    return edges.n_edge, edges.overflow
