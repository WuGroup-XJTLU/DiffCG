"""In-process sampling with m3md (design section 12): NVT Langevin BAOAB.

The trajectory advances in host-visible chunks. If a chunk overflows the neighbour list, it is rerun from its
start with a larger list (m3md's ``run_chunks`` only repairs after the fact), so every stored frame is computed
with complete neighbour lists. ``U_eta`` is then recomputed on the stored frames by
:class:`~diffcg.evaluate.FrameEvaluator`, the same energy the reweighting uses.
"""

from __future__ import annotations

import dataclasses
import logging
import time

import jax
import jax.numpy as jnp
import m3md
import numpy as np
from m3md.integrators import drift, force_evaluate, kick, langevin_baoab, maxwell_velocities, ou
from m3md.propagate import MDState, chain, run

from ..evaluate import FrameEvaluator
from ..models.model import Model
from ..statepoint import Configuration, Ensemble, StatePoint

__all__ = ["M3MDSampler"]

_log = logging.getLogger(__name__)


class M3MDSampler:
    """Samples state points with m3md.

    Args:
        model: the CG model (any model m3md can evaluate, including NN models later).
        candidates: neighbour candidate stage for m3md (``"dense"``, ``"cell"``, ``"auto"``).
        realloc_factor: capacity growth when a chunk overflows the neighbour list.
    """

    engine = "m3md"

    def __init__(self, model: Model, *, candidates: str = "dense", realloc_factor: float = 1.5):
        self.model = model
        self.candidates = candidates
        self.realloc_factor = float(realloc_factor)
        self._potentials: dict[str, object] = {}
        self._evaluators: dict[str, FrameEvaluator] = {}
        self._jitted: dict[tuple, object] = {}
        self._capacity: dict[str, int] = {}

    # ------------------------------------------------------------------ setup
    def _potential(self, sp: StatePoint):
        if sp.name not in self._potentials:
            self._potentials[sp.name] = self.model.potential(sp.topology)
        return self._potentials[sp.name]

    def _propagator(self, sp: StatePoint, params, builder):
        s = sp.sampling
        pot = self._potential(sp)
        if builder is None:  # bonded-only model: no neighbour list to update
            dt = s.dt
            return chain(kick(dt / 2), drift(dt / 2), ou(dt, s.friction, sp.kT), drift(dt / 2),
                         force_evaluate(pot, params), kick(dt / 2))
        return langevin_baoab(pot, params, builder, s.dt, s.friction, sp.kT)

    def _initialize(self, sp: StatePoint, params, builder, state) -> MDState:
        pot = self._potential(sp)
        if builder is None:
            edges = m3md.bond_edges(state, np.array([[0, min(1, sp.topology.n_particles - 1)]]))
            out = pot(params, state, None)
            return MDState(state=state, forces=out.forces, energies=out.energy, edges=edges)
        return m3md.initialize(pot, params, builder, state)

    def _init_fn(self, sp, builder):
        key = ("init", sp.name, None if builder is None else builder.capacity)
        if key not in self._jitted:
            self._potential(sp)  # build it outside jit: it holds constant arrays that must not become tracers
            self._jitted[key] = jax.jit(lambda params, state: self._initialize(sp, params, builder, state))
        return self._jitted[key]

    def _advance_fn(self, sp, builder, n_steps):
        key = ("advance", sp.name, None if builder is None else builder.capacity, n_steps)
        if key not in self._jitted:
            def advance(params, md, k):
                md, _ = run(self._propagator(sp, params, builder), k, md, n_steps)
                return md

            self._jitted[key] = jax.jit(advance)
        return self._jitted[key]

    def _frames_fn(self, sp, builder, n_frames):
        stride = sp.sampling.stride
        key = ("frames", sp.name, None if builder is None else builder.capacity, n_frames, stride)
        if key not in self._jitted:
            def frames(params, md, k):
                prop = self._propagator(sp, params, builder)

                def one(m, kk):
                    m, _ = run(prop, kk, m, stride)
                    st = m.state
                    return m, (st.particles.position, st.systems.cell[0], m3md.kinetic_energy(st)[0], m.energies[0])

                return jax.lax.scan(one, md, jax.random.split(k, n_frames))

            self._jitted[key] = jax.jit(frames)
        return self._jitted[key]

    # --------------------------------------------------------------- sampling
    def _chunk(self, fn_factory, sp, params, md, builder, key, *args):
        """Run one chunk; on neighbour overflow, rerun it from ``md`` with a larger list."""
        while True:
            out = fn_factory(sp, builder, *args)(params, md, key)
            md_new = out[0] if isinstance(out, tuple) else out
            if builder is None or not bool(md_new.edges.overflow):
                return out, md, builder
            cap = max(int(builder.capacity * self.realloc_factor) + 1, builder.estimate_capacity(md.state))
            _log.info("%s: neighbour list overflow at capacity %d; rerunning the chunk with %d",
                      sp.name, builder.capacity, cap)
            builder = builder.with_capacity(cap)
            md = dataclasses.replace(md, edges=builder.build(md.state))

    def sample(self, params, sp: StatePoint, start: Configuration | None, key) -> tuple[Ensemble, Configuration]:
        """Equilibrate from ``start`` (``sp.start`` when None), then store ``n_frames`` frames every ``stride``
        steps. Returns the ensemble and the final configuration (for ``resample="continue"``)."""
        if sp.pressure is not None:
            raise NotImplementedError("NPT sampling with m3md needs the m3md barostat (design section 17, item 4)")
        t0 = time.perf_counter()
        start = sp.start if start is None else start
        top, s = sp.topology, sp.sampling
        key = m3md.as_key(key)
        k_vel, k_eq, k_prod = jax.random.split(key, 3)
        state = m3md.from_system(
            np.asarray(start.positions), None if start.velocities is None else np.asarray(start.velocities),
            mass=top.masses, species=top.types, cell=np.asarray(start.box),
        )
        if start.velocities is None:
            state = maxwell_velocities(state, k_vel, sp.kT)
        builder = self.model.neighbor_builder(top, skin=s.skin, candidates=self.candidates)
        if builder is not None:  # the capacity only grows, so later samples reuse the compiled functions
            builder = builder.resolve(state)
            builder = builder.with_capacity(max(builder.estimate_capacity(state), self._capacity.get(sp.name, 0)))
        md = self._init_fn(sp, builder)(params, state)
        while builder is not None and bool(md.edges.overflow):
            builder = builder.with_capacity(int(builder.capacity * self.realloc_factor) + 1)
            md = self._init_fn(sp, builder)(params, state)

        steps_per_chunk = s.chunk_frames * s.stride
        done = 0
        while done < s.n_equilibrate:
            n = min(steps_per_chunk, s.n_equilibrate - done)
            k_eq, sub = jax.random.split(k_eq)
            md, _, builder = self._chunk(self._advance_fn, sp, params, md, builder, sub, n)
            done += n

        pos, box, kin, u_md = [], [], [], []
        stored = 0
        while stored < s.n_frames:
            n = min(s.chunk_frames, s.n_frames - stored)
            k_prod, sub = jax.random.split(k_prod)
            (md, rec), _, builder = self._chunk(self._frames_fn, sp, params, md, builder, sub, n)
            for lst, x in zip((pos, box, kin, u_md), rec):
                lst.append(np.asarray(x))
            stored += n
        pos, box, kin, u_md = (np.concatenate(x) for x in (pos, box, kin, u_md))
        if builder is not None:
            self._capacity[sp.name] = int(builder.capacity)

        ev = self._evaluators.get(sp.name)
        if ev is None:
            ev = self._evaluators[sp.name] = FrameEvaluator(self.model, top)
        ev.prepare(pos, box)
        res = ev(params, pos, box)
        if np.any(np.asarray(res.overflow)):
            raise RuntimeError("neighbour list overflow while evaluating U_eta")
        u_eta = np.asarray(res.energy)
        dev = float(np.max(np.abs(u_eta - u_md)) / sp.kT) if len(u_eta) else 0.0
        end = Configuration(np.asarray(md.state.particles.position), np.asarray(md.state.systems.cell[0]),
                            np.asarray(md.state.particles.velocity))
        meta = {
            "engine": self.engine, "temperature": sp.temperature, "dt": s.dt, "friction": s.friction,
            "n_equilibrate": s.n_equilibrate, "stride": s.stride, "neighbour_capacity":
            None if builder is None else int(builder.capacity), "max_abs_u_md_minus_u_eta_kT": dev,
            "wall_time_s": time.perf_counter() - t0, "m3md": m3md.__version__, "jax": jax.__version__,
        }
        # rounding of a sum of many pair terms: allow 100 ulp of the largest energy (float32: ~1e-5 relative)
        tol = max(1e-3, 100 * np.finfo(u_eta.dtype).eps * float(np.max(np.abs(u_eta), initial=0.0)) / sp.kT)
        if dev > tol:
            _log.warning("%s: MD and evaluator energies differ by up to %.3g kT", sp.name, dev)
        ensemble = Ensemble(sp.name, pos, box, kin, u_eta, jax.tree_util.tree_map(jnp.asarray, params), meta)
        return ensemble, end
