"""Sampling with fastMD (design section 12): tabulated models only, NVT Langevin (BAOAB) on the GPU.

Each call exports the model at the sampling parameters (tables, data file, config; :mod:`diffcg.export.fastmd`),
equilibrates in a resident ``fastmd.Simulation`` and stores frames every ``stride`` steps. ``U_eta`` is always
recomputed in JAX by :class:`~diffcg.evaluate.FrameEvaluator`. The per-frame difference ``U_fastMD - U_JAX`` has a
constant part (table interpolation, harmless for reweighting) and a spread; a large spread means the ensemble was
not sampled from ``exp(-beta U_eta)``, so the sampler warns and, beyond ``spread_max_kT``, stops.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..evaluate import FrameEvaluator
from ..export.fastmd import TableGrid, export_fastmd
from ..models.model import Model
from ..statepoint import Configuration, Ensemble, StatePoint

__all__ = ["FastMDSampler", "check_jax_memory", "import_fastmd"]

_log = logging.getLogger(__name__)


def import_fastmd():
    """The fastMD Python module (built separately with CUDA: ``pip install`` in a fastMD checkout)."""
    try:
        import fastmd
    except ImportError as err:  # pragma: no cover - depends on the installation
        raise ImportError("the fastmd module is not installed; build it from https://github.com/Chenghao-Wu/fastMD "
                          "(pip install . with the CUDA toolkit)") from err
    return fastmd


def check_jax_memory() -> None:
    """JAX preallocates most of the GPU by default, which leaves fastMD nothing. Raise unless that is off."""
    if jax.default_backend() != "gpu":
        return
    pre = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").lower()
    if pre in ("false", "0") or "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ:
        return
    raise RuntimeError("JAX and fastMD share the GPU: set XLA_PYTHON_CLIENT_PREALLOCATE=false (or "
                       "XLA_PYTHON_CLIENT_MEM_FRACTION) before JAX starts")


def _seed(key) -> int:
    key = jax.random.key(key) if isinstance(key, int) else key
    return int(jax.random.randint(key, (), 1, 2**31 - 1))


def maxwell_velocities(masses: np.ndarray, kT: float, seed: int) -> np.ndarray:
    """Maxwell-Boltzmann velocities (nm/ps) with zero total momentum."""
    rng = np.random.default_rng(seed)
    m = np.asarray(masses, float)[:, None]
    v = rng.normal(size=(len(m), 3)) * np.sqrt(kT / m)
    return v - np.sum(m * v, axis=0) / np.sum(m)


class FastMDSampler:
    """Samples state points with fastMD.

    Args:
        model: a tabulated model (pair, bond, angle, dihedral tables and priors; at most 16 bead types).
        workdir: where the exported files go (one subdirectory per state point); default a temporary directory.
        grid: table grid steps.
        spread_warn_kT, spread_max_kT: thresholds on the standard deviation over frames of
            ``(U_fastMD - U_JAX) / kT``.
    """

    engine = "fastmd"

    def __init__(self, model: Model, *, workdir: str | Path | None = None, grid: TableGrid | None = None,
                 spread_warn_kT: float = 0.1, spread_max_kT: float = 1.0):
        self.fastmd = import_fastmd()
        check_jax_memory()
        self.model = model
        self.workdir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="diffcg_fastmd_"))
        self.grid = grid or TableGrid()
        self.spread_warn_kT, self.spread_max_kT = float(spread_warn_kT), float(spread_max_kT)
        self._evaluators: dict[str, FrameEvaluator] = {}

    def sample(self, params, sp: StatePoint, start: Configuration | None, key) -> tuple[Ensemble, Configuration]:
        """Equilibrate from ``start`` (``sp.start`` when None), then store ``n_frames`` frames every ``stride``
        steps. Returns the ensemble and the final configuration."""
        if sp.pressure is not None:
            raise NotImplementedError("NPT sampling through DiffCG is not available yet (design section 17)")
        t0 = time.perf_counter()
        start = sp.start if start is None else start
        top, s = sp.topology, sp.sampling
        seed = _seed(key)
        vel = maxwell_velocities(top.masses, sp.kT, seed) if start.velocities is None else np.asarray(start.velocities)
        exp = export_fastmd(self.workdir / sp.name, self.model, params, top, np.asarray(start.positions),
                            np.asarray(start.box), kT=sp.kT, dt=s.dt, friction=s.friction, skin=s.skin,
                            n_steps=s.n_equilibrate + s.n_frames * s.stride, seed=seed, velocities=vel,
                            grid=self.grid)
        sim = self.fastmd.Simulation.from_text(exp.config_text)
        try:
            if s.n_equilibrate:
                sim.run(s.n_equilibrate)
            pos, kin, u_fast = [], [], []
            for _ in range(s.n_frames):
                sim.run(s.stride)
                pos.append(np.array(sim.positions, dtype=np.float64))
                t = sim.thermo()
                kin.append(t.kinetic_energy)
                u_fast.append(t.potential_energy)
            end = Configuration(np.array(sim.positions, np.float64), np.asarray(start.box, np.float64),
                                np.array(sim.velocities, np.float64))
        finally:
            del sim  # free the GPU memory now
        pos = np.stack(pos)
        box = np.broadcast_to(np.asarray(start.box, np.float64), (len(pos), 3)).copy()
        kin, u_fast = np.asarray(kin), np.asarray(u_fast)

        ev = self._evaluators.get(sp.name)
        if ev is None:
            ev = self._evaluators[sp.name] = FrameEvaluator(self.model, top)
        ev.prepare(pos, box)
        res = ev(params, pos, box)
        if np.any(np.asarray(res.overflow)):
            raise RuntimeError("neighbour list overflow while evaluating U_eta")
        u_eta = np.asarray(res.energy, np.float64)
        delta = (u_fast - u_eta) / sp.kT
        spread = float(np.std(delta)) if len(delta) > 1 else 0.0
        meta = {
            "engine": self.engine, "temperature": sp.temperature, "dt": s.dt, "friction": s.friction,
            "n_equilibrate": s.n_equilibrate, "stride": s.stride, "seed": seed, "files": str(exp.directory),
            "u_fastmd_minus_u_eta_mean_kT": float(np.mean(delta)), "u_fastmd_minus_u_eta_spread_kT": spread,
            "wall_time_s": time.perf_counter() - t0, "fastmd": getattr(self.fastmd, "__version__", "unknown"),
            "jax": jax.__version__,
        }
        if spread > self.spread_max_kT:
            raise RuntimeError(f"{sp.name}: U_fastMD - U_JAX varies by {spread:.3g} kT over the frames (limit "
                               f"{self.spread_max_kT} kT): the samples are not from exp(-beta U_eta); refine the "
                               f"table grid or check the export ({exp.directory})")
        if spread > self.spread_warn_kT:
            _log.warning("%s: U_fastMD - U_JAX varies by %.3g kT over the frames", sp.name, spread)
        ensemble = Ensemble(sp.name, pos, box, kin, u_eta, jax.tree_util.tree_map(jnp.asarray, params), meta)
        return ensemble, end
