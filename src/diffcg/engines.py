"""Engine consistency (design section 12): fastMD and DiffCG's JAX energy on identical configurations.

For each frame the exported model is evaluated in a resident ``fastmd.Simulation`` (positions set, velocities
zero, so the pressure tensor times the volume is the virial) and in JAX. Differences come from the table
interpolation and fastMD's float32 arithmetic; the tolerances below hold for the default :class:`TableGrid`.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

from .evaluate import FrameEvaluator
from .export.fastmd import TableGrid, export_fastmd
from .models.model import Model
from .topology import Topology

__all__ = ["EngineCheck", "check_engines"]

_VOIGT = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))  # fastMD's pressure order: xx xy xz yy yz zz


@dataclasses.dataclass(frozen=True)
class EngineCheck:
    """Agreement of fastMD with JAX over ``n_frames`` frames.

    Attributes:
        energy_offset_kT: mean of ``(U_fastMD - U_JAX) / kT`` (a constant offset does not affect reweighting).
        energy_spread_kT: its standard deviation over the frames (what reweighting sees).
        energy_max_rel: largest ``|U_fastMD - U_JAX| / |U_JAX|``.
        force_rel_rms: RMS force difference over the RMS force.
        force_max_rel: largest force-component difference over the largest force component.
        virial_rel: largest virial-component difference over the largest virial component.
        passed: all within the tolerances given to :func:`check_engines`.
    """

    n_frames: int
    energy_offset_kT: float
    energy_spread_kT: float
    energy_max_rel: float
    force_rel_rms: float
    force_max_rel: float
    virial_rel: float
    passed: bool
    tolerances: dict

    def summary(self) -> str:
        return (f"{self.n_frames} frames: energy offset {self.energy_offset_kT:.3g} kT, spread "
                f"{self.energy_spread_kT:.3g} kT, max rel {self.energy_max_rel:.2g}; forces rel RMS "
                f"{self.force_rel_rms:.2g}, max rel {self.force_max_rel:.2g}; virial rel {self.virial_rel:.2g} -> "
                f"{'PASS' if self.passed else 'FAIL'}")


DEFAULT_TOLERANCES = {"energy_spread_kT": 0.05, "energy_max_rel": 1e-3, "force_rel_rms": 2e-3, "virial_rel": 2e-3}


def check_engines(
    model: Model,
    params,
    topology: Topology,
    positions: np.ndarray,
    boxes: np.ndarray,
    *,
    kT: float,
    grid: TableGrid | None = None,
    workdir: str | Path | None = None,
    tolerances: dict | None = None,
) -> EngineCheck:
    """Compare fastMD and JAX energies, forces and virials on the frames ``positions [F, N, 3]``, ``boxes [F, 3]``.

    ``kT`` (kJ/mol) only scales the energy differences. Frames with different boxes get their own fastMD setup.
    """
    from .sampling.fastmd_backend import check_jax_memory, import_fastmd

    fastmd = import_fastmd()
    check_jax_memory()
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    positions = np.asarray(positions, np.float64)
    boxes = np.broadcast_to(np.asarray(boxes, np.float64), (len(positions), 3))
    root = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="diffcg_check_"))

    ev = FrameEvaluator(model, topology).prepare(positions, boxes)
    res = ev(params, positions, boxes, virial=True)
    u_jax = np.asarray(res.energy, np.float64)
    w_jax = np.asarray(res.virial, np.float64)
    f_jax = np.asarray(ev.forces(params, positions, boxes), np.float64)

    u_fm, f_fm, w_fm = np.zeros(len(positions)), np.zeros_like(positions), np.zeros_like(w_jax)
    distinct = {tuple(b) for b in boxes.tolist()}
    for k_box, b in enumerate(sorted(distinct)):
        frames = [k for k in range(len(positions)) if tuple(boxes[k].tolist()) == b]
        exp = export_fastmd(root / f"box{k_box}", model, params, topology, positions[frames[0]], np.asarray(b),
                            kT=kT, dt=1e-3, friction=1.0, skin=0.1, n_steps=1, grid=grid or TableGrid())
        sim = fastmd.Simulation.from_text(exp.config_text)
        try:
            sim.velocities = np.zeros((topology.n_particles, 3))
            vol = float(np.prod(b))
            for k in frames:
                sim.set_positions(positions[k])
                f_fm[k] = np.asarray(sim.forces, np.float64)
                t = sim.thermo()
                u_fm[k] = t.potential_energy
                p = np.asarray(t.pressure, np.float64).reshape(-1)
                if p.size == 9:
                    w_fm[k] = p.reshape(3, 3) * vol
                else:
                    for (a, c), v in zip(_VOIGT, p):
                        w_fm[k, a, c] = w_fm[k, c, a] = v * vol
        finally:
            del sim

    du = (u_fm - u_jax) / kT
    rms_f = float(np.sqrt(np.mean(f_jax**2)))
    out = {
        "n_frames": len(positions),
        "energy_offset_kT": float(np.mean(du)),
        "energy_spread_kT": float(np.std(du)) if len(du) > 1 else 0.0,
        "energy_max_rel": float(np.max(np.abs(u_fm - u_jax) / np.maximum(np.abs(u_jax), 1e-12))),
        "force_rel_rms": float(np.sqrt(np.mean((f_fm - f_jax) ** 2)) / max(rms_f, 1e-30)),
        "force_max_rel": float(np.max(np.abs(f_fm - f_jax)) / max(float(np.max(np.abs(f_jax))), 1e-30)),
        "virial_rel": float(np.max(np.abs(w_fm - w_jax)) / max(float(np.max(np.abs(w_jax))), 1e-30)),
    }
    passed = (out["energy_spread_kT"] <= tol["energy_spread_kT"] and out["energy_max_rel"] <= tol["energy_max_rel"]
              and out["force_rel_rms"] <= tol["force_rel_rms"] and out["virial_rel"] <= tol["virial_rel"])
    return EngineCheck(**out, passed=bool(passed), tolerances=tol)
