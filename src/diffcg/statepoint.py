"""State points, configurations and ensembles (design section 6).

A :class:`StatePoint` says what to simulate (topology, temperature, cell, initial configuration, sampling
settings). A sampler turns model parameters and a :class:`Configuration` into an :class:`Ensemble`: the stored
frames, their kinetic energies and ``U_eta``, the energies at the sampling parameters evaluated by DiffCG's own
JAX energy (so ensembles from any engine are reweighted the same way).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import numpy as np

from . import units
from .topology import Topology

__all__ = ["Configuration", "Ensemble", "SamplingSettings", "StatePoint"]


@dataclasses.dataclass(frozen=True)
class SamplingSettings:
    """MD settings in GROMACS units (ps, nm).

    Attributes:
        dt: time step (ps).
        friction: Langevin friction (1/ps).
        n_equilibrate: steps before the first stored frame.
        n_frames: stored frames.
        stride: steps between stored frames.
        skin: neighbour-list skin (nm).
        chunk_frames: frames per host-visible chunk; neighbour-list overflow is checked (and the chunk redone with
            a larger list) between chunks.
    """

    dt: float = 0.005
    friction: float = 1.0
    n_equilibrate: int = 1000
    n_frames: int = 100
    stride: int = 100
    skin: float = 0.2
    chunk_frames: int = 25

    def __post_init__(self):
        if self.dt <= 0 or self.friction <= 0 or self.skin < 0:
            raise ValueError("need dt > 0, friction > 0, skin >= 0")
        if min(self.n_frames, self.stride, self.chunk_frames) < 1 or self.n_equilibrate < 0:
            raise ValueError("need n_frames, stride, chunk_frames >= 1 and n_equilibrate >= 0")


@dataclasses.dataclass(frozen=True)
class Configuration:
    """One configuration: positions ``[N, 3]`` and box ``[3]`` (nm), velocities ``[N, 3]`` (nm/ps) or None (drawn
    from Maxwell-Boltzmann at the state point's temperature)."""

    positions: np.ndarray
    box: np.ndarray
    velocities: np.ndarray | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class StatePoint:
    """A thermodynamic state to sample.

    Attributes:
        name: unique name (used for targets, checkpoints and logs).
        topology: the CG topology.
        temperature: K.
        start: initial configuration.
        sampling: MD settings.
        pressure: bar, for NPT; None means NVT in ``start.box``.
        resample: ``"continue"`` from the last configuration or ``"reset"`` to ``start`` (crystals that could melt
            early in training).
    """

    name: str
    topology: Topology
    temperature: float
    start: Configuration
    sampling: SamplingSettings = SamplingSettings()
    pressure: float | None = None
    resample: Literal["continue", "reset"] = "continue"

    def __post_init__(self):
        n = self.topology.n_particles
        if np.shape(self.start.positions) != (n, 3) or np.shape(self.start.box) != (3,):
            raise ValueError(f"start needs positions [{n}, 3] and box [3]")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.resample not in ("continue", "reset"):
            raise ValueError(f"unknown resample policy {self.resample!r}")

    @property
    def kT(self) -> float:
        return units.kT(self.temperature)

    @property
    def beta(self) -> float:
        return 1.0 / self.kT


@dataclasses.dataclass(frozen=True, eq=False)
class Ensemble:
    """Frames sampled at parameters ``params_eta``.

    Attributes:
        name: state-point name.
        positions: ``[F, N, 3]`` nm.
        boxes: ``[F, 3]`` nm.
        kinetic: ``[F]`` kinetic energy, kJ/mol.
        u_eta: ``[F]`` potential energy at ``params_eta`` from DiffCG's JAX energy, kJ/mol.
        params_eta: the sampling parameters.
        metadata: engine, seed, steps, wall time, versions.
    """

    name: str
    positions: np.ndarray
    boxes: np.ndarray
    kinetic: np.ndarray
    u_eta: np.ndarray
    params_eta: Any
    metadata: dict = dataclasses.field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(np.shape(self.positions)[0])
