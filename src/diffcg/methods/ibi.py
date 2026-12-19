"""Iterative Boltzmann inversion (design section 11).

Every iteration samples each state point at the current parameters (no reweighting), measures the target
distributions and updates the tables::

    V(x) <- V(x) + alpha kT ln(P_theta(x) / P_ref(x))

on the grid points where both distributions exceed ``threshold`` times their maximum, smoothed by a moving
average of ``smooth`` points and interpolated onto the knots. Several state points driving the same table row
are averaged with their weights. A pressure target adds the VOTCA "simple" correction to the pair tables,
``dV(r) = A (1 - r / r_cut)`` with ``A = -sgn(dP) 0.1 kT min(1, |pressure_scale dP|)``.

The update rule follows DiffCG v0.1 ``learning/ibi.py`` (``alpha = 0.2``, moving-average smoothing); the start
is a Boltzmann inversion of the targets (:meth:`IBI.boltzmann_init`, with the bond and angle Jacobians, which the
ratio in the update does not need).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import units
from ..evaluate import FrameEvaluator, pressure
from ..models.model import Model, save_model
from ..statepoint import Configuration, Ensemble, StatePoint

__all__ = ["IBI", "IBITarget"]

_log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, eq=False)
class IBITarget:
    """A reference distribution that drives the rows of one table.

    Attributes:
        statepoint: where the distribution is measured.
        term: name of the model's table term (``PairTable`` for RDFs, the bonded tables for bonded
            distributions); rows are matched by name (``observable.names`` and the table's names).
        observable: an RDF or bonded distribution (``diffcg.observables``).
        target: reference values ``[rows, nbins]`` on ``observable.grid.centres``.
        weight: weight of this state point when several drive the same row.
    """

    statepoint: str
    term: str
    observable: object
    target: np.ndarray
    weight: float = 1.0

    @property
    def key(self) -> str:
        return f"{self.statepoint}/{self.term}"


def _moving_average(y, window):
    if window <= 1:
        return y
    pad = window // 2
    return np.convolve(np.pad(y, (pad, window - 1 - pad), mode="edge"), np.ones(window) / window, mode="valid")


def _jacobian(kind: str, x):
    if kind == "bond":
        return np.maximum(x, 1e-12) ** 2
    if kind == "angle":
        return np.maximum(np.sin(x), 1e-12)
    return np.ones_like(x)


class IBI:
    """Iterative Boltzmann inversion over one or more state points.

    Args:
        model: the CG model; the terms named by the targets must be tables.
        statepoints: the state points (NVT).
        targets: the reference distributions.
        sampler: a backend with ``sample(params, statepoint, start, key)`` (e.g. ``M3MDSampler``).
        alpha: update damping.
        smooth: moving-average window (grid points) of the update; 1 disables it.
        threshold: grid points where either distribution is below this fraction of its maximum are not updated.
        pressure: optional target pressures in bar by state point; they correct every pair table.
        pressure_scale: VOTCA ``pscale`` (1/bar).
        run_dir: where ``history.jsonl`` and the final model go.
        seed: base seed for sampling.
    """

    def __init__(self, model: Model, statepoints: Sequence[StatePoint], targets: Sequence[IBITarget], sampler, *,
                 alpha: float = 0.2, smooth: int = 3, threshold: float = 1e-3,
                 pressure: Mapping[str, float] | None = None, pressure_scale: float = 3e-4, run_dir=None,
                 seed: int = 0):
        self.model, self.sampler = model, sampler
        self.statepoints = {sp.name: sp for sp in statepoints}
        self.targets = list(targets)
        for t in self.targets:
            if t.statepoint not in self.statepoints:
                raise ValueError(f"target {t.key} uses an unknown state point")
            term = model.terms.get(t.term)
            if term is None or not hasattr(term, "spline"):
                raise ValueError(f"target {t.key}: {t.term!r} is not a table term of the model")
            if not set(t.observable.names) & set(term.names):
                raise ValueError(f"target {t.key}: no rows of {t.observable.names} are tabulated in {t.term!r}")
            if np.shape(t.target) != (len(t.observable.names), t.observable.grid.nbins):
                raise ValueError(f"target {t.key}: expected shape {(len(t.observable.names), t.observable.grid.nbins)}")
        self.alpha, self.smooth, self.threshold = float(alpha), int(smooth), float(threshold)
        self.pressure = dict(pressure or {})
        self.pressure_scale = float(pressure_scale)
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.seed = int(seed)
        self.configs: dict[str, Configuration] = {}
        self.history: list[dict] = []
        self.step = 0
        self._evaluators: dict[str, FrameEvaluator] = {}

    # ------------------------------------------------------------------ start
    def boltzmann_init(self, params=None, *, jacobian: bool = True):
        """Set the targeted table rows to ``-kT ln(P_ref / J)`` (``J``: ``r^2`` for bonds, ``sin theta`` for angles,
        1 otherwise; ``jacobian=False`` drops it, as DiffCG v0.1 did).

        Priors are not subtracted: they add to the tables. Outside the range where the target exceeds
        ``threshold`` the tables are held constant, except that pair tables continue linearly towards short
        distances when the slope there is repulsive. Pair tables are shifted to zero at the cutoff, bonded tables
        to a zero minimum. Several targets of one row are averaged by weight."""
        params = self.model.init_params() if params is None else jax.tree_util.tree_map(lambda x: x, params)
        acc: dict[tuple[str, str], list] = {}
        for t in self.targets:
            sp = self.statepoints[t.statepoint]
            term = self.model.terms[t.term]
            x = np.asarray(t.observable.grid.centres)
            kind = term.kind
            for row, name in enumerate(t.observable.names):
                if name not in term.names:
                    continue
                p = np.asarray(t.target[row], float)
                ok = p > self.threshold * p.max()
                if ok.sum() < 2:
                    raise ValueError(f"target {t.key} row {name}: too few non-zero points")
                v = -sp.kT * np.log(np.where(ok, p, 1.0) / (_jacobian(kind, x) if jacobian else 1.0))
                knots = term.knots
                lo, hi = x[ok][0], x[ok][-1]
                y = np.interp(knots, x[ok], v[ok])
                if kind == "pair":
                    i0 = np.searchsorted(knots, lo)
                    if 0 < i0 < len(knots) - 1:
                        slope = (y[i0 + 1] - y[i0]) / (knots[i0 + 1] - knots[i0])
                        if slope < 0:
                            y[:i0] = y[i0] + slope * (knots[:i0] - knots[i0])
                    y = y - y[-1]
                else:
                    inside = (knots >= lo) & (knots <= hi)
                    y = y - (y[inside].min() if inside.any() else y.min())
                acc.setdefault((t.term, name), []).append((t.weight, y))
        for (term, name), items in acc.items():
            w = np.array([a for a, _ in items])
            y = np.sum([a * b for a, b in items], axis=0) / w.sum()
            params[term] = {**params[term], name: jnp.asarray(y, jnp.asarray(params[term][name]).dtype)}
        return params

    # -------------------------------------------------------------- iteration
    def _sample(self, params, name) -> Ensemble:
        sp = self.statepoints[name]
        start = self.configs.get(name) if sp.resample == "continue" else None
        key = jax.random.fold_in(jax.random.key(self.seed), self.step * len(self.statepoints)
                                 + sorted(self.statepoints).index(name))
        ens, end = self.sampler.sample(params, sp, start, key)
        self.configs[name] = end
        return ens

    def _pressure_bar(self, params, name, ens) -> float:
        ev = self._evaluators.get(name)
        if ev is None:
            ev = self._evaluators[name] = FrameEvaluator(self.model, self.statepoints[name].topology)
        ev.prepare(ens.positions, ens.boxes)
        vir = ev(params, ens.positions, ens.boxes, virial=True).virial
        return float(np.mean(units.internal_to_bar(pressure(vir, jnp.asarray(ens.kinetic), ens.boxes))))

    def iterate(self, params):
        """Sample every state point at ``params`` and return ``(updated params, report)``."""
        t0 = time.perf_counter()
        ens = {n: self._sample(params, n) for n in self.statepoints}
        report = {"step": self.step + 1, "rmse": {}, "nrmse": {}, "pressure_bar": {}}
        updates: dict[tuple[str, str], list] = {}
        p_updates: dict[tuple[str, str], list] = {}
        for t in self.targets:
            sp = self.statepoints[t.statepoint]
            e = ens[t.statepoint]
            term = self.model.terms[t.term]
            pred = np.asarray(t.observable.batch(e.positions, e.boxes)).mean(axis=0)
            x = np.asarray(t.observable.grid.centres)
            for row, name in enumerate(t.observable.names):
                p_ref, p_sim = np.asarray(t.target[row], float), pred[row]
                rmse = float(np.sqrt(np.mean((p_sim - p_ref) ** 2)))
                report["rmse"][f"{t.key}/{name}"] = rmse
                report["nrmse"][f"{t.key}/{name}"] = rmse / float(np.max(np.abs(p_ref)) + 1e-30)
                if name not in term.names:
                    continue
                ok = (p_ref > self.threshold * p_ref.max()) & (p_sim > self.threshold * max(p_sim.max(), 1e-30))
                dv = np.where(ok, self.alpha * sp.kT * np.log(np.where(ok, p_sim, 1.0) / np.where(ok, p_ref, 1.0)), 0.0)
                dv = _moving_average(dv, self.smooth) * ok
                updates.setdefault((t.term, name), []).append((t.weight, np.interp(term.knots, x, dv, left=0.0,
                                                                                        right=0.0)))
        for name, target_bar in self.pressure.items():
            sp = self.statepoints[name]
            p = self._pressure_bar(params, name, ens[name])
            report["pressure_bar"][name] = p
            dp = p - target_bar
            a = -np.sign(dp) * 0.1 * sp.kT * min(1.0, abs(self.pressure_scale * dp))
            for tname, term in self.model.terms.items():
                if term.kind == "pair" and hasattr(term, "spline"):
                    r = term.knots
                    for row in term.names:
                        p_updates.setdefault((tname, row), []).append((1.0, a * (1.0 - r / term.r_cut)))
        # structural updates are averaged over the states that drive a row; pressure corrections add on top
        new = jax.tree_util.tree_map(lambda v: v, params)
        for group in (updates, p_updates):
            for (tname, row), items in group.items():
                w = np.array([a for a, _ in items])
                dv = np.sum([a * b for a, b in items], axis=0) / w.sum()
                old = jnp.asarray(new[tname][row])
                new[tname] = {**new[tname], row: old + jnp.asarray(dv, old.dtype)}
        self.step += 1
        report["time_s"] = time.perf_counter() - t0
        return new, report

    def run(self, params, n_iterations: int):
        """Run ``n_iterations`` iterations; returns the parameters after the last update."""
        for _ in range(int(n_iterations)):
            params, report = self.iterate(params)
            self.history.append(report)
            _log.info("IBI %d: max NRMSE %.3g, pressure %s", report["step"], max(report["nrmse"].values()),
                      report["pressure_bar"])
            if self.run_dir is not None:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                with open(self.run_dir / "history.jsonl", "a") as f:
                    f.write(json.dumps(report) + "\n")
        if self.run_dir is not None:
            save_model(self.run_dir / "final", self.model, params)
        return params
