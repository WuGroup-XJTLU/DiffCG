"""Objective terms on reweighted ensembles (design sections 4 and 10).

For every state point the trainer evaluates the model once per loss evaluation on the stored frames
(``u_theta`` and, when a term asks for it, the virials) and derives the reweighting weights; each term then reads
the :class:`StateData` of the states it uses. Parameter-independent observables (RDFs, bonded distributions) are
computed once per ensemble in :meth:`Objective.prepare` and passed in as arrays, so the jitted loss only
recomputes what depends on the parameters.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .. import units
from ..estimators import reweighted_mean
from ..evaluate import pressure
from ..statepoint import Ensemble

__all__ = ["Objective", "ObservableMatch", "PressureMatch", "StateData"]


@dataclasses.dataclass(frozen=True)
class StateData:
    """What the terms see of one state point inside the loss (all JAX arrays except ``beta``)."""

    weights: jax.Array  # [F] reweighting weights eta -> theta
    ess: jax.Array  # effective sample size
    u_theta: jax.Array  # [F]
    u_eta: jax.Array  # [F] energies at the sampling parameters
    virial: jax.Array | None  # [F, 3, 3] if any term needs it
    kinetic: jax.Array  # [F]
    boxes: jax.Array  # [F, 3]
    cache: dict  # per-term cached arrays from prepare(), keyed by term name
    beta: float


class Objective:
    """Base class. Subclasses set ``statepoints`` and implement :meth:`value`."""

    name: str = ""
    statepoints: tuple[str, ...] = ()
    needs_virial: bool = False

    def prepare(self, statepoint: str, ensemble: Ensemble) -> dict[str, Any] | None:
        """Parameter-independent arrays for this term, computed once per new ensemble (default: none)."""
        return None

    def value(self, params, states: dict[str, StateData]) -> tuple[jax.Array, dict]:
        raise NotImplementedError

    def state(self) -> dict:
        """Checkpointed state (offsets, weighting statistics); JSON-serialisable."""
        return {}

    def load_state(self, state: dict) -> None:
        pass


class ObservableMatch(Objective):
    """``weight * mean(((<O>_theta - O_ref) / scale)^2)`` for a parameter-independent observable.

    Args:
        name: term name (unique within the loss).
        statepoint: the state point the observable is measured at.
        observable: a frame observable with ``batch(positions, boxes) -> [F, ...]`` (``diffcg.observables``).
        target: reference values, broadcastable to one frame's observable.
        scale: uncertainty or normalisation, broadcastable like ``target`` (default 1).
        weight: term weight.
    """

    def __init__(self, name: str, statepoint: str, observable, target, *, scale=1.0, weight: float = 1.0):
        self.name, self.statepoints = name, (statepoint,)
        self.observable = observable
        self.target = np.asarray(target, float)
        self.scale = np.asarray(scale, float)
        self.weight = float(weight)
        if np.any(self.scale <= 0):
            raise ValueError("scale must be positive")

    def prepare(self, statepoint, ensemble):
        return {"values": np.asarray(self.observable.batch(ensemble.positions, ensemble.boxes))}

    def predict(self, sd: StateData) -> jax.Array:
        return reweighted_mean(sd.cache[self.name]["values"], sd.weights)

    def value(self, params, states):
        sd = states[self.statepoints[0]]
        pred = self.predict(sd)
        loss = self.weight * jnp.mean(((pred - self.target) / self.scale) ** 2)
        return loss, {"prediction": pred}


class PressureMatch(Objective):
    """``weight * ((<P>_theta - P_ref) / scale)^2`` with pressures in bar.

    The per-frame pressure is ``(2 KE + Tr W) / (3 V)`` with the stored kinetic energies; ``W`` is recomputed
    at theta, so this term needs the virials.
    """

    needs_virial = True

    def __init__(self, name: str, statepoint: str, target_bar: float, *, scale_bar: float = 1.0,
                 weight: float = 1.0):
        if scale_bar <= 0:
            raise ValueError("scale_bar must be positive")
        self.name, self.statepoints = name, (statepoint,)
        self.target, self.scale, self.weight = float(target_bar), float(scale_bar), float(weight)

    def predict(self, sd: StateData) -> jax.Array:
        p = units.internal_to_bar(pressure(sd.virial, sd.kinetic, sd.boxes))
        return reweighted_mean(p, sd.weights)

    def value(self, params, states):
        pred = self.predict(states[self.statepoints[0]])
        return self.weight * ((pred - self.target) / self.scale) ** 2, {"prediction": pred}
