"""Weighting of the objective terms (design section 10).

A scheme gives one multiplier per term for the next update (:meth:`Weighting.weights`) and learns from the
unweighted term losses after each update (:meth:`Weighting.update`). The multipliers enter the loss as constants,
so the model gradient is ``sum_i w_i grad L_i``; the schemes' own statistics or parameters are updated on the host
and checkpointed through :meth:`state`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["AWLWeights", "CoVWeights", "FixedWeights", "LinearRamp", "UncertaintyWeights", "Weighting"]


class Weighting:
    """Base class: every term has weight 1."""

    def __init__(self, names: Sequence[str] = ()):
        self.names = list(names)

    def bind(self, names: Sequence[str]) -> None:
        """Called by the trainer with the objective names, in order."""
        if self.names and list(self.names) != list(names):
            raise ValueError(f"weighting was built for terms {self.names}, the trainer has {list(names)}")
        self.names = list(names)

    def weights(self, step: int) -> dict[str, float]:
        return {n: 1.0 for n in self.names}

    def update(self, losses: Mapping[str, float], step: int) -> None:
        pass

    def state(self) -> dict:
        return {}

    def load_state(self, state: dict) -> None:
        pass

    def _vec(self, d: Mapping[str, float]) -> np.ndarray:
        return np.array([float(d[k]) for k in self.names])


class FixedWeights(Weighting):
    """Constant multipliers (default 1 for terms not listed)."""

    def __init__(self, weights: Mapping[str, float] | None = None):
        super().__init__()
        self.fixed = dict(weights or {})

    def weights(self, step):
        return {n: float(self.fixed.get(n, 1.0)) for n in self.names}


class LinearRamp(Weighting):
    """Warm-up: term ``name`` goes linearly from ``start`` to ``end`` over updates ``[step0, step1]``; other terms
    have weight 1. ``ramps = {name: (start, end, step0, step1)}``."""

    def __init__(self, ramps: Mapping[str, tuple[float, float, int, int]]):
        super().__init__()
        for name, (_, _, s0, s1) in ramps.items():
            if s1 <= s0:
                raise ValueError(f"ramp of {name!r} needs step1 > step0")
        self.ramps = dict(ramps)

    def weights(self, step):
        out = {}
        for n in self.names:
            if n in self.ramps:
                a, b, s0, s1 = self.ramps[n]
                f = min(max((step - s0) / (s1 - s0), 0.0), 1.0)
                out[n] = float(a + f * (b - a))
            else:
                out[n] = 1.0
        return out


class CoVWeights(Weighting):
    """Coefficient-of-variation weighting (Groenendijk et al., WACV 2021).

    With ``l_i = L_i / mean(L_i)`` (running mean of past losses), the weights are
    ``alpha_i = (std(l_i) / mean(l_i)) / sum_j (std(l_j) / mean(l_j))`` from Welford statistics of ``l``; the
    first two updates use ``1 / K``. Terms whose loss keeps changing relative to its history get more weight.
    DiffCG v0.1 ``learning/multiobj.py`` implemented this with one running mean shared by ``l`` and ``L``; this
    version keeps them apart, as in the paper.
    """

    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps
        self.t = 0
        self.mean_L = self.mean_l = self.m2_l = None

    def weights(self, step):
        k = len(self.names)
        if self.t < 2 or self.mean_l is None:
            return {n: 1.0 / k for n in self.names}
        std = np.sqrt(self.m2_l / self.t)
        cov = std / np.maximum(self.mean_l, self.eps)
        total = cov.sum()
        if not np.isfinite(total) or total <= 0:
            return {n: 1.0 / k for n in self.names}
        return dict(zip(self.names, (cov / total).tolist()))

    def update(self, losses, step):
        L = self._vec(losses)
        if self.mean_L is None:
            self.mean_L = L.copy()
            self.mean_l, self.m2_l = np.zeros_like(L), np.zeros_like(L)
        ratio = L / np.maximum(self.mean_L, self.eps)
        self.t += 1
        delta = ratio - self.mean_l
        self.mean_l = self.mean_l + delta / self.t
        self.m2_l = self.m2_l + delta * (ratio - self.mean_l)
        self.mean_L = self.mean_L + (L - self.mean_L) / self.t if self.t > 1 else self.mean_L

    def state(self):
        if self.mean_L is None:
            return {"t": 0}
        return {"t": self.t, "mean_L": self.mean_L.tolist(), "mean_l": self.mean_l.tolist(),
                "m2_l": self.m2_l.tolist()}

    def load_state(self, state):
        self.t = int(state.get("t", 0))
        if "mean_L" in state:
            self.mean_L, self.mean_l, self.m2_l = (np.asarray(state[k], float) for k in ("mean_L", "mean_l", "m2_l"))


class _AdamScalars:
    def __init__(self, n, lr, b1, b2, eps):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = np.zeros(n), np.zeros(n), 0

    def step(self, x, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g**2
        mh, vh = self.m / (1 - self.b1**self.t), self.v / (1 - self.b2**self.t)
        return x - self.lr * mh / (np.sqrt(vh) + self.eps)


class UncertaintyWeights(Weighting):
    """Homoscedastic uncertainty weighting with floors and ceilings (Kendall, Gal & Cipolla 2018; GradCG; DiffCG-water
    ``diffttc_core.UncertaintyWeights``).

    ``L_tot = sum_i exp(-s_i) L_i + s_i``: the model sees ``exp(-s_i) grad L_i``, and ``s_i = log sigma_i^2`` follows
    ``dL_tot/ds_i = 1 - exp(-s_i) L_i`` with its own Adam, so ``exp(-s_i) L_i -> 1``. A floor ``f_i > 0`` keeps
    ``s_i >= log f_i`` (an objective at its noise level keeps a bounded weight); a ceiling ``c_i > 0`` keeps
    ``s_i <= log c_i`` (an objective far from its target keeps weight ``>= 1 / c_i``). The first update initialises
    ``s_i = log max(L_i, f_i)``, clipped, so all terms start balanced.
    """

    def __init__(self, lr: float = 0.05, floors: Mapping[str, float] | None = None,
                 ceilings: Mapping[str, float] | None = None, b1: float = 0.9, b2: float = 0.99, eps: float = 1e-8):
        super().__init__()
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.floors, self.ceilings = dict(floors or {}), dict(ceilings or {})
        self.s = None
        self._adam = None

    def _bounds(self):
        f = np.array([float(self.floors.get(k, 0.0)) for k in self.names])
        c = np.array([float(self.ceilings.get(k, 0.0)) for k in self.names])
        lo = np.where(f > 0, np.log(np.where(f > 0, f, 1.0)), -np.inf)
        hi = np.where(c > 0, np.log(np.where(c > 0, c, 1.0)), np.inf)
        return lo, hi

    def weights(self, step):
        if self.s is None:
            return {n: 1.0 for n in self.names}
        return dict(zip(self.names, np.exp(-self.s).tolist()))

    def update(self, losses, step):
        L = self._vec(losses)
        lo, hi = self._bounds()
        if self.s is None:
            f = np.array([float(self.floors.get(k, 0.0)) for k in self.names])
            self.s = np.clip(np.log(np.maximum(L, np.maximum(f, 1e-30))), lo, hi)
            self._adam = _AdamScalars(len(L), self.lr, self.b1, self.b2, self.eps)
            return
        g = 1.0 - np.exp(-self.s) * L
        # projected gradient: drop components pushing an s_i that sits on its bound further out
        g = np.where(((self.s <= lo) & (g > 0)) | ((self.s >= hi) & (g < 0)), 0.0, g)
        self.s = np.clip(self._adam.step(self.s, g), lo, hi)

    def objective(self, losses) -> float:
        """``sum_i exp(-s_i) L_i + s_i``."""
        return float(np.sum(np.exp(-self.s) * self._vec(losses) + self.s))

    def state(self):
        if self.s is None:
            return {}
        a = self._adam
        return {"names": self.names, "s": self.s.tolist(), "m": a.m.tolist(), "v": a.v.tolist(), "t": a.t}

    def load_state(self, state):
        if "s" in state:
            self.s = np.asarray(state["s"], float)
            self._adam = _AdamScalars(len(self.s), self.lr, self.b1, self.b2, self.eps)
            self._adam.m, self._adam.v = np.asarray(state["m"], float), np.asarray(state["v"], float)
            self._adam.t = int(state["t"])


class AWLWeights(Weighting):
    """Automatic weighted loss (Liebel & Koerner 2018; GradCG ``automaticweightedloss``):
    ``L_tot = sum_i L_i / (2 p_i^2) + log(1 + p_i^2)``. GradCG trained ``p_i`` with the model's optimiser; here
    they have their own Adam on the host (``dL_tot/dp_i = -L_i / p_i^3 + 2 p_i / (1 + p_i^2)``), like
    :class:`UncertaintyWeights`, so the model gradient is ``sum_i grad L_i / (2 p_i^2)``.
    """

    def __init__(self, lr: float = 0.05, init: float = 1.0, b1: float = 0.9, b2: float = 0.99, eps: float = 1e-8):
        super().__init__()
        self.lr, self.init, self.b1, self.b2, self.eps = lr, float(init), b1, b2, eps
        self.p = None
        self._adam = None

    def weights(self, step):
        if self.p is None:
            return {n: 0.5 / self.init**2 for n in self.names}
        return dict(zip(self.names, (0.5 / self.p**2).tolist()))

    def update(self, losses, step):
        L = self._vec(losses)
        if self.p is None:
            self.p = np.full(len(L), self.init)
            self._adam = _AdamScalars(len(L), self.lr, self.b1, self.b2, self.eps)
        g = -L / self.p**3 + 2 * self.p / (1 + self.p**2)
        self.p = np.maximum(self._adam.step(self.p, g), 1e-6)

    def state(self):
        if self.p is None:
            return {}
        a = self._adam
        return {"p": self.p.tolist(), "m": a.m.tolist(), "v": a.v.tolist(), "t": a.t}

    def load_state(self, state):
        if "p" in state:
            self.p = np.asarray(state["p"], float)
            self._adam = _AdamScalars(len(self.p), self.lr, self.b1, self.b2, self.eps)
            self._adam.m, self._adam.v = np.asarray(state["m"], float), np.asarray(state["v"], float)
            self._adam.t = int(state["t"])
