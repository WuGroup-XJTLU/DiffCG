"""Free-energy estimators (design section 9): FEP by reweighting, BAR with a moving-block bootstrap, and the
cumulative phase offsets and coexistence residual of DiffTTC.

Ported from DiffCG-water ``cg_model_m3md/diffttc_core.py``. Energies are totals in kJ/mol. FEP is in JAX
(gradients flow through ``U_theta``); BAR runs in NumPy float64 at resampling time.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp as jlogsumexp
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

__all__ = ["BARResult", "PhaseOffset", "bar", "coexistence_residual", "exp_estimates", "fep"]


def fep(u_theta, u_eta, kT):
    """``dF(eta -> theta) = -kT log < exp(-(U_theta - U_eta) / kT) >_eta`` (differentiable)."""
    x = -(jnp.asarray(u_theta) - jnp.asarray(u_eta)) / kT
    return -kT * (jlogsumexp(x) - jnp.log(x.shape[0]))


def exp_estimates(du_f, du_r, kT) -> tuple[float, float]:
    """Zwanzig estimates of ``F1 - F0``: forward from samples of 0 (``du_f = U1 - U0``), reverse from samples of 1
    (``du_r = U0 - U1``)."""
    du_f, du_r = np.asarray(du_f, float), np.asarray(du_r, float)
    fwd = -kT * (logsumexp(-du_f / kT) - np.log(len(du_f)))
    rev = kT * (logsumexp(-du_r / kT) - np.log(len(du_r)))
    return float(fwd), float(rev)


def _bar_solve(du_f, du_r, kT) -> float:
    b = 1.0 / kT
    m = np.log(len(du_f) / len(du_r))

    def g(df):
        # Bennett: sum_F fermi(b (du_f - dF) + M) = sum_R fermi(b (du_r + dF) - M), fermi(x) = 1 / (1 + e^x)
        return np.sum(expit(-(b * (du_f - df) + m))) - np.sum(expit(-(b * (du_r + df) - m)))

    fwd, rev = exp_estimates(du_f, du_r, kT)
    lo, hi = min(fwd, rev) - 5 * kT, max(fwd, rev) + 5 * kT
    for _ in range(60):
        if g(lo) < 0 < g(hi):
            break
        lo -= 10 * kT
        hi += 10 * kT
    return float(brentq(g, lo, hi, xtol=1e-10 * kT))


@dataclasses.dataclass(frozen=True)
class BARResult:
    df: float  # F1 - F0, kJ/mol
    se: float  # moving-block bootstrap standard error
    exp_forward: float
    exp_reverse: float


def bar(du_f, du_r, kT, *, n_boot: int = 200, block: int = 10, seed: int = 0) -> BARResult:
    """BAR estimate of ``F1 - F0`` with a moving-block bootstrap standard error.

    ``du_f = U1 - U0`` on samples of state 0, ``du_r = U0 - U1`` on samples of state 1. Consecutive MD frames are
    correlated, so the bootstrap resamples blocks of ``block`` consecutive frames.
    """
    du_f, du_r = np.asarray(du_f, float), np.asarray(du_r, float)
    if len(du_f) == 0 or len(du_r) == 0:
        raise ValueError("BAR needs samples from both states")
    df = _bar_solve(du_f, du_r, kT)
    rng = np.random.default_rng(seed)

    def resample(x):
        b = max(1, min(block, len(x)))
        starts = rng.integers(0, len(x) - b + 1, max(1, len(x) // b))
        return np.concatenate([x[s : s + b] for s in starts])

    boots = [_bar_solve(resample(du_f), resample(du_r), kT) for _ in range(n_boot)]
    se = float(np.std(boots, ddof=1)) if n_boot > 1 else float("nan")
    return BARResult(df, se, *exp_estimates(du_f, du_r, kT))


class PhaseOffset:
    """Cumulative free-energy offset ``C = F(eta) - F(theta_0)`` of one phase (total kJ/mol) and its variance.

    Each resampling adds the BAR estimate between the old and new sampling parameters. The offset is never reset
    when the sampling reference changes, so ``C + dF(eta -> theta)`` stays ``F(theta) - F(theta_0)``.
    """

    def __init__(self, n_beads: int):
        self.n = int(n_beads)
        self.c = 0.0
        self.var = 0.0
        self.history: list[tuple] = []  # (step, dF, se, exp_fwd, exp_rev)

    def update(self, step: int, result: BARResult) -> None:
        self.c += result.df
        self.var += result.se**2
        self.history.append((int(step), result.df, result.se, result.exp_forward, result.exp_reverse))

    @property
    def se(self) -> float:
        return float(np.sqrt(self.var))

    def state(self) -> dict:
        return {"n_beads": self.n, "c_total": self.c, "c_se": self.se, "history": [list(h) for h in self.history]}

    @classmethod
    def from_state(cls, st: dict) -> PhaseOffset:
        o = cls(st["n_beads"])
        o.c, o.var, o.history = float(st["c_total"]), float(st["c_se"]) ** 2, [tuple(h) for h in st["history"]]
        return o


def coexistence_residual(anchor_dmu, offset_l: PhaseOffset, df_l, offset_s: PhaseOffset, df_s):
    """DiffTTC residual per bead: ``r = dmu_theta0 + (C_L + dF_L) / N_L - (C_S + dF_S) / N_S``, with ``dF`` the
    reweighting estimates ``dF(eta -> theta)`` of the liquid (L) and solid (S) phases. Zero at coexistence."""
    return anchor_dmu + (offset_l.c + df_l) / offset_l.n - (offset_s.c + df_s) / offset_s.n
