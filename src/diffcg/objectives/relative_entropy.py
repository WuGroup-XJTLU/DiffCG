"""Relative entropy (Shell, J. Chem. Phys. 129, 144108 (2008)) as an objective term (design sections 4 and 11).

Up to a parameter-independent constant, the relative entropy of the CG model with respect to the mapped AA
ensemble of one state point is

    S(theta) = beta <U_theta>_AA + ln Z_theta,  ln Z_theta - ln Z_eta = ln <exp(-beta (U_theta - U_eta))>_eta,

so ``S = beta <U_theta>_AA + ln <exp(-beta (U_theta - U_eta))>_eta`` uses the mapped AA frames (fixed) and the
CG frames sampled at eta (resampled by the trainer when the ESS drops). Its gradient is
``beta (<dU/dtheta>_AA - <dU/dtheta>_theta)``. DiffCG v0.1 ``learning/relative_entropy.py`` computed this gradient
directly; its resampling test was inverted (it resampled when the ESS was high) and is not ported.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..evaluate import FrameEvaluator
from ..models.model import Model
from ..topology import Topology
from .base import Objective

__all__ = ["RelativeEntropy"]


class RelativeEntropy(Objective):
    """``weight * S(theta) / n`` for one state point, with ``n`` the number of beads (``per_bead=True``) or 1.

    Args:
        name: term name.
        statepoint: the state point whose CG ensemble gives ``ln Z_theta``.
        model, topology: the CG model and the topology of the mapped frames (the state point's topology).
        positions, boxes: mapped AA frames ``[F, N, 3]`` and boxes ``[F, 3]`` (nm), at the state point's
            temperature.
        weight: term weight.
        per_bead: divide by the number of beads, so values are comparable between system sizes.
        candidates: neighbour candidate stage for the AA frames.
    """

    def __init__(self, name: str, statepoint: str, model: Model, topology: Topology, positions, boxes, *,
                 weight: float = 1.0, per_bead: bool = True, candidates: str = "dense"):
        positions, boxes = np.asarray(positions), np.asarray(boxes)
        if positions.ndim != 3 or positions.shape[1] != topology.n_particles or boxes.shape != (len(positions), 3):
            raise ValueError("need mapped frames [F, N, 3] with the topology's N beads and boxes [F, 3]")
        self.name, self.statepoints = name, (statepoint,)
        self.weight = float(weight)
        self.n = topology.n_particles if per_bead else 1
        self.evaluator = FrameEvaluator(model, topology, candidates=candidates).prepare(positions, boxes)
        self._frames = {"positions": jnp.asarray(positions), "boxes": jnp.asarray(boxes)}

    def prepare(self, statepoint, ensemble):
        return self._frames  # device arrays, passed into the jitted loss as arguments

    def terms(self, params, sd) -> tuple[jax.Array, jax.Array]:
        """``(beta <U_theta>_AA, ln <exp(-beta (U_theta - U_eta))>_eta)``, both per ``n``."""
        c = sd.cache[self.name]
        u_aa = self.evaluator(params, c["positions"], c["boxes"]).energy
        d = -sd.beta * (sd.u_theta - sd.u_eta)
        log_ratio = jax.scipy.special.logsumexp(d) - jnp.log(d.shape[0])
        return sd.beta * jnp.mean(u_aa) / self.n, log_ratio / self.n

    def value(self, params, states):
        aa, log_ratio = self.terms(params, states[self.statepoints[0]])
        return self.weight * (aa + log_ratio), {"prediction": jnp.stack([aa, log_ratio])}
