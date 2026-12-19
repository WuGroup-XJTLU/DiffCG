"""Reweighting from the sampling parameters eta to the current parameters theta (design section 9).

Frames sampled with ``U_eta`` carry weights ``w = softmax(-beta (U_theta - U_eta))``; the effective sample size
is ``exp(-sum w log w)``. Everything is computed in log space, so no weight underflows, and is differentiable in
``U_theta`` (DiffTRe; chemtrain ``reweighting._build_weights``, ported via DiffCG-water ``build_weights``).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.special import logsumexp

__all__ = ["effective_sample_size", "log_weights", "reweighted_mean", "weights_and_ess"]


def log_weights(u_theta, u_eta, beta):
    """``log w`` ``[F]``: the normalised log weights of frames sampled at eta, evaluated at theta."""
    x = -beta * (jnp.asarray(u_theta) - jnp.asarray(u_eta))
    return x - logsumexp(x)


def effective_sample_size(log_w):
    """``exp(-sum w log w)``: F for uniform weights, 1 when one frame carries all the weight."""
    return jnp.exp(-jnp.sum(jnp.exp(log_w) * log_w))


def weights_and_ess(u_theta, u_eta, beta):
    """Weights ``[F]`` and effective sample size."""
    lw = log_weights(u_theta, u_eta, beta)
    return jnp.exp(lw), effective_sample_size(lw)


def reweighted_mean(values, weights):
    """``sum_f w_f A_f`` over the leading (frame) axis of ``values``."""
    v = jnp.asarray(values)
    return jnp.tensordot(jnp.asarray(weights, v.dtype), v, axes=(0, 0))
