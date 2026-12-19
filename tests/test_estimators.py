import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffcg.estimators import (
    PhaseOffset,
    bar,
    coexistence_residual,
    effective_sample_size,
    exp_estimates,
    fep,
    log_weights,
    reweighted_mean,
    weights_and_ess,
)

KT = 2.5


def test_uniform_weights_at_eta():
    u = np.random.default_rng(0).normal(size=50) * 10
    w, ess = weights_and_ess(u, u, 1 / KT)
    np.testing.assert_allclose(w, 1 / 50, rtol=1e-12)
    np.testing.assert_allclose(ess, 50, rtol=1e-12)


def test_weights_match_softmax_and_survive_large_energies():
    rng = np.random.default_rng(1)
    u_eta = rng.normal(size=40) * 1e4  # exp(-beta u) would overflow
    u_theta = u_eta + rng.normal(size=40) * 3
    w, ess = weights_and_ess(u_theta, u_eta, 1 / KT)
    x = -(u_theta - u_eta) / KT
    ref = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    np.testing.assert_allclose(w, ref, rtol=1e-10)
    np.testing.assert_allclose(ess, np.exp(-np.sum(ref * np.log(ref))), rtol=1e-10)
    # one frame dominating gives ESS -> 1
    lw = log_weights(jnp.array([0.0, 1e3, 1e3]), jnp.zeros(3), 1.0)
    np.testing.assert_allclose(effective_sample_size(lw), 1.0, rtol=1e-12)


def test_reweighted_gradient_is_covariance():
    # U_theta = theta * x per frame: d<A>/dtheta at theta = eta equals -beta cov(A, x) (DiffTRe identity)
    rng = np.random.default_rng(2)
    x, a = rng.normal(size=200), rng.normal(size=(200, 3))
    a[:, 0] += 2 * x
    eta = 0.7

    def mean_a(theta):
        w, _ = weights_and_ess(theta * x, eta * x, 1 / KT)
        return reweighted_mean(a, w)

    np.testing.assert_allclose(mean_a(eta), a.mean(0), rtol=1e-12)
    g = jax.jacobian(mean_a)(eta)
    cov = ((a - a.mean(0)) * (x - x.mean())[:, None]).mean(0)
    np.testing.assert_allclose(g, -cov / KT, rtol=1e-10, atol=1e-12)


def harmonic_samples(k, n, rng):
    return rng.normal(scale=np.sqrt(KT / k), size=n)


def test_fep_and_bar_recover_harmonic_free_energy():
    # 1-D oscillators: F1 - F0 = kT/2 ln(k1/k0)
    rng = np.random.default_rng(3)
    k0, k1 = 10.0, 14.0
    exact = 0.5 * KT * np.log(k1 / k0)
    x0, x1 = harmonic_samples(k0, 20000, rng), harmonic_samples(k1, 20000, rng)
    du_f = 0.5 * (k1 - k0) * x0**2
    du_r = -0.5 * (k1 - k0) * x1**2
    assert abs(float(fep(0.5 * k1 * x0**2, 0.5 * k0 * x0**2, KT)) - exact) < 0.01
    fwd, rev = exp_estimates(du_f, du_r, KT)
    assert abs(fwd - exact) < 0.01 and abs(rev - exact) < 0.01
    res = bar(du_f, du_r, KT, n_boot=100, block=1)
    assert abs(res.df - exact) < 4 * res.se + 1e-3
    assert 0 < res.se < 0.01


def test_bar_bootstrap_error_matches_spread_and_correlated_blocks():
    k0, k1, n = 10.0, 30.0, 400
    estimates, ses = [], []
    for seed in range(30):
        rng = np.random.default_rng(100 + seed)
        x0, x1 = harmonic_samples(k0, n, rng), harmonic_samples(k1, n, rng)
        res = bar(0.5 * (k1 - k0) * x0**2, -0.5 * (k1 - k0) * x1**2, KT, n_boot=100, block=1, seed=seed)
        estimates.append(res.df)
        ses.append(res.se)
    spread = np.std(estimates, ddof=1)
    assert 0.6 < np.mean(ses) / spread < 1.6
    # correlated samples (each value repeated 10 times): blocks of 10 recover the error, blocks of 1 underestimate it
    rng = np.random.default_rng(7)
    x0, x1 = np.repeat(harmonic_samples(k0, 40, rng), 10), np.repeat(harmonic_samples(k1, 40, rng), 10)
    du_f, du_r = 0.5 * (k1 - k0) * x0**2, -0.5 * (k1 - k0) * x1**2
    assert bar(du_f, du_r, KT, block=10).se > 2 * bar(du_f, du_r, KT, block=1).se


def test_phase_offsets_and_residual():
    rng = np.random.default_rng(4)
    off_l, off_s = PhaseOffset(100), PhaseOffset(80)
    for step, (k0, k1) in enumerate([(10.0, 12.0), (12.0, 11.0)]):
        x0, x1 = harmonic_samples(k0, 2000, rng), harmonic_samples(k1, 2000, rng)
        off_l.update(step, bar(0.5 * (k1 - k0) * x0**2, -0.5 * (k1 - k0) * x1**2, KT, n_boot=20))
    np.testing.assert_allclose(off_l.c, 0.5 * KT * np.log(11.0 / 10.0), atol=0.05)
    assert len(off_l.history) == 2 and off_l.se > 0
    back = PhaseOffset.from_state(off_l.state())
    assert back.c == off_l.c and back.se == pytest.approx(off_l.se) and back.history == off_l.history
    r = coexistence_residual(0.3, off_l, 2.0, off_s, -1.0)
    np.testing.assert_allclose(r, 0.3 + (off_l.c + 2.0) / 100 - (0.0 - 1.0) / 80)
    with pytest.raises(ValueError, match="both states"):
        bar([], [1.0], KT)
