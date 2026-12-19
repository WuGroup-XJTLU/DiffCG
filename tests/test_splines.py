import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.interpolate as si

from diffcg.models import CubicSpline

RNG = np.random.default_rng(42)
KNOTS = np.sort(np.r_[0.3, 1.5, RNG.uniform(0.3, 1.5, 12)])  # non-uniform on purpose
VALUES = np.sin(4 * KNOTS) / KNOTS


@pytest.mark.parametrize("bc", ["not-a-knot", "natural"])
def test_matches_scipy_inside(bc):
    s = CubicSpline(KNOTS, bc=bc)
    ref = si.CubicSpline(KNOTS, VALUES, bc_type=bc)
    x = np.linspace(KNOTS[0], KNOTS[-1], 997)
    np.testing.assert_allclose(s(VALUES, x), ref(x), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s.derivative(VALUES, x), ref(x, 1), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(s(VALUES, KNOTS), VALUES, rtol=1e-12, atol=1e-14)


def test_periodic_matches_scipy_and_wraps():
    knots = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    y = np.cos(knots) + 0.3 * np.sin(3 * knots)
    s = CubicSpline(knots, bc="periodic")
    ref = si.CubicSpline(np.r_[knots, np.pi], np.r_[y, y[0]], bc_type="periodic")
    x = np.linspace(-np.pi, np.pi, 501)
    np.testing.assert_allclose(s(y, x), ref(x), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s.derivative(y, x), ref(x, 1), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(s(y, x + 2 * np.pi), s(y, x), atol=1e-12)
    np.testing.assert_allclose(s(y, x - 4 * np.pi), s(y, x), atol=1e-12)


def test_not_a_knot_reproduces_cubics():
    p = np.polynomial.Polynomial([0.5, -2.0, 1.0, 3.0])
    s = CubicSpline(KNOTS)
    x = np.linspace(KNOTS[0], KNOTS[-1], 301)
    np.testing.assert_allclose(s(p(KNOTS), x), p(x), rtol=1e-10, atol=1e-10)


def test_linear_in_values_and_basis():
    s = CubicSpline(KNOTS)
    y1, y2 = RNG.normal(size=len(KNOTS)), RNG.normal(size=len(KNOTS))
    x = np.linspace(0.1, 1.8, 200)  # includes both extrapolation regions
    np.testing.assert_allclose(s(2.0 * y1 - 3.0 * y2, x), 2.0 * s(y1, x) - 3.0 * s(y2, x), atol=1e-11)
    np.testing.assert_allclose(s.basis(x) @ y1, s(y1, x), atol=1e-12)
    # jacobian with respect to the knot values is the basis
    jac = jax.jacfwd(lambda y: s(y, jnp.asarray(x)))(jnp.asarray(y1))
    np.testing.assert_allclose(jac, s.basis(x), atol=1e-12)


def test_linear_extrapolation_is_continuous():
    s = CubicSpline(KNOTS)
    eps = 1e-6
    for x0 in (KNOTS[0], KNOTS[-1]):
        lo, hi = x0 - eps, x0 + eps
        slope = float(s.derivative(VALUES, x0))
        # value continuous to first order across the end knot, slope continuous
        assert float(s(VALUES, hi) - s(VALUES, lo)) == pytest.approx(slope * 2 * eps, abs=1e-9)
        assert float(s.derivative(VALUES, hi)) == pytest.approx(float(s.derivative(VALUES, lo)), abs=1e-4)
    far = KNOTS[-1] + np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(np.diff(s(VALUES, far), n=2), 0.0, atol=1e-12)  # straight line


def test_derivative_matches_autodiff():
    s = CubicSpline(KNOTS, bc="natural")
    x = jnp.linspace(0.2, 1.7, 50)
    auto = jax.vmap(jax.grad(lambda xx: s(jnp.asarray(VALUES), xx)))(x)
    np.testing.assert_allclose(s.derivative(VALUES, x), auto, rtol=1e-9, atol=1e-10)


def test_fit_recovers_values_and_smooths():
    s = CubicSpline(KNOTS)
    np.testing.assert_allclose(s.fit(KNOTS, VALUES), VALUES, atol=1e-10)
    x = np.linspace(KNOTS[0], KNOTS[-1], 400)
    noisy = np.sin(4 * x) / x + RNG.normal(scale=0.05, size=x.size)
    rough = s.fit(x, noisy)
    smooth = s.fit(x, noisy, smoothing=10.0)
    assert np.sum(np.diff(smooth, 2) ** 2) < np.sum(np.diff(rough, 2) ** 2)


def test_jit_and_float32():
    s = CubicSpline(KNOTS)
    y32 = jnp.asarray(VALUES, dtype=jnp.float32)
    out = jax.jit(s.__call__)(y32, jnp.linspace(0.3, 1.5, 7, dtype=jnp.float32))
    assert out.dtype == jnp.float32
    np.testing.assert_allclose(out, s(VALUES, np.linspace(0.3, 1.5, 7)), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "args, match",
    [
        (([0.0, 1.0, 1.0, 2.0],), "strictly increasing"),
        (([0.0, 1.0, 2.0],), "at least 4"),
        (([0.0, 1.0, 2.0], "periodic", 2.0), "less than one period"),
        (([0.0, 1.0, 2.0], "cubic"), "unknown boundary"),
    ],
)
def test_errors(args, match):
    with pytest.raises(ValueError, match=match):
        CubicSpline(*args)
