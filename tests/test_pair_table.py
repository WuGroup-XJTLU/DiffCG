import jax
import jax.numpy as jnp
import m3md
import numpy as np
import pytest
from m3md.partition import NeighborListBuilder

from diffcg.models import CubicSpline
from diffcg.models.tables import PairTable, smooth_switch

BOX = np.array([3.0, 3.0, 3.0])


def random_system(n=24, seed=0):
    rng = np.random.default_rng(seed)
    # jittered lattice: no overlaps, many pairs inside the cutoff
    g = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    pos = (g + 0.5) * BOX / 3 + rng.normal(scale=0.12, size=(n, 3))
    species = rng.integers(0, 2, size=n)
    return pos % BOX, species


def make_params(table, seed=1):
    rng = np.random.default_rng(seed)
    k = table.knots
    return {name: jnp.asarray(2.0 * np.exp(-3.0 * (k - 0.3)) * (1 + 0.1 * p) + 0.05 * rng.normal(size=k.size))
            for p, name in enumerate(table.pair_names)}


def min_image_pairs(pos):
    i, j = np.triu_indices(len(pos), k=1)
    d = pos[i] - pos[j]
    d -= BOX * np.round(d / BOX)
    return i, j, np.linalg.norm(d, axis=1)


def test_smooth_switch_values_and_continuity():
    r_on, r_cut = 0.9, 1.2
    assert float(smooth_switch(0.5, r_on, r_cut)) == 1.0
    assert float(smooth_switch(1.3, r_on, r_cut)) == 0.0
    eps = 1e-6
    for r0 in (r_on, r_cut):
        lo, hi = float(smooth_switch(r0 - eps, r_on, r_cut)), float(smooth_switch(r0 + eps, r_on, r_cut))
        assert abs(hi - lo) < 1e-9  # C1: the value changes only at second order across both ends
    grad = jax.grad(lambda r: smooth_switch(r, r_on, r_cut))
    assert abs(float(grad(r_on + 1e-9))) < 1e-6 and abs(float(grad(r_cut - 1e-9))) < 1e-6


def test_switch_and_terms_have_finite_gradients_without_switching_region():
    # r_on = r_cut (the default) once gave NaN gradients everywhere through the unused polynomial branch
    r = jnp.array([0.3, 0.7, 0.99, 1.0, 1.3])
    for r_on in (1.0, 0.8):
        g = jax.vmap(jax.grad(lambda x, r_on=r_on: smooth_switch(x, r_on, 1.0)))(r)
        assert np.all(np.isfinite(g))
    table = PairTable(("A",), r_min=0.2, r_cut=1.0, n_knots=8)
    y = {"A-A": jnp.linspace(2.0, 0.0, 8)}
    g = jax.vmap(jax.grad(lambda x: table.pair_energy(y, x, 0, 0)))(r)
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g[-2:], 0.0)


def test_spline_rows_equal_single_rows():
    s = CubicSpline(np.linspace(0.3, 1.2, 10))
    Y = np.random.default_rng(3).normal(size=(3, 10))
    x = np.linspace(0.2, 1.3, 40)
    rows = np.arange(40) % 3
    expected = np.array([float(s(Y[r], xx)) for r, xx in zip(rows, x)])
    np.testing.assert_allclose(s.rows(Y, rows, x), expected, atol=1e-12)
    expected_d = np.array([float(s.derivative(Y[r], xx)) for r, xx in zip(rows, x)])
    np.testing.assert_allclose(s.rows_derivative(Y, rows, x), expected_d, atol=1e-12)


def test_two_particle_energy_matches_spline():
    table = PairTable(("A",), r_min=0.3, r_cut=1.2, r_on=0.9, n_knots=20)
    params = make_params(table)
    pot = table.potential()
    for r in (0.25, 0.5, 0.95, 1.1, 1.25):
        state = m3md.from_system(jnp.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]]), cell=BOX)
        expected = float(table.spline(params["A-A"], r) * smooth_switch(r, 0.9, 1.2))
        assert float(pot(params, state).energy[0]) == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_mixture_type_pairs_and_untabulated_pairs():
    table = PairTable(("A", "B"), r_min=0.3, r_cut=1.2, n_knots=12, pairs=["B-A", "B-B"])  # no A-A term
    assert table.pair_names == ("A-B", "B-B")
    params = {"A-B": jnp.full(12, 1.0), "B-B": jnp.full(12, 10.0)}
    pos = jnp.array([[0.5, 0.5, 0.5], [0.9, 0.5, 0.5], [0.5, 0.9, 0.5], [0.5, 0.5, 0.9]])
    species = jnp.array([0, 0, 1, 1])  # A A B B
    e = float(table.potential()(params, m3md.from_system(pos, cell=BOX, species=species)).energy[0])
    # A-A (1 pair): 0; A-B (4 pairs): 1 each; B-B (1 pair): 10. No switching (r_on = r_cut), all r < 1.2
    assert e == pytest.approx(4 * 1.0 + 10.0, rel=1e-12)


def test_forces_match_finite_differences():
    pos, species = random_system()
    table = PairTable(("A", "B"), r_min=0.3, r_cut=1.2, r_on=1.0, n_knots=25)
    params = make_params(table)
    pot = table.potential()

    def energy(x):
        return pot(params, m3md.from_system(x, cell=BOX, species=species)).energy[0]

    out = pot(params, m3md.from_system(jnp.asarray(pos), cell=BOX, species=species))
    h = 1e-6
    rng = np.random.default_rng(5)
    for _ in range(6):
        a, c = rng.integers(len(pos)), rng.integers(3)
        dp = np.zeros_like(pos)
        dp[a, c] = h
        fd = -(float(energy(jnp.asarray(pos + dp))) - float(energy(jnp.asarray(pos - dp)))) / (2 * h)
        assert float(out.forces[a, c]) == pytest.approx(fd, rel=1e-6, abs=1e-8)


def test_virial_trace_matches_volume_derivative():
    pos, species = random_system(seed=2)
    table = PairTable(("A", "B"), r_min=0.3, r_cut=1.2, r_on=1.0, n_knots=25)
    params = make_params(table)
    pot = table.potential()

    def energy(lam):  # uniform scaling of positions and box
        return pot(params, m3md.from_system(jnp.asarray(pos) * lam, cell=BOX * lam, species=species)).energy[0]

    w = pot(params, m3md.from_system(jnp.asarray(pos), cell=BOX, species=species), virial=True).virial[0]
    h = 1e-6
    dE = (float(energy(1 + h)) - float(energy(1 - h))) / (2 * h)
    assert float(jnp.trace(w)) == pytest.approx(-dE, rel=1e-6)  # Tr W = sum d.F = -dE/dlambda


def test_gradient_wrt_knot_values_is_basis_sum():
    pos, species = random_system(seed=3)
    table = PairTable(("A", "B"), r_min=0.3, r_cut=1.2, r_on=1.0, n_knots=15)
    params = make_params(table)
    pot = table.potential()
    state = m3md.from_system(jnp.asarray(pos), cell=BOX, species=species)
    grads = jax.grad(lambda p: pot(p, state).energy[0])(params)
    i, j, r = min_image_pairs(pos)
    inside = r < table.r_cut
    names = {(0, 0): "A-A", (0, 1): "A-B", (1, 0): "A-B", (1, 1): "B-B"}
    weight = np.asarray(smooth_switch(r, 1.0, 1.2))[:, None] * table.spline.basis(r)
    for name in table.pair_names:
        sel = inside & np.array([names[(species[a], species[b])] == name for a, b in zip(i, j)])
        np.testing.assert_allclose(grads[name], weight[sel].sum(axis=0), rtol=1e-10, atol=1e-12)


def test_neighbor_list_matches_dense():
    pos, species = random_system(seed=4)
    table = PairTable(("A", "B"), r_min=0.3, r_cut=1.2, r_on=1.0, n_knots=15)
    params = make_params(table)
    pot = table.potential()
    state = m3md.from_system(jnp.asarray(pos), cell=BOX, species=species)
    edges = NeighborListBuilder(cutoff=1.2, skin=0.1, candidates="dense", capacity=400).build(state)
    assert not bool(edges.overflow)
    np.testing.assert_allclose(pot(params, state, edges).energy, pot(params, state).energy, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"r_min": 1.0, "r_cut": 0.5, "n_knots": 10}, "r_min < r_cut"),
        ({"r_min": 0.3, "r_cut": 1.0, "r_on": 1.1, "n_knots": 10}, "r_on"),
        ({"r_min": 0.3, "r_cut": 1.0, "n_knots": 10, "pairs": ["A-C"]}, "not pairs"),
    ],
)
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PairTable(("A", "B"), **kwargs)
