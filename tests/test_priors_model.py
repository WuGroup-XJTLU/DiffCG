import json

import jax
import jax.numpy as jnp
import m3md
import numpy as np
import optax
import pytest
from test_bonded_tables import chain_system, fd_forces

from diffcg.io import load_tree, save_tree
from diffcg.models import (
    AnglePrior,
    AngleTable,
    BondPrior,
    BondTable,
    DihedralTable,
    Model,
    PairPrior,
    PairTable,
    load_model,
    save_model,
)
from diffcg.models.tables import smooth_switch
from diffcg.topology import Topology


def two_beads(r, si=0, sj=1):
    pos = jnp.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]])
    return m3md.from_system(pos, species=jnp.array([si, sj]), cell=jnp.full(3, 5.0))


# --- pair priors ------------------------------------------------------------


@pytest.mark.parametrize(
    ("form", "values", "ref"),
    [
        ("lj", {"sigma": 0.4, "epsilon": 1.5}, lambda r: 4 * 1.5 * ((0.4 / r) ** 12 - (0.4 / r) ** 6)),
        ("rn", {"sigma": 0.4, "epsilon": 1.5}, lambda r: 1.5 * (0.4 / r) ** 9),
        ("soft", {"A": 2.0}, lambda r: 2.0 * (1 + np.cos(np.pi * r / 1.2))),
        ("wca", {"sigma": 0.4, "epsilon": 1.5},
         lambda r: (4 * 1.5 * ((0.4 / r) ** 12 - (0.4 / r) ** 6) + 1.5) * (r < 2 ** (1 / 6) * 0.4)),
    ],
)
def test_pair_prior_forms(form, values, ref):
    prior = PairPrior(("A", "B"), form=form, r_cut=1.2, n=9.0, **values)
    pot = prior.potential()
    params = prior.init_params()
    for r in (0.35, 0.42, 0.5, 0.9, 1.19, 1.3):
        e = float(pot(params, two_beads(r)).energy[0])
        expected = ref(r) if r < 1.2 else 0.0
        np.testing.assert_allclose(e, expected, rtol=1e-10, atol=1e-12)


def test_pair_prior_switch_per_pair_values_and_subset():
    prior = PairPrior(("A", "B"), form="rn", r_cut=1.0, r_on=0.8, pairs=["A-A", "B-A"],
                      sigma={"A-A": 0.3, "A-B": 0.4}, epsilon=2.0)
    assert prior.pair_names == ("A-A", "A-B")
    params = prior.init_params()
    pot = prior.potential()
    r = 0.9
    expected = 2.0 * (0.4 / r) ** 12 * float(smooth_switch(r, 0.8, 1.0))
    np.testing.assert_allclose(pot(params, two_beads(r, 0, 1)).energy, [expected], rtol=1e-10)
    np.testing.assert_allclose(pot(params, two_beads(0.5, 1, 1)).energy, [0.0])  # B-B not included
    np.testing.assert_allclose(
        prior.pair_energy(params, jnp.array([0.5]), jnp.array([0]), jnp.array([0])), [2.0 * (0.3 / 0.5) ** 12]
    )


def test_pair_prior_errors():
    with pytest.raises(ValueError, match="unknown pair prior"):
        PairPrior(("A",), form="morse", r_cut=1.0, sigma=1.0)
    with pytest.raises(ValueError, match="needs values"):
        PairPrior(("A",), form="lj", r_cut=1.0, sigma=0.3)
    with pytest.raises(ValueError, match="beyond r_cut"):
        PairPrior(("A",), form="wca", r_cut=0.4, sigma=0.4, epsilon=1.0)
    top = Topology(type_names=("B", "A"), types=[0, 1], masses=1.0)
    with pytest.raises(ValueError, match="has types"):
        PairPrior(("A", "B"), form="soft", r_cut=1.0, A=1.0).potential(top)


# --- bonded priors ------------------------------------------------------------


def test_bonded_priors_match_m3md_and_finite_differences():
    top, state, _ = chain_system()
    hb = BondPrior(top.bond_type_names, form="harmonic", k={"main": 3000.0, "end": 1000.0}, r0=0.45)
    ha = AnglePrior(top.angle_type_names, form="harmonic", k=60.0, theta0=2.0)
    pb, pa = hb.init_params(), ha.init_params()
    # same as m3md's built-ins with per-type parameters
    ref_b = m3md.harmonic_bonds(top.bonds, types=top.bond_types)(
        {"k": jnp.array([3000.0, 1000.0]), "r0": 0.45}, state)
    ref_a = m3md.harmonic_angles(top.angles)({"k": 60.0, "theta0": 2.0}, state)
    np.testing.assert_allclose(hb.potential(top)(pb, state).energy, ref_b.energy, rtol=1e-12)
    np.testing.assert_allclose(ha.potential(top)(pa, state).forces, ref_a.forces, atol=1e-10)
    for prior in (BondPrior(top.bond_type_names, form="fene", k=30.0, r0=0.8),
                  AnglePrior(top.angle_type_names, form="cosine", k=50.0, theta0=1.9)):
        pot, params = prior.potential(top), prior.init_params()
        np.testing.assert_allclose(pot(params, state).forces, fd_forces(pot, params, state), rtol=1e-6, atol=1e-6)
    # energy() on given coordinates
    x = m3md.bond_angles(state, top.angles)
    np.testing.assert_allclose(ha.energy(pa, x, np.zeros(len(x), int)).sum(), ref_a.energy[0], rtol=1e-12)


# --- model --------------------------------------------------------------------


def polymer_model(top):
    return Model({
        "pair": PairTable(top.type_names, r_min=0.25, r_cut=1.0, r_on=0.9, n_knots=12),
        "core": PairPrior(top.type_names, form="rn", r_cut=1.0, sigma=0.3, epsilon=1.0),
        "bond": BondTable(top.bond_type_names, r_min=0.3, r_max=0.6, n_knots=10),
        "bond_prior": BondPrior(top.bond_type_names, form="harmonic", k=500.0, r0=0.45),
        "angle": AngleTable(top.angle_type_names, n_knots=12),
        "dihedral": DihedralTable(top.dihedral_type_names, n_knots=12),
    })


def random_model_params(model, seed=0):
    rng = np.random.default_rng(seed)
    params = model.init_params()
    for name, term in model.terms.items():
        if term.trainable:
            params[name] = {k: jnp.asarray(rng.normal(size=v.shape)) for k, v in params[name].items()}
    return params


def test_model_energy_is_sum_of_terms():
    top, state, _ = chain_system()
    model = polymer_model(top)
    assert model.cutoff == 1.0
    params = random_model_params(model)
    edges = m3md.dense_edges(state)
    out = model.potential(top)(params, state, edges, virial=True)
    parts = [term.potential(top)(params[name], state, edges, virial=True) for name, term in model.terms.items()]
    np.testing.assert_allclose(out.energy, sum(p.energy for p in parts), rtol=1e-12)
    np.testing.assert_allclose(out.forces, sum(p.forces for p in parts), atol=1e-10)
    np.testing.assert_allclose(out.virial, sum(p.virial for p in parts), atol=1e-10)


def test_trainable_mask_freezes_priors_in_optax():
    top, state, _ = chain_system()
    model = polymer_model(top)
    params = random_model_params(model)
    mask = model.trainable_mask(params)
    assert mask["pair"]["A-B"] is True and mask["core"]["A-A"]["sigma"] is False
    pot = model.potential(top)
    loss = lambda p: pot.energy_per_system(p, state, m3md.dense_edges(state)).sum()
    opt = optax.chain(optax.masked(optax.adam(0.1), mask),
                      optax.masked(optax.set_to_zero(), jax.tree_util.tree_map(lambda m: not m, mask)))
    state_opt = opt.init(params)
    updates, _ = opt.update(jax.grad(loss)(params), state_opt, params)
    new = optax.apply_updates(params, updates)
    assert float(jnp.abs(new["pair"]["A-B"] - params["pair"]["A-B"]).max()) > 0
    assert float(new["core"]["A-A"]["sigma"]) == float(params["core"]["A-A"]["sigma"])
    assert float(new["bond_prior"]["main"]["k"]) == 500.0


def test_save_and_load_round_trip(tmp_path):
    top, state, _ = chain_system()
    model = polymer_model(top)
    params = random_model_params(model)
    save_model(tmp_path / "final", model, params)
    spec = json.loads((tmp_path / "final" / "model.json").read_text())
    assert spec["diffcg_model"] == 1 and spec["terms"]["core"]["class"] == "PairPrior"
    model2, params2 = load_model(tmp_path / "final")
    assert model2.spec() == model.spec()
    edges = m3md.dense_edges(state)
    e1 = model.potential(top)(params, state, edges).energy
    e2 = model2.potential(top)(params2, state, edges).energy
    np.testing.assert_allclose(e2, e1, rtol=1e-12)


def test_tree_io_and_model_errors(tmp_path):
    tree = {"a": {"b": np.arange(3.0), "c": 2.0}, "d": np.eye(2)}
    save_tree(tmp_path / "t.npz", tree)
    back = load_tree(tmp_path / "t.npz")
    np.testing.assert_array_equal(back["a"]["b"], tree["a"]["b"])
    assert back["a"]["c"].shape == () and float(back["a"]["c"]) == 2.0
    with pytest.raises(ValueError, match="without"):
        save_tree(tmp_path / "bad.npz", {"a/b": 1.0})
    with pytest.raises(ValueError, match="at least one"):
        Model({})
    with pytest.raises(ValueError, match="version"):
        Model.from_spec({"diffcg_model": 99, "terms": {}})
    with pytest.raises(ValueError, match="unknown term class"):
        Model.from_spec({"diffcg_model": 1, "terms": {"x": {"class": "Nope"}}})
    top, _, _ = chain_system()
    with pytest.raises(ValueError, match="lack terms"):
        save_model(tmp_path / "m", polymer_model(top), {"pair": {}})
