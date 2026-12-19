import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from test_bonded_tables import BOX, chain_system
from test_evaluate import liquid_frames, liquid_model

from diffcg.evaluate import FrameEvaluator
from diffcg.methods import force_match, force_match_sgd
from diffcg.models import AngleTable, BondPrior, BondTable, DihedralTable, Model, PairPrior


def true_pair_params(model):
    p = model.init_params()
    r = model.terms["pair"].knots
    for k, name in enumerate(model.terms["pair"].names):
        p["pair"][name] = jnp.asarray((1.0 + 0.5 * k) * np.exp(-(((r - 0.5) / 0.12) ** 2)) - 0.3 * (1 - r / 0.9))
    return p


def test_force_match_recovers_pair_tables_of_a_mixture():
    top, frames, boxes = liquid_frames(n_frames=12, seed=7)
    model = liquid_model(top)
    true = true_pair_params(model)
    f = np.asarray(FrameEvaluator(model, top).prepare(frames, boxes).forces(true, frames, boxes))
    res = force_match(model, top, frames, boxes, f, smoothness=1e-9)
    assert res.chi2 < 1e-12 * res.target_ms and res.explained > 1 - 1e-12
    # knots inside the sampled range of distances are recovered
    r = model.terms["pair"].knots
    covered = (r > 0.36) & (r < 0.85)
    for name in model.terms["pair"].names:
        np.testing.assert_allclose(np.asarray(res.params["pair"][name])[covered],
                                   np.asarray(true["pair"][name])[covered], atol=1e-5)
    # the fixed prior is untouched
    np.testing.assert_allclose(res.params["core"]["A-B"]["sigma"], true["core"]["A-B"]["sigma"])


def chain_frames(n_frames=24, seed=0):
    top, _, x0 = chain_system(n_chains=4, n_per=8, seed=seed)
    rng = np.random.default_rng(seed + 1)
    frames = np.stack([(x0 + rng.normal(scale=0.06, size=x0.shape)) % BOX for _ in range(n_frames)])
    return top, frames, np.full((n_frames, 3), BOX)


def test_force_match_recovers_bonded_tables_with_a_prior():
    top, frames, boxes = chain_frames()
    model = Model({
        "bond": BondTable(["main", "end"], r_min=0.2, r_max=0.8, n_knots=13),
        "bond_prior": BondPrior(["main", "end"], form="harmonic", k=500.0, r0=0.45),
        "angle": AngleTable(["A", "B"], n_knots=19),
        "dihedral": DihedralTable(["chain"], n_knots=12),
    })
    true = model.init_params()
    rb, ra, rd = (model.terms[t].knots for t in ("bond", "angle", "dihedral"))
    true["bond"] = {"main": jnp.asarray(20 * (rb - 0.45) ** 2), "end": jnp.asarray(-5 * rb)}
    true["angle"] = {"A": jnp.asarray(3 * np.cos(ra)), "B": jnp.asarray(2 * (ra - 2.0) ** 2)}
    true["dihedral"] = {"chain": jnp.asarray(1.5 * np.cos(rd) + 0.5 * np.cos(3 * rd))}
    f = np.asarray(FrameEvaluator(model, top).prepare(frames, boxes).forces(true, frames, boxes))
    res = force_match(model, top, frames, boxes, f, smoothness=1e-9)
    assert res.explained > 1 - 1e-10
    # forces are reproduced; table values agree up to a constant (forces do not fix the energy zero)
    f_fit = np.asarray(FrameEvaluator(model, top).prepare(frames, boxes).forces(res.params, frames, boxes))
    np.testing.assert_allclose(f_fit, f, atol=1e-6 * np.abs(f).max())
    x = np.asarray(FrameEvaluator(model, top).prepare(frames, boxes).state(frames[0], boxes[0]).particles.position)
    assert x.shape == (32, 3)
    d_true = np.asarray(true["dihedral"]["chain"])
    d_fit = np.asarray(res.params["dihedral"]["chain"])
    np.testing.assert_allclose(d_fit - d_fit.mean(), d_true - d_true.mean(), atol=1e-5)


def test_linear_check_gradient_and_sgd_for_an_analytic_prior():
    top, frames, boxes = liquid_frames(n_frames=6, seed=3)
    model = Model({"lj": PairPrior(top.type_names, form="lj", r_cut=0.9, trainable=True, sigma=0.3, epsilon=1.0)})
    true = model.init_params()
    ev = FrameEvaluator(model, top).prepare(frames, boxes)
    f = np.asarray(ev.forces(true, frames, boxes))
    with pytest.raises(ValueError, match="not linear"):
        force_match(model, top, frames, boxes, f)
    start = {"lj": {k: {"sigma": jnp.asarray(0.29), "epsilon": jnp.asarray(0.8)} for k in true["lj"]}}
    # the gradient of the force loss (reverse mode through m3md's force evaluation) matches finite differences
    loss = lambda p: jnp.mean((ev.forces(p, frames, boxes) - f) ** 2)
    g = jax.grad(loss)(start)
    for q in ("sigma", "epsilon"):
        h = 1e-6
        up = jax.tree_util.tree_map(lambda x: x, start)
        dn = jax.tree_util.tree_map(lambda x: x, start)
        up["lj"]["A-B"][q] = start["lj"]["A-B"][q] + h
        dn["lj"]["A-B"][q] = start["lj"]["A-B"][q] - h
        np.testing.assert_allclose(g["lj"]["A-B"][q], (loss(up) - loss(dn)) / (2 * h), rtol=1e-4)
    res = force_match_sgd(model, top, frames, boxes, f, params=start, optimizer=optax.adam(3e-3), epochs=300,
                          batch_size=6)
    assert res.chi2 < 0.05 * float(loss(start))
    for k in true["lj"]:
        assert abs(float(res.params["lj"][k]["sigma"]) - 0.3) < 0.01
        assert abs(float(res.params["lj"][k]["epsilon"]) - 1.0) < 0.2
