import jax
import jax.numpy as jnp
import m3md
import numpy as np
import pytest
from test_bonded_tables import BOX, chain_system

from diffcg.evaluate import FrameEvaluator, pressure
from diffcg.models import AngleTable, BondPrior, Model, PairPrior, PairTable
from diffcg.topology import Topology


def liquid_frames(n=60, box=2.0, n_frames=4, seed=0):
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    frames = np.stack([((g + 0.5) * box / 4 + rng.normal(scale=0.06, size=(n, 3))) % box for _ in range(n_frames)])
    boxes = np.full((n_frames, 3), box) * (1 + 0.02 * rng.normal(size=(n_frames, 1)))
    top = Topology(type_names=("A", "B"), types=rng.integers(0, 2, n), masses=[10.0, 20.0][0], molecules=np.arange(n))
    return top, frames % boxes[:, None, :], boxes


def liquid_model(top):
    return Model({
        "pair": PairTable(top.type_names, r_min=0.25, r_cut=0.9, r_on=0.8, n_knots=14),
        "core": PairPrior(top.type_names, form="rn", r_cut=0.9, sigma=0.3, epsilon=0.5),
    })


def random_params(model, seed=1):
    rng = np.random.default_rng(seed)
    p = model.init_params()
    for name, term in model.terms.items():
        if term.trainable:
            p[name] = {k: jnp.asarray(rng.normal(size=v.shape)) for k, v in p[name].items()}
    return p


def brute_pair_energy(model, top, pos, box, excluded=()):
    i, j = np.triu_indices(top.n_particles, 1)
    keep = np.array([(a, b) not in excluded for a, b in zip(i, j)])
    i, j = i[keep], j[keep]
    d = pos[j] - pos[i]
    d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=1)
    return lambda params: sum(
        jnp.sum(term.pair_energy(params[name], jnp.asarray(r), top.types[i], top.types[j]))
        for name, term in model.terms.items() if term.kind == "pair"
    )


def test_energies_match_dense_m3md_evaluation():
    top, frames, boxes = liquid_frames()
    model = liquid_model(top)
    params = random_params(model)
    ev = FrameEvaluator(model, top, batch_size=2).prepare(frames, boxes)
    res = ev(params, frames, boxes, virial=True)
    assert not np.any(res.overflow)
    pot = model.potential(top)
    for f in range(len(frames)):
        s = ev.state(frames[f], boxes[f])
        ref = pot(params, s, m3md.dense_edges(s), virial=True)
        np.testing.assert_allclose(res.energy[f], ref.energy[0], rtol=1e-10)
        np.testing.assert_allclose(res.virial[f], ref.virial[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(res.energy[f], brute_pair_energy(model, top, frames[f], boxes[f])(params),
                                   rtol=1e-10)


def test_exclusions_and_bonded_terms():
    top, state, _ = chain_system(n_chains=4, n_per=7)
    model = Model({
        "pair": PairTable(top.type_names, r_min=0.25, r_cut=1.0, n_knots=12),
        "bond": BondPrior(top.bond_type_names, form="harmonic", k=1000.0, r0=0.45),
        "angle": AngleTable(top.angle_type_names, n_knots=10),
    }, exclude_bonds=2)
    params = random_params(model)
    pos = np.asarray(state.particles.position)
    frames, boxes = pos[None], np.full((1, 3), BOX)
    ev = FrameEvaluator(model, top).prepare(frames, boxes)
    e = ev.energies(params, frames, boxes)[0]
    excluded = {tuple(p) for p in top.excluded_pairs(2)}
    bonded = sum(model.terms[k].potential(top)(params[k], ev.state(pos, boxes[0])).energy[0] for k in ("bond", "angle"))
    ref = brute_pair_energy(model, top, pos, boxes[0], excluded)(params) + bonded
    np.testing.assert_allclose(e, ref, rtol=1e-10)
    # without exclusions the pair energy differs (the check above is not vacuous)
    no_ex = Model(model.terms, exclude_bonds=0)
    e0 = FrameEvaluator(no_ex, top).prepare(frames, boxes).energies(params, frames, boxes)[0]
    assert abs(float(e0 - e)) > 1e-3


def test_virial_trace_is_strain_derivative_and_gradients_flow():
    top, frames, boxes = liquid_frames(seed=2)
    model = liquid_model(top)
    params = random_params(model)
    ev = FrameEvaluator(model, top).prepare(frames * 1.01, boxes * 1.01)
    res = ev(params, frames, boxes, virial=True)
    eps = 1e-6
    ep = ev.energies(params, frames * (1 + eps), boxes * (1 + eps))
    em = ev.energies(params, frames * (1 - eps), boxes * (1 - eps))
    np.testing.assert_allclose(np.trace(res.virial, axis1=1, axis2=2), -(ep - em) / (2 * eps), rtol=1e-6, atol=1e-6)
    # the energy is linear in the knot values: the gradient of sum_f U_f equals the sum of per-frame brute force
    g = jax.grad(lambda p: ev.energies(p, frames, boxes).sum())(params)
    g_ref = jax.grad(lambda p: sum(brute_pair_energy(model, top, frames[f], boxes[f])(p)
                                   for f in range(len(frames))))(params)
    for name in ("A-A", "A-B", "B-B"):
        np.testing.assert_allclose(g["pair"][name], g_ref["pair"][name], rtol=1e-9, atol=1e-12)
    # pressure gradient (reverse over the displacement gradient) is finite
    kin = np.full(len(frames), 1.5 * top.n_particles * 2.5)
    gp = jax.grad(lambda p: pressure(ev(p, frames, boxes, virial=True).virial, kin, boxes).mean())(params)
    assert all(np.all(np.isfinite(v)) for v in jax.tree_util.tree_leaves(gp))


def test_remat_gives_the_same_values_and_gradients():
    top, frames, boxes = liquid_frames(seed=4)
    model = liquid_model(top)
    params = random_params(model)
    kin = np.full(len(frames), 1.5 * top.n_particles * 2.5)
    out = []
    for remat in (False, True):
        ev = FrameEvaluator(model, top, remat=remat).prepare(frames, boxes)

        def loss(p, ev=ev):
            r = ev(p, frames, boxes, virial=True)
            w = jax.nn.softmax(-(r.energy - r.energy.mean()) / 2.5)
            return jnp.sum(w * pressure(r.virial, kin, boxes))

        out.append(jax.value_and_grad(loss)(params))
    (v0, g0), (v1, g1) = out
    np.testing.assert_allclose(v1, v0, rtol=1e-12)
    for a, b in zip(jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g0), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)

def test_compiled_functions_are_reused():
    """Evaluations and observables of new frames with the same shapes must not recompile (slow on GPUs)."""
    from diffcg.observables import RDF

    top, frames, boxes = liquid_frames(seed=5)
    model = liquid_model(top)
    params = random_params(model)
    ev = FrameEvaluator(model, top).prepare(frames, boxes)
    ev(params, frames, boxes)
    ev.prepare(frames, boxes)  # compiles the pair count once more, for the final capacity
    n_fns, cap = len(ev._fns), ev.builder.capacity
    for _ in range(2):
        frames, boxes = frames[::-1], boxes[::-1]  # same pair counts, new frame order
        ev.prepare(frames, boxes)
        ev(params, frames, boxes)
    assert ev.builder.capacity == cap and len(ev._fns) == n_fns
    assert all(fn._cache_size() == 1 for fn in ev._fns.values())
    rdf = RDF(top, r_cut=0.9, nbins=20)
    rdf.batch(frames, boxes)
    rdf.batch(frames[::-1], boxes[::-1])
    assert rdf._batch_fn._cache_size() == 1

def test_pressure_overflow_and_errors():
    top, frames, boxes = liquid_frames()
    model = liquid_model(top)
    params = random_params(model)
    params["pair"] = jax.tree_util.tree_map(jnp.zeros_like, params["pair"])
    params["core"] = {k: {"sigma": v["sigma"], "epsilon": 0.0 * v["epsilon"]} for k, v in params["core"].items()}
    ev = FrameEvaluator(model, top)
    with pytest.raises(RuntimeError, match="prepare"):
        ev(params, frames, boxes)
    ev.prepare(frames, boxes)
    res = ev(params, frames, boxes, virial=True)
    kin = np.full(len(frames), 1.5 * top.n_particles * 2.5)
    # zero potential: ideal gas, P = N kT / V
    np.testing.assert_allclose(pressure(res.virial, kin, boxes), top.n_particles * 2.5 / np.prod(boxes, axis=1),
                               rtol=1e-12)
    ev.builder = ev.builder.with_capacity(10)
    assert np.all(ev(params, frames, boxes).overflow)
    # bonded-only models need no neighbour list
    ctop, state, _ = chain_system()
    bonded = Model({"bond": BondPrior(ctop.bond_type_names, form="harmonic", k=100.0, r0=0.45)})
    ev2 = FrameEvaluator(bonded, ctop)
    pos = np.asarray(state.particles.position)[None]
    e = ev2.energies(bonded.init_params(), pos, np.full((1, 3), BOX))
    assert ev2.builder is None and np.isfinite(e[0])
