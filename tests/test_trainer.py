import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from diffcg import units
from diffcg.evaluate import FrameEvaluator, pressure
from diffcg.models import Model, PairPrior, load_model
from diffcg.objectives import Objective, ObservableMatch, PressureMatch
from diffcg.observables import RDF
from diffcg.sampling import M3MDSampler
from diffcg.statepoint import Configuration, SamplingSettings, StatePoint
from diffcg.topology import Topology
from diffcg.train import Trainer

TRUE = {"sigma": {"A-A": 0.34, "A-B": 0.36, "B-B": 0.38}, "epsilon": {"A-A": 1.2, "A-B": 1.0, "B-B": 0.9}}


def mixture(n_side=4, spacing=0.45, T=150.0, **sampling):
    g = np.stack(np.meshgrid(*[np.arange(n_side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    n = len(g)
    top = Topology(type_names=("A", "B"), types=np.arange(n) % 2, masses=40.0, molecules=np.arange(n))
    settings = SamplingSettings(**{"dt": 0.005, "friction": 2.0, "n_equilibrate": 300, "n_frames": 40, "stride": 25,
                                   "chunk_frames": 20, **sampling})
    return StatePoint("mix", top, T, Configuration((g + 0.5) * spacing, np.full(3, n_side * spacing)), settings)


def lj_model(top, sigma, epsilon, trainable=True):
    return Model({
        "lj": PairPrior(top.type_names, form="lj", r_cut=0.95, r_on=0.85, sigma=sigma, epsilon=epsilon,
                        trainable=trainable),
    })


def reference(sp, n_frames=200, seed=11):
    """'AA' data from the true model: RDFs and pressure."""
    model = lj_model(sp.topology, **TRUE)
    params = model.init_params()
    long = StatePoint(sp.name, sp.topology, sp.temperature, sp.start,
                      SamplingSettings(dt=0.005, friction=2.0, n_equilibrate=1000, n_frames=n_frames, stride=25,
                                       chunk_frames=50))
    ens, _ = M3MDSampler(model).sample(params, long, None, seed)
    rdf = RDF(sp.topology, r_cut=0.9, nbins=45)
    g = np.asarray(rdf.batch(ens.positions, ens.boxes)).mean(0)
    ev = FrameEvaluator(model, sp.topology).prepare(ens.positions, ens.boxes)
    vir = ev(params, ens.positions, ens.boxes, virial=True).virial
    p = float(np.mean(units.internal_to_bar(pressure(vir, ens.kinetic, ens.boxes))))
    return rdf, g, p


def test_objectives_at_eta_are_plain_averages():
    sp = mixture()
    model = lj_model(sp.topology, **TRUE)
    params = model.init_params()
    rdf = RDF(sp.topology, r_cut=0.9, nbins=30)
    objs = [ObservableMatch("rdf", "mix", rdf, np.ones((3, 30))), PressureMatch("p", "mix", 0.0, scale_bar=100.0)]
    tr = Trainer(model, [sp], objs, M3MDSampler(model), optax.adam(1e-3))
    tr.resample(params, ["mix"])
    (_, aux), _ = tr.value_and_grad(params)
    ens = tr.ensembles["mix"]
    np.testing.assert_allclose(aux["ess"]["mix"], ens.n_frames, rtol=1e-10)
    np.testing.assert_allclose(aux["predictions"]["rdf"], np.asarray(rdf.batch(ens.positions, ens.boxes)).mean(0),
                               rtol=1e-10)
    vir = tr.evaluators["mix"](params, ens.positions, ens.boxes, virial=True).virial
    p = units.internal_to_bar(pressure(vir, ens.kinetic, ens.boxes)).mean()
    np.testing.assert_allclose(aux["predictions"]["p"], p, rtol=1e-10)
    np.testing.assert_allclose(aux["terms"]["p"], (p / 100.0) ** 2, rtol=1e-10)


def test_trainer_mechanics_checkpoint_and_frozen_terms(tmp_path):
    sp = mixture(n_frames=10, n_equilibrate=50)
    model = Model({
        "lj": PairPrior(sp.topology.type_names, form="lj", r_cut=0.95, sigma=0.36, epsilon=1.0, trainable=True),
        "core": PairPrior(sp.topology.type_names, form="rn", r_cut=0.95, sigma=0.3, epsilon=0.5),
    })
    params = model.init_params()
    rdf = RDF(sp.topology, r_cut=0.9, nbins=30)
    objs = [ObservableMatch("rdf", "mix", rdf, np.ones((3, 30)), weight=1.0)]
    tr = Trainer(model, [sp], objs, M3MDSampler(model), optax.adam(0.01), ess_fraction=0.999, run_dir=tmp_path,
                 checkpoint_every=2)
    p1, opt1 = tr.run(params, 3)
    assert tr.step == 3 and len(tr.history) == 3
    assert any(h["resampled"] for h in tr.history)  # ESS fell below 99.9 % after a step
    assert float(p1["core"]["A-A"]["sigma"]) == 0.3  # frozen prior
    assert float(p1["lj"]["A-B"]["sigma"]) != 0.36
    lines = (tmp_path / "history.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["step"] == 3
    ck = tmp_path / "checkpoints" / "step_000003"
    assert (ck / "states" / "mix" / "eta.npz").exists()
    m2, p2 = load_model(tmp_path / "final")
    assert m2.spec() == model.spec()
    np.testing.assert_allclose(p2["lj"]["A-B"]["sigma"], p1["lj"]["A-B"]["sigma"])
    tr2 = Trainer(model, [sp], objs, M3MDSampler(model), optax.adam(0.01))
    p3, opt3 = tr2.load_checkpoint(ck, params)
    assert tr2.step == 3 and "mix" in tr2.ensembles
    np.testing.assert_allclose(p3["lj"]["A-B"]["sigma"], p1["lj"]["A-B"]["sigma"])
    for a, b in zip(jax.tree_util.tree_leaves(opt3), jax.tree_util.tree_leaves(opt1)):
        np.testing.assert_allclose(a, b)
    tr2.run(p3, 1, opt3)
    assert tr2.step == 4


class _Blowup(Objective):
    """Loss (eps - 2)^2 that is NaN once epsilon(A-A) exceeds 1.5."""

    name, statepoints = "blowup", ("mix",)

    def value(self, params, states):
        e = params["lj"]["A-A"]["epsilon"]
        return jnp.where(e > 1.5, jnp.nan, (e - 2.0) ** 2), {}


def test_rollback_halves_the_step():
    sp = mixture(n_frames=5, n_equilibrate=20)
    model = lj_model(sp.topology, sigma=0.36, epsilon=1.0)
    tr = Trainer(model, [sp], [_Blowup()], M3MDSampler(model), optax.sgd(0.3), ess_fraction=0.0)
    params, _ = tr.run(model.init_params(), 4)
    assert tr.lr_factor < 1.0
    assert float(params["lj"]["A-A"]["epsilon"]) <= 1.5


@pytest.mark.slow
def test_difftre_recovers_lj_mixture_from_rdfs_and_pressure():
    # sigma starts 6 % off; with 80 frames per ensemble the error after 40 updates stayed below 1.6 % over seeds 1-4
    sp = mixture(n_frames=80)
    rdf, g_ref, p_ref = reference(sp)
    start = {"sigma": {k: v * 1.06 for k, v in TRUE["sigma"].items()}, "epsilon": 1.0}
    model = lj_model(sp.topology, **start)
    objs = [ObservableMatch("rdf", "mix", rdf, g_ref, scale=0.1), PressureMatch("p", "mix", p_ref, scale_bar=200.0)]
    tr = Trainer(model, [sp], objs, M3MDSampler(model), optax.adam(0.004), ess_fraction=0.6, seed=5)
    params, _ = tr.run(model.init_params(), 40)
    first, last = tr.history[0]["loss"], np.mean([h["loss"] for h in tr.history[-5:]])
    assert last < 0.15 * first
    for pair, s in TRUE["sigma"].items():
        assert abs(float(params["lj"][pair]["sigma"]) / s - 1) < 0.025, pair


def test_multistate_ensembles_are_independent():
    cold, hot = mixture(T=120.0, n_frames=8, n_equilibrate=50), mixture(T=220.0, n_frames=12, n_equilibrate=50)
    cold = StatePoint("cold", cold.topology, cold.temperature, cold.start, cold.sampling)
    hot = StatePoint("hot", hot.topology, hot.temperature, hot.start, hot.sampling, resample="reset")
    model = lj_model(cold.topology, sigma=0.36, epsilon=1.0)
    rdf = RDF(cold.topology, r_cut=0.9, nbins=30)
    objs = [ObservableMatch("rdf_cold", "cold", rdf, np.ones((3, 30))),
            PressureMatch("p_hot", "hot", 0.0, scale_bar=100.0)]
    tr = Trainer(model, [cold, hot], objs, M3MDSampler(model), optax.adam(0.01), ess_fraction=0.0)
    tr.run(model.init_params(), 2)
    assert tr.ensembles["cold"].n_frames == 8 and tr.ensembles["hot"].n_frames == 12
    assert set(tr.history[-1]["ess"]) == {"cold", "hot"}
    k_cold = tr.ensembles["cold"].kinetic.mean() / (1.5 * cold.topology.n_particles * cold.kT)
    k_hot = tr.ensembles["hot"].kinetic.mean() / (1.5 * hot.topology.n_particles * hot.kT)
    assert 0.7 < k_cold < 1.3 and 0.7 < k_hot < 1.3  # each state runs at its own temperature
    # resampling one state leaves the other ensemble untouched
    before = tr.ensembles["cold"]
    tr.resample(model.init_params(), ["hot"])
    assert tr.ensembles["cold"] is before
    with pytest.raises(ValueError, match="unknown state points"):
        Trainer(model, [cold], objs, M3MDSampler(model), optax.adam(0.01))


@pytest.mark.slow
def test_multistate_difftre_recovers_lj_mixture():
    states, objs = [], []
    for T in (130.0, 190.0):
        sp = mixture(T=T, n_frames=60)
        sp = StatePoint(f"T{T:g}", sp.topology, T, sp.start, sp.sampling)
        rdf, g_ref, p_ref = reference(sp)
        states.append(sp)
        objs += [ObservableMatch(f"rdf_{sp.name}", sp.name, rdf, g_ref, scale=0.1),
                 PressureMatch(f"p_{sp.name}", sp.name, p_ref, scale_bar=200.0)]
    start = {"sigma": {k: v * 1.06 for k, v in TRUE["sigma"].items()}, "epsilon": 1.0}
    model = lj_model(states[0].topology, **start)
    tr = Trainer(model, states, objs, M3MDSampler(model), optax.adam(0.004), ess_fraction=0.6, seed=3)
    params, _ = tr.run(model.init_params(), 40)
    # over seeds 1, 2, 4, 6: sigma within 1.3 %, final/initial loss 0.10-0.26 (two noisy states)
    assert np.mean([h["loss"] for h in tr.history[-5:]]) < 0.35 * tr.history[0]["loss"]
    for pair, s in TRUE["sigma"].items():
        assert abs(float(params["lj"][pair]["sigma"]) / s - 1) < 0.025, pair
