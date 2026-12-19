import json

import numpy as np
import optax
import pytest
from test_trainer import lj_model, mixture

from diffcg.objectives import (
    AWLWeights,
    CoVWeights,
    FixedWeights,
    LinearRamp,
    ObservableMatch,
    PressureMatch,
    UncertaintyWeights,
    Weighting,
)
from diffcg.observables import RDF
from diffcg.sampling import M3MDSampler
from diffcg.train import Trainer

NAMES = ["a", "b", "c"]


def bound(scheme):
    scheme.bind(NAMES)
    return scheme


def test_fixed_and_ramp():
    w = bound(FixedWeights({"b": 3.0}))
    assert w.weights(0) == {"a": 1.0, "b": 3.0, "c": 1.0}
    r = bound(LinearRamp({"c": (0.0, 2.0, 10, 20)}))
    assert [r.weights(s)["c"] for s in (0, 10, 15, 20, 99)] == [0.0, 0.0, 1.0, 2.0, 2.0]
    assert r.weights(15)["a"] == 1.0
    with pytest.raises(ValueError, match="step1"):
        LinearRamp({"c": (0.0, 1.0, 5, 5)})
    with pytest.raises(ValueError, match="built for"):
        Weighting(["y"]).bind(["x"])


def test_cov_weights_favour_changing_losses():
    w = bound(CoVWeights())
    np.testing.assert_allclose(list(w.weights(0).values()), 1 / 3)
    rng = np.random.default_rng(0)
    for t in range(200):
        # a: constant, b: decays steadily, c: noisy around a constant
        w.update({"a": 2.0, "b": 5.0 * 0.98**t, "c": 1.0 + 0.3 * rng.normal()}, t)
    a = w.weights(200)
    assert abs(sum(a.values()) - 1) < 1e-12
    assert a["a"] < 1e-6 and a["b"] > 0.2 and a["c"] > 0.2
    # Welford statistics against NumPy
    L = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 3.0], [4.0, 4.0, 3.0], [1.0, 3.0, 3.0]])
    w2 = bound(CoVWeights())
    for t, row in enumerate(L):
        w2.update(dict(zip(NAMES, row)), t)
    means = np.array([L[: k + 1].mean(0) for k in range(len(L))])
    ratios = np.vstack([np.ones(3), L[1:] / means[:-1]])
    cov = ratios.std(0) / ratios.mean(0)
    np.testing.assert_allclose(list(w2.weights(4).values()), cov / cov.sum(), rtol=1e-12)
    w3 = bound(CoVWeights())
    w3.load_state(json.loads(json.dumps(w2.state())))
    assert w3.weights(4) == w2.weights(4)


def test_uncertainty_weights_balance_floors_and_ceilings():
    w = bound(UncertaintyWeights(lr=0.05, floors={"a": 0.5}, ceilings={"c": 2.0}))
    assert w.weights(0) == {"a": 1.0, "b": 1.0, "c": 1.0}
    losses = {"a": 0.01, "b": 3.0, "c": 50.0}
    w.update(losses, 0)  # initialisation: s = log max(L, floor), clipped by the ceiling
    np.testing.assert_allclose(w.s, [np.log(0.5), np.log(3.0), np.log(2.0)])
    for t in range(1, 400):
        w.update(losses, t)
    wt = w.weights(400)
    np.testing.assert_allclose(wt["b"] * losses["b"], 1.0, rtol=1e-3)  # exp(-s) L -> 1
    np.testing.assert_allclose(wt["a"], 2.0, rtol=1e-12)  # floor 0.5 caps the weight at 2
    np.testing.assert_allclose(wt["c"], 0.5, rtol=1e-12)  # ceiling 2 keeps the weight at 1/2
    w2 = bound(UncertaintyWeights(lr=0.05, floors={"a": 0.5}, ceilings={"c": 2.0}))
    w2.load_state(json.loads(json.dumps(w.state())))
    w.update(losses, 400)
    w2.update(losses, 400)
    np.testing.assert_allclose(w2.s, w.s)


def test_awl_reaches_its_stationary_point():
    w = bound(AWLWeights(lr=0.02))
    losses = {"a": 0.5, "b": 2.0, "c": 8.0}
    for t in range(3000):
        w.update(losses, t)
    L = np.array(list(losses.values()))
    p2 = (L + np.sqrt(L**2 + 8 * L)) / 4  # dL_tot/dp = 0  <=>  2 p^4 - L p^2 - L = 0
    # Adam hovers within ~lr of the optimum
    np.testing.assert_allclose(list(w.weights(0).values()), 0.5 / p2, rtol=5e-3)


def test_trainer_applies_and_checkpoints_weights(tmp_path):
    sp = mixture(n_frames=8, n_equilibrate=50)
    model = lj_model(sp.topology, sigma=0.36, epsilon=1.0)
    rdf = RDF(sp.topology, r_cut=0.9, nbins=30)
    objs = [ObservableMatch("rdf", "mix", rdf, np.ones((3, 30))), PressureMatch("p", "mix", 0.0, scale_bar=100.0)]
    scheme = UncertaintyWeights(lr=0.1)
    tr = Trainer(model, [sp], objs, M3MDSampler(model), optax.adam(0.005), ess_fraction=0.0, run_dir=tmp_path,
                 checkpoint_every=3, weighting=scheme)
    params = model.init_params()
    tr.resample(params, ["mix"])
    (l1, aux), _ = tr.value_and_grad(params)
    np.testing.assert_allclose(l1, aux["terms"]["rdf"] + aux["terms"]["p"], rtol=1e-12)  # weights 1 before update
    tr.run(params, 3)
    h = tr.history
    assert h[0]["weights"] == {"rdf": 1.0, "p": 1.0}
    np.testing.assert_allclose(h[1]["weights"]["rdf"] * h[0]["terms"]["rdf"], 1.0, rtol=1e-10)  # initialised
    np.testing.assert_allclose(h[2]["loss"], sum(h[2]["weights"][k] * h[2]["terms"][k] for k in ("rdf", "p")),
                               rtol=1e-10)
    saved = json.loads((tmp_path / "checkpoints" / "step_000003" / "objective_state.json").read_text())
    np.testing.assert_allclose(saved["__weighting__"]["s"], scheme.s)
