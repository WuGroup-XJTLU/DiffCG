import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from test_trainer import TRUE, lj_model, mixture

from diffcg.evaluate import FrameEvaluator
from diffcg.objectives import RelativeEntropy
from diffcg.sampling import M3MDSampler
from diffcg.statepoint import SamplingSettings, StatePoint
from diffcg.train import Trainer


def aa_frames(sp, n_frames=200, seed=11):
    """'Mapped AA' frames: samples of the true model."""
    model = lj_model(sp.topology, **TRUE)
    long = StatePoint(sp.name, sp.topology, sp.temperature, sp.start,
                      SamplingSettings(dt=0.005, friction=2.0, n_equilibrate=1000, n_frames=n_frames, stride=25,
                                       chunk_frames=50))
    ens, _ = M3MDSampler(model).sample(model.init_params(), long, None, seed)
    return ens.positions, ens.boxes


def test_value_and_gradient_at_eta():
    sp = mixture(n_frames=15, n_equilibrate=100)
    x_aa, b_aa = aa_frames(sp, n_frames=12)
    model = lj_model(sp.topology, sigma=0.37, epsilon=1.1)
    params = model.init_params()
    rem = RelativeEntropy("rem", "mix", model, sp.topology, x_aa, b_aa)
    tr = Trainer(model, [sp], [rem], M3MDSampler(model), optax.adam(1e-3))
    tr.resample(params, ["mix"])
    (_, aux), grads = tr.value_and_grad(params)
    aa, log_ratio = np.asarray(aux["predictions"]["rem"])
    assert abs(log_ratio) < 1e-12  # theta = eta
    ens = tr.ensembles["mix"]
    n = sp.topology.n_particles
    ev = FrameEvaluator(model, sp.topology).prepare(ens.positions, ens.boxes)
    np.testing.assert_allclose(aa, sp.beta * np.mean(np.asarray(rem.evaluator.energies(params, x_aa, b_aa))) / n,
                               rtol=1e-12)
    # gradient = beta (<dU/dtheta>_AA - <dU/dtheta>_eta) / N
    g_aa = jax.grad(lambda p: jnp.mean(rem.evaluator.energies(p, x_aa, b_aa)))(params)
    g_cg = jax.grad(lambda p: jnp.mean(ev.energies(p, ens.positions, ens.boxes)))(params)
    expect = jax.tree_util.tree_map(lambda a, c: sp.beta * (a - c) / n, g_aa, g_cg)
    for a, b in zip(jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(expect), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-12)
    with pytest.raises(ValueError, match="mapped frames"):
        RelativeEntropy("rem", "mix", model, sp.topology, x_aa[:, :5], b_aa)


@pytest.mark.slow
def test_rem_recovers_lj_mixture():
    # seeds 1-5: sigma within 1.4 %; epsilon within 17 % (40 Adam steps of 0.004 move epsilon by at most 0.16)
    sp = mixture(n_frames=80)
    x_aa, b_aa = aa_frames(sp)
    start = {"sigma": {k: v * 1.06 for k, v in TRUE["sigma"].items()}, "epsilon": 1.0}
    model = lj_model(sp.topology, **start)
    rem = RelativeEntropy("rem", "mix", model, sp.topology, x_aa, b_aa)
    tr = Trainer(model, [sp], [rem], M3MDSampler(model), optax.adam(0.004), ess_fraction=0.6, seed=5)
    params, _ = tr.run(model.init_params(), 40)
    for pair, s in TRUE["sigma"].items():
        assert abs(float(params["lj"][pair]["sigma"]) / s - 1) < 0.02, pair
    for pair, e in TRUE["epsilon"].items():
        assert abs(float(params["lj"][pair]["epsilon"]) / e - 1) < 0.25, pair
