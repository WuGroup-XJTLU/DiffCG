"""Dense-backward gathers (``diffcg.models.gather``) and ``Model.stop_untrained``."""

import jax
import jax.numpy as jnp
import numpy as np
from test_evaluate import liquid_frames, liquid_model, random_params

from diffcg.evaluate import FrameEvaluator
from diffcg.models.gather import take


def test_dense_and_scatter_backward_agree(monkeypatch):
    rng = np.random.default_rng(0)
    table = jnp.asarray(rng.normal(size=7))
    idx = jnp.asarray(rng.integers(0, 7, size=(50, 3)))  # repeated indices, 2-D
    w = jnp.asarray(rng.normal(size=(50, 3)))
    x = jnp.asarray(rng.normal(size=(50, 3)))

    def f(t, x):
        return jnp.sum(w * take(t, idx) * jnp.sin(x))

    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DIFFCG_DENSE_TAKE", flag)
        out[flag] = (f(table, x), jax.grad(f)(table, x), jax.jacfwd(f)(table, x),
                     jax.grad(f, argnums=1)(table, x))  # table not differentiated: symbolic-zero tangent
    for a, b in zip(out["0"], out["1"]):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    expected = np.zeros(7)
    np.add.at(expected, np.asarray(idx).ravel(), np.asarray(w * jnp.sin(x)).ravel())
    np.testing.assert_allclose(out["1"][1], expected, rtol=1e-12)


def test_stop_untrained_removes_only_frozen_gradients(monkeypatch):
    top, frames, boxes = liquid_frames(n_frames=2)
    model = liquid_model(top)  # "pair" trains, the "core" prior does not
    params = random_params(model)
    for flag in ("0", "1"):
        monkeypatch.setenv("DIFFCG_DENSE_TAKE", flag)
        ev = FrameEvaluator(model, top).prepare(frames, boxes)  # new jit cache: the flag is read at trace time
        def virial_sum(p, ev=ev):
            return jnp.sum(ev(p, frames, boxes, virial=True).virial)

        g_all = jax.grad(virial_sum)(params)
        g = jax.grad(lambda p: virial_sum(model.stop_untrained(p)))(params)
        for leaf in jax.tree_util.tree_leaves(g["core"]):
            assert np.all(np.asarray(leaf) == 0)
        assert any(np.any(np.asarray(leaf) != 0) for leaf in jax.tree_util.tree_leaves(g_all["core"]))
        jax.tree_util.tree_map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-10), g["pair"], g_all["pair"])
