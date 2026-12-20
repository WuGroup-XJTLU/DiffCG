"""The training loop shared by the reweighting methods (design section 13).

Per update: resample state points whose effective sample size fell below ``ess_fraction * F`` (and states without
an ensemble), evaluate the summed objective and its gradient by reweighting from the sampling parameters, and take
an optax step on the trainable terms. A non-finite loss or gradient rolls back to the previous parameters and
halves the step (DiffCG-water guard). History goes to ``history.jsonl``; checkpoints to ``checkpoints/step_N``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..estimators import effective_sample_size, log_weights
from ..evaluate import FrameEvaluator
from ..io.trees import load_tree, save_tree
from ..models.model import Model, save_model
from ..objectives.base import Objective, StateData
from ..objectives.weighting import Weighting
from ..statepoint import Configuration, Ensemble, StatePoint

__all__ = ["Trainer"]

_log = logging.getLogger(__name__)


def _finite(tree) -> bool:
    return all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(tree))


def _to_float(x):
    a = np.asarray(x)
    return float(a) if a.ndim == 0 else a.tolist()


class Trainer:
    """Reweighting trainer (DiffTRe and the other objective-based methods).

    Args:
        model: the CG model; its ``trainable_mask`` selects the parameters that move.
        statepoints: the state points (unique names).
        objectives: terms whose losses are summed.
        sampler: a backend with ``sample(params, statepoint, start, key) -> (Ensemble, Configuration)``.
        optimizer: an optax transformation (e.g. ``optax.adam(1e-3)``).
        ess_fraction: resample a state when its ESS drops below this fraction of its frames.
        run_dir: where history, checkpoints and the final model go (None: keep in memory only).
        checkpoint_every: updates between checkpoints.
        max_halvings: step halvings allowed in a row before giving up on non-finite values.
        seed: base seed for sampling.
        weighting: scheme multiplying the term losses (``diffcg.objectives.weighting``); default all 1.
    """

    def __init__(self, model: Model, statepoints: Sequence[StatePoint], objectives: Sequence[Objective], sampler,
                 optimizer: optax.GradientTransformation, *, ess_fraction: float = 0.5, run_dir=None,
                 checkpoint_every: int = 10, max_halvings: int = 6, seed: int = 0,
                 weighting: Weighting | None = None):
        self.model, self.sampler, self.optimizer = model, sampler, optimizer
        self.statepoints = {sp.name: sp for sp in statepoints}
        if len(self.statepoints) != len(statepoints):
            raise ValueError("state point names must be unique")
        self.objectives = list(objectives)
        names = [o.name for o in self.objectives]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError(f"objective names must be unique and non-empty, got {names}")
        for o in self.objectives:
            missing = set(o.statepoints) - set(self.statepoints)
            if missing:
                raise ValueError(f"objective {o.name!r} uses unknown state points {sorted(missing)}")
        self.ess_fraction = float(ess_fraction)
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.checkpoint_every, self.max_halvings, self.seed = int(checkpoint_every), int(max_halvings), int(seed)
        self.weighting = Weighting() if weighting is None else weighting
        self.weighting.bind(names)
        self.needs_virial = {n: any(o.needs_virial and n in o.statepoints for o in self.objectives)
                             for n in self.statepoints}
        self.evaluators = {n: FrameEvaluator(model, sp.topology) for n, sp in self.statepoints.items()}
        self.ensembles: dict[str, Ensemble] = {}
        self.configs: dict[str, Configuration] = {}
        self.cache: dict[str, dict] = {}
        self.history: list[dict] = []
        self.step = 0
        self.lr_factor = 1.0
        self._n_samples = 0
        self._jitted: dict[tuple, object] = {}

    # ---------------------------------------------------------------- sampling
    def resample(self, params, names) -> None:
        for name in names:
            sp = self.statepoints[name]
            start = self.configs.get(name) if sp.resample == "continue" else None
            key = jax.random.fold_in(jax.random.key(self.seed), self._n_samples)
            self._n_samples += 1
            ens, end = self.sampler.sample(params, sp, start, key)
            self.ensembles[name], self.configs[name] = ens, end
            self.evaluators[name].prepare(ens.positions, ens.boxes)
            self.cache[name] = {}
            for o in self.objectives:
                if name in o.statepoints:
                    arrays = o.prepare(name, ens)
                    if arrays is not None:
                        self.cache[name][o.name] = arrays
            _log.info("step %d: sampled %s (%d frames)", self.step, name, ens.n_frames)

    # -------------------------------------------------------------------- loss
    def _data(self):
        return {
            n: {"positions": e.positions, "boxes": e.boxes, "kinetic": e.kinetic, "u_eta": e.u_eta,
                "cache": self.cache[n]}
            for n, e in self.ensembles.items()
        }

    def _loss(self, params, data, weights):
        params = self.model.stop_untrained(params)
        states = {}
        for n, d in data.items():
            sp = self.statepoints[n]
            res = self.evaluators[n](params, d["positions"], d["boxes"], virial=self.needs_virial[n])
            lw = log_weights(res.energy, d["u_eta"], sp.beta)
            states[n] = StateData(weights=jnp.exp(lw), ess=effective_sample_size(lw), u_theta=res.energy,
                                  u_eta=d["u_eta"], virial=res.virial, kinetic=d["kinetic"], boxes=d["boxes"], cache=d["cache"],
                                  beta=sp.beta)
        total = 0.0
        terms, preds = {}, {}
        for o in self.objectives:
            loss, aux = o.value(params, states)
            total = total + weights[o.name] * loss
            terms[o.name] = loss
            if "prediction" in aux:
                preds[o.name] = aux["prediction"]
        ess = {n: s.ess for n, s in states.items()}
        return total, {"terms": terms, "ess": ess, "predictions": preds}

    def value_and_grad(self, params):
        """``((loss, aux), grads)`` at ``params`` on the current ensembles."""
        key = tuple((n, None if ev.builder is None else ev.builder.capacity, self.ensembles[n].n_frames)
                    for n, ev in sorted(self.evaluators.items()))
        if key not in self._jitted:
            self._jitted[key] = jax.jit(jax.value_and_grad(self._loss, has_aux=True))
        w = {k: jnp.asarray(v) for k, v in self.weighting.weights(self.step).items()}
        return self._jitted[key](params, self._data(), w)

    # -------------------------------------------------------------------- loop
    def run(self, params, n_updates: int, opt_state=None):
        """Run ``n_updates`` updates from ``params``; returns ``(params, opt_state)``. The returned parameters
        have been evaluated once more and have a finite loss and gradient (otherwise they are rolled back)."""
        mask = self.model.trainable_mask(params)
        if opt_state is None:
            opt_state = self.optimizer.init(params)
        missing = [n for n in self.statepoints if n not in self.ensembles]
        if missing:
            self.resample(params, missing)
        prev = None  # (params, opt_state, grads) before the last update, for rollback
        halvings = 0
        target = self.step + int(n_updates)
        while True:  # every pass checks the current parameters; the loop ends only on checked ones
            t0 = time.perf_counter()
            (loss, aux), grads = self.value_and_grad(params)
            resampled = []
            low = [n for n, e in aux["ess"].items() if float(e) < self.ess_fraction * self.ensembles[n].n_frames]
            if low and _finite((loss, grads)):
                self.resample(params, low)
                resampled = low
                (loss, aux), grads = self.value_and_grad(params)
            if not _finite((loss, grads)):
                if prev is None or halvings >= self.max_halvings:
                    raise FloatingPointError(f"non-finite loss or gradient at step {self.step}")
                halvings += 1
                self.lr_factor *= 0.5
                _log.warning("step %d: non-finite loss/gradient; rolling back, step factor %g", self.step,
                             self.lr_factor)
                params, opt_state, grads = prev
                params, opt_state = self._apply(params, opt_state, grads, mask)
                continue
            halvings = 0
            if self.step >= target:
                break
            prev = (params, opt_state, grads)
            weights_used = self.weighting.weights(self.step)
            params, opt_state = self._apply(params, opt_state, grads, mask)
            self.step += 1
            self.weighting.update({k: float(v) for k, v in aux["terms"].items()}, self.step)
            # the record holds the loss at the parameters this update started from
            rec = {"step": self.step, "loss": float(loss), "weights": weights_used,
                   "terms": {k: float(v) for k, v in aux["terms"].items()},
                   "ess": {k: float(v) for k, v in aux["ess"].items()},
                   "predictions": {k: _to_float(v) for k, v in aux["predictions"].items() if np.size(v) <= 8},
                   "lr_factor": self.lr_factor, "resampled": resampled, "time_s": time.perf_counter() - t0}
            self.history.append(rec)
            if self.run_dir is not None:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                with open(self.run_dir / "history.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if self.step % self.checkpoint_every == 0 or self.step == target:
                    self.save_checkpoint(params, opt_state)
        if self.run_dir is not None:
            save_model(self.run_dir / "final", self.model, params)
        return params, opt_state

    def _apply(self, params, opt_state, grads, mask):
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        updates = jax.tree_util.tree_map(lambda u, m: u * self.lr_factor if m else jnp.zeros_like(u), updates, mask)
        return optax.apply_updates(params, updates), opt_state

    # ------------------------------------------------------------- checkpoints
    def save_checkpoint(self, params, opt_state) -> Path:
        d = self.run_dir / "checkpoints" / f"step_{self.step:06d}"
        (d / "states").mkdir(parents=True, exist_ok=True)
        save_tree(d / "params.npz", params)
        leaves = jax.tree_util.tree_leaves(opt_state)
        np.savez(d / "opt_state.npz", **{f"leaf_{i:05d}": np.asarray(x) for i, x in enumerate(leaves)})
        (d / "trainer.json").write_text(json.dumps(
            {"step": self.step, "lr_factor": self.lr_factor, "n_samples": self._n_samples, "seed": self.seed}))
        state = {o.name: o.state() for o in self.objectives}
        state["__weighting__"] = self.weighting.state()
        (d / "objective_state.json").write_text(json.dumps(state))
        for n, ens in self.ensembles.items():
            s = d / "states" / n
            s.mkdir(exist_ok=True)
            save_tree(s / "eta.npz", ens.params_eta)
            c = self.configs[n]
            cfg = {"positions": c.positions, "box": c.box}
            if c.velocities is not None:
                cfg["velocities"] = c.velocities
            np.savez(s / "last_config.npz", **cfg)
            (s / "meta.json").write_text(json.dumps(ens.metadata, default=str))
        return d

    def load_checkpoint(self, directory, params_template):
        """Restore parameters, optimiser state and trainer counters, and resample every state point at its stored
        sampling parameters from its stored configuration (so offsets and references stay valid).
        Returns ``(params, opt_state)``."""
        d = Path(directory)
        params = jax.tree_util.tree_map(jnp.asarray, load_tree(d / "params.npz"))
        template = self.optimizer.init(params_template)
        treedef = jax.tree_util.tree_structure(template)
        with np.load(d / "opt_state.npz") as f:
            leaves = [jnp.asarray(f[k]) for k in sorted(f.files)]
        opt_state = jax.tree_util.tree_unflatten(treedef, leaves)
        meta = json.loads((d / "trainer.json").read_text())
        self.step, self.lr_factor, self._n_samples = meta["step"], meta["lr_factor"], meta["n_samples"]
        states = json.loads((d / "objective_state.json").read_text())
        for o in self.objectives:
            o.load_state(states.get(o.name, {}))
        self.weighting.load_state(states.get("__weighting__", {}))
        for n in self.statepoints:
            s = d / "states" / n
            if not s.exists():
                continue
            with np.load(s / "last_config.npz") as f:
                self.configs[n] = Configuration(f["positions"], f["box"], f.get("velocities"))
            eta = jax.tree_util.tree_map(jnp.asarray, load_tree(s / "eta.npz"))
            self.resample(eta, [n])  # "reset" state points start again from their initial configuration
        return params, opt_state
