"""A CG model: a sum of named terms (design section 7).

``params[term][name]`` holds each term's parameters (knot values of a table, the values of a prior), so
parameters can be frozen per term. :func:`save_model` writes ``model.json`` (the terms and their grids, cutoffs and
forms) and ``params.npz``; together they rebuild the model without the training configuration.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
from m3md.bonded import exclusion_mask
from m3md.partition import NeighborListBuilder
from m3md.potential import sum_potentials

from ..io.trees import load_tree, save_tree
from ..topology import Topology
from .priors import AnglePrior, BondPrior, PairPrior
from .tables import AngleTable, BondTable, DihedralTable, PairTable

__all__ = ["Model", "load_model", "save_model", "term_from_spec"]

SPEC_VERSION = 1
TERM_CLASSES = {
    cls.__name__: cls for cls in (PairTable, BondTable, AngleTable, DihedralTable, PairPrior, BondPrior, AnglePrior)
}


def term_from_spec(spec: Mapping):
    """Rebuild a term from its :meth:`spec` dict."""
    spec = dict(spec)
    cls = TERM_CLASSES.get(spec.pop("class", None))
    if cls is None:
        raise ValueError(f"unknown term class in spec {spec}; known: {sorted(TERM_CLASSES)}")
    return cls(**spec)


class Model:
    """Sum of named terms; each term contributes ``params[name]``.

    Args:
        terms: name -> term (``PairTable``, ``BondTable``, ``AngleTable``, ``DihedralTable``, ``PairPrior``,
            ``BondPrior``, ``AnglePrior``). Names must not contain ``/``.
        exclude_bonds: non-bonded (pair) terms skip bead pairs at most this many bonds apart: 1 excludes 1-2
            pairs, 2 also 1-3, 3 also 1-4; 0 excludes nothing. Applied through the neighbour list.
    """

    def __init__(self, terms: Mapping[str, object], *, exclude_bonds: int = 0):
        if not terms:
            raise ValueError("a model needs at least one term")
        for name in terms:
            if not name or "/" in name:
                raise ValueError(f"term names must be non-empty without '/', got {name!r}")
        if exclude_bonds < 0:
            raise ValueError("exclude_bonds must be >= 0")
        self.terms = dict(terms)
        self.exclude_bonds = int(exclude_bonds)

    @property
    def cutoff(self) -> float | None:
        """Largest pair cutoff (nm): the neighbour-list range the model needs; None without pair terms."""
        cuts = [t.r_cut for t in self.terms.values() if t.kind == "pair"]
        return max(cuts) if cuts else None

    @property
    def has_pair_terms(self) -> bool:
        return any(t.kind == "pair" for t in self.terms.values())

    def neighbor_builder(self, topology: Topology, *, skin: float = 0.0, **kwargs) -> NeighborListBuilder | None:
        """m3md neighbour-list builder for the pair terms (cutoff + skin, with the model's exclusions); None
        without pair terms. ``kwargs`` go to :class:`m3md.partition.NeighborListBuilder` (``candidates``,
        ``capacity``, ...)."""
        if not self.has_pair_terms:
            return None
        masks = ()
        if self.exclude_bonds > 0:
            pairs = topology.excluded_pairs(self.exclude_bonds)
            if len(pairs):
                masks = (exclusion_mask(pairs),)
        return NeighborListBuilder(cutoff=self.cutoff, skin=float(skin), extra_masks=masks, **kwargs)

    def init_params(self) -> dict:
        return {name: term.init_params() for name, term in self.terms.items()}

    def trainable_mask(self, params: Mapping) -> dict:
        """Pytree of bools like ``params``: True for the leaves of trainable terms (for ``optax.masked``)."""
        return {name: jax.tree_util.tree_map(lambda _, t=self.terms[name].trainable: t, sub)
                for name, sub in params.items()}

    def stop_untrained(self, params: Mapping) -> dict:
        """``params`` with ``jax.lax.stop_gradient`` on the terms that do not train, so gradients (which the
        optimisers mask anyway) are not computed for them."""
        return {name: sub if self.terms[name].trainable else jax.tree_util.tree_map(jax.lax.stop_gradient, sub)
                for name, sub in params.items()}

    def potential(self, topology: Topology):
        """m3md potential of the whole model for this topology (params = the model's params dict)."""
        return sum_potentials(**{name: term.potential(topology) for name, term in self.terms.items()})

    def spec(self) -> dict:
        return {"diffcg_model": SPEC_VERSION, "exclude_bonds": self.exclude_bonds,
                "terms": {name: term.spec() for name, term in self.terms.items()}}

    @classmethod
    def from_spec(cls, spec: Mapping) -> Model:
        version = spec.get("diffcg_model")
        if version != SPEC_VERSION:
            raise ValueError(f"unsupported model spec version {version!r} (this DiffCG reads {SPEC_VERSION})")
        terms = {name: term_from_spec(t) for name, t in spec["terms"].items()}
        return cls(terms, exclude_bonds=int(spec.get("exclude_bonds", 0)))

    def __repr__(self) -> str:
        inner = ", ".join(f"{name}={term!r}" for name, term in self.terms.items())
        return f"Model({inner}, exclude_bonds={self.exclude_bonds})"


def save_model(directory: str | Path, model: Model, params: Mapping) -> Path:
    """Write ``model.json`` and ``params.npz`` into ``directory`` (created if needed)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    missing = set(model.terms) - set(params)
    if missing:
        raise ValueError(f"params lack terms {sorted(missing)}")
    (d / "model.json").write_text(json.dumps(model.spec(), indent=2) + "\n")
    save_tree(d / "params.npz", {name: params[name] for name in model.terms})
    return d


def load_model(directory: str | Path) -> tuple[Model, dict]:
    """Read a model written by :func:`save_model`; parameters come back as JAX arrays."""
    d = Path(directory)
    model = Model.from_spec(json.loads((d / "model.json").read_text()))
    params = jax.tree_util.tree_map(jnp.asarray, load_tree(d / "params.npz"))
    return model, params
