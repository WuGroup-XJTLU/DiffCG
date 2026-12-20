"""Analytic prior terms (design section 7): pair repulsions and bonded springs.

Priors usually stay fixed (``trainable=False``) and control regions the tables cannot: the core below a pair
table's first knot, bonds and angles outside their tables. Their parameters still live in the params dict
(``params[term][name] = {"sigma": ..., "epsilon": ...}``), so a prior can be trained when wanted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import jax.numpy as jnp
import numpy as np
from m3md.bonded import angle_potential, bond_potential
from m3md.potential import pair_potential

from ..topology import Topology, pair_name
from .gather import take
from .tables import _BondedTable, check_type_names, smooth_switch

__all__ = ["AnglePrior", "BondPrior", "PairPrior"]

WCA_RANGE = 2.0 ** (1.0 / 6.0)


# Pair forms: energy(r, p) with p a dict of per-edge parameter arrays.
# "rn" and "soft" are ported from DiffCG v0.1 diffcg/energy.py (generic_repulsion, soft).
def _lj(r, p):
    sr6 = (p["sigma"] / r) ** 6
    return 4.0 * p["epsilon"] * (sr6 * sr6 - sr6)


def _wca(r, p):
    e = _lj(r, p) + p["epsilon"]
    return jnp.where(r < WCA_RANGE * p["sigma"], e, 0.0)


def _soft(r, p, r_cut):  # LAMMPS pair_style soft: A (1 + cos(pi r / r_cut))
    return p["A"] * (1.0 + jnp.cos(jnp.pi * r / r_cut))


PAIR_FORMS = {"lj": ("sigma", "epsilon"), "wca": ("sigma", "epsilon"), "rn": ("sigma", "epsilon"), "soft": ("A",)}


class PairPrior:
    """Analytic non-bonded pair term.

    Forms (r in nm, energies in kJ/mol):

    - ``"lj"``: ``4 eps [(sigma/r)^12 - (sigma/r)^6]``
    - ``"wca"``: LJ shifted up by ``eps`` and cut at ``2^(1/6) sigma``
    - ``"rn"``: ``eps (sigma/r)^n`` with a fixed exponent ``n`` (default 12)
    - ``"soft"``: ``A (1 + cos(pi r / r_cut))``

    ``lj`` and ``rn`` are multiplied by :func:`smooth_switch` between ``r_on`` and ``r_cut``. Parameter values are
    scalars (the same for every pair) or dicts keyed by pair name. Type pairs not in ``pairs`` do not interact.
    """

    kind = "pair"

    def __init__(
        self,
        type_names: Sequence[str],
        *,
        form: str,
        r_cut: float,
        r_on: float | None = None,
        pairs: Sequence[str] | None = None,
        n: float = 12.0,
        trainable: bool = False,
        **values,
    ):
        if form not in PAIR_FORMS:
            raise ValueError(f"unknown pair prior {form!r}; forms: {sorted(PAIR_FORMS)}")
        self.form, self.n, self.trainable = form, float(n), bool(trainable)
        self.type_names = tuple(str(t) for t in type_names)
        self.r_cut = float(r_cut)
        self.r_on = self.r_cut if r_on is None else float(r_on)
        if not 0.0 < self.r_on <= self.r_cut:
            raise ValueError("need 0 < r_on <= r_cut")
        t = self.type_names
        all_pairs = [pair_name(t[a], t[b]) for a in range(len(t)) for b in range(a, len(t))]
        self.pair_names = tuple(all_pairs if pairs is None else (pair_name(*q.split("-")) for q in pairs))
        if set(self.pair_names) - set(all_pairs):
            raise ValueError(f"pairs {sorted(set(self.pair_names) - set(all_pairs))} are not pairs of types {t}")
        keys = PAIR_FORMS[form]
        if set(values) != set(keys):
            raise ValueError(f"form {form!r} needs values for {keys}, got {sorted(values)}")
        self.values = {}
        for name in self.pair_names:
            self.values[name] = {
                k: float(v[name]) if isinstance(v, Mapping) else float(v) for k, v in values.items()
            }
        if form == "wca":
            reach = WCA_RANGE * max(v["sigma"] for v in self.values.values())
            if reach > self.r_cut + 1e-12:
                raise ValueError(f"WCA reaches {reach:.4g} nm, beyond r_cut = {self.r_cut}")
        index = {name: k for k, name in enumerate(self.pair_names)}
        self._table = np.array([[index.get(pair_name(a, b), -1) for b in t] for a in t], np.int32).reshape(
            len(t), len(t)
        )

    @property
    def names(self) -> tuple[str, ...]:
        return self.pair_names

    def init_params(self) -> dict:
        return {name: {k: jnp.asarray(v) for k, v in vals.items()} for name, vals in self.values.items()}

    def _energy(self, P, row, r):
        p = {k: take(v, jnp.maximum(row, 0)) for k, v in P.items()}
        if self.form == "lj":
            e = _lj(r, p) * smooth_switch(r, self.r_on, self.r_cut)
        elif self.form == "rn":
            e = p["epsilon"] * (p["sigma"] / r) ** self.n * smooth_switch(r, self.r_on, self.r_cut)
        elif self.form == "wca":
            e = _wca(r, p)
        else:
            e = _soft(r, p, self.r_cut)
        return jnp.where((row >= 0) & (r < self.r_cut), e, 0.0)

    def _stack(self, params):
        return {k: jnp.stack([jnp.asarray(params[name][k]) for name in self.pair_names]) for k in PAIR_FORMS[self.form]}

    def pair_energy(self, params, r, species_i, species_j):
        row = jnp.asarray(self._table)[species_i, species_j]
        return self._energy(self._stack(params), row, r)

    def potential(self, topology: Topology | None = None):
        check_type_names(self, topology)
        table = jnp.asarray(self._table)

        def resolve(params, si, sj):
            return self._stack(params), table[si, sj]

        def kernel(r2, edge_params):
            P, row = edge_params
            return self._energy(P, row, jnp.sqrt(r2))

        return pair_potential(kernel, resolve)

    def spec(self) -> dict:
        keys = PAIR_FORMS[self.form]
        return {"class": "PairPrior", "type_names": list(self.type_names), "form": self.form, "r_cut": self.r_cut,
                "r_on": self.r_on, "pairs": list(self.pair_names), "n": self.n, "trainable": self.trainable,
                **{k: {name: v[k] for name, v in self.values.items()} for k in keys}}

    def __repr__(self) -> str:
        return f"PairPrior({self.form}, pairs={self.pair_names}, r_cut={self.r_cut})"


BOND_FORMS = {"harmonic": ("k", "r0"), "fene": ("k", "r0")}
ANGLE_FORMS = {"harmonic": ("k", "theta0"), "cosine": ("k", "theta0")}


class _BondedPrior(_BondedTable):
    """Analytic bonded term; reuses the topology selection of the bonded tables."""

    forms: dict
    _class = ""

    def __init__(self, type_names: Sequence[str], *, form: str, trainable: bool = False, **values):
        if form not in self.forms:
            raise ValueError(f"unknown {self.kind} prior {form!r}; forms: {sorted(self.forms)}")
        self.form, self.trainable = form, bool(trainable)
        self.names = tuple(str(t) for t in type_names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError(f"need distinct {self.kind} type names, got {self.names}")
        keys = self.forms[form]
        if set(values) != set(keys):
            raise ValueError(f"form {form!r} needs values for {keys}, got {sorted(values)}")
        self.values = {
            name: {k: float(v[name]) if isinstance(v, Mapping) else float(v) for k, v in values.items()}
            for name in self.names
        }

    def init_params(self) -> dict:
        return {name: {k: jnp.asarray(v) for k, v in vals.items()} for name, vals in self.values.items()}

    def _stack(self, params):
        return {k: jnp.stack([jnp.asarray(params[name][k]) for name in self.names]) for k in self.forms[self.form]}

    def energy(self, params, x, rows):
        P = self._stack(params)
        return self._kernel(x, {k: take(v, rows) for k, v in P.items()})

    def potential(self, topology: Topology):
        idx, rows = self.terms(topology)
        if len(idx) == 0:
            raise ValueError(f"the topology has no {self.kind}s of types {self.names}")

        def resolve(params, types):
            return {k: take(v, types) for k, v in self._stack(params).items()}

        return type(self)._factory(idx, self._potential_kernel, resolve, types=rows)

    def spec(self) -> dict:
        return {"class": self._class, "type_names": list(self.names), "form": self.form,
                "trainable": self.trainable,
                **{k: {name: v[k] for name, v in self.values.items()} for k in self.forms[self.form]}}

    def __repr__(self) -> str:
        return f"{self._class}({self.form}, types={self.names})"


class BondPrior(_BondedPrior):
    """Bond prior: ``"harmonic"`` ``0.5 k (r - r0)^2`` or ``"fene"`` ``-0.5 k r0^2 ln(1 - (r/r0)^2)``."""

    kind, forms, _class = "bond", BOND_FORMS, "BondPrior"
    _factory = staticmethod(bond_potential)

    def _kernel(self, r, p):
        if self.form == "harmonic":
            return 0.5 * p["k"] * (r - p["r0"]) ** 2
        x = jnp.minimum((r / p["r0"]) ** 2, 1.0 - 1e-7)
        return -0.5 * p["k"] * p["r0"] ** 2 * jnp.log(1.0 - x)

    def _potential_kernel(self, r2, p):  # m3md bond kernels receive squared lengths
        return self._kernel(jnp.sqrt(r2), p)


class AnglePrior(_BondedPrior):
    """Angle prior (radians): ``"harmonic"`` ``0.5 k (theta - theta0)^2`` or ``"cosine"``
    ``0.5 k (cos theta - cos theta0)^2`` (GROMACS angle types 1 and 2)."""

    kind, forms, _class = "angle", ANGLE_FORMS, "AnglePrior"
    _factory = staticmethod(angle_potential)

    def _kernel(self, theta, p):
        if self.form == "harmonic":
            return 0.5 * p["k"] * (theta - p["theta0"]) ** 2
        return 0.5 * p["k"] * (jnp.cos(theta) - jnp.cos(p["theta0"])) ** 2

    def _potential_kernel(self, theta, p):
        return self._kernel(theta, p)
