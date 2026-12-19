"""Tabulated interaction terms (design section 7).

A table term holds one :class:`~diffcg.models.splines.CubicSpline` grid and, as parameters, one vector of knot
values per type pair (or bonded type), keyed by name: ``params = {"A-A": y, "A-B": y, ...}``. The term turns
into an m3md potential, so energies, forces and virials come from m3md (pair kernels over the neighbour list,
fixed-term kernels over the topology's bonds, angles and dihedrals).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from m3md.bonded import angle_potential, bond_potential, dihedral_potential
from m3md.potential import pair_potential

from ..topology import Topology, pair_name
from .splines import CubicSpline

__all__ = ["AngleTable", "BondTable", "DihedralTable", "PairTable", "smooth_switch"]


def check_type_names(term, topology: Topology | None) -> None:
    """Pair terms index types by m3md species, so their type names must be the topology's, in order."""
    if topology is not None and tuple(term.type_names) != tuple(topology.type_names):
        raise ValueError(f"{type(term).__name__} has types {term.type_names}, the topology {topology.type_names}")


def smooth_switch(r, r_on: float, r_cut: float):
    """C1 switching factor: 1 below ``r_on``, 0 above ``r_cut``, and
    ``(rc² - r²)² (rc² + 2r² - 3ron²) / (rc² - ron²)³`` in between (HOOMD/XPLOR form, as in DiffCG v0.1)."""
    if r_on >= r_cut:  # no switching region: a plain cut (the formula below would divide by zero)
        return jnp.where(r < r_cut, 1.0, 0.0)
    rc2, ro2 = r_cut * r_cut, r_on * r_on
    r2 = jnp.clip(r, r_on, r_cut) ** 2  # evaluate the polynomial only inside [r_on, r_cut]: finite gradients
    inner = (rc2 - r2) ** 2 * (rc2 + 2.0 * r2 - 3.0 * ro2) / (rc2 - ro2) ** 3
    return jnp.where(r < r_on, 1.0, jnp.where(r < r_cut, inner, 0.0))


class _Table:
    """Knot grid plus one knot-value vector per name in ``self.names``."""

    spline: CubicSpline
    names: tuple[str, ...]
    trainable: bool = True

    @property
    def knots(self) -> np.ndarray:
        return self.spline.knots

    def init_params(self, value: float = 0.0) -> dict[str, jnp.ndarray]:
        """Knot values for every tabulated name, all equal to ``value``."""
        return {name: jnp.full(self.spline.n_knots, value) for name in self.names}

    def stack(self, params) -> jnp.ndarray:
        """``[P, K]`` knot values in the order of ``names``."""
        return jnp.stack([jnp.asarray(params[name]) for name in self.names])


class PairTable(_Table):
    """Non-bonded pair potential tabulated on ``n_knots`` uniform knots in ``[r_min, r_cut]``.

    The energy of a pair of types ``(a, b)`` at distance ``r`` is ``spline(y_ab, r) * smooth_switch(r)``: zero
    beyond ``r_cut``, and linear extrapolation below ``r_min`` (a repulsive prior should control the core).
    Type pairs not listed in ``pairs`` do not interact through this term.

    Args:
        type_names: bead type names of the system, in the order of the m3md ``species`` indices.
        r_min, r_cut: first and last knot (nm).
        n_knots: number of knots.
        r_on: start of the switching region; ``r_on = r_cut`` disables it (the table must then go to zero at
            ``r_cut`` by itself).
        pairs: names of the tabulated type pairs (``"A-B"``); default all pairs.
        bc: spline boundary condition.
        trainable: whether training updates this term.
    """

    kind = "pair"

    def __init__(
        self,
        type_names: Sequence[str],
        *,
        r_min: float,
        r_cut: float,
        n_knots: int,
        r_on: float | None = None,
        pairs: Sequence[str] | None = None,
        bc: str = "not-a-knot",
        trainable: bool = True,
    ):
        self.type_names = tuple(str(t) for t in type_names)
        self.trainable = bool(trainable)
        self.n_knots, self.bc = int(n_knots), bc
        if not 0.0 <= r_min < r_cut:
            raise ValueError("need 0 <= r_min < r_cut")
        self.r_min, self.r_cut = float(r_min), float(r_cut)
        self.r_on = self.r_cut if r_on is None else float(r_on)
        if not self.r_min <= self.r_on <= self.r_cut:
            raise ValueError("need r_min <= r_on <= r_cut")
        self.spline = CubicSpline(np.linspace(self.r_min, self.r_cut, n_knots), bc=bc)
        t = self.type_names
        all_pairs = [pair_name(t[a], t[b]) for a in range(len(t)) for b in range(a, len(t))]
        if pairs is None:
            self.pair_names = tuple(all_pairs)
        else:
            self.pair_names = tuple(pair_name(*p.split("-")) for p in pairs)
            unknown = set(self.pair_names) - set(all_pairs)
            if unknown:
                raise ValueError(f"pairs {sorted(unknown)} are not pairs of types {t}")
        index = {name: k for k, name in enumerate(self.pair_names)}
        n = len(t)
        table = np.full((n, n), -1, np.int32)  # species pair -> row of the stacked knot values, -1 = no term
        for a in range(n):
            for b in range(n):
                table[a, b] = index.get(pair_name(t[a], t[b]), -1)
        self._table = table

    @property
    def names(self) -> tuple[str, ...]:
        return self.pair_names

    def pair_energy(self, params, r, species_i, species_j):
        """Energy of pairs at distances ``r`` between beads of species ``species_i``, ``species_j``."""
        row = jnp.asarray(self._table)[species_i, species_j]
        return self._energy(self.stack(params), row, r)

    def _energy(self, Y, row, r):
        e = self.spline.rows(Y, jnp.maximum(row, 0), r) * smooth_switch(r, self.r_on, self.r_cut)
        return jnp.where((row >= 0) & (r < self.r_cut), e, 0.0)

    def spec(self) -> dict:
        return {"class": "PairTable", "type_names": list(self.type_names), "r_min": self.r_min,
                "r_cut": self.r_cut, "r_on": self.r_on, "n_knots": self.n_knots, "pairs": list(self.pair_names),
                "bc": self.bc, "trainable": self.trainable}

    def potential(self, topology: Topology | None = None):
        """m3md potential of this term (params = the dict of knot values).

        With a topology, its bead type names must be ``type_names`` (m3md species index both).
        """
        check_type_names(self, topology)
        table = jnp.asarray(self._table)

        def resolve(params, si, sj):
            return self.stack(params), table[si, sj]

        def kernel(r2, edge_params):
            Y, row = edge_params
            return self._energy(Y, row, jnp.sqrt(r2))

        return pair_potential(kernel, resolve)

    def __repr__(self) -> str:
        return (
            f"PairTable(pairs={self.pair_names}, r=[{self.r_min}, {self.r_cut}], r_on={self.r_on}, "
            f"K={self.spline.n_knots})"
        )


class _BondedTable(_Table):
    """Shared code of the bond, angle and dihedral tables."""

    kind: str  # "bond", "angle" or "dihedral": selects the topology lists
    _factory = None

    def __init__(self, type_names: Sequence[str], spline: CubicSpline, trainable: bool = True):
        self.trainable = bool(trainable)
        self.names = tuple(str(t) for t in type_names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError(f"need distinct {self.kind} type names, got {self.names}")
        self.spline = spline

    @property
    def type_names(self) -> tuple[str, ...]:
        return self.names

    def energy(self, params, x, rows):
        """Energy of terms with coordinate ``x`` whose types are ``rows`` (indices into ``type_names``)."""
        return self.spline.rows(self.stack(params), rows, x)

    def terms(self, topology: Topology) -> tuple[np.ndarray, np.ndarray]:
        """The topology's terms of the tabulated types and their rows in ``type_names``."""
        idx = getattr(topology, self.kind + "s")
        names = getattr(topology, self.kind + "_type_names")
        missing = set(self.names) - set(names)
        if missing:
            raise ValueError(f"{self.kind} types {sorted(missing)} are not in the topology ({names})")
        index = {name: k for k, name in enumerate(self.names)}
        row_of_type = np.array([index.get(name, -1) for name in names], np.int32)
        rows = row_of_type[getattr(topology, self.kind + "_types")]
        keep = rows >= 0
        return idx[keep], rows[keep]

    def _coordinate(self, x):
        return x

    def potential(self, topology: Topology):
        """m3md potential of this term over the topology's terms (params = the dict of knot values)."""
        idx, rows = self.terms(topology)
        if len(idx) == 0:
            raise ValueError(f"the topology has no {self.kind}s of types {self.names}")

        def resolve(params, types):
            return self.stack(params), types

        def kernel(x, term_params):
            Y, r = term_params
            return self.spline.rows(Y, r, self._coordinate(x))

        return type(self)._factory(idx, kernel, resolve, types=rows)


class BondTable(_BondedTable):
    """Bond potential tabulated in the bond length ``r`` (nm) on ``n_knots`` uniform knots in
    ``[r_min, r_max]``, continued linearly outside (a prior should keep bonds in range).

    Args:
        type_names: tabulated bond type names (``Topology.bond_type_names``); bonds of other types are left out.
    """

    kind = "bond"
    _factory = staticmethod(bond_potential)

    def __init__(self, type_names: Sequence[str], *, r_min: float, r_max: float, n_knots: int,
                 bc: str = "not-a-knot", trainable: bool = True):
        if not 0.0 <= r_min < r_max:
            raise ValueError("need 0 <= r_min < r_max")
        super().__init__(type_names, CubicSpline(np.linspace(r_min, r_max, n_knots), bc=bc), trainable)

    def spec(self) -> dict:
        k = self.knots
        return {"class": "BondTable", "type_names": list(self.names), "r_min": float(k[0]), "r_max": float(k[-1]),
                "n_knots": self.spline.n_knots, "bc": self.spline.bc, "trainable": self.trainable}

    def _coordinate(self, r2):  # m3md bond kernels receive squared lengths
        return jnp.sqrt(r2)

    def __repr__(self) -> str:
        k = self.knots
        return f"BondTable(types={self.names}, r=[{k[0]}, {k[-1]}], K={self.spline.n_knots})"


class AngleTable(_BondedTable):
    """Angle potential tabulated in the bond angle ``theta`` (radians) on ``n_knots`` uniform knots in
    ``[theta_min, theta_max]`` (default ``[0, pi]``), continued linearly outside."""

    kind = "angle"
    _factory = staticmethod(angle_potential)

    def __init__(self, type_names: Sequence[str], *, n_knots: int, theta_min: float = 0.0,
                 theta_max: float = np.pi, bc: str = "not-a-knot", trainable: bool = True):
        if not 0.0 <= theta_min < theta_max <= np.pi:
            raise ValueError("need 0 <= theta_min < theta_max <= pi")
        super().__init__(type_names, CubicSpline(np.linspace(theta_min, theta_max, n_knots), bc=bc), trainable)

    def spec(self) -> dict:
        k = self.knots
        return {"class": "AngleTable", "type_names": list(self.names), "n_knots": self.spline.n_knots,
                "theta_min": float(k[0]), "theta_max": float(k[-1]), "bc": self.spline.bc,
                "trainable": self.trainable}

    def __repr__(self) -> str:
        k = self.knots
        return f"AngleTable(types={self.names}, theta=[{k[0]:.4g}, {k[-1]:.4g}], K={self.spline.n_knots})"


class DihedralTable(_BondedTable):
    """Proper dihedral potential, a periodic spline in ``phi`` (radians, IUPAC convention, 0 = cis) on
    ``n_knots`` uniform knots ``-pi + 2 pi k / n_knots``."""

    kind = "dihedral"
    _factory = staticmethod(dihedral_potential)

    def __init__(self, type_names: Sequence[str], *, n_knots: int, trainable: bool = True):
        knots = -np.pi + 2.0 * np.pi * np.arange(n_knots) / n_knots
        super().__init__(type_names, CubicSpline(knots, bc="periodic", period=2.0 * np.pi), trainable)

    def spec(self) -> dict:
        return {"class": "DihedralTable", "type_names": list(self.names), "n_knots": self.spline.n_knots,
                "trainable": self.trainable}

    def __repr__(self) -> str:
        return f"DihedralTable(types={self.names}, K={self.spline.n_knots}, periodic)"
