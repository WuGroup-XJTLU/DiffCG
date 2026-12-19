"""Tabulated interaction terms (design section 7).

A table term holds one :class:`~diffcg.models.splines.CubicSpline` grid and, as parameters, one vector of knot
values per type pair (or bonded type), keyed by name: ``params = {"A-A": y, "A-B": y, ...}``. The term turns
into an m3md potential, so energies, forces and virials come from m3md's pair machinery.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from m3md.potential import pair_potential

from ..topology import pair_name
from .splines import CubicSpline

__all__ = ["PairTable", "smooth_switch"]


def smooth_switch(r, r_on: float, r_cut: float):
    """C1 switching factor: 1 below ``r_on``, 0 above ``r_cut``, and
    ``(rc² - r²)² (rc² + 2r² - 3ron²) / (rc² - ron²)³`` in between (HOOMD/XPLOR form, as in DiffCG v0.1)."""
    rc2, ro2, r2 = r_cut * r_cut, r_on * r_on, r * r
    inner = (rc2 - r2) ** 2 * (rc2 + 2.0 * r2 - 3.0 * ro2) / (rc2 - ro2) ** 3
    return jnp.where(r < r_on, 1.0, jnp.where(r < r_cut, inner, 0.0))


class PairTable:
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
    """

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
    ):
        self.type_names = tuple(type_names)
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
    def knots(self) -> np.ndarray:
        return self.spline.knots

    def init_params(self, value: float = 0.0) -> dict[str, jnp.ndarray]:
        """Knot values for every tabulated pair, all equal to ``value``."""
        return {name: jnp.full(self.spline.n_knots, value) for name in self.pair_names}

    def stack(self, params) -> jnp.ndarray:
        """``[P, K]`` knot values in the order of ``pair_names``."""
        return jnp.stack([jnp.asarray(params[name]) for name in self.pair_names])

    def pair_energy(self, params, r, species_i, species_j):
        """Energy of pairs at distances ``r`` between beads of species ``species_i``, ``species_j``."""
        row = jnp.asarray(self._table)[species_i, species_j]
        return self._energy(self.stack(params), row, r)

    def _energy(self, Y, row, r):
        e = self.spline.rows(Y, jnp.maximum(row, 0), r) * smooth_switch(r, self.r_on, self.r_cut)
        return jnp.where((row >= 0) & (r < self.r_cut), e, 0.0)

    def potential(self):
        """m3md potential of this term (params = the dict of knot values)."""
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
