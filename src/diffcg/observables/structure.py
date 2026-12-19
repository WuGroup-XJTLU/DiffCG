"""Structural observables of one frame (design section 8): RDF by type pair, and bond, angle and dihedral
distributions by bonded type.

Each observable is built once from a :class:`~diffcg.topology.Topology` (static index lists, NumPy) and then
called on ``positions [N, 3]`` and an orthorhombic ``box [3]`` (nm), or with :meth:`batch` on ``[F, N, 3]`` and
``[F, 3]``. Results are JAX arrays ``[rows, nbins]``; rows follow ``names``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from ..topology import Topology, pair_name
from .histograms import Grid, gaussian_histogram

__all__ = [
    "RDF",
    "AngleDistribution",
    "BondDistribution",
    "DihedralDistribution",
    "bond_angles",
    "bond_lengths",
    "dihedral_angles",
    "minimum_image",
]


def minimum_image(d, box):
    """Minimum-image displacement in an orthorhombic box."""
    return d - box * jnp.round(d / box)


def _norm(v):
    s2 = jnp.sum(v * v, axis=-1)
    ok = s2 > 0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, s2, 1.0)), 0.0)


def _chain_vectors(pos, box, idx):
    return [minimum_image(pos[idx[:, m + 1]] - pos[idx[:, m]], box) for m in range(idx.shape[1] - 1)]


def bond_lengths(pos, box, bonds):
    (b,) = _chain_vectors(pos, box, bonds)
    return _norm(b)


def bond_angles(pos, box, angles):
    """Angles at the middle bead, radians in ``[0, pi]`` (same definition as ``m3md.bond_angles``)."""
    b1, b2 = _chain_vectors(pos, box, angles)
    u, v = -b1, b2
    return jnp.arctan2(_norm(jnp.cross(u, v)), jnp.sum(u * v, axis=-1))


def dihedral_angles(pos, box, dihedrals):
    """Proper dihedrals, radians in ``(-pi, pi]``, IUPAC convention (same as ``m3md.dihedral_angles``)."""
    b1, b2, b3 = _chain_vectors(pos, box, dihedrals)
    n2 = jnp.cross(b2, b3)
    return jnp.arctan2(_norm(b2) * jnp.sum(b1 * n2, axis=-1), jnp.sum(jnp.cross(b1, b2) * n2, axis=-1))


class _FrameObservable:
    names: tuple[str, ...]
    grid: Grid

    def __call__(self, positions, box):
        raise NotImplementedError

    def batch(self, positions, boxes):
        """``[F, rows, nbins]`` for frames ``[F, N, 3]`` and boxes ``[F, 3]`` (one frame at a time).

        The map is jitted once per observable, so repeated calls with the same shapes do not recompile."""
        fn = self.__dict__.get("_batch_fn")
        if fn is None:
            fn = self._batch_fn = jax.jit(lambda p, b: jax.lax.map(lambda a: self(a[0], a[1]), (p, b)))
        return fn(jnp.asarray(positions), jnp.asarray(boxes))

    @property
    def centres(self) -> np.ndarray:
        return self.grid.centres


class RDF(_FrameObservable):
    """Radial distribution functions ``g_ab(r)`` by type pair, smoothed with chemtrain's kernel.

    Args:
        topology: bead types, molecules and bonds.
        r_cut, nbins, r_start: the grid (bin width ``(r_cut - r_start) / nbins``, as chemtrain).
        pairs: type pairs (``"A-B"``); default all pairs.
        selection: ``"all"`` pairs, ``"inter"``-molecular or ``"intra"``-molecular pairs only.
        exclude_bonds: also drop pairs at most this many bonds apart (1-2, 1-3, ... exclusions); 0 = none.
        norm: ``"density"`` divides by ``N_a N_b / V`` times the shell volume (chemtrain ``init_rdf``, used by the
            DiffCG-water targets; a single-type RDF then tends to ``(N - 1) / N``); ``"pairs"`` divides by the
            number of counted pairs over ``V`` (DiffCG v0.1 inter-molecular RDF; tends to 1).
        chunk: pairs evaluated per step (memory bound).
    """

    def __init__(
        self,
        topology: Topology,
        *,
        r_cut: float,
        nbins: int,
        r_start: float = 0.0,
        pairs: Sequence[str] | None = None,
        selection: Literal["all", "inter", "intra"] = "all",
        exclude_bonds: int = 0,
        norm: Literal["density", "pairs"] = "density",
        sigma: float | None = None,
        chunk: int = 1 << 16,
    ):
        if selection not in ("all", "inter", "intra"):
            raise ValueError(f"unknown selection {selection!r}")
        if norm not in ("density", "pairs"):
            raise ValueError(f"unknown norm {norm!r}")
        self.grid = Grid(float(r_start), float(r_cut), int(nbins))
        self.sigma, self.selection, self.norm = sigma, selection, norm
        t = topology.type_names
        all_pairs = [pair_name(t[a], t[b]) for a in range(len(t)) for b in range(a, len(t))]
        self.names = tuple(all_pairs if pairs is None else (pair_name(*p.split("-")) for p in pairs))
        if set(self.names) - set(all_pairs):
            raise ValueError(f"pairs {sorted(set(self.names) - set(all_pairs))} are not pairs of types {t}")
        index = {name: k for k, name in enumerate(self.names)}
        table = np.array([[index.get(pair_name(a, b), -1) for b in t] for a in t], np.int32).reshape(len(t), len(t))

        n = topology.n_particles
        i, j = np.triu_indices(n, k=1)
        types = topology.types
        row = table[types[i], types[j]]
        keep = row >= 0
        same = topology.molecules[i] == topology.molecules[j]
        if selection == "inter":
            keep &= ~same
        elif selection == "intra":
            keep &= same
        if exclude_bonds > 0:
            ex = topology.excluded_pairs(exclude_bonds).astype(np.int64)
            keep[_pair_positions(ex[:, 0], ex[:, 1], n)] = False
        i, j, row = i[keep], j[keep], row[keep]
        if len(i) == 0:
            raise ValueError("no bead pairs match the RDF selection")

        counts = np.bincount(types, minlength=len(t)).astype(np.float64)
        scale = np.zeros(len(self.names))
        for name, k in index.items():
            a, b = (t.index(s) for s in name.split("-"))
            if norm == "density":
                scale[k] = (2.0 if a == b else 1.0) / (counts[a] * counts[b])
            else:
                m = np.count_nonzero(row == k)
                scale[k] = 1.0 / m if m else 0.0
        self.n_pairs = np.bincount(row, minlength=len(self.names))
        e = self.grid.edges
        self._scale = scale[:, None] / (4.0 / 3.0 * np.pi * (e[1:] ** 3 - e[:-1] ** 3))[None, :]

        c = int(min(chunk, len(i)))
        pad = (-len(i)) % c
        self._i = jnp.asarray(np.r_[i, np.zeros(pad, i.dtype)].reshape(-1, c), jnp.int32)
        self._j = jnp.asarray(np.r_[j, np.zeros(pad, j.dtype)].reshape(-1, c), jnp.int32)
        self._row = jnp.asarray(np.r_[row, -np.ones(pad, np.int32)].reshape(-1, c), jnp.int32)

    def __call__(self, positions, box):
        pos, box = jnp.asarray(positions), jnp.asarray(box)
        P = len(self.names)

        def body(acc, chunk):
            i, j, row = chunk
            r = _norm(minimum_image(pos[j] - pos[i], box))
            return acc + gaussian_histogram(r, self.grid, rows=row, n_rows=P, sigma=self.sigma), None

        acc, _ = jax.lax.scan(body, jnp.zeros((P, self.grid.nbins), pos.dtype), (self._i, self._j, self._row))
        return acc * jnp.prod(box) * jnp.asarray(self._scale, pos.dtype)


def _pair_positions(a, b, n):
    """Positions of the pairs ``(a, b)`` in ``np.triu_indices(n, 1)`` order."""
    i, j = np.minimum(a, b), np.maximum(a, b)
    return i * n - i * (i + 1) // 2 + (j - i - 1)


class _BondedDistribution(_FrameObservable):
    """Distribution of a bonded coordinate by bonded type, normalised to unit integral (trapezoid rule over the
    bin centres, as DiffCG v0.1 and its targets)."""

    kind = ""

    def __init__(self, topology: Topology, grid: Grid, types: Sequence[str] | None, sigma: float | None):
        all_names = getattr(topology, self.kind + "_type_names")
        self.names = tuple(all_names if types is None else (str(t) for t in types))
        missing = set(self.names) - set(all_names)
        if missing:
            raise ValueError(f"{self.kind} types {sorted(missing)} are not in the topology ({all_names})")
        index = {name: k for k, name in enumerate(self.names)}
        rows = np.array([index.get(name, -1) for name in all_names], np.int32)[getattr(topology, self.kind + "_types")]
        keep = rows >= 0
        if not keep.any():
            raise ValueError(f"the topology has no {self.kind}s of types {self.names}")
        self.grid, self.sigma = grid, sigma
        self._idx = jnp.asarray(getattr(topology, self.kind + "s")[keep], jnp.int32)
        self._rows = jnp.asarray(rows[keep], jnp.int32)

    def _coordinate(self, pos, box):
        raise NotImplementedError

    def values(self, positions, box):
        """The coordinate of every selected term ``[M]`` (nm or rad)."""
        return self._coordinate(jnp.asarray(positions), jnp.asarray(box))

    def __call__(self, positions, box):
        x = self.values(positions, box)
        h = gaussian_histogram(x, self.grid, rows=self._rows, n_rows=len(self.names), sigma=self.sigma)
        c = jnp.asarray(self.grid.centres, h.dtype)
        integral = jnp.trapezoid(h, c, axis=-1)
        if self.grid.periodic:  # close the loop: the last and first centres are one bin apart
            integral = integral + 0.5 * (h[:, -1] + h[:, 0]) * self.grid.width
        return h / jnp.where(jnp.abs(integral) < 1e-30, 1.0, integral)[:, None]


class BondDistribution(_BondedDistribution):
    """Bond-length distribution ``P(r)`` per bond type on ``[r_min, r_max]`` (nm)."""

    kind = "bond"

    def __init__(self, topology, *, r_max: float, nbins: int, r_min: float = 0.0, types=None, sigma=None):
        super().__init__(topology, Grid(float(r_min), float(r_max), int(nbins)), types, sigma)

    def _coordinate(self, pos, box):
        return bond_lengths(pos, box, self._idx)


class AngleDistribution(_BondedDistribution):
    """Bond-angle distribution ``P(theta)`` per angle type on ``[0, pi]`` (radians)."""

    kind = "angle"

    def __init__(self, topology, *, nbins: int, types=None, sigma=None):
        super().__init__(topology, Grid(0.0, float(np.pi), int(nbins)), types, sigma)

    def _coordinate(self, pos, box):
        return bond_angles(pos, box, self._idx)


class DihedralDistribution(_BondedDistribution):
    """Dihedral distribution ``P(phi)`` per dihedral type on the periodic grid ``[-pi, pi)`` (IUPAC)."""

    kind = "dihedral"

    def __init__(self, topology, *, nbins: int, types=None, sigma=None):
        super().__init__(topology, Grid(-float(np.pi), float(np.pi), int(nbins), periodic=True), types, sigma)

    def _coordinate(self, pos, box):
        return dihedral_angles(pos, box, self._idx)
