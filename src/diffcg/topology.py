"""Static description of a CG system: bead types, masses, molecules and bonded interactions (design section 6).

Everything here is NumPy and immutable; it never enters a JAX trace. Tables and other parameters are keyed by
the *names* of types (``"A"``, ``"A-B"``, ``"A-B-A"``), so models stay readable and portable between systems that
number their types differently.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

__all__ = ["Topology", "angles_and_dihedrals", "chain_name", "pair_name"]

_KINDS = {"bonds": 2, "angles": 3, "dihedrals": 4}


def pair_name(a: str, b: str) -> str:
    """Canonical name of an unordered type pair, e.g. ``pair_name("B", "A") == "A-B"``."""
    return "-".join(sorted((a, b)))


def chain_name(names: Sequence[str]) -> str:
    """Canonical name of a bonded chain of types read in either direction, e.g. ``"C-B-A" -> "A-B-C"``."""
    fwd, rev = "-".join(names), "-".join(reversed(names))
    return min(fwd, rev)


def angles_and_dihedrals(bonds: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """All angles ``(i, j, k)`` and proper dihedrals ``(i, j, k, l)`` implied by a bond graph of ``n`` beads.

    Each angle and dihedral appears once (the order is deterministic); three-membered rings give no dihedrals.
    """
    bonds = np.asarray(bonds, dtype=np.int64).reshape(-1, 2)
    nbr: list[list[int]] = [[] for _ in range(n)]
    for i, j in bonds:
        nbr[i].append(int(j))
        nbr[j].append(int(i))
    nbr = [sorted(set(x)) for x in nbr]
    angles = [(a, j, c) for j in range(n) for ia, a in enumerate(nbr[j]) for c in nbr[j][ia + 1:]]
    dihedrals = []
    for j, k in sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in bonds}):
        dihedrals += [(i, j, k, m) for i in nbr[j] if i != k for m in nbr[k] if m not in (j, i)]
    return (np.asarray(angles, np.int32).reshape(-1, 3), np.asarray(dihedrals, np.int32).reshape(-1, 4))


def _as_index_array(x, width: int, name: str) -> np.ndarray:
    a = np.asarray(x if x is not None else np.zeros((0, width)), dtype=np.int64)
    if a.size == 0:
        a = a.reshape(0, width)
    if a.ndim != 2 or a.shape[1] != width:
        raise ValueError(f"{name} must have shape [M, {width}], got {a.shape}")
    return a.astype(np.int32)


@dataclasses.dataclass(frozen=True, eq=False)
class Topology:
    """Bead types, masses, molecule ids and bonded lists of one system (0-based indices).

    Attributes:
        type_names: name of each bead type; ``types`` indexes this tuple.
        types: ``[N]`` bead type index.
        masses: ``[N]`` masses in amu.
        molecules: ``[N]`` molecule id (0-based, consecutive ids are not required).
        bonds, angles, dihedrals: ``[M, 2]``, ``[A, 3]``, ``[D, 4]`` bead indices.
        bond_types, angle_types, dihedral_types: type index of each bonded term.
        bond_type_names, angle_type_names, dihedral_type_names: names those indices refer to.
    """

    type_names: tuple[str, ...]
    types: np.ndarray
    masses: np.ndarray
    molecules: np.ndarray | None = None
    bonds: np.ndarray | None = None
    bond_types: np.ndarray | None = None
    bond_type_names: tuple[str, ...] = ()
    angles: np.ndarray | None = None
    angle_types: np.ndarray | None = None
    angle_type_names: tuple[str, ...] = ()
    dihedrals: np.ndarray | None = None
    dihedral_types: np.ndarray | None = None
    dihedral_type_names: tuple[str, ...] = ()

    def __post_init__(self):
        set_ = lambda k, v: object.__setattr__(self, k, v)
        types = np.asarray(self.types, dtype=np.int32)
        n = types.shape[0]
        if types.ndim != 1:
            raise ValueError(f"types must be 1-D, got shape {types.shape}")
        set_("type_names", tuple(str(t) for t in self.type_names))
        if len(set(self.type_names)) != len(self.type_names):
            raise ValueError(f"duplicate type names: {self.type_names}")
        if n and (types.min() < 0 or types.max() >= len(self.type_names)):
            raise ValueError("types index outside type_names")
        set_("types", types)
        masses = np.broadcast_to(np.asarray(self.masses, dtype=np.float64), (n,)).copy()
        if np.any(masses <= 0):
            raise ValueError("masses must be positive")
        set_("masses", masses)
        mol = np.zeros(n, np.int32) if self.molecules is None else np.asarray(self.molecules, dtype=np.int32)
        if mol.shape != (n,):
            raise ValueError(f"molecules must have shape [{n}], got {mol.shape}")
        set_("molecules", mol)

        for kind, width in _KINDS.items():
            idx = _as_index_array(getattr(self, kind), width, kind)
            if idx.size and (idx.min() < 0 or idx.max() >= n):
                raise ValueError(f"{kind} index outside 0..{n - 1}")
            if np.any(np.diff(np.sort(idx, axis=1), axis=1) == 0):
                raise ValueError(f"{kind} contain a repeated bead")
            tkey = kind[:-1] + "_types"
            names = tuple(str(t) for t in getattr(self, kind[:-1] + "_type_names"))
            t = getattr(self, tkey)
            t = np.zeros(len(idx), np.int32) if t is None else np.asarray(t, dtype=np.int32)
            if t.shape != (len(idx),):
                raise ValueError(f"{tkey} must have shape [{len(idx)}], got {t.shape}")
            if len(idx) and not names:
                names = tuple(str(k + 1) for k in range(int(t.max()) + 1))
            if len(t) and (t.min() < 0 or t.max() >= len(names)):
                raise ValueError(f"{tkey} index outside {kind[:-1]}_type_names")
            set_(kind, idx)
            set_(tkey, t)
            set_(kind[:-1] + "_type_names", names)

    @classmethod
    def from_bonds(cls, type_names: Sequence[str], types, masses, bonds, *, molecules=None, angles: bool = True,
                   dihedrals: bool = True) -> Topology:
        """Topology whose bonded types are named after the bead types (``"A-B"``, ``"A-B-A"``, ...).

        Angles and dihedrals are generated from the bond graph when requested; molecules default to the connected
        components of the bond graph.
        """
        from scipy.sparse.csgraph import connected_components

        type_names = tuple(str(t) for t in type_names)
        types = np.asarray(types, np.int32)
        n = len(types)
        bonds = _as_index_array(bonds, 2, "bonds")
        if molecules is None:
            graph = sp.coo_matrix((np.ones(len(bonds)), (bonds[:, 0], bonds[:, 1])), shape=(n, n))
            molecules = connected_components(graph, directed=False)[1]
        ang, dih = angles_and_dihedrals(bonds, n)
        lists = {"bonds": bonds, "angles": ang if angles else ang[:0], "dihedrals": dih if dihedrals else dih[:0]}
        kw = {}
        for kind, idx in lists.items():
            names = [chain_name([type_names[t] for t in types[row]]) for row in idx]
            unique = tuple(sorted(set(names)))
            kw[kind] = idx
            kw[kind[:-1] + "_types"] = np.array([unique.index(x) for x in names], np.int32)
            kw[kind[:-1] + "_type_names"] = unique
        return cls(type_names=type_names, types=types, masses=masses, molecules=molecules, **kw)

    # ------------------------------------------------------------------ sizes
    @property
    def n_particles(self) -> int:
        return int(self.types.shape[0])

    @property
    def n_types(self) -> int:
        return len(self.type_names)

    @property
    def n_molecules(self) -> int:
        return int(np.unique(self.molecules).size)

    @property
    def total_mass(self) -> float:
        return float(self.masses.sum())

    # ------------------------------------------------------------- type pairs
    @property
    def pair_type_names(self) -> tuple[str, ...]:
        """Names of the unordered type pairs, in the order used by :meth:`pair_type_table`."""
        t = self.type_names
        return tuple(pair_name(t[a], t[b]) for a in range(len(t)) for b in range(a, len(t)))

    def pair_type_table(self) -> np.ndarray:
        """``[T, T]`` symmetric table mapping two bead types to their pair index."""
        n = self.n_types
        table = np.zeros((n, n), np.int32)
        k = 0
        for a in range(n):
            for b in range(a, n):
                table[a, b] = table[b, a] = k
                k += 1
        return table

    # ------------------------------------------------------------- exclusions
    def excluded_pairs(self, max_bonds: int = 3) -> np.ndarray:
        """Bead pairs ``i < j`` at most ``max_bonds`` bonds apart in the bond graph, ``[K, 2]``.

        ``max_bonds`` = 1, 2, 3 gives the usual 1-2, 1-3 and 1-4 exclusions; 0 gives none.
        """
        n = self.n_particles
        if max_bonds <= 0 or len(self.bonds) == 0:
            return np.zeros((0, 2), np.int32)
        i, j = self.bonds[:, 0], self.bonds[:, 1]
        adj = sp.coo_matrix((np.ones(2 * len(i), np.int32), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        adj.data[:] = 1
        reach = adj.copy()
        step = adj.copy()
        for _ in range(max_bonds - 1):
            step = step @ adj
            step.data[:] = 1
            reach = reach + step
        upper = sp.triu(reach, k=1).tocoo()
        pairs = np.stack([upper.row, upper.col], axis=1).astype(np.int32)
        return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]

    # ------------------------------------------------------- periodic images
    def make_whole(self, positions: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Unwrap bonded molecules so no bond crosses the periodic boundary (orthogonal box).

        Walks each connected component of the bond graph breadth-first and places every bead at the minimum
        image of the bead it was reached from. Needs every bond shorter than half the box. Beads without bonds
        are returned unchanged.
        """
        from scipy.sparse.csgraph import breadth_first_order, connected_components

        x = np.array(positions, dtype=float, copy=True)
        box = np.asarray(box, dtype=float)
        if len(self.bonds) == 0:
            return x
        n = self.n_particles
        i, j = self.bonds[:, 0], self.bonds[:, 1]
        graph = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
        n_comp, label = connected_components(graph, directed=False)
        sizes = np.bincount(label, minlength=n_comp)
        for c in np.flatnonzero(sizes > 1):
            root = int(np.flatnonzero(label == c)[0])
            order, parent = breadth_first_order(graph, root, directed=False, return_predecessors=True)
            for k in order[1:]:
                d = x[k] - x[parent[k]]
                x[k] = x[parent[k]] + d - box * np.round(d / box)
        return x

    # -------------------------------------------------------------- utilities
    def select_types(self, names: Sequence[str]) -> np.ndarray:
        """Indices of the beads whose type name is in ``names``."""
        wanted = [self.type_names.index(n) for n in names]
        return np.flatnonzero(np.isin(self.types, wanted))

    def __repr__(self) -> str:
        return (
            f"Topology(N={self.n_particles}, types={self.type_names}, molecules={self.n_molecules}, "
            f"bonds={len(self.bonds)}, angles={len(self.angles)}, dihedrals={len(self.dihedrals)})"
        )
