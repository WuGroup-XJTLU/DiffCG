"""Linear, non-overlapping AA -> CG maps: bead positions, mapped forces and the CG topology.

Each atom belongs to at most one bead. A bead's position is ``R_I = sum_i c_i r_i`` over its atoms with weights
``c_i`` summing to one (mass weights: centre of mass; equal weights: centre of geometry). The mapped force is the
sum of the forces on the bead's atoms, the force map that is consistent with such a position map (Noid et al.,
J. Chem. Phys. 128, 244114 (2008)): its expectation is the mean force on the CG coordinates, which force
matching fits.

Atoms of one bead are first placed at the minimum image of the bead's first atom, so a bead must be smaller than
half the box. Atoms left out of every bead (``atom_bead = -1``) carry neither position nor force into the CG
model; constrained and virtual-site forces must be handled when the AA forces are written (record how in the
reference manifest).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from ..topology import Topology

__all__ = ["Mapping", "groups_by_molecule", "mapping_from_groups"]


@dataclasses.dataclass(frozen=True, eq=False)
class Mapping:
    """A linear map from ``n_atoms`` atoms to the beads of ``topology``.

    Attributes:
        atom_bead: ``[n_atoms]`` bead of each atom, ``-1`` for atoms that are not mapped.
        weights: ``[n_atoms]`` position weights ``c_i``; they sum to one over the atoms of each bead.
        topology: the CG topology.
    """

    atom_bead: np.ndarray
    weights: np.ndarray
    topology: Topology

    def __post_init__(self):
        a = np.asarray(self.atom_bead, np.int64)
        w = np.asarray(self.weights, float)
        n = self.topology.n_particles
        if a.ndim != 1 or w.shape != a.shape:
            raise ValueError("atom_bead and weights must be 1-D arrays of the same length")
        if a.max(initial=-1) >= n or a.min(initial=0) < -1:
            raise ValueError(f"atom_bead must lie in -1..{n - 1}")
        if np.any(np.bincount(a[a >= 0], minlength=n) == 0):
            raise ValueError("every bead needs at least one atom")
        if np.any(w[a < 0] != 0):
            raise ValueError("unmapped atoms must have zero weight")
        sums = np.bincount(a[a >= 0], weights=w[a >= 0], minlength=n)
        if not np.allclose(sums, 1.0):
            raise ValueError("position weights must sum to one per bead")
        object.__setattr__(self, "atom_bead", a.astype(np.int32))
        object.__setattr__(self, "weights", w)
        mapped = np.flatnonzero(a >= 0)
        # first atom of every bead: the unwrapping reference
        first = np.full(n, -1)
        for i in mapped[::-1]:
            first[a[i]] = i
        object.__setattr__(self, "_mapped", mapped)
        object.__setattr__(self, "_first", first)
        object.__setattr__(self, "_sum", sp.csr_matrix((np.ones(len(mapped)), (a[mapped], mapped)), shape=(n, len(a))))
        object.__setattr__(self, "_avg", sp.csr_matrix((w[mapped], (a[mapped], np.arange(len(mapped)))),
                                                       shape=(n, len(mapped))))

    @property
    def n_atoms(self) -> int:
        return len(self.atom_bead)

    @property
    def n_beads(self) -> int:
        return self.topology.n_particles

    def positions(self, aa_positions, box) -> np.ndarray:
        """Bead positions ``[..., N, 3]`` from atom positions ``[..., n_atoms, 3]`` (nm) in orthogonal boxes
        ``[..., 3]``, wrapped into ``[0, box)``."""
        x = np.asarray(aa_positions, float)
        box = np.asarray(box, float)[..., None, :]
        m, a = self._mapped, self.atom_bead[self._mapped]
        ref = x[..., self._first[a], :]
        d = x[..., m, :] - ref
        d -= box * np.round(d / box)
        return np.mod(_apply(self._avg, ref + d), box)

    def forces(self, aa_forces) -> np.ndarray:
        """Mapped forces ``[..., N, 3]``: the sum of the forces on each bead's atoms."""
        return _apply(self._sum, np.asarray(aa_forces, float))


def _apply(matrix, x):
    """``matrix @ x`` over the particle axis (-2) of ``x [..., n, 3]``."""
    flat = np.moveaxis(x, -2, 0).reshape(x.shape[-2], -1)
    out = (matrix @ flat).reshape((matrix.shape[0],) + x.shape[:-2] + (3,))
    return np.moveaxis(out, 0, -2)


def mapping_from_groups(groups: Sequence[Sequence[int]], bead_types: Sequence[str], *, n_atoms: int,
                        atom_masses=None, weighting: str = "com", aa_bonds=None, bonds=None,
                        bead_masses=None, angles: bool = True, dihedrals: bool = True,
                        type_names: Sequence[str] | None = None) -> Mapping:
    """Build a :class:`Mapping` and its CG topology from lists of atom indices.

    Args:
        groups: atoms of each bead (0-based); a bead's first atom is its unwrapping reference.
        bead_types: type name of each bead.
        n_atoms: number of atoms in the AA system.
        atom_masses: ``[n_atoms]`` masses (amu), needed for ``weighting="com"`` and the default bead masses.
        weighting: ``"com"`` (mass weights) or ``"cog"`` (equal weights).
        aa_bonds: ``[M, 2]`` atom bonds; beads are bonded when an atom bond joins them (used if ``bonds`` is None).
        bonds: ``[M, 2]`` bead bonds, overriding ``aa_bonds``.
        bead_masses: CG masses; default the summed atom masses.
        angles, dihedrals: generate them from the CG bonds.
        type_names: order of the bead type names (default: sorted).
    """
    atom_bead = np.full(n_atoms, -1, np.int64)
    for b, g in enumerate(groups):
        g = np.asarray(g, np.int64)
        if np.any(atom_bead[g] >= 0):
            raise ValueError(f"bead {b} shares atoms with another bead; overlapping maps are not supported")
        atom_bead[g] = b
    masses = None if atom_masses is None else np.asarray(atom_masses, float)
    if weighting == "com":
        if masses is None:
            raise ValueError("weighting='com' needs atom_masses")
        raw = np.where(atom_bead >= 0, masses, 0.0)
    elif weighting == "cog":
        raw = (atom_bead >= 0).astype(float)
    else:
        raise ValueError(f"unknown weighting {weighting!r}")
    n = len(groups)
    tot = np.bincount(atom_bead[atom_bead >= 0], weights=raw[atom_bead >= 0], minlength=n)
    weights = np.where(atom_bead >= 0, raw / tot[np.maximum(atom_bead, 0)], 0.0)
    if bead_masses is None:
        if masses is None:
            raise ValueError("give atom_masses or bead_masses")
        bead_masses = np.bincount(atom_bead[atom_bead >= 0], weights=masses[atom_bead >= 0], minlength=n)
    if bonds is None:
        bonds = np.zeros((0, 2), np.int64)
        if aa_bonds is not None:
            ab = atom_bead[np.asarray(aa_bonds, np.int64).reshape(-1, 2)]
            ab = ab[(ab[:, 0] >= 0) & (ab[:, 1] >= 0) & (ab[:, 0] != ab[:, 1])]
            bonds = np.unique(np.sort(ab, axis=1), axis=0)
    names = tuple(sorted(set(map(str, bead_types)))) if type_names is None else tuple(type_names)
    types = np.array([names.index(str(t)) for t in bead_types], np.int32)
    top = Topology.from_bonds(names, types, bead_masses, bonds, angles=angles, dihedrals=dihedrals)
    return Mapping(atom_bead, weights, top)


def groups_by_molecule(template: Sequence[Sequence[int]], n_molecules: int, atoms_per_molecule: int,
                       offset: int = 0) -> list[list[int]]:
    """Bead groups for ``n_molecules`` consecutive copies of one molecule, given the groups of the first copy
    (indices relative to its first atom)."""
    return [[offset + m * atoms_per_molecule + i for i in g] for m in range(n_molecules) for g in template]
