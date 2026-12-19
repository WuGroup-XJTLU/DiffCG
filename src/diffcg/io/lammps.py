"""LAMMPS data files: read into a Topology plus coordinates, and write them back (fastMD's input format).

Supported: orthogonal boxes; atom styles ``atomic``, ``charge``, ``bond``/``angle``/``molecular`` and ``full``
(with or without image flags); ``Masses``, ``Atoms``, ``Velocities``, ``Bonds``, ``Angles``, ``Dihedrals``.
Coefficient sections are skipped. Impropers are not part of the DiffCG model and are dropped with a warning.

Units: ``units="real"`` reads Å and Å/fs (LAMMPS ``real``); ``units="nm"`` reads nm and nm/ps. Everything
returned is in nm and nm/ps (design section 15).
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from ..topology import Topology
from ..units import KJ_PER_KCAL, NM_PER_ANGSTROM, PS_PER_FS

__all__ = ["LammpsData", "LammpsDump", "read_lammps_data", "read_lammps_dump", "write_lammps_data"]

Units = Literal["real", "nm"]
_LENGTH = {"real": NM_PER_ANGSTROM, "nm": 1.0}
_VELOCITY = {"real": NM_PER_ANGSTROM / PS_PER_FS, "nm": 1.0}  # 1 Å/fs = 100 nm/ps

# column layout of each atom style: (has molecule column, has charge column)
_STYLES = {
    "atomic": (False, False),
    "charge": (False, True),
    "bond": (True, False),
    "angle": (True, False),
    "molecular": (True, False),
    "full": (True, True),
}
_HEADER_COUNTS = re.compile(r"^(\d+)\s+(atoms|bonds|angles|dihedrals|impropers)$")
_HEADER_TYPES = re.compile(r"^(\d+)\s+(atom|bond|angle|dihedral|improper)\s+types$")
_HEADER_BOX = re.compile(r"^(\S+)\s+(\S+)\s+([xyz])lo\s+[xyz]hi$")
_HEADER_TILT = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+xy\s+xz\s+yz$")


@dataclasses.dataclass(frozen=True, eq=False)
class LammpsData:
    """Contents of a LAMMPS data file in DiffCG units.

    ``positions`` are wrapped into ``[0, box)`` (the file's box origin is subtracted and kept in ``origin``);
    ``images`` are the periodic image flags, so ``positions + images * box`` gives unwrapped coordinates.
    Beads are ordered by their LAMMPS atom id (``atom_ids``).
    """

    topology: Topology
    positions: np.ndarray
    box: np.ndarray
    images: np.ndarray
    origin: np.ndarray
    atom_ids: np.ndarray
    velocities: np.ndarray | None = None
    charges: np.ndarray | None = None

    def unwrapped_positions(self) -> np.ndarray:
        return self.positions + self.images * self.box


def _split_comment(line: str) -> tuple[str, str]:
    body, _, comment = line.partition("#")
    return body.strip(), comment.strip()


def _infer_style(n_columns: int, n_bonds: int) -> str:
    base = n_columns - 3 if n_columns in (8, 9, 10) else n_columns
    if base == 5:
        return "atomic"
    if base == 7:
        return "full"
    if base == 6:
        if n_bonds > 0:
            return "molecular"
        raise ValueError(
            "atom style is ambiguous (6 columns: 'charge' or 'molecular'); pass atom_style or add '# style' "
            "after the Atoms keyword"
        )
    raise ValueError(f"cannot infer the atom style from {n_columns} columns")


def read_lammps_data(
    path: str | Path,
    *,
    units: Units = "real",
    atom_style: str | None = None,
    type_names: Mapping[int, str] | Sequence[str] | None = None,
    bond_type_names: Sequence[str] | None = None,
    angle_type_names: Sequence[str] | None = None,
    dihedral_type_names: Sequence[str] | None = None,
) -> LammpsData:
    """Read a LAMMPS data file.

    Args:
        path: the data file.
        units: ``"real"`` (Å, Å/fs) or ``"nm"`` (nm, nm/ps) for the values in the file.
        atom_style: overrides the ``Atoms # style`` comment and column-count inference.
        type_names: names of the bead types, either a sequence in LAMMPS type order or a mapping
            ``{lammps_type: name}``. Defaults to the comments in the ``Masses`` section when every type has one,
            otherwise ``"1"``, ``"2"``, ...
        bond_type_names, angle_type_names, dihedral_type_names: names of the bonded types in LAMMPS type
            order; default ``"1"``, ``"2"``, ...
    """
    if units not in _LENGTH:
        raise ValueError(f"units must be 'real' or 'nm', got {units!r}")
    lines = Path(path).read_text().splitlines()

    counts = {"atoms": 0, "bonds": 0, "angles": 0, "dihedrals": 0, "impropers": 0}
    ntypes = {"atom": 0, "bond": 0, "angle": 0, "dihedral": 0, "improper": 0}
    lo, hi = np.zeros(3), np.zeros(3)
    sections: dict[str, tuple[str, list[str]]] = {}
    current = None
    for raw in lines[1:]:  # the first line is the title
        body, comment = _split_comment(raw)
        if not body:
            continue
        if current is None:
            if m := _HEADER_COUNTS.match(body):
                counts[m.group(2)] = int(m.group(1))
                continue
            if m := _HEADER_TYPES.match(body):
                ntypes[m.group(2)] = int(m.group(1))
                continue
            if m := _HEADER_BOX.match(body):
                k = "xyz".index(m.group(3))
                lo[k], hi[k] = float(m.group(1)), float(m.group(2))
                continue
            if m := _HEADER_TILT.match(body):
                if any(float(m.group(k)) != 0.0 for k in (1, 2, 3)):
                    raise NotImplementedError("triclinic boxes are not supported")
                continue
        if body[0].isalpha():
            current = body
            sections[current] = (comment, [])
        elif current is None:
            continue  # unsupported header keyword (e.g. 'extra bond per atom'); nothing to read
        else:
            sections[current][1].append(raw)

    n = counts["atoms"]
    if "Atoms" not in sections:
        raise ValueError(f"{path}: no Atoms section")
    lf, vf = _LENGTH[units], _VELOCITY[units]

    # ---- masses and type names
    masses_by_type: dict[int, float] = {}
    mass_comments: dict[int, str] = {}
    for row in sections.get("Masses", ("", []))[1]:
        body, comment = _split_comment(row)
        t, m = body.split()[:2]
        masses_by_type[int(t)] = float(m)
        if comment:
            mass_comments[int(t)] = comment.split()[0]
    lammps_types = list(range(1, ntypes["atom"] + 1))
    if type_names is None:
        if mass_comments and all(t in mass_comments for t in lammps_types):
            names = [mass_comments[t] for t in lammps_types]
        else:
            names = [str(t) for t in lammps_types]
    elif isinstance(type_names, Mapping):
        names = [str(type_names[t]) for t in lammps_types]
    else:
        names = [str(x) for x in type_names]
    if len(names) != ntypes["atom"]:
        raise ValueError(f"{len(names)} type names for {ntypes['atom']} atom types")

    # ---- atoms
    style_comment, atom_rows = sections["Atoms"]
    rows = [_split_comment(r)[0].split() for r in atom_rows]
    if len(rows) != n:
        raise ValueError(f"{path}: header says {n} atoms, Atoms section has {len(rows)}")
    style = atom_style or (style_comment.split()[0] if style_comment else None)
    style = style or _infer_style(len(rows[0]), counts["bonds"])
    if style not in _STYLES:
        raise NotImplementedError(f"atom style {style!r} is not supported")
    has_mol, has_q = _STYLES[style]
    width = 2 + has_mol + has_q + 3
    if any(len(r) not in (width, width + 3) for r in rows):
        raise ValueError(f"{path}: Atoms rows do not match atom style {style!r} ({width} or {width + 3} columns)")
    ids = np.array([int(r[0]) for r in rows])
    order = np.argsort(ids)
    ids = ids[order]
    if len(np.unique(ids)) != n:
        raise ValueError(f"{path}: duplicate atom ids")
    rows = [rows[k] for k in order]
    col = 1
    mol = np.array([int(r[col]) for r in rows]) if has_mol else np.ones(n, int)
    col += has_mol
    ltype = np.array([int(r[col]) for r in rows])
    col += 1
    charges = np.array([float(r[col]) for r in rows]) if has_q else None
    col += has_q
    xyz = np.array([[float(v) for v in r[col : col + 3]] for r in rows])
    images = np.array([[int(v) for v in r[col + 3 : col + 6]] if len(r) == width + 3 else [0, 0, 0] for r in rows])
    missing = set(ltype.tolist()) - set(masses_by_type)
    if missing:
        raise ValueError(f"{path}: no mass for atom types {sorted(missing)}")

    box = (hi - lo) * lf
    origin = lo * lf
    pos = xyz * lf - origin
    shift = np.floor(pos / box)  # bring positions written slightly outside the box back in
    pos = pos - shift * box
    images = images + shift.astype(int)
    _, mol_index = np.unique(mol, return_inverse=True)

    velocities = None
    if "Velocities" in sections:
        vrows = [_split_comment(r)[0].split() for r in sections["Velocities"][1]]
        vmap = {int(r[0]): [float(v) for v in r[1:4]] for r in vrows}
        velocities = np.array([vmap[i] for i in ids]) * vf

    index_of = {int(a): k for k, a in enumerate(ids)}

    def bonded(section: str, width_: int, count: str, type_count: str, given_names):
        rows_ = [_split_comment(r)[0].split() for r in sections.get(section, ("", []))[1]]
        if len(rows_) != counts[count]:
            raise ValueError(f"{path}: header says {counts[count]} {count}, {section} section has {len(rows_)}")
        idx = np.array([[index_of[int(v)] for v in r[2 : 2 + width_]] for r in rows_], dtype=int).reshape(-1, width_)
        t = np.array([int(r[1]) - 1 for r in rows_], dtype=int)
        nt = ntypes[type_count]
        bnames = tuple(given_names) if given_names is not None else tuple(str(k + 1) for k in range(nt))
        if len(bnames) != nt:
            raise ValueError(f"{len(bnames)} {type_count} type names for {nt} {type_count} types")
        return idx, t, bnames

    bonds, bond_t, bond_n = bonded("Bonds", 2, "bonds", "bond", bond_type_names)
    angles, angle_t, angle_n = bonded("Angles", 3, "angles", "angle", angle_type_names)
    dihedrals, dih_t, dih_n = bonded("Dihedrals", 4, "dihedrals", "dihedral", dihedral_type_names)
    if counts["impropers"]:
        warnings.warn(f"{path}: {counts['impropers']} impropers ignored (not supported by DiffCG models)")

    topology = Topology(
        type_names=tuple(names),
        types=ltype - 1,
        masses=np.array([masses_by_type[t] for t in ltype]),
        molecules=mol_index,
        bonds=bonds,
        bond_types=bond_t,
        bond_type_names=bond_n,
        angles=angles,
        angle_types=angle_t,
        angle_type_names=angle_n,
        dihedrals=dihedrals,
        dihedral_types=dih_t,
        dihedral_type_names=dih_n,
    )
    return LammpsData(
        topology=topology,
        positions=pos,
        box=box,
        images=images,
        origin=origin,
        atom_ids=ids,
        velocities=velocities,
        charges=charges,
    )


def write_lammps_data(
    path: str | Path,
    topology: Topology,
    positions: np.ndarray,
    box: np.ndarray,
    *,
    velocities: np.ndarray | None = None,
    units: Units = "nm",
    title: str = "written by DiffCG",
) -> None:
    """Write a LAMMPS data file (``molecular`` style if there are bonded terms, else ``atomic``).

    ``positions`` may be unwrapped: they are wrapped into ``[0, box)`` and the image flags are written, so the
    molecules can be rebuilt. Type names go into comments of the ``Masses`` section; each type's mass is the
    mass of its first bead (beads of one type must share a mass).
    """
    if units not in _LENGTH:
        raise ValueError(f"units must be 'real' or 'nm', got {units!r}")
    top = topology
    n = top.n_particles
    positions = np.asarray(positions, dtype=float)
    box = np.asarray(box, dtype=float)
    if positions.shape != (n, 3) or box.shape != (3,):
        raise ValueError(f"positions must be [{n}, 3] and box [3], got {positions.shape} and {box.shape}")
    type_mass = np.zeros(top.n_types)
    for t in range(top.n_types):
        m = top.masses[top.types == t]
        if m.size and not np.allclose(m, m[0]):
            raise ValueError(f"beads of type {top.type_names[t]!r} have different masses")
        type_mass[t] = m[0] if m.size else 1.0
    images = np.floor(positions / box).astype(int)
    wrapped = (positions - images * box) / _LENGTH[units]
    L = box / _LENGTH[units]
    molecular = bool(len(top.bonds) or len(top.angles) or len(top.dihedrals))

    out = [title, ""]
    out.append(f"{n} atoms")
    for kind in ("bonds", "angles", "dihedrals"):
        if len(getattr(top, kind)) or molecular:
            out.append(f"{len(getattr(top, kind))} {kind}")
    out.append(f"{top.n_types} atom types")
    if molecular:
        out += [
            f"{max(1, len(top.bond_type_names))} bond types",
            f"{max(1, len(top.angle_type_names))} angle types",
            f"{max(1, len(top.dihedral_type_names))} dihedral types",
        ]
    out += ["", *(f"0 {L[k]:.10g} {a}lo {a}hi" for k, a in enumerate("xyz")), "", "Masses", ""]
    out += [f"{t + 1} {type_mass[t]:.10g} # {top.type_names[t]}" for t in range(top.n_types)]
    out += ["", f"Atoms # {'molecular' if molecular else 'atomic'}", ""]
    for i in range(n):
        x, y, z = wrapped[i]
        ix, iy, iz = images[i]
        mol = f"{top.molecules[i] + 1} " if molecular else ""
        out.append(f"{i + 1} {mol}{top.types[i] + 1} {x:.10g} {y:.10g} {z:.10g} {ix} {iy} {iz}")
    if velocities is not None:
        v = np.asarray(velocities, dtype=float) / _VELOCITY[units]
        out += ["", "Velocities", ""] + [f"{i + 1} {a:.10g} {b:.10g} {c:.10g}" for i, (a, b, c) in enumerate(v)]
    for section, kind in (("Bonds", "bonds"), ("Angles", "angles"), ("Dihedrals", "dihedrals")):
        idx, t = getattr(top, kind), getattr(top, kind[:-1] + "_types")
        if len(idx):
            out += ["", section, ""]
            out += [f"{k + 1} {t[k] + 1} " + " ".join(str(a + 1) for a in idx[k]) for k in range(len(idx))]
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------------------------------------ dump files
_FORCE = {"real": KJ_PER_KCAL / NM_PER_ANGSTROM, "nm": 1.0}  # kcal mol^-1 A^-1 -> kJ mol^-1 nm^-1


@dataclasses.dataclass(frozen=True, eq=False)
class LammpsDump:
    """Frames of a LAMMPS dump in DiffCG units, atoms ordered by id.

    ``positions [F, n, 3]`` (nm; unwrapped when the dump has ``xu``/image flags, else as written), ``boxes
    [F, 3]`` (nm), ``forces``/``velocities`` ``[F, n, 3]`` (kJ mol^-1 nm^-1, nm/ps) or None, ``timesteps [F]``,
    ``ids``/``types`` ``[n]`` of the first frame.
    """

    timesteps: np.ndarray
    boxes: np.ndarray
    positions: np.ndarray
    forces: np.ndarray | None
    velocities: np.ndarray | None
    ids: np.ndarray
    types: np.ndarray

    @property
    def n_frames(self) -> int:
        return len(self.timesteps)


def _dump_frames(lines):
    i, n = 0, len(lines)
    while i < n:
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            continue
        step = int(lines[i + 1].split()[0])
        if not lines[i + 2].startswith("ITEM: NUMBER OF ATOMS"):
            raise ValueError(f"line {i + 3}: expected 'ITEM: NUMBER OF ATOMS'")
        n_atoms = int(lines[i + 3])
        head = lines[i + 4].split()
        if head[:3] != ["ITEM:", "BOX", "BOUNDS"]:
            raise ValueError(f"line {i + 5}: expected 'ITEM: BOX BOUNDS'")
        if "xy" in head:
            raise NotImplementedError("triclinic dumps are not supported")
        bounds = np.array([lines[i + 5 + k].split()[:2] for k in range(3)], float)
        cols = lines[i + 8].split()[2:]
        start = i + 9
        yield step, bounds, cols, lines[start:start + n_atoms]
        i = start + n_atoms


def read_lammps_dump(path: str | Path, *, units: Units = "real", every: int = 1, max_frames: int | None = None
                     ) -> LammpsDump:
    """Read an orthogonal-box text dump (``dump custom`` with ``id`` and positions ``x``/``xu``/``xs``, and
    optionally image flags ``ix iy iz``, forces ``fx fy fz``, velocities ``vx vy vz``).

    ``units="real"`` converts Å, kcal mol^-1 Å^-1 and Å/fs; ``units="nm"`` reads nm, kJ mol^-1 nm^-1, nm/ps.
    ``every`` keeps every k-th frame; ``max_frames`` stops after that many kept frames.
    """
    if units not in _LENGTH:
        raise ValueError(f"units must be 'real' or 'nm', got {units!r}")
    lines = Path(path).read_text().splitlines()
    steps, boxes, pos, frc, vel = [], [], [], [], []
    ids0 = types0 = None
    for k, (step, bounds, cols, rows) in enumerate(_dump_frames(lines)):
        if k % every:
            continue
        data = np.array([r.split() for r in rows], float)
        col = {c: j for j, c in enumerate(cols)}
        order = np.argsort(data[:, col["id"]])
        data = data[order]
        lo, length = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
        if all(c in col for c in ("xu", "yu", "zu")):
            x = data[:, [col["xu"], col["yu"], col["zu"]]] - lo
        elif all(c in col for c in ("x", "y", "z")):
            x = data[:, [col["x"], col["y"], col["z"]]] - lo
            if all(c in col for c in ("ix", "iy", "iz")):
                x = x + data[:, [col["ix"], col["iy"], col["iz"]]] * length
        elif all(c in col for c in ("xs", "ys", "zs")):
            x = data[:, [col["xs"], col["ys"], col["zs"]]] * length
            if all(c in col for c in ("ix", "iy", "iz")):
                x = x + data[:, [col["ix"], col["iy"], col["iz"]]] * length
        else:
            raise ValueError(f"{path}: no position columns in {cols}")
        ids = data[:, col["id"]].astype(np.int64)
        if ids0 is None:
            ids0 = ids
            types0 = data[:, col["type"]].astype(np.int64) if "type" in col else np.ones(len(ids), np.int64)
        elif not np.array_equal(ids, ids0):
            raise ValueError(f"{path}: timestep {step} has different atom ids")
        steps.append(step)
        boxes.append(length * _LENGTH[units])
        pos.append(x * _LENGTH[units])
        if all(c in col for c in ("fx", "fy", "fz")):
            frc.append(data[:, [col["fx"], col["fy"], col["fz"]]] * _FORCE[units])
        if all(c in col for c in ("vx", "vy", "vz")):
            vel.append(data[:, [col["vx"], col["vy"], col["vz"]]] * _VELOCITY[units])
        if max_frames is not None and len(steps) >= max_frames:
            break
    if not steps:
        raise ValueError(f"{path}: no frames")
    stack = lambda xs: np.stack(xs) if len(xs) == len(steps) else None
    return LammpsDump(np.array(steps), np.stack(boxes), np.stack(pos), stack(frc), stack(vel), ids0, types0)
