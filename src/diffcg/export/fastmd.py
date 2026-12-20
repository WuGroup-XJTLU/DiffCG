"""Export a tabulated model to fastMD (design section 12): tables, a LAMMPS data file and a config.

fastMD interpolates energies and forces linearly on uniform grids (``E`` and ``F/r`` for pairs and bonds, ``E`` and
``-dE/dtheta`` for angles and dihedrals) and clamps the coordinate into the table range. The tables are sampled
from DiffCG's own JAX energy, with forces from automatic differentiation, so the two engines differ only by the
interpolation error (second order in the grid step).

Exclusions: without OPLS dihedrals or Ewald, fastMD excludes exactly the bonded (1-2) pairs of the data file. The
model's 1-3 (and 1-4) exclusions are therefore written as extra bonds of a zero-force type: a table of zeros, or
``bond_harmonic t 0 0`` when there are no bond tables (fastMD allows one bond style per run and needs parameters for
every bond type). Type pairs without a table get ``lj a b 0 0`` (fastMD needs an interaction for every pair).
A model that keeps bonded pairs in the pair potential (``exclude_bonds=0`` with bonds) cannot be exported.
Bonded terms whose type no model term covers contribute nothing in DiffCG: angles and dihedrals of such types are
left out of the data file, bonds of such types get the zero-force type (they still carry the 1-2 exclusion).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..io.lammps import write_lammps_data
from ..models.model import Model
from ..models.tables import BondTable
from ..topology import Topology, pair_name

__all__ = ["MAX_TYPES", "FastMDExport", "FastMDTables", "TableGrid", "export_fastmd", "fastmd_topology",
           "tabulate", "write_tables"]

MAX_TYPES = 16  # fastMD's limit on bead types
_EXCLUDE_TYPE = "_diffcg_exclusion"
_ZERO_TABLE_RANGE = (0.01, 1.0)  # nm; fastMD clamps r into the table range, so any range gives zero force


@dataclasses.dataclass(frozen=True)
class TableGrid:
    """Grid steps of the exported tables.

    Attributes:
        pair_dr: pair-table step (nm).
        pair_r_min: first pair-table distance (nm); fastMD clamps shorter distances to it.
        bond_dr: bond-table step (nm).
        bond_range: ``(r_lo, r_hi)`` of the bond tables (nm); default from the model's bond terms (see
            :func:`tabulate`).
        angle_step: angle-table step (degrees), on ``[0, 180]``.
        dihedral_step: dihedral-table step (degrees), on ``[-180, 180]``.
    """

    pair_dr: float = 5e-4
    pair_r_min: float = 0.05
    bond_dr: float = 5e-4
    bond_range: tuple[float, float] | None = None
    angle_step: float = 0.1
    dihedral_step: float = 0.1


@dataclasses.dataclass(frozen=True)
class FastMDTables:
    """Sampled tables. ``pairs[(a, b)]`` (type indices, ``a <= b``) and ``bonds/angles/dihedrals[t]`` (bonded type
    indices of the topology) are ``(x, E, F)``: ``x`` in nm or degrees, ``E`` in kJ/mol, ``F = -dE/dx`` in kJ/mol/nm
    or kJ/mol/degree."""

    pairs: dict
    bonds: dict
    angles: dict
    dihedrals: dict
    r_cut: float | None


@dataclasses.dataclass(frozen=True)
class FastMDExport:
    """Files of one export: ``config_text`` names the data and table files by absolute path."""

    directory: Path
    config_text: str
    data_path: Path
    table_paths: dict
    topology: Topology  # the topology written to the data file (with exclusion bonds)
    tables: FastMDTables


# ------------------------------------------------------------------------------------------------ tabulation
def _grid(lo: float, hi: float, step: float) -> np.ndarray:
    n = max(2, math.ceil((hi - lo) / step - 1e-9) + 1)
    return np.linspace(lo, hi, n)


def _sample(energy, x: np.ndarray, scale: float = 1.0):
    """``E(x)`` and ``-dE/dx`` on the grid; ``x`` is converted by ``scale`` (e.g. degrees -> radians) first."""
    xs = jnp.asarray(x * scale)
    e = jax.vmap(energy)(xs)
    f = -jax.vmap(jax.grad(energy))(xs) * scale
    return np.array(e, np.float64), np.array(f, np.float64)  # writable copies


def _pair_terms(model: Model):
    return [(name, t) for name, t in model.terms.items() if t.kind == "pair"]


def _bonded_terms(model: Model, kind: str, type_name: str):
    return [(name, t, t.names.index(type_name)) for name, t in model.terms.items()
            if t.kind == kind and type_name in t.names]


def _bond_range(model: Model, params) -> tuple[float, float]:
    """Default bond-table range: down to 0.01 nm, up to 1.5x the largest bond-table knot or 2x the largest prior
    ``r0`` (FENE: just inside ``r0``)."""
    hi = []
    for name, t in model.terms.items():
        if t.kind != "bond":
            continue
        if isinstance(t, BondTable):
            hi.append(1.5 * float(np.max(t.knots)))
        form = getattr(t, "form", None)
        if form in ("harmonic", "fene"):
            r0 = max(float(np.asarray(params[name][n]["r0"])) for n in t.names)
            # FENE diverges at r0 (DiffCG clamps it to a flat plateau beyond); fastMD clamps r > r_hi to r_hi
            hi.append(0.999 * r0 if form == "fene" else 2.0 * r0)
    return 0.01, max(hi) if hi else 1.0


def tabulate(model: Model, params, topology: Topology, grid: TableGrid = TableGrid()) -> FastMDTables:
    """Sample the model's pair and bonded energies on the export grids.

    Pairs: every type pair with a nonzero energy on ``[pair_r_min, r_cut]``, the sum of all pair terms. Bonded
    types: the sum of the terms that cover the type. Bond tables are also cut where the energy stops being
    finite.
    """
    if topology.n_types > MAX_TYPES:
        raise ValueError(f"fastMD supports at most {MAX_TYPES} bead types, the topology has {topology.n_types}")
    pairs = {}
    r_cut = model.cutoff
    pair_terms = _pair_terms(model)
    if pair_terms:
        r = _grid(grid.pair_r_min, r_cut, grid.pair_dr)
        for a in range(topology.n_types):
            for b in range(a, topology.n_types):
                def energy(x, a=a, b=b):
                    si, sj = jnp.full((1,), a), jnp.full((1,), b)
                    return sum(t.pair_energy(params[n], x[None], si, sj)[0] for n, t in pair_terms)

                e, f = _sample(energy, r)
                if not (np.all(np.isfinite(e)) and np.all(np.isfinite(f))):
                    raise ValueError(f"pair {pair_name(topology.type_names[a], topology.type_names[b])}: "
                                     f"non-finite energy on [{r[0]}, {r[-1]}] nm; raise TableGrid.pair_r_min")
                if np.any(e != 0.0) or np.any(f != 0.0):
                    pairs[(a, b)] = (r, e, f)

    bonded = {"bond": {}, "angle": {}, "dihedral": {}}
    for kind, out in bonded.items():
        names = getattr(topology, kind + "_type_names")
        for t, type_name in enumerate(names):
            terms = _bonded_terms(model, kind, type_name)
            if not terms:
                continue

            def energy(x, terms=terms):
                return sum(term.energy(params[n], x[None], jnp.full((1,), row))[0] for n, term, row in terms)

            if kind == "bond":
                lo, hi = grid.bond_range or _bond_range(model, params)
                x = _grid(lo, hi, grid.bond_dr)
                e, f = _sample(energy, x)
                ok = np.isfinite(e) & np.isfinite(f)
                if not ok[0]:
                    raise ValueError(f"bond type {type_name!r}: non-finite energy at r = {x[0]} nm")
                last = len(x) if ok.all() else int(np.argmin(ok)) - 1  # keep a margin before the divergence
                if last < 2:
                    raise ValueError(f"bond type {type_name!r}: finite only on [{x[0]}, {x[1]}] nm")
                x, e, f = x[:last], e[:last], f[:last]
            elif kind == "angle":
                x = _grid(0.0, 180.0, grid.angle_step)
                e, f = _sample(energy, x, math.pi / 180.0)
            else:
                x = _grid(-180.0, 180.0, grid.dihedral_step)
                e, f = _sample(energy, x, math.pi / 180.0)
                e[-1], f[-1] = e[0], f[0]  # one period: fastMD requires identical end rows
            if not (np.all(np.isfinite(e)) and np.all(np.isfinite(f))):
                raise ValueError(f"{kind} type {type_name!r}: non-finite energy on the table grid")
            out[t] = (x, e, f)
    return FastMDTables(pairs, bonded["bond"], bonded["angle"], bonded["dihedral"], r_cut)


# ------------------------------------------------------------------------------------------------ files
def _section(keyword: str, comment: str, x, e, f, uniform_r: bool) -> list[str]:
    n = len(x)
    head = f"N {n} R {x[0]:.12g} {x[-1]:.12g}" if uniform_r else f"N {n}"
    rows = [f"{k + 1} {x[k]:.12g} {e[k]:.12g} {f[k]:.12g}" for k in range(n)]
    return [f"# {comment}", keyword, head, "", *rows, ""]


def write_tables(tables: FastMDTables, topology: Topology, directory: str | Path) -> dict:
    """Write ``pair.table``, ``bond.table``, ``angle.table`` and ``dihedral.table`` (LAMMPS format: force column
    ``F = -dE/dx``, angles in degrees). Returns ``{(kind, key): (path, keyword)}``."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    tn = topology.type_names
    groups = {
        "pair": [((a, b), f"PAIR_{a}_{b}", f"pair {pair_name(tn[a], tn[b])}", v) for (a, b), v in tables.pairs.items()],
        "bond": [(t, f"BOND_{t}", f"bond type {topology.bond_type_names[t]}", v) for t, v in tables.bonds.items()],
        "angle": [(t, f"ANGLE_{t}", f"angle type {topology.angle_type_names[t]}", v)
                  for t, v in tables.angles.items()],
        "dihedral": [(t, f"DIHEDRAL_{t}", f"dihedral type {topology.dihedral_type_names[t]}", v)
                     for t, v in tables.dihedrals.items()],
    }
    for kind, entries in groups.items():
        if not entries:
            continue
        path = (d / f"{kind}.table").resolve()
        lines = [f"# DiffCG {kind} tables (nm, kJ/mol{', degrees' if kind in ('angle', 'dihedral') else ''})", ""]
        for key, keyword, comment, (x, e, f) in entries:
            lines += _section(keyword, comment, x, e, f, uniform_r=kind in ("pair", "bond"))
            out[(kind, key)] = (path, keyword)
        path.write_text("\n".join(lines))
    return out


def fastmd_topology(model: Model, topology: Topology, tables: FastMDTables) -> tuple[Topology, int | None]:
    """The topology fastMD should read: the model's exclusions as bonds, uncovered angles/dihedrals removed.

    Returns the topology and the index of the zero-force bond type (None if not needed)."""
    top = topology
    n_bonds = len(top.bonds)
    if model.has_pair_terms and n_bonds and model.exclude_bonds < 1:
        raise ValueError("fastMD always excludes bonded pairs from the pair potential; export needs exclude_bonds >= 1")
    bonds = np.asarray(top.bonds, np.int64).reshape(-1, 2)
    btypes = np.asarray(top.bond_types, np.int64).reshape(-1)
    names = list(top.bond_type_names)
    zero = None
    uncovered = np.array([t not in tables.bonds for t in btypes], bool) if n_bonds else np.zeros(0, bool)
    extra = np.zeros((0, 2), np.int64)
    if model.has_pair_terms and model.exclude_bonds > 1 and n_bonds:
        excl = top.excluded_pairs(model.exclude_bonds)
        have = {tuple(sorted(p)) for p in bonds.tolist()}
        extra = np.array([p for p in excl.tolist() if tuple(sorted(p)) not in have], np.int64).reshape(-1, 2)
    if len(extra) or uncovered.any():
        zero = len(names)
        names.append(_EXCLUDE_TYPE)
        btypes = np.where(uncovered, zero, btypes)
    bonds = np.concatenate([bonds, extra]) if len(extra) else bonds
    btypes = np.concatenate([btypes, np.full(len(extra), zero, np.int64)]) if len(extra) else btypes

    keep_a = np.array([t in tables.angles for t in np.asarray(top.angle_types).reshape(-1)], bool)
    keep_d = np.array([t in tables.dihedrals for t in np.asarray(top.dihedral_types).reshape(-1)], bool)
    new = dataclasses.replace(
        top,
        bonds=bonds.astype(np.int32), bond_types=btypes.astype(np.int32), bond_type_names=tuple(names),
        angles=np.asarray(top.angles).reshape(-1, 3)[keep_a], angle_types=np.asarray(top.angle_types).reshape(-1)[keep_a],
        dihedrals=np.asarray(top.dihedrals).reshape(-1, 4)[keep_d],
        dihedral_types=np.asarray(top.dihedral_types).reshape(-1)[keep_d],
    )
    return new, zero


def export_fastmd(
    directory: str | Path,
    model: Model,
    params,
    topology: Topology,
    positions: np.ndarray,
    box: np.ndarray,
    *,
    kT: float,
    dt: float,
    friction: float,
    skin: float,
    n_steps: int,
    seed: int = 1,
    velocities: np.ndarray | None = None,
    grid: TableGrid = TableGrid(),
    extra_config: tuple[str, ...] = (),
) -> FastMDExport:
    """Write the tables, the data file and the config of an NVT Langevin run (``Tdamp = 1 / friction``).

    Units are DiffCG's (nm, ps, amu, kJ/mol); fastMD is unit-agnostic and takes the temperature as ``kT``.
    """
    d = Path(directory).resolve()
    d.mkdir(parents=True, exist_ok=True)
    tables = tabulate(model, params, topology, grid)
    top, zero = fastmd_topology(model, topology, tables)
    written = tables
    if zero is not None and tables.bonds:  # one bond style: the zero-force type becomes a table of zeros
        x = np.array([_ZERO_TABLE_RANGE[0], _ZERO_TABLE_RANGE[1]])
        written = dataclasses.replace(tables, bonds={**tables.bonds, zero: (x, np.zeros(2), np.zeros(2))})
    paths = write_tables(written, top, d)
    data_path = d / "system.data"
    write_lammps_data(data_path, top, positions, box, velocities=velocities, units="nm", title="DiffCG -> fastMD")
    rc = tables.r_cut if tables.r_cut is not None else 0.1  # no pair terms: fastMD's (zero) LJ needs some cutoff
    lines = [
        "# DiffCG -> fastMD (nm, ps, amu, kJ/mol; temperature as kT)",
        f"ntypes {top.n_types}",
        f"rc {rc:.12g}",
        f"skin {skin:.12g}",
        f"dt {dt:.12g}",
        f"nsteps {max(1, int(n_steps))}",
        f"nvt_langevin {kT:.12g} {kT:.12g} {1.0 / friction:.12g} {int(seed)}",
        f"lammps_data_file {data_path}",
    ]
    for (kind, key), (path, keyword) in paths.items():
        if kind == "pair":
            lines.append(f"table {key[0]} {key[1]} {path} {keyword} force")
        elif kind == "bond":
            lines.append(f"bond_table {key} {path} {keyword} force")
        elif kind == "angle":
            lines.append(f"angle_table {key} {path} {keyword} degrees")
        else:
            lines.append(f"dihedral_table {key} {path} {keyword} degrees")
    for a in range(top.n_types):  # fastMD needs an interaction for every type pair: zero LJ where no table
        for b in range(a, top.n_types):
            if (a, b) not in tables.pairs:
                lines.append(f"lj {a} {b} 0 0")
    if zero is not None and not tables.bonds:
        lines.append(f"bond_harmonic {zero} 0 0")
    lines += list(extra_config)
    text = "\n".join(lines) + "\n"
    (d / "run.conf").write_text(text)
    return FastMDExport(d, text, data_path, paths, top, tables)
