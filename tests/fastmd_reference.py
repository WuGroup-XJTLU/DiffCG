"""A numpy stand-in for fastMD's table path, for CPU tests of the export (no CUDA needed).

Mirrors fastMD 0.2 (``src/io/table_parser.cpp``, ``src/force/table.cu``, ``src/force/bonded_terms.cuh``):
tables on uniform grids, linear interpolation of E and F/r (pairs, bonds) or -dE/dx (angles, dihedrals), the
coordinate clamped into the table range; pairs within ``rc`` interact unless bonded in the data file; dihedrals
by the Blondel-Karplus atan2 in the IUPAC convention. The GPU check (``diffcg.engines``) tests fastMD itself.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import numpy as np

from diffcg.io.lammps import read_lammps_data


def parse_table(path, keyword, kind):
    """``(x, f, e)`` in kernel units: radians and per-radian forces for angles/dihedrals, F/r for pairs/bonds."""
    lines = Path(path).read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split()[:1] == [keyword])
    head = lines[k + 1].split()
    assert head[0] == "N"
    n = int(head[1])
    rows = [ln.split() for ln in lines[k + 2:] if ln.strip() and not ln.startswith("#")][:n]
    assert len(rows) == n
    x, e, f = (np.array([float(r[c]) for r in rows]) for c in (1, 2, 3))
    if "R" in head:
        lo, hi = float(head[head.index("R") + 1]), float(head[head.index("R") + 2])
        x = lo + (hi - lo) * np.arange(n) / (n - 1)
    dx = (x[-1] - x[0]) / (n - 1)
    assert np.all(np.abs(np.diff(x) - dx) <= 1e-3 * dx), "spacing not uniform"
    if kind in ("angle", "dihedral"):
        x, f = np.radians(x), f * 180.0 / np.pi
    if kind == "dihedral":
        assert abs(x[0] + np.pi) < 1e-5 and abs(x[-1] - np.pi) < 1e-5
        assert e[0] == e[-1] and f[0] == f[-1]
    elif kind == "angle":
        assert x[0] >= -1e-6 and x[-1] <= np.pi + 1e-6
    else:
        assert x[0] > 0
        f = f / x
    return x, f, e


def lerp(table, q):
    x, f, e = table
    n = len(x)
    dx = (x[-1] - x[0]) / (n - 1)
    qc = np.clip(q, x[0], x[-1])
    idx = np.clip(((qc - x[0]) / dx).astype(int), 0, n - 2)
    t = (qc - (x[0] + idx * dx)) / dx
    return f[idx] + t * (f[idx + 1] - f[idx]), e[idx] + t * (e[idx + 1] - e[idx])


class FastMDReference:
    def __init__(self, config_text: str):
        self.pair, self.bond, self.angle, self.dihedral, self.zero_bonds = {}, {}, {}, {}, set()
        self.zero_pairs = set()
        for line in config_text.splitlines():
            w = shlex.split(line.split("#")[0])
            if not w:
                continue
            if w[0] == "rc":
                self.rc = float(w[1])
            elif w[0] == "lammps_data_file":
                self.data = read_lammps_data(w[1], units="nm")
            elif w[0] == "table":
                a, b = int(w[1]), int(w[2])
                self.pair[(a, b)] = self.pair[(b, a)] = parse_table(w[3], w[4], "pair")
            elif w[0] in ("bond_table", "angle_table", "dihedral_table"):
                kind = w[0].split("_")[0]
                getattr(self, kind)[int(w[1])] = parse_table(w[2], w[3], kind)
            elif w[0] == "lj":
                assert float(w[3]) == 0.0, "only zero LJ entries are mirrored"
                self.zero_pairs |= {(int(w[1]), int(w[2])), (int(w[2]), int(w[1]))}
            elif w[0] == "bond_harmonic":
                assert float(w[2]) == 0.0
                self.zero_bonds.add(int(w[1]))
        # fastMD's config checks: one bond style, and parameters for every bond type of the data file
        assert not (self.bond and self.zero_bonds), "fastMD allows one bond style (bond_table or bond_harmonic)"
        top = self.data.topology
        nt = len(top.type_names)
        pairs = set(self.pair) | self.zero_pairs
        assert not set(self.pair) & self.zero_pairs, "fastMD rejects lj and table for the same pair"
        assert all((a, b) in pairs for a in range(nt) for b in range(nt)), "fastMD needs every type pair"
        covered = set(self.bond) | self.zero_bonds
        assert set(np.asarray(top.bond_types).tolist()) <= covered, "fastMD needs parameters for every bond type"
        self.bonded = {tuple(sorted(p)) for p in np.asarray(top.bonds).tolist()}

    def energy_forces(self, pos, box):
        """Total energy and the pair + bond forces (angle and dihedral forces are not mirrored)."""
        top = self.data.topology
        n = len(pos)
        energy, forces = 0.0, np.zeros((n, 3))
        i, j = np.triu_indices(n, 1)
        d = pos[i] - pos[j]
        d -= box * np.round(d / box)
        r = np.linalg.norm(d, axis=1)
        keep = (r < self.rc) & np.array([(a, b) not in self.bonded for a, b in zip(i, j)])
        ti, tj = top.types[i], top.types[j]
        for (a, b), table in self.pair.items():
            if a > b:
                continue
            sel = keep & (((ti == a) & (tj == b)) | ((ti == b) & (tj == a)))
            f_over_r, e = lerp(table, r[sel])
            energy += e.sum()
            fv = f_over_r[:, None] * d[sel]
            np.add.at(forces, i[sel], fv)
            np.add.at(forces, j[sel], -fv)
        bonds, btypes = np.asarray(top.bonds), np.asarray(top.bond_types)
        for t, table in self.bond.items():
            b = bonds[btypes == t]
            db = pos[b[:, 0]] - pos[b[:, 1]]
            db -= box * np.round(db / box)
            f_over_r, e = lerp(table, np.linalg.norm(db, axis=1))
            energy += e.sum()
            np.add.at(forces, b[:, 0], f_over_r[:, None] * db)
            np.add.at(forces, b[:, 1], -f_over_r[:, None] * db)
        assert set(np.unique(btypes)) <= set(self.bond) | self.zero_bonds, "bond type without parameters"
        angles, atypes = np.asarray(top.angles).reshape(-1, 3), np.asarray(top.angle_types)
        for t, table in self.angle.items():
            a = angles[atypes == t]
            u = pos[a[:, 0]] - pos[a[:, 1]]
            v = pos[a[:, 2]] - pos[a[:, 1]]
            u -= box * np.round(u / box)
            v -= box * np.round(v / box)
            c = np.clip(np.sum(u * v, 1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)
            energy += lerp(table, np.arccos(c))[1].sum()
        dih, dtypes = np.asarray(top.dihedrals).reshape(-1, 4), np.asarray(top.dihedral_types)
        for t, table in self.dihedral.items():
            q = dih[dtypes == t]
            mi = lambda x: x - box * np.round(x / box)
            F = mi(pos[q[:, 0]] - pos[q[:, 1]])
            G = mi(pos[q[:, 1]] - pos[q[:, 2]])
            H = mi(pos[q[:, 3]] - pos[q[:, 2]])
            A, B = np.cross(F, G), np.cross(H, G)
            cos_part = np.sum(A * B, 1)
            sin_part = np.sum(np.cross(B, A) * G, 1) / np.linalg.norm(G, axis=1)
            energy += lerp(table, np.arctan2(sin_part, cos_part))[1].sum()
        return energy, forces
