from pathlib import Path

import numpy as np
import pytest

from diffcg.io import read_lammps_data, write_lammps_data

V01 = Path(__file__).parent / "fixtures" / "v01"


def min_image_bonds(data):
    t = data.topology
    d = data.positions[t.bonds[:, 0]] - data.positions[t.bonds[:, 1]]
    d -= data.box * np.round(d / data.box)
    return np.linalg.norm(d, axis=1)


@pytest.mark.parametrize("T", [300, 400, 500, 600])
def test_polystyrene_matches_v01_lists_and_bond_target(T):
    d = read_lammps_data(V01 / "polystyrene" / f"T{T}" / "PS.data")  # 'full' style inferred from 7 columns
    t = d.topology
    assert (t.n_particles, len(t.bonds), len(t.angles), len(t.dihedrals)) == (500, 450, 400, 0)
    assert t.n_molecules == 50 and np.all(np.bincount(t.molecules) == 10)
    assert np.all(t.masses == 104.0)
    assert np.all(t.molecules[t.bonds[:, 0]] == t.molecules[t.bonds[:, 1]])
    assert np.all((d.positions >= 0) & (d.positions < d.box))
    bonds_csv = np.loadtxt(V01 / "polystyrene" / "polymer" / "bond.csv", dtype=int) - 1
    angles_csv = np.loadtxt(V01 / "polystyrene" / "polymer" / "angle.csv", dtype=int) - 1
    assert np.array_equal(t.bonds, bonds_csv) and np.array_equal(t.angles, angles_csv)
    # Å -> nm conversion and bond indexing, checked against the independent v0.1 target distribution
    target = np.loadtxt(V01 / "polystyrene" / f"T{T}" / "bondAA_smooth.dist.tgt", usecols=(0, 1))
    target_mean = (target[:, 0] * target[:, 1]).sum() / target[:, 1].sum()
    assert min_image_bonds(d).mean() == pytest.approx(target_mean, rel=0.03)
    # the file has no image flags: chains cross the boundary until made whole
    whole = t.make_whole(d.positions, d.box)
    lengths = np.linalg.norm(whole[t.bonds[:, 0]] - whole[t.bonds[:, 1]], axis=1)
    np.testing.assert_allclose(lengths, min_image_bonds(d), rtol=1e-12)


def test_spce_water_and_its_oxygen_mapping():
    w = read_lammps_data(V01 / "spce_water" / "SPCE_water.data")
    o = read_lammps_data(V01 / "spce_water" / "SPCE_water_oxygen.data")
    assert w.topology.n_particles == 900 and w.topology.n_molecules == 300
    assert w.topology.type_names == ("1", "2") and np.allclose(w.topology.masses[w.topology.types == 1], 15.9994)
    np.testing.assert_allclose(w.box, 2.08020599198, rtol=1e-10)
    np.testing.assert_allclose(w.origin, -1.04010299599, rtol=1e-10)
    oh = np.linalg.norm(np.diff(w.unwrapped_positions()[w.topology.bonds], axis=1)[:, 0], axis=1)
    np.testing.assert_allclose(oh, 0.1, atol=1e-9)  # rigid SPC/E O-H = 1.0 Å
    oxygens = w.topology.select_types(["2"])
    np.testing.assert_array_equal(o.positions, w.positions[oxygens])
    assert o.topology.n_particles == 300 and len(o.topology.bonds) == 0


@pytest.mark.parametrize("units", ["nm", "real"])
def test_round_trip(tmp_path, units):
    d = read_lammps_data(V01 / "polystyrene" / "T300" / "PS.data", type_names=["PS"])
    whole = d.topology.make_whole(d.positions, d.box)
    v = np.random.default_rng(0).normal(size=whole.shape)
    path = tmp_path / "ps.data"
    write_lammps_data(path, d.topology, whole, d.box, velocities=v, units=units)
    back = read_lammps_data(path, units=units)
    t0, t1 = d.topology, back.topology
    assert t1.type_names == ("PS",)  # names travel in the Masses comments
    for name in ("types", "masses", "molecules", "bonds", "bond_types", "angles", "angle_types"):
        np.testing.assert_array_equal(getattr(t1, name), getattr(t0, name), err_msg=name)
    np.testing.assert_allclose(back.box, d.box, rtol=1e-9)
    np.testing.assert_allclose(back.positions, d.positions, atol=1e-8)
    np.testing.assert_allclose(back.unwrapped_positions(), whole, atol=1e-8)  # image flags keep chains whole
    np.testing.assert_allclose(back.velocities, v, rtol=1e-9, atol=1e-12)


SYNTHETIC = """\
synthetic: atomic style with images, shuffled ids, comments
3 atoms
2 atom types
0.0 10.0 xlo xhi
-5.0 5.0 ylo yhi
0.0 20.0 zlo zhi
0.0 0.0 0.0 xy xz yz

Masses

1 18.0 # W
2 32.0 # M

Pair Coeffs # lj/cut

1 0.1 3.0
2 0.2 3.5

Atoms # atomic

3 2 1.0 1.0 1.0 0 0 0
1 1 10.5 0.0 2.0 1 0 -1
2 1 -1.0 4.0 19.0 0 0 0

Velocities

1 0.01 0.0 0.0
2 0.0 0.02 0.0
3 0.0 0.0 -0.03
"""


def test_synthetic_atomic_file(tmp_path):
    path = tmp_path / "syn.data"
    path.write_text(SYNTHETIC)
    d = read_lammps_data(path, units="real")
    assert d.topology.type_names == ("W", "M")
    assert d.atom_ids.tolist() == [1, 2, 3]
    assert d.topology.types.tolist() == [0, 0, 1]
    np.testing.assert_allclose(d.box, [1.0, 1.0, 2.0])
    np.testing.assert_allclose(d.origin, [0.0, -0.5, 0.0])
    # atom 1 sits at x = 10.5 Å outside the box: wrapped to 0.05 nm with its image flag raised by one
    np.testing.assert_allclose(d.positions[0], [0.05, 0.5, 0.2])
    assert d.images[0].tolist() == [2, 0, -1]
    np.testing.assert_allclose(d.positions[1], [0.9, 0.9, 1.9])
    assert d.images[1].tolist() == [-1, 0, 0]
    np.testing.assert_allclose(d.unwrapped_positions()[0], [2.05, 0.5, -1.8])
    np.testing.assert_allclose(d.velocities, [[1.0, 0, 0], [0, 2.0, 0], [0, 0, -3.0]])  # Å/fs -> nm/ps (x100)


def test_errors_and_warnings(tmp_path):
    tri = tmp_path / "tri.data"
    tri.write_text(SYNTHETIC.replace("0.0 0.0 0.0 xy xz yz", "1.0 0.0 0.0 xy xz yz"))
    with pytest.raises(NotImplementedError, match="triclinic"):
        read_lammps_data(tri)

    amb = tmp_path / "amb.data"
    amb.write_text("t\n1 atoms\n1 atom types\n0 1 xlo xhi\n0 1 ylo yhi\n0 1 zlo zhi\n\nMasses\n\n1 1.0\n\n"
                   "Atoms\n\n1 1 0.0 0.5 0.5 0.5\n")
    with pytest.raises(ValueError, match="ambiguous"):
        read_lammps_data(amb)
    assert read_lammps_data(amb, atom_style="charge").charges.tolist() == [0.0]

    short = tmp_path / "short.data"
    short.write_text(SYNTHETIC.replace("3 atoms", "4 atoms"))
    with pytest.raises(ValueError, match="header says 4 atoms"):
        read_lammps_data(short)

    imp = tmp_path / "imp.data"
    imp.write_text(SYNTHETIC.replace("3 atoms\n", "3 atoms\n1 impropers\n"))
    with pytest.warns(UserWarning, match="impropers ignored"):
        read_lammps_data(imp)

    with pytest.raises(ValueError, match="units"):
        read_lammps_data(imp, units="metal")
