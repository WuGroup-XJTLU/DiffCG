import numpy as np
import pytest

from diffcg.io import read_lammps_dump
from diffcg.mapping import Mapping, groups_by_molecule, mapping_from_groups
from diffcg.topology import Topology, angles_and_dihedrals
from diffcg.units import KJ_PER_KCAL


def test_angles_and_dihedrals_of_branched_and_ring_graphs():
    # star: 0 bonded to 1, 2, 3; then 3-4
    ang, dih = angles_and_dihedrals([[0, 1], [0, 2], [0, 3], [3, 4]], 5)
    assert sorted(map(tuple, ang)) == [(0, 3, 4), (1, 0, 2), (1, 0, 3), (2, 0, 3)]
    assert sorted(map(tuple, dih)) == [(1, 0, 3, 4), (2, 0, 3, 4)]
    # four-membered ring: 4 angles, 4 dihedrals; three-membered ring: 3 angles, no dihedrals
    ang, dih = angles_and_dihedrals([[0, 1], [1, 2], [2, 3], [3, 0]], 4)
    assert len(ang) == 4 and len(dih) == 4
    ang, dih = angles_and_dihedrals([[0, 1], [1, 2], [2, 0]], 3)
    assert len(ang) == 3 and len(dih) == 0


def test_topology_from_bonds_names_bonded_types_by_bead_types():
    top = Topology.from_bonds(["A", "B"], [0, 1, 1, 0, 0, 0], 2.0, [[0, 1], [1, 2], [2, 3], [3, 4]])
    assert top.bond_type_names == ("A-A", "A-B", "B-B")
    assert [top.bond_type_names[t] for t in top.bond_types] == ["A-B", "B-B", "A-B", "A-A"]
    assert top.angle_type_names == ("A-A-B", "A-B-B")
    assert top.dihedral_type_names == ("A-A-B-B", "A-B-B-A")
    assert top.molecules.tolist() == [0, 0, 0, 0, 0, 1]
    no_dih = Topology.from_bonds(["A"], [0, 0, 0, 0], 1.0, [[0, 1], [1, 2], [2, 3]], dihedrals=False)
    assert len(no_dih.angles) == 2 and len(no_dih.dihedrals) == 0


def water_like(n_mol=4, box=1.2, seed=0):
    """Three-atom molecules (masses 16, 1, 1), some straddling the box edge."""
    rng = np.random.default_rng(seed)
    centre = rng.uniform(0, box, (n_mol, 3))
    centre[0] = [box - 0.01, 0.005, box / 2]  # across two faces
    offsets = np.array([[0.0, 0.0, 0.0], [0.08, 0.05, 0.0], [-0.08, 0.05, 0.02]])
    x = (centre[:, None, :] + offsets[None]).reshape(-1, 3)
    masses = np.tile([16.0, 1.0, 1.0], n_mol)
    return np.mod(x, box), masses, centre, offsets


def test_com_positions_across_the_boundary_and_summed_forces():
    box = np.full(3, 1.2)
    x, masses, centre, offsets = water_like(box=1.2)
    groups = groups_by_molecule([[0, 1, 2]], 4, 3)
    m = mapping_from_groups(groups, ["W"] * 4, n_atoms=12, atom_masses=masses)
    com = centre + (offsets * np.array([16, 1, 1])[:, None]).sum(0) / 18
    np.testing.assert_allclose(m.positions(x, box), np.mod(com, box), atol=1e-12)
    np.testing.assert_allclose(m.topology.masses, 18.0)
    f = np.random.default_rng(1).normal(size=(12, 3))
    np.testing.assert_allclose(m.forces(f), f.reshape(4, 3, 3).sum(1), atol=1e-12)
    # several frames at once agree with frame by frame
    xs = np.stack([x, np.mod(x + 0.3, 1.2)])
    fs = np.stack([f, 2 * f])
    boxes = np.stack([box, box])
    np.testing.assert_allclose(m.positions(xs, boxes)[1], m.positions(xs[1], box), atol=1e-12)
    np.testing.assert_allclose(m.forces(fs)[1], m.forces(fs[1]), atol=1e-12)
    # centre of geometry
    cog = mapping_from_groups(groups, ["W"] * 4, n_atoms=12, weighting="cog", bead_masses=18.0)
    np.testing.assert_allclose(cog.positions(x, box), np.mod(centre + offsets.mean(0), box), atol=1e-12)


def test_unmapped_atoms_cg_bonds_and_errors():
    # chain of 7 atoms; atom 6 is a virtual site left out; beads {0,1}, {2,3}, {4,5}
    masses = np.ones(7)
    m = mapping_from_groups([[0, 1], [2, 3], [4, 5]], ["A", "B", "A"], n_atoms=7, atom_masses=masses,
                            aa_bonds=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]])
    assert m.topology.bonds.tolist() == [[0, 1], [1, 2]]
    assert m.topology.angle_type_names == ("A-B-A",) and len(m.topology.dihedrals) == 0
    f = np.arange(21.0).reshape(7, 3)
    np.testing.assert_allclose(m.forces(f), [f[0] + f[1], f[2] + f[3], f[4] + f[5]])
    assert m.atom_bead[6] == -1 and m.weights[6] == 0
    with pytest.raises(ValueError, match="overlapping"):
        mapping_from_groups([[0, 1], [1, 2]], ["A", "A"], n_atoms=3, atom_masses=np.ones(3))
    with pytest.raises(ValueError, match="sum to one"):
        Mapping(np.array([0, 0]), np.array([0.5, 0.6]), Topology(("A",), [0], 1.0))
    with pytest.raises(ValueError, match="at least one atom"):
        Mapping(np.array([0, 0]), np.array([0.5, 0.5]), Topology(("A",), [0, 0], 1.0))


DUMP = """ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
3
ITEM: BOX BOUNDS pp pp pp
-5.0 5.0
0.0 10.0
0.0 20.0
ITEM: ATOMS id type xs ys zs ix iy iz fx fy fz
3 2 0.5 0.5 0.5 0 0 0 1.0 0.0 0.0
1 1 0.1 0.2 0.3 1 0 -1 0.0 2.0 0.0
2 1 0.9 0.9 0.9 0 0 0 0.0 0.0 3.0
ITEM: TIMESTEP
200
ITEM: NUMBER OF ATOMS
3
ITEM: BOX BOUNDS pp pp pp
-5.0 5.0
0.0 10.0
0.0 20.0
ITEM: ATOMS id type xs ys zs ix iy iz fx fy fz
1 1 0.2 0.2 0.3 0 0 0 0.0 0.0 0.0
2 1 0.9 0.9 0.9 0 0 0 0.0 0.0 0.0
3 2 0.5 0.5 0.5 0 0 0 0.0 0.0 0.0
"""


def test_read_lammps_dump_real_units(tmp_path):
    p = tmp_path / "f.dump"
    p.write_text(DUMP)
    d = read_lammps_dump(p, units="real")
    assert d.n_frames == 2 and d.timesteps.tolist() == [100, 200]
    assert d.ids.tolist() == [1, 2, 3] and d.types.tolist() == [1, 1, 2]
    np.testing.assert_allclose(d.boxes[0], [1.0, 1.0, 2.0])
    # atom 1: scaled (0.1, 0.2, 0.3) with images (1, 0, -1), relative to the box origin, in nm
    np.testing.assert_allclose(d.positions[0, 0], [0.1 + 1.0, 0.2, 0.6 - 2.0])
    np.testing.assert_allclose(d.forces[0, 1], [0.0, 0.0, 3.0 * KJ_PER_KCAL * 10])
    assert d.velocities is None
    one = read_lammps_dump(p, units="real", every=2)
    assert one.timesteps.tolist() == [100]
    assert read_lammps_dump(p, units="real", max_frames=1).n_frames == 1
