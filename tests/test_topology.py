import numpy as np
import pytest

from diffcg.topology import Topology, pair_name


def chain(n, n_types=1):
    return Topology(
        type_names=tuple("ABC"[:n_types]),
        types=np.arange(n) % n_types,
        masses=1.0,
        bonds=[(k, k + 1) for k in range(n - 1)],
    )


def test_defaults_and_sizes():
    t = chain(5)
    assert t.n_particles == 5 and t.n_types == 1 and t.n_molecules == 1
    assert t.masses.shape == (5,) and t.total_mass == 5.0
    assert t.bond_types.tolist() == [0, 0, 0, 0] and t.bond_type_names == ("1",)
    assert t.angles.shape == (0, 3) and t.dihedrals.shape == (0, 4)
    assert t.angle_type_names == () and t.dihedral_type_names == ()


@pytest.mark.parametrize("n", [2, 5, 10])
def test_chain_exclusion_counts(n):
    t = chain(n)
    counts = [len(t.excluded_pairs(k)) for k in (0, 1, 2, 3)]
    assert counts == [0, n - 1, (n - 1) + max(n - 2, 0), (n - 1) + max(n - 2, 0) + max(n - 3, 0)]


def test_exclusions_ring_and_star():
    ring = Topology(type_names=("A",), types=np.zeros(6), masses=1.0, bonds=[(k, (k + 1) % 6) for k in range(6)])
    assert len(ring.excluded_pairs(1)) == 6
    assert len(ring.excluded_pairs(2)) == 12
    assert len(ring.excluded_pairs(3)) == 15  # every pair of a 6-ring is at most 3 bonds apart
    star = Topology(type_names=("A",), types=np.zeros(4), masses=1.0, bonds=[(0, 1), (0, 2), (0, 3)])
    assert star.excluded_pairs(2).tolist() == [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]


def test_excluded_pairs_are_sorted_unique_upper():
    p = chain(8).excluded_pairs(3)
    assert np.all(p[:, 0] < p[:, 1])
    assert len(np.unique(p, axis=0)) == len(p)
    assert p.tolist() == sorted(p.tolist())


def test_pair_types():
    t = Topology(type_names=("A", "B", "C"), types=[0, 1, 2], masses=1.0)
    assert t.pair_type_names == ("A-A", "A-B", "A-C", "B-B", "B-C", "C-C")
    table = t.pair_type_table()
    assert np.array_equal(table, table.T)
    assert [t.pair_type_names[table[a, b]] for a, b in [(1, 0), (2, 1), (2, 2)]] == ["A-B", "B-C", "C-C"]
    assert pair_name("B", "A") == "A-B"


def test_select_types():
    t = Topology(type_names=("W", "M"), types=[0, 1, 1, 0, 1], masses=[18.0, 32.0, 32.0, 18.0, 32.0])
    assert t.select_types(["M"]).tolist() == [1, 2, 4]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"type_names": ("A",), "types": [0, 1], "masses": 1.0}, "types index"),
        ({"type_names": ("A", "A"), "types": [0], "masses": 1.0}, "duplicate"),
        ({"type_names": ("A",), "types": [0, 0], "masses": [1.0, 0.0]}, "positive"),
        ({"type_names": ("A",), "types": [0, 0], "masses": 1.0, "bonds": [(0, 2)]}, "bonds index"),
        ({"type_names": ("A",), "types": [0, 0, 0], "masses": 1.0, "angles": [(0, 1, 0)]}, "repeated"),
        (
            {"type_names": ("A",), "types": [0, 0], "masses": 1.0,
             "bonds": [(0, 1)], "bond_types": [1], "bond_type_names": ("x",)},
            "bond_types index",
        ),
        ({"type_names": ("A",), "types": [0, 0], "masses": 1.0, "molecules": [0]}, "molecules"),
    ],
)
def test_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Topology(**kwargs)


def test_make_whole_reconnects_chain_across_boundary():
    box = np.array([2.0, 2.0, 2.0])
    straight = np.array([[0.2 * k + 0.1, 1.0, 1.0] for k in range(15)])  # 2.8 nm long: wraps once
    wrapped = straight % box
    t = chain(15)
    whole = t.make_whole(wrapped, box)
    bonds = np.linalg.norm(np.diff(whole, axis=0), axis=1)
    np.testing.assert_allclose(bonds, 0.2, atol=1e-12)
    np.testing.assert_allclose(whole - whole[0], straight - straight[0], atol=1e-12)


def test_make_whole_leaves_unbonded_beads():
    t = Topology(type_names=("A",), types=[0, 0], masses=1.0)
    x = np.array([[0.1, 0.1, 0.1], [1.9, 1.9, 1.9]])
    np.testing.assert_array_equal(t.make_whole(x, np.full(3, 2.0)), x)
