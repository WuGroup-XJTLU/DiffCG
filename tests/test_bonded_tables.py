from pathlib import Path

import jax
import jax.numpy as jnp
import m3md
import numpy as np
import pytest

from diffcg.io import read_lammps_data
from diffcg.models import AngleTable, BondTable, DihedralTable
from diffcg.topology import Topology

BOX = 2.5
PS = Path(__file__).parent / "fixtures" / "v01" / "polystyrene" / "T500" / "PS.data"


def chain_system(n_chains=3, n_per=7, bond=0.45, seed=0):
    """Random-walk chains of alternating A/B beads; bond types A-B and B-A ends, two angle types."""
    rng = np.random.default_rng(seed)
    pos, types, bonds, angles, dihedrals = [], [], [], [], []
    for c in range(n_chains):
        base = c * n_per
        x = rng.uniform(0, BOX, 3)
        for k in range(n_per):
            if k:
                step = rng.normal(size=3)
                x = x + bond * (1 + 0.1 * rng.normal()) * step / np.linalg.norm(step)
            pos.append(x.copy())
            types.append(k % 2)
        bonds += [[base + k, base + k + 1] for k in range(n_per - 1)]
        angles += [[base + k, base + k + 1, base + k + 2] for k in range(n_per - 2)]
        dihedrals += [[base + k, base + k + 1, base + k + 2, base + k + 3] for k in range(n_per - 3)]
    types = np.array(types)
    bonds, angles, dihedrals = np.array(bonds), np.array(angles), np.array(dihedrals)
    top = Topology(
        type_names=("A", "B"), types=types, masses=1.0, molecules=np.repeat(np.arange(n_chains), n_per),
        bonds=bonds, bond_types=(np.arange(len(bonds)) % 3 == 0).astype(int), bond_type_names=("main", "end"),
        angles=angles, angle_types=types[angles[:, 1]], angle_type_names=("A", "B"),
        dihedrals=dihedrals, dihedral_types=np.zeros(len(dihedrals), int), dihedral_type_names=("chain",),
    )
    unwrapped = np.asarray(pos)
    state = m3md.from_system(jnp.asarray(unwrapped % BOX), species=jnp.asarray(types), cell=jnp.full(3, BOX))
    return top, state, unwrapped


def with_positions(state, pos):
    import dataclasses

    return dataclasses.replace(state, particles=dataclasses.replace(state.particles, position=pos))


def fd_forces(pot, params, state, eps=1e-6):
    pos = np.asarray(state.particles.position)
    fd = np.zeros_like(pos)
    for a in range(pos.shape[0]):
        for d in range(3):
            p, m = pos.copy(), pos.copy()
            p[a, d] += eps
            m[a, d] -= eps
            ep = pot.energy_per_system(params, with_positions(state, jnp.asarray(p)), None).sum()
            em = pot.energy_per_system(params, with_positions(state, jnp.asarray(m)), None).sum()
            fd[a, d] = -(ep - em) / (2 * eps)
    return fd


TABLES = {
    "bond": lambda: BondTable(("main", "end"), r_min=0.3, r_max=0.6, n_knots=12),
    "angle": lambda: AngleTable(("A", "B"), n_knots=16),
    "dihedral": lambda: DihedralTable(("chain",), n_knots=18),
}


def coordinate(kind, state, idx):
    return {"bond": m3md.bond_lengths, "angle": m3md.bond_angles, "dihedral": m3md.dihedral_angles}[kind](
        state, idx
    )


def random_params(table, seed=2):
    rng = np.random.default_rng(seed)
    return {name: jnp.asarray(rng.normal(size=table.spline.n_knots) * 5.0) for name in table.type_names}


@pytest.mark.parametrize("kind", list(TABLES))
def test_energy_equals_spline_of_coordinate(kind):
    top, state, _ = chain_system()
    table = TABLES[kind]()
    params = random_params(table)
    idx, rows = table.terms(top)
    x = np.asarray(coordinate(kind, state, idx))
    expected = sum(float(table.spline(params[table.type_names[r]], xx)) for r, xx in zip(rows, x))
    out = table.potential(top)(params, state)
    np.testing.assert_allclose(out.energy, [expected], rtol=1e-10)
    np.testing.assert_allclose(table.energy(params, x, rows).sum(), expected, rtol=1e-10)


@pytest.mark.parametrize("kind", list(TABLES))
def test_forces_and_virial(kind):
    top, state, unwrapped = chain_system()
    table = TABLES[kind]()
    params = random_params(table)
    pot = table.potential(top)
    out = pot(params, state, virial=True)
    assert float(np.abs(out.forces).max()) > 1.0
    np.testing.assert_allclose(out.forces, fd_forces(pot, params, state), rtol=1e-6, atol=1e-6)
    # intramolecular terms: W = sum_i r_i x F_i with unwrapped positions
    np.testing.assert_allclose(
        out.virial[0], np.einsum("na,nb->ab", unwrapped, np.asarray(out.forces)), atol=1e-8
    )


@pytest.mark.parametrize("kind", list(TABLES))
def test_knot_gradient_is_basis_sum(kind):
    # U is linear in the knot values: dU/dy_k(type) = sum over terms of that type of phi_k(x)
    top, state, _ = chain_system()
    table = TABLES[kind]()
    pot = table.potential(top)
    g = jax.grad(lambda p: pot.energy_per_system(p, state, None).sum())(random_params(table))
    idx, rows = table.terms(top)
    phi = table.spline.basis(np.asarray(coordinate(kind, state, idx)))
    for r, name in enumerate(table.type_names):
        np.testing.assert_allclose(g[name], phi[rows == r].sum(0), atol=1e-10)


def test_tables_reproduce_analytic_potentials():
    top, state, _ = chain_system()
    # harmonic angle 0.5 k (theta - theta0)^2 and periodic dihedral k (1 + cos(3 phi - phi0))
    k_a, th0, k_d, phi0 = 80.0, 2.0, 4.0, 0.3
    at = AngleTable(("A", "B"), n_knots=60)
    dt = DihedralTable(("chain",), n_knots=72)
    pa = {n: jnp.asarray(0.5 * k_a * (at.knots - th0) ** 2) for n in at.type_names}
    pd = {"chain": jnp.asarray(k_d * (1 + np.cos(3 * dt.knots - phi0)))}
    ref_a = m3md.harmonic_angles(top.angles)({"k": k_a, "theta0": th0}, state)
    ref_d = m3md.periodic_dihedrals(top.dihedrals)({"k": k_d, "n": 3.0, "phi0": phi0}, state)
    for table, params, ref in ((at, pa, ref_a), (dt, pd, ref_d)):
        out = table.potential(top)(params, state)
        np.testing.assert_allclose(out.energy, ref.energy, rtol=1e-4)
        np.testing.assert_allclose(out.forces, ref.forces, atol=2e-3 * float(np.abs(ref.forces).max()))


def test_dihedral_table_is_periodic():
    dt = DihedralTable(("chain",), n_knots=12)
    y = np.random.default_rng(0).normal(size=12)
    s = dt.spline
    for x in (np.pi - 1e-9, -np.pi + 1e-9, np.pi, -np.pi):
        np.testing.assert_allclose(float(s(y, x)), float(s(y, x + 2 * np.pi)), atol=1e-12)
    np.testing.assert_allclose(float(s(y, np.pi - 1e-7)), float(s(y, -np.pi + 1e-7)), atol=1e-5)
    np.testing.assert_allclose(float(s.derivative(y, np.pi - 1e-9)), float(s.derivative(y, -np.pi + 1e-9)),
                               atol=1e-6)


def test_subset_of_types_and_errors():
    top, _, _ = chain_system()
    only_end = BondTable(("end",), r_min=0.3, r_max=0.6, n_knots=8)
    idx, rows = only_end.terms(top)
    np.testing.assert_array_equal(idx, top.bonds[top.bond_types == 1])
    assert np.all(rows == 0)
    with pytest.raises(ValueError, match="not in the topology"):
        BondTable(("missing",), r_min=0.3, r_max=0.6, n_knots=8).terms(top)
    with pytest.raises(ValueError, match="distinct"):
        AngleTable(("A", "A"), n_knots=8)
    with pytest.raises(ValueError, match="theta"):
        AngleTable(("A",), n_knots=8, theta_max=4.0)
    no_dihedrals = Topology(type_names=("A",), types=np.zeros(3, int), masses=1.0, bonds=[[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="not in the topology"):
        DihedralTable(("chain",), n_knots=8).potential(no_dihedrals)


def test_polystyrene_bond_and_angle_tables():
    data = read_lammps_data(PS)
    top = data.topology
    state = m3md.from_system(jnp.asarray(data.positions), species=jnp.asarray(top.types),
                             cell=jnp.asarray(data.box))
    bt = BondTable(top.bond_type_names, r_min=0.3, r_max=0.6, n_knots=20)
    at = AngleTable(top.angle_type_names, n_knots=30)
    # bond lengths through m3md (minimum image) agree with the whole molecules from the topology
    whole = top.make_whole(data.positions, data.box)
    ref = np.linalg.norm(whole[top.bonds[:, 1]] - whole[top.bonds[:, 0]], axis=1)
    np.testing.assert_allclose(m3md.bond_lengths(state, top.bonds), ref, rtol=1e-10)
    pot = m3md.sum_potentials(bond=bt.potential(top), angle=at.potential(top))
    params = {"bond": bt.init_params(1.0), "angle": at.init_params(0.5)}
    out = pot(params, state, virial=True)
    # constant tables: energy = value x number of terms, no forces
    np.testing.assert_allclose(out.energy, [1.0 * len(top.bonds) + 0.5 * len(top.angles)], rtol=1e-10)
    np.testing.assert_allclose(out.forces, 0.0, atol=1e-9)
