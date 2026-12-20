"""fastMD export on the CPU: the written tables, read and interpolated as fastMD does (``fastmd_reference``), must
reproduce DiffCG's JAX energies up to second-order interpolation error. The GPU check of fastMD itself is in
``test_engines.py`` (marker ``fastmd``)."""

import jax.numpy as jnp
import numpy as np
import pytest
from fastmd_reference import FastMDReference, parse_table
from test_evaluate import liquid_frames, liquid_model, random_params
from test_fm import chain_frames

from diffcg.evaluate import FrameEvaluator
from diffcg.export import TableGrid, export_fastmd, tabulate
from diffcg.models import AngleTable, BondPrior, BondTable, DihedralTable, Model, PairPrior, PairTable
from diffcg.topology import Topology

DEFAULT = TableGrid()
FINE = TableGrid(pair_dr=2.5e-4, bond_dr=2.5e-4, angle_step=0.05, dihedral_step=0.05)


def chain_model(top, exclude_bonds=2):
    return Model({
        "pair": PairTable(top.type_names, r_min=0.25, r_cut=0.9, r_on=0.8, n_knots=14),
        "core": PairPrior(top.type_names, form="rn", r_cut=0.9, sigma=0.3, epsilon=0.5),
        "bond": BondTable(["main", "end"], r_min=0.2, r_max=0.8, n_knots=13),
        "bond_prior": BondPrior(["main", "end"], form="harmonic", k=500.0, r0=0.45),
        "angle": AngleTable(["A", "B"], n_knots=19),
        "dihedral": DihedralTable(["chain"], n_knots=12),
    }, exclude_bonds=exclude_bonds)


def chain_params(model):
    p = random_params(model)
    rd = model.terms["dihedral"].knots  # not symmetric in phi: tests the sign convention of the dihedral
    p["dihedral"] = {"chain": jnp.asarray(1.5 * np.cos(rd) + 0.8 * np.sin(rd) + 0.5 * np.sin(2 * rd))}
    return p


def errors(tmp_path, model, params, top, frames, boxes, grid=DEFAULT):
    ev = FrameEvaluator(model, top).prepare(frames, boxes)
    e_jax = np.asarray(ev(params, frames, boxes).energy)
    f_jax = np.asarray(ev.forces(params, frames, boxes))
    exp = export_fastmd(tmp_path, model, params, top, frames[0], boxes[0], kT=2.5, dt=0.002, friction=1.0,
                        skin=0.1, n_steps=10, grid=grid)
    ref = FastMDReference(exp.config_text)
    out = [ref.energy_forces(frames[k], boxes[k]) for k in range(len(frames))]
    return exp, ref, e_jax, np.array([e for e, _ in out]), f_jax, np.stack([f for _, f in out])


def test_pair_tables_reproduce_the_jax_mixture(tmp_path):
    top, frames, boxes = liquid_frames()
    model = liquid_model(top)
    params = random_params(model)
    exp, _, e_jax, e_ref, f_jax, f_ref = errors(tmp_path / "a", model, params, top, frames, boxes)
    assert sorted(exp.tables.pairs) == [(0, 0), (0, 1), (1, 1)]
    assert "rc 0.9\n" in exp.config_text and "nvt_langevin 2.5 2.5 1 1" in exp.config_text
    np.testing.assert_allclose(e_ref, e_jax, rtol=2e-4)
    np.testing.assert_allclose(f_ref, f_jax, atol=1e-3 * np.abs(f_jax).max())
    *_, e_fine, _, _ = errors(tmp_path / "b", model, params, top, frames, boxes, FINE)
    assert np.abs(e_fine - e_jax).max() < 0.5 * np.abs(e_ref - e_jax).max()  # second order in the grid step


def test_bonded_tables_exclusions_and_dihedral_convention(tmp_path):
    top, frames, boxes = chain_frames(n_frames=3)
    model = chain_model(top)
    params = chain_params(model)
    exp, ref, e_jax, e_ref, *_ = errors(tmp_path / "a", model, params, top, frames, boxes)
    n_13 = 4 * 6  # 4 chains of 8 beads
    written = ref.data.topology
    assert len(written.bonds) == len(top.bonds) + n_13
    assert written.bond_types.max() == 2 and np.sum(written.bond_types == 2) == n_13
    assert "bond_harmonic" not in exp.config_text  # fastMD allows one bond style: the zero type is a table
    assert "BOND_2 force" in exp.config_text and np.all(np.array(ref.bond[2][1:]) == 0)
    np.testing.assert_array_equal(written.angles, top.angles)
    np.testing.assert_array_equal(written.dihedrals, top.dihedrals)
    np.testing.assert_allclose(written.masses, top.masses)
    np.testing.assert_allclose(e_ref, e_jax, rtol=2e-4)
    *_, e_fine, _, _ = errors(tmp_path / "b", model, params, top, frames, boxes, FINE)
    assert np.abs(e_fine - e_jax).max() < 0.5 * np.abs(e_ref - e_jax).max()
    x, _, e = parse_table(exp.table_paths[("dihedral", 0)][0], "DIHEDRAL_0", "dihedral")
    assert len(x) == 3601 and e[0] == e[-1]


def test_one_to_four_exclusions(tmp_path):
    top, frames, boxes = chain_frames(n_frames=2)
    model = chain_model(top, exclude_bonds=3)
    params = chain_params(model)
    _, ref, e_jax, e_ref, *_ = errors(tmp_path, model, params, top, frames, boxes)
    assert len(ref.data.topology.bonds) == len(top.bonds) + 4 * (6 + 5)  # 1-3 and 1-4 pairs
    np.testing.assert_allclose(e_ref, e_jax, rtol=2e-4)


def test_uncovered_terms_fene_and_errors(tmp_path):
    top, frames, boxes = chain_frames(n_frames=2)
    # no dihedral or angle terms, bond type "end" not covered: dihedrals/angles dropped, "end" bonds get zero force
    model = Model({
        "core": PairPrior(top.type_names, form="rn", r_cut=0.9, sigma=0.3, epsilon=0.5),
        "fene": BondPrior(["main"], form="fene", k=30.0, r0=0.7),
    }, exclude_bonds=2)  # (with 1-3 pairs in the r^-12 core of these random walks, E ~ 1e7 kJ/mol)
    params = model.init_params()
    exp, ref, e_jax, e_ref, *_ = errors(tmp_path / "a", model, params, top, frames, boxes)
    written = ref.data.topology
    assert len(written.angles) == 0 and len(written.dihedrals) == 0
    end = np.r_[top.bond_types == 1, np.ones(len(written.bonds) - len(top.bonds), bool)]
    np.testing.assert_array_equal(written.bond_types[end], 2)  # uncovered bonds and 1-3 exclusions: zero force
    np.testing.assert_array_equal(written.bond_types[~end], 0)
    assert "BOND_2 force" in exp.config_text and "bond_harmonic" not in exp.config_text
    r = exp.tables.bonds[0][0]
    assert r[-1] < 0.7 and r[-1] > 0.69  # the FENE table stops just inside r0
    np.testing.assert_allclose(e_ref, e_jax, rtol=2e-4)

    # no bonded terms at all: every bond (and exclusion) gets the zero type as bond_harmonic, no bond table
    pairs_only = Model({"core": PairPrior(top.type_names, form="rn", r_cut=0.9, sigma=0.3, epsilon=0.5)},
                       exclude_bonds=2)
    exp, ref, e_jax, e_ref, *_ = errors(tmp_path / "c", pairs_only, pairs_only.init_params(), top, frames, boxes)
    assert "bond_harmonic 2 0 0" in exp.config_text and "bond_table" not in exp.config_text
    assert set(ref.data.topology.bond_types.tolist()) == {2}
    np.testing.assert_allclose(e_ref, e_jax, rtol=2e-4)

    # no pair terms: every type pair gets a zero LJ entry, no exclusion bonds
    bonded = Model({k: v for k, v in chain_model(top).terms.items() if k not in ("pair", "core")})
    exp, ref, e_jax, e_ref, *_ = errors(tmp_path / "d", bonded, chain_params(bonded), top, frames, boxes)
    assert all(f"lj {a} {b} 0 0" in exp.config_text for a, b in ((0, 0), (0, 1), (1, 1)))
    assert "\ntable " not in exp.config_text and len(ref.data.topology.bonds) == len(top.bonds)
    np.testing.assert_allclose(e_ref, e_jax, rtol=2e-4)

    with pytest.raises(ValueError, match="exclude_bonds"):
        export_fastmd(tmp_path / "b", chain_model(top, exclude_bonds=0), chain_params(chain_model(top)), top,
                      frames[0], boxes[0], kT=2.5, dt=0.002, friction=1.0, skin=0.1, n_steps=10)
    many = Topology(type_names=tuple(f"T{k}" for k in range(17)), types=np.arange(17), masses=1.0)
    with pytest.raises(ValueError, match="at most 16"):
        tabulate(Model({"core": PairPrior(many.type_names, form="rn", r_cut=0.9, sigma=0.3, epsilon=0.5)}),
                 {"core": None}, many)
