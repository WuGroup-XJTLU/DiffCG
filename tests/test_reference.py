import os
from pathlib import Path

import numpy as np
import pytest

from diffcg.io import read_lammps_data
from diffcg.observables import RDF, AngleDistribution, BondDistribution
from diffcg.reference import (
    Reference,
    Target,
    load_reference,
    read_votca_table,
    reference_from_diffcg_water,
    reference_from_v01,
    save_reference,
)

FIX = Path(__file__).parent / "fixtures" / "v01"
PS = FIX / "polystyrene" / "T500"
V01_FILES = {"rdf": ("nb_smoothed.dist.tgt", "1-1"), "bond": ("bondAA_smooth.dist.tgt", "1"),
             "angle": ("angleAAA.dist.tgt", "1"), "dihedral": ("dihedralAAAA.dist.tgt", "1")}


def test_v01_polystyrene_targets_and_interpolation():
    ref = reference_from_v01(PS, "T500", V01_FILES, temperature=500.0)
    x, y = read_votca_table(PS / "bondAA_smooth.dist.tgt")
    np.testing.assert_array_equal(ref.targets["bond"].row("1"), y)
    # on the table's own grid the interpolation returns the table
    assert y[400:420].min() > 0.1
    np.testing.assert_allclose(ref.targets["bond"].on(x[400:420], rows=["1"])[0], y[400:420], rtol=1e-12)
    # observables of the PS topology can be matched by row name and grid
    top = read_lammps_data(PS / "PS.data").topology
    bdf = BondDistribution(top, r_max=1.0, nbins=100)
    t = ref.targets["bond"].on(bdf.centres, rows=bdf.names)
    assert t.shape == (1, 100) and abs(np.sum(t) * bdf.grid.width - 1) < 0.01
    adf = AngleDistribution(top, nbins=60)
    assert ref.targets["angle"].on(adf.centres, rows=adf.names).shape == (1, 60)
    rdf = RDF(top, r_cut=1.5, nbins=50, selection="inter")
    assert ref.targets["rdf"].on(rdf.centres, rows=rdf.names).shape == (1, 50)
    with pytest.raises(ValueError, match="outside"):
        ref.targets["rdf"].on([0.5, 5.0])


def test_save_load_round_trip(tmp_path):
    t = Target(np.linspace(0, 1, 11), np.vstack([np.arange(11.0), np.ones(11)]), 0.1 * np.ones((2, 11)),
               ("A-A", "A-B"), "test kernel")
    ref = Reference("s1", 300.0, {"rdf": t}, {"pressure_bar": (1.5, 0.2), "density_g_cm3": (0.9, None)},
                    np.zeros((4, 3)), np.ones(3), {"source": "unit test"})
    back = load_reference(save_reference(tmp_path / "ref", ref))
    assert back.name == "s1" and back.temperature == 300.0 and back.manifest == {"source": "unit test"}
    np.testing.assert_array_equal(back.targets["rdf"].values, t.values)
    np.testing.assert_array_equal(back.targets["rdf"].error, t.error)
    assert back.targets["rdf"].rows == ("A-A", "A-B") and back.targets["rdf"].definition == "test kernel"
    assert back.scalars == {"pressure_bar": (1.5, 0.2), "density_g_cm3": (0.9, None)}
    np.testing.assert_array_equal(back.box, np.ones(3))
    np.testing.assert_allclose(back.targets["rdf"].on([0.25], rows=["A-B"]), [[1.0]])
    np.testing.assert_allclose(back.targets["rdf"].on([0.25], quantity="error"), [[0.1], [0.1]])
    with pytest.raises(ValueError, match="row names"):
        Target(np.arange(3.0), np.ones((2, 3)), rows=("A",))


def fake_water_npz(path):
    r = np.linspace(0, 1.03, 311)
    th = np.linspace(np.pi / 300, np.pi - np.pi / 300, 150)
    np.savez(path, model=np.array("tip4pice"), phase=np.array("ice"), mapping=np.array("o-site-v1"),
             temperature=np.array(270.0), rdf=np.column_stack([r, 1 + np.sin(r)]), rdf_err=np.full(311, 0.01),
             rdf_definition=np.array("trainer kernel"), adf=np.column_stack([th, np.sin(th) / 2]),
             adf_err=np.full(150, 0.02), pressure_bar=np.array(-2.26), pressure_bar_err=np.array(2.67),
             density_npt_kg_m3=np.array(905.7), density_npt_kg_m3_err=np.array(0.04),
             r_init=np.zeros((8, 3)), box=np.array([1.0, 2.0, 3.0]), preps=np.array([0, 1, 2]))


def test_diffcg_water_converter(tmp_path):
    fake_water_npz(tmp_path / "w.npz")
    ref = reference_from_diffcg_water(tmp_path / "w.npz")
    assert ref.name == "ice_T270" and ref.temperature == 270.0
    np.testing.assert_allclose(ref.scalar("density_g_cm3"), 0.9057)
    np.testing.assert_allclose(ref.scalars["density_g_cm3"][1], 4e-5)
    assert ref.targets["rdf"].rows == ("A-A",) and ref.targets["rdf"].values.shape == (1, 311)
    assert ref.manifest["mapping"] == "o-site-v1" and ref.manifest["preps"] == [0, 1, 2]
    np.testing.assert_array_equal(ref.box, [1.0, 2.0, 3.0])


@pytest.mark.skipif(not os.environ.get("DIFFCG_WATER_TARGETS"), reason="set DIFFCG_WATER_TARGETS to a targets/ dir")
def test_real_diffcg_water_targets_match_rdf_grid():
    d = Path(os.environ["DIFFCG_WATER_TARGETS"])
    ref = reference_from_diffcg_water(min(d.glob("*_osite.npz")))
    # the trainer grid: 300 chemtrain bins on [0, 1] nm (+ 10 beyond, g(0) = 0 prepended)
    x = ref.targets["rdf"].x
    np.testing.assert_allclose(x[1:301], (np.arange(300) + 0.5) / 300, atol=1e-9)
    assert ref.targets["rdf"].on(x[1:301]).shape == (1, 300)
