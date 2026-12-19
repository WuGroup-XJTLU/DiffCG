import math

import pytest

import diffcg
from diffcg import units


def test_package_imports_with_m3md():
    import m3md

    assert diffcg.__version__.startswith("2.")
    assert hasattr(m3md, "langevin_baoab")


def test_kT_at_300K():
    assert units.kT(300.0) == pytest.approx(2.494338785, rel=1e-9)


def test_one_bar_in_internal_units():
    # 1 bar = 1e5 Pa = 1e5 * N_A * 1e-27 / 1e3 kJ mol^-1 nm^-3 = 0.0602214076
    assert units.bar_to_internal(1.0) == pytest.approx(0.0602214076, rel=1e-12)
    assert units.BAR_PER_KJ_MOL_NM3 == pytest.approx(16.6053906717, rel=1e-10)


def test_pressure_round_trip():
    for p in (-250.0, 0.0, 1.0, 1.0e4):
        assert units.internal_to_bar(units.bar_to_internal(p)) == pytest.approx(p, rel=1e-12, abs=1e-12)


def test_density_of_water():
    # 1000 H2O (18.01528 g/mol) in a 3.1 nm cube (29.791 nm^3): 1.00416 g/cm^3
    rho = units.density_g_cm3(1000 * 18.01528, 3.1**3)
    assert rho == pytest.approx(18015.28 / (3.1**3 * 1e-21) / units.AVOGADRO, rel=1e-12)
    assert rho == pytest.approx(1.00416, abs=1e-5)


def test_lammps_real_conversions():
    assert 46.29037 * units.NM_PER_ANGSTROM == pytest.approx(4.629037)
    assert 1.0 * units.KJ_PER_KCAL == 4.184
    assert 2.0 * units.PS_PER_FS == pytest.approx(0.002)
    assert math.isclose(units.G_CM3_PER_AMU_NM3, 1.66053906717e-3, rel_tol=1e-10)
