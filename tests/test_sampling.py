import dataclasses

import jax
import numpy as np
import pytest

from diffcg import units
from diffcg.evaluate import FrameEvaluator
from diffcg.models import BondPrior, Model, PairPrior
from diffcg.sampling import M3MDSampler
from diffcg.statepoint import Configuration, SamplingSettings, StatePoint
from diffcg.topology import Topology


def lj_statepoint(n_side=4, spacing=0.42, T=300.0, **sampling):
    g = np.stack(np.meshgrid(*[np.arange(n_side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = (g + 0.5) * spacing
    box = np.full(3, n_side * spacing)
    n = len(pos)
    top = Topology(type_names=("A", "B"), types=np.arange(n) % 2, masses=40.0, molecules=np.arange(n))
    settings = SamplingSettings(**{"dt": 0.004, "friction": 2.0, "n_equilibrate": 200, "n_frames": 20, "stride": 20,
                                   "chunk_frames": 5, **sampling})
    return StatePoint("lj", top, T, Configuration(pos, box), settings)


def lj_model(top):
    return Model({"lj": PairPrior(top.type_names, form="lj", r_cut=0.9, r_on=0.8, sigma=0.34, epsilon=1.0)})


def test_sample_shapes_energies_and_reproducibility():
    sp = lj_statepoint()
    model = lj_model(sp.topology)
    params = model.init_params()
    sampler = M3MDSampler(model)
    ens, end = sampler.sample(params, sp, None, 0)
    n = sp.topology.n_particles
    assert ens.positions.shape == (20, n, 3) and ens.boxes.shape == (20, 3) and ens.kinetic.shape == (20,)
    # U_eta from the evaluator equals the energy the integrator saw at each stored frame
    assert ens.metadata["max_abs_u_md_minus_u_eta_kT"] < 1e-6
    np.testing.assert_allclose(ens.u_eta, FrameEvaluator(model, sp.topology).prepare(ens.positions, ens.boxes)
                               .energies(params, ens.positions, ens.boxes), rtol=1e-10)
    assert end.positions.shape == (n, 3) and end.velocities.shape == (n, 3)
    ens2, _ = sampler.sample(params, sp, None, 0)
    np.testing.assert_allclose(ens2.positions, ens.positions, rtol=0, atol=1e-10)
    ens3, _ = sampler.sample(params, sp, None, 1)
    assert not np.allclose(ens3.positions, ens.positions)
    # continuing from the end configuration keeps going from there
    ens4, _ = sampler.sample(params, sp, end, 2)
    assert ens4.n_frames == 20


def test_neighbour_overflow_reruns_the_chunk():
    sp = lj_statepoint()
    model = lj_model(sp.topology)
    params = model.init_params()
    ref, _ = M3MDSampler(model).sample(params, sp, None, 3)
    small = M3MDSampler(model)
    orig = model.neighbor_builder

    def tiny_builder(top, **kw):  # start from a list far too small for the system
        b = orig(top, **kw)
        return dataclasses.replace(b, capacity_multiplier=0.05)

    model.neighbor_builder = tiny_builder
    try:
        got, _ = small.sample(params, sp, None, 3)
    finally:
        del model.neighbor_builder
    assert got.metadata["neighbour_capacity"] > 0
    # the overflowing chunks were rerun, so the trajectory equals the one with an adequate list (up to summation order)
    np.testing.assert_allclose(got.positions, ref.positions, rtol=0, atol=1e-8)


def test_temperature_and_harmonic_equipartition():
    # dimers with stiff harmonic bonds, no pair terms: <K> = 3/2 N kT and <U_bond> ~ kT/2 per bond
    n_mol, T = 60, 350.0
    rng = np.random.default_rng(0)
    centres = rng.uniform(0, 5.0, (n_mol, 3))
    pos = np.concatenate([centres, centres + [0.3, 0, 0]])
    order = np.ravel(np.column_stack([np.arange(n_mol), np.arange(n_mol) + n_mol]))
    pos = pos[order]
    bonds = np.column_stack([np.arange(0, 2 * n_mol, 2), np.arange(1, 2 * n_mol, 2)])
    top = Topology(type_names=("A",), types=np.zeros(2 * n_mol, int), masses=20.0, molecules=np.repeat(np.arange(n_mol), 2),
                   bonds=bonds)
    k = 50000.0
    model = Model({"bond": BondPrior(top.bond_type_names, form="harmonic", k=k, r0=0.3)})
    settings = SamplingSettings(dt=0.002, friction=5.0, n_equilibrate=2000, n_frames=400, stride=10, chunk_frames=100)
    sp = StatePoint("dimers", top, T, Configuration(pos, np.full(3, 5.0)), settings)
    ens, _ = M3MDSampler(model).sample(model.init_params(), sp, None, 7)
    kT = units.kT(T)
    n = 2 * n_mol
    np.testing.assert_allclose(ens.kinetic.mean() / (1.5 * n * kT), 1.0, atol=0.03)
    # a stiff 3-D harmonic bond has <U> = kT/2 (+ O(kT / (k r0^2)))
    np.testing.assert_allclose(ens.u_eta.mean() / (n_mol * 0.5 * kT), 1.0, atol=0.08)


def test_npt_not_yet_supported_and_validation():
    sp = lj_statepoint()
    model = lj_model(sp.topology)
    npt = dataclasses.replace(sp, pressure=1.0)
    with pytest.raises(NotImplementedError, match="barostat"):
        M3MDSampler(model).sample(model.init_params(), npt, None, 0)
    with pytest.raises(ValueError, match="positions"):
        StatePoint("x", sp.topology, 300.0, Configuration(np.zeros((3, 3)), np.ones(3)))
    with pytest.raises(ValueError, match="dt"):
        SamplingSettings(dt=0.0)
    assert jax.numpy.isclose(sp.beta, 1 / units.kT(300.0))
