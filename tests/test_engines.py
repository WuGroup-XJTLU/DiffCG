"""fastMD against DiffCG's JAX energy (design section 12). Needs the fastmd module and a CUDA GPU (marker
``fastmd``); the same tables are checked on the CPU, through a numpy mirror of fastMD, in ``test_export_fastmd.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from test_evaluate import liquid_frames, liquid_model, random_params
from test_export_fastmd import chain_model, chain_params
from test_fm import chain_frames

from diffcg import units
from diffcg.engines import check_engines
from diffcg.statepoint import SamplingSettings, StatePoint

pytestmark = pytest.mark.fastmd
fastmd = pytest.importorskip("fastmd")

REPO = Path(__file__).resolve().parents[1]


def polystyrene():
    path = REPO / "examples" / "polystyrene" / "difftre_4state.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    top, start = ps.load_state(600)
    model = ps.build_model()
    params = ps.boltzmann_init(model, ps.load_reference(600), units.kT(600.0))
    return ps, top, start, model, params


def test_mixture_pair_tables(tmp_path):
    top, frames, boxes = liquid_frames()  # every frame has its own box
    model = liquid_model(top)
    res = check_engines(model, random_params(model), top, frames, boxes, kT=2.5, workdir=tmp_path)
    assert res.n_frames == len(frames)
    assert res.passed, res.summary()


def test_chain_bonded_tables_and_exclusions(tmp_path):
    top, frames, boxes = chain_frames(n_frames=4)
    for exclude in (2, 3):
        model = chain_model(top, exclude_bonds=exclude)
        res = check_engines(model, chain_params(model), top, frames, boxes, kT=2.5, workdir=tmp_path / str(exclude))
        assert res.passed, f"exclude_bonds={exclude}: {res.summary()}"


def test_polystyrene_boltzmann_start(tmp_path):
    _, top, start, model, params = polystyrene()
    rng = np.random.default_rng(0)
    frames = np.stack([start.positions + rng.normal(scale=0.01, size=start.positions.shape) for _ in range(4)])
    res = check_engines(model, params, top, frames, np.tile(start.box, (4, 1)), kT=units.kT(600.0),
                        workdir=tmp_path)
    assert res.passed, res.summary()


def test_fastmd_sampler_polystyrene(tmp_path):
    from diffcg.sampling import FastMDSampler

    _, top, start, model, params = polystyrene()
    s = SamplingSettings(dt=0.004, friction=1.0, n_equilibrate=500, n_frames=20, stride=20, skin=0.2)
    sp = StatePoint("T600", top, 600.0, start, s)
    sampler = FastMDSampler(model, workdir=tmp_path)
    ens, end = sampler.sample(params, sp, None, 3)
    assert ens.positions.shape == (20, top.n_particles, 3) and end.velocities is not None
    assert ens.metadata["u_fastmd_minus_u_eta_spread_kT"] < 0.1
    kT_kin = 2 * np.mean(ens.kinetic) / (3 * top.n_particles)
    assert abs(kT_kin / sp.kT - 1) < 0.05
    ens2, _ = sampler.sample(params, sp, end, 4)  # continue from the end configuration
    assert np.all(np.isfinite(ens2.u_eta))


@pytest.mark.slow
def test_fastmd_and_m3md_sample_the_same_ensemble(tmp_path):
    """Mean potential energy and non-bonded RDF of PS at 600 K from both engines (statistical comparison)."""
    from diffcg.sampling import FastMDSampler, M3MDSampler

    ps, top, start, model, params = polystyrene()
    s = SamplingSettings(dt=0.004, friction=1.0, n_equilibrate=5000, n_frames=200, stride=50, skin=0.2)
    sp = StatePoint("T600", top, 600.0, start, s)
    fm, _ = FastMDSampler(model, workdir=tmp_path).sample(params, sp, None, 1)
    m3, _ = M3MDSampler(model).sample(params, sp, None, 2)
    n = top.n_particles
    du = (np.mean(fm.u_eta) - np.mean(m3.u_eta)) / (n * sp.kT)
    assert abs(du) < 0.02, f"mean U differs by {du:.3g} kT per bead"
    rdf = ps.observables(top)["rdf"]
    g_fm = np.mean(np.asarray(rdf.batch(fm.positions, fm.boxes)), axis=0)
    g_m3 = np.mean(np.asarray(rdf.batch(m3.positions, m3.boxes)), axis=0)
    assert np.linalg.norm(g_fm - g_m3) / np.linalg.norm(g_m3) < 0.03
