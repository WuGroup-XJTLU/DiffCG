"""Smoke tests of the example scripts (tiny settings, so they keep running as the library changes)."""

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_polystyrene_train_resume_evaluate(tmp_path):
    ps = load(REPO / "examples" / "polystyrene" / "difftre_4state.py")
    tiny = ["--temperatures", "600", "--frames", "6", "--stride", "4", "--equilibrate", "8", "--chunk", "3",
            "--checkpoint-every", "1", "--run-dir", str(tmp_path)]
    ps.main(["train", "--updates", "1", *tiny])
    ps.main(["train", "--updates", "2", "--resume", *tiny])
    history = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [h["step"] for h in history] == [1, 2]
    assert set(history[0]["terms"]) == {f"T600/{k}" for k in ("rdf", "bond", "angle", "dihedral", "pressure")}
    ps.main(["evaluate", *tiny])
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert set(metrics) == {"final", "init"}
    assert np.isfinite(metrics["final"]["T600"]["pressure_bar"])
    assert 0.0 < metrics["init"]["T600"]["dihedral"]["overlap"] <= 1.0


def test_polystyrene_boltzmann_start_matches_v01_pretrained():
    """The Boltzmann-inversion start reproduces the pair knots of v0.1 ``pretrained_params.npy`` (same grid)."""
    ps = load(REPO / "examples" / "polystyrene" / "difftre_4state.py")
    from diffcg.units import kT

    model = ps.build_model()
    params = ps.boltzmann_init(model, ps.load_reference(600), kT(600))
    pair = np.asarray(params["pair"]["PS-PS"])
    # v0.1 example/polystyrene/pretrained_params.npy, pair knots 6, 12, ..., 36 (fitted to the same BI values)
    v01 = np.array([4.551, 1.622, 0.913, 0.918, 0.244, -0.248])
    np.testing.assert_allclose(pair[6:37:6], v01, atol=0.05)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree_util.tree_leaves(params))
