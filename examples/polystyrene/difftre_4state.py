"""Four-state DiffTRe of the 1-bead-per-monomer polystyrene melt (T = 300, 400, 500, 600 K).

Port of DiffCG v0.1 ``example/polystyrene`` (``common.py``, ``run_diffsim_multiobj.py``) and the Boltzmann
inversion start of ``scripts/create_pretrained_params.py`` (JCTC 20, 2605 (2024)). The settings follow v0.1:

- 50 chains of 10 beads (104 amu), NVT at the atomistic density of each temperature (``PS.data``).
- Pair table on 80 knots in [0.4, 2.0] nm, switched off between 1.5 and 2.0 nm, plus eps (sigma/r)^8 with
  sigma = 0.6 nm, eps = 1 kJ/mol. Pair terms skip 1-2 and 1-3 pairs (v0.1 ``exclusion_level=3``).
- Bond table on 45 knots in [0.1, 1.0] nm plus 0.5 k (b - 0.45)^2, k = 5000; angle table on 55 knots in
  [0.1, 3.14] plus 0.5 k (theta - 1.5)^2, k = 50; periodic dihedral table on 100 knots. v0.1 also had a harmonic
  (non-periodic) dihedral prior; it is not ported, the periodic table covers the whole range.
- Targets: non-bonded RDF without 1-2, 1-3, 1-4 pairs, normalised by the pair count (v0.1 ``InterRDF``),
  300 bins on [0, 2] nm; bond, angle and dihedral distributions with 200 bins; pressure 1 bar.
- Sampling: dt = 4 fs, 1000 equilibration steps, 500 frames every 12 steps (v0.1: 6000 steps logged every 12).
  v0.1 used a Berendsen thermostat; m3md runs Langevin BAOAB with friction 1/ps.
- Resample when ESS < 0.9 N (v0.1 ``reweight_ratio``); Adam(0.9, 0.99) with step 0.1 * 0.005^(t/200);
  coefficient-of-variation weighting of the terms (v0.1 ``multiobj="coweighting"``).
- Start: direct Boltzmann inversion of the T = 600 K targets minus the priors, as v0.1 ``pretrained_params.npy``
  (no Jacobian, valid region between the 1e-4 and 1 - 1e-4 quantiles, constant outside it).

With ``--engine fastmd`` the sampling runs in fastMD (tables exported at every resample, ``run-dir/fastmd``).

Usage::

    python examples/polystyrene/difftre_4state.py train --run-dir runs/ps4 --updates 300
    python examples/polystyrene/difftre_4state.py evaluate --run-dir runs/ps4

``evaluate`` samples the trained model (``run-dir/final``) and the Boltzmann-inversion start at every
temperature without reweighting and writes ``metrics.json`` and ``evaluation.npz`` (predictions and targets).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import jax
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tests" / "fixtures" / "v01" / "polystyrene"
TEMPERATURES = (300, 400, 500, 600)
R_CUT, R_ON = 2.0, 1.5
TARGET_FILES = {"rdf": "nb_smoothed.dist.tgt", "bond": "bondAA_smooth.dist.tgt", "angle": "angleAAA.dist.tgt",
                "dihedral": "dihedralAAAA.dist.tgt"}
PRESSURE_BAR = 1.0
log = logging.getLogger("ps4")


# ----------------------------------------------------------------------------- system and targets
def load_state(temperature: int, data: Path = DATA):
    """Topology and starting configuration (nm) of one temperature."""
    from diffcg.io.lammps import read_lammps_data
    from diffcg.statepoint import Configuration
    from diffcg.topology import Topology

    d = read_lammps_data(data / f"T{temperature}" / "PS.data", units="real", type_names=["PS"])
    t = d.topology
    angles = np.loadtxt(data / "polymer" / "angle.csv", dtype=int) - 1
    dihedrals = np.loadtxt(data / "polymer" / "dihedral.csv", dtype=int) - 1
    top = Topology(type_names=t.type_names, types=t.types, masses=t.masses, molecules=t.molecules, bonds=t.bonds,
                   angles=angles, dihedrals=dihedrals)
    return top, Configuration(positions=d.positions, box=d.box)


def load_reference(temperature: int, data: Path = DATA):
    from diffcg.reference import reference_from_v01

    rows = {"rdf": "PS-PS", "bond": "1", "angle": "1", "dihedral": "1"}
    return reference_from_v01(data / f"T{temperature}", f"T{temperature}",
                              {k: (f, rows[k]) for k, f in TARGET_FILES.items()}, temperature=temperature)


def observables(top):
    from diffcg.observables.structure import RDF, AngleDistribution, BondDistribution, DihedralDistribution

    return {"rdf": RDF(top, r_cut=R_CUT, nbins=300, exclude_bonds=3, norm="pairs"),
            "bond": BondDistribution(top, r_max=1.0, nbins=200),
            "angle": AngleDistribution(top, nbins=200),
            "dihedral": DihedralDistribution(top, nbins=200)}


def target_on(ref, key, grid):
    """Target values on the observable grid, ``[1, nbins]``; negative interpolation wiggles are set to 0."""
    t = ref.targets[key]
    return np.maximum(t.on(np.clip(grid.centres, t.x[0], t.x[-1])), 0.0).reshape(1, -1)


# ----------------------------------------------------------------------------- model
def build_model():
    from diffcg.models.model import Model
    from diffcg.models.priors import AnglePrior, BondPrior, PairPrior
    from diffcg.models.tables import AngleTable, BondTable, DihedralTable, PairTable

    return Model({
        "pair": PairTable(["PS"], r_min=0.4, r_cut=R_CUT, r_on=R_ON, n_knots=80),
        "pair_prior": PairPrior(["PS"], form="rn", n=8, r_cut=R_CUT, r_on=R_ON, sigma=0.6, epsilon=1.0),
        "bond": BondTable(["1"], r_min=0.1, r_max=1.0, n_knots=45),
        "bond_prior": BondPrior(["1"], form="harmonic", k=5000.0, r0=0.45),
        "angle": AngleTable(["1"], theta_min=0.1, theta_max=3.14, n_knots=55),
        "angle_prior": AnglePrior(["1"], form="harmonic", k=50.0, theta0=1.5),
        "dihedral": DihedralTable(["1"], n_knots=100),
    }, exclude_bonds=2)


def _valid_region(x, p, quantile=1e-4):
    c = np.cumsum(np.maximum(p, 0.0))
    c = c / c[-1]
    return x[np.searchsorted(c, quantile)], x[min(np.searchsorted(c, 1.0 - quantile), len(x) - 1)]


def boltzmann_init(model, ref, kT: float, quantile: float = 1e-4):
    """Table knots from -kT ln P (no Jacobian) minus the priors; constant outside the valid region.

    Port of DiffCG v0.1 ``scripts/create_pretrained_params.py`` (which fitted the splines to the same values).
    """
    import jax.numpy as jnp

    params = model.init_params()
    priors = {"pair": "pair_prior", "bond": "bond_prior", "angle": "angle_prior", "dihedral": None}
    for name, prior in priors.items():
        t = ref.targets["rdf" if name == "pair" else name]
        x, p = t.x, np.atleast_2d(t.values)[0]
        lo, hi = _valid_region(x, p, quantile)
        if name == "pair":
            lo = max(lo, 0.4)
        knots = model.terms[name].knots
        inside = (knots >= lo) & (knots <= hi)
        pk = np.interp(np.clip(knots, x[0], x[-1]), x, p)
        u = -kT * np.log(np.maximum(pk, 1e-12))
        u = u - (u[inside][-1] if name == "pair" else u[inside].min())
        if prior is not None:
            term, pp = model.terms[prior], params[prior]
            if name == "pair":
                u = u - np.asarray(term.pair_energy(pp, jnp.asarray(knots), 0, 0))
            else:
                u = u - np.asarray(term.energy(pp, jnp.asarray(knots), jnp.zeros(len(knots), int)))
        first, last = np.flatnonzero(inside)[[0, -1]]
        u[:first], u[last + 1:] = u[first], u[last]
        key = model.terms[name].names[0]
        params[name] = {key: jnp.asarray(u)}
    return params


# ----------------------------------------------------------------------------- objectives
def statepoints(temperatures, sampling, data=DATA):
    from diffcg.statepoint import StatePoint

    out = []
    for T in temperatures:
        top, start = load_state(T, data)
        out.append(StatePoint(f"T{T}", top, float(T), start, sampling))
    return out


def build_objectives(sps, refs, *, pressure: bool = True):
    from diffcg.objectives.base import ObservableMatch, PressureMatch

    out = []
    for sp in sps:
        ref = refs[sp.name]
        for key, obs in observables(sp.topology).items():
            target = target_on(ref, key, obs.grid)
            out.append(ObservableMatch(f"{sp.name}/{key}", sp.name, obs, target, scale=float(target.max())))
        if pressure:
            out.append(PressureMatch(f"{sp.name}/pressure", sp.name, PRESSURE_BAR, scale_bar=50.0))
    return out


def optimizer(lr: float = 0.1, decay_steps: int = 200, decay_rate: float = 0.005):
    import optax

    return optax.chain(optax.scale_by_adam(b1=0.9, b2=0.99),
                       optax.scale_by_schedule(optax.exponential_decay(-lr, decay_steps, decay_rate)))


def sampling_settings(args):
    from diffcg.statepoint import SamplingSettings

    return SamplingSettings(dt=0.004, friction=1.0, n_equilibrate=args.equilibrate, n_frames=args.frames,
                            stride=args.stride, skin=0.2, chunk_frames=args.chunk)


# ----------------------------------------------------------------------------- commands
def make_sampler(model, args, label="sampling"):
    """m3md (default) or fastMD (``--engine fastmd``; needs the fastmd module and a CUDA GPU)."""
    if args.engine == "fastmd":
        from diffcg.sampling import FastMDSampler

        return FastMDSampler(model, workdir=Path(args.run_dir) / "fastmd" / label)
    from diffcg.sampling import M3MDSampler

    return M3MDSampler(model)


def train(args):
    from diffcg.models.model import save_model
    from diffcg.objectives.weighting import CoVWeights, FixedWeights
    from diffcg.train.trainer import Trainer
    from diffcg.units import kT

    run = Path(args.run_dir)
    temps = tuple(args.temperatures)
    sps = statepoints(temps, sampling_settings(args), Path(args.data))
    refs = {f"T{T}": load_reference(T, Path(args.data)) for T in temps}
    model = build_model()
    init_ref = load_reference(args.init_temperature, Path(args.data))
    params = boltzmann_init(model, init_ref, kT(args.init_temperature))
    save_model(run / "init", model, params)
    trainer = Trainer(model, sps, build_objectives(sps, refs, pressure=not args.no_pressure),
                      make_sampler(model, args), optimizer(args.lr, args.decay_steps, args.decay_rate),
                      ess_fraction=args.ess, run_dir=run, checkpoint_every=args.checkpoint_every, seed=args.seed,
                      weighting=CoVWeights() if args.weighting == "cov" else FixedWeights())
    opt_state = None
    if args.resume:
        ckpts = sorted((run / "checkpoints").glob("step_*"))
        if ckpts:
            params, opt_state = trainer.load_checkpoint(ckpts[-1], params)
            log.info("resumed from %s", ckpts[-1])
    t0 = time.perf_counter()
    block = args.checkpoint_every if args.max_minutes else args.updates
    while trainer.step < args.updates:  # blocks end on a checkpoint, so a job cut by the time budget can resume
        params, opt_state = trainer.run(params, min(block, args.updates - trainer.step), opt_state)
        elapsed = time.perf_counter() - t0
        per_update = elapsed / max(1, len(trainer.history))
        if args.max_minutes and elapsed + 1.5 * per_update * block > 60 * args.max_minutes:
            log.info("stopping at step %d: time budget of %g min reached", trainer.step, args.max_minutes)
            break
    log.info("trained to step %d in %.0f s", trainer.step, time.perf_counter() - t0)


def _summary(pred, target, x):
    d = pred - target
    return {"rmse": float(np.sqrt(np.mean(d**2))), "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(target)),
            "overlap": float(1.0 - 0.5 * np.trapezoid(np.abs(d), x)) if x is not None else None}


def _block_se(x, n_blocks=10):
    n_blocks = min(n_blocks, len(x))
    if n_blocks < 2:
        return float("nan")
    b = np.array([blk.mean() for blk in np.array_split(np.asarray(x), n_blocks)])
    return float(b.std(ddof=1) / np.sqrt(n_blocks))


def evaluate(args):
    import jax.numpy as jnp

    from diffcg import units
    from diffcg.evaluate import FrameEvaluator, pressure
    from diffcg.models.model import load_model

    run = Path(args.run_dir)
    temps = tuple(args.temperatures)
    sps = statepoints(temps, sampling_settings(args), Path(args.data))
    models = {label: load_model(run / label) for label in args.models}
    metrics, arrays = {}, {}
    for label, (model, params) in models.items():
        sampler = make_sampler(model, args, f"evaluate_{label}")
        for i, sp in enumerate(sps):
            ref = load_reference(int(sp.temperature), Path(args.data))
            t0 = time.perf_counter()
            ens, _ = sampler.sample(params, sp, None, jax.random.key(args.seed + i))
            ev = FrameEvaluator(model, sp.topology).prepare(ens.positions, ens.boxes)
            res = ev(params, ens.positions, ens.boxes, virial=True)
            p_bar = np.asarray(units.internal_to_bar(pressure(res.virial, jnp.asarray(ens.kinetic), ens.boxes)))
            m = {"pressure_bar": float(p_bar.mean()), "pressure_se_bar": _block_se(p_bar),
                 "time_s": time.perf_counter() - t0}
            for key, obs in observables(sp.topology).items():
                pred = np.asarray(obs.batch(ens.positions, ens.boxes)).mean(axis=0).reshape(1, -1)
                target = target_on(ref, key, obs.grid)
                m[key] = _summary(pred[0], target[0], None if key == "rdf" else obs.grid.centres)
                arrays[f"{label}/{sp.name}/{key}/pred"] = pred[0]
                arrays[f"{label}/{sp.name}/{key}/target"] = target[0]
                arrays[f"{sp.name}/{key}/x"] = obs.grid.centres
            metrics.setdefault(label, {})[sp.name] = m
            log.info("%s %s: %s", label, sp.name, json.dumps(m))
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1))
    np.savez(run / "evaluation.npz", **arrays)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["train", "evaluate"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--temperatures", type=int, nargs="+", default=list(TEMPERATURES))
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--frames", type=int, default=500)
    p.add_argument("--stride", type=int, default=12)
    p.add_argument("--equilibrate", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--ess", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--decay-steps", type=int, default=200)
    p.add_argument("--decay-rate", type=float, default=0.005)
    p.add_argument("--init-temperature", type=int, default=600)
    p.add_argument("--no-pressure", action="store_true")
    p.add_argument("--weighting", choices=["cov", "fixed"], default="cov",
                   help="train: CoV weighting as in v0.1, or every term weight 1")
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-minutes", type=float, default=None, help="train: stop at a checkpoint before this budget")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--engine", choices=["m3md", "fastmd"], default="m3md",
                   help="MD engine for sampling (fastmd: tabulated export, CUDA GPU)")
    p.add_argument("--models", nargs="+", default=["final", "init"], help="evaluate: model directories in run-dir")
    p.add_argument("--x64", action="store_true", help="double precision (slow on consumer GPUs)")
    args = p.parse_args(argv)
    if args.x64:  # only switch it on: callers (e.g. the tests) may have enabled it already
        jax.config.update("jax_enable_x64", True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log.info("JAX %s, backend %s, devices %s, x64 %s", jax.__version__, jax.default_backend(), jax.devices(),
             jax.config.jax_enable_x64)
    {"train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
