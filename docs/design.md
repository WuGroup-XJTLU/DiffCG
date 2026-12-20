# DiffCG 2.0 design

Status: draft for review, 2026-12-20. Branch `main` of `WuGroup-XJTLU/DiffCG` (branch `v2` merged 2026-12-20).

DiffCG 2.0 is a rewrite. It brings the group's differentiable and systematic coarse-graining (CG) methods into one
library built on one MD engine (m3md) and one set of building blocks, with fastMD as the production engine for
tabulated models. It is for group use first and a public release later.

## 1. Scope

**In v2.0**

| Area | Content |
|---|---|
| Systems | 1-bead-per-molecule liquids and their mixtures; bonded CG polymers (bonds, angles, dihedrals, exclusions) |
| Models | Tabulated pair / bond / angle / dihedral terms for any number of bead types; analytic priors; one NN model (DPA4C, ported from DiffCG-water) |
| Bottom-up methods | Force matching (FM), relative entropy (REM), iterative Boltzmann inversion (IBI) with pressure correction, all multistate |
| Differentiable methods | DiffTRe (multistate, structural and thermodynamic targets), DiffTTC (phase coexistence) |
| Multi-objective | Fixed, ramped, CoV, automatic (AWL) and uncertainty weighting |
| Engines | m3md (in-process JAX, training and NN models); fastMD (sampling and production of tabulated models) |
| Workflows | Staged runs (e.g. IBI, then DiffTRe, then DiffTTC), NPT and direct-coexistence validation, export to fastMD |

**Later (v2.1+)**: IMC; DiffSim (backpropagation through MD); MACE and NEP models; temperature-dependent tables
U(x, T) = A(x) + B(x) T; MBAR; triclinic cells; LAMMPS export and backend; m3flow / agent integration.

**Out of scope**: atomistic force fields, all-atom MD (references come from GROMACS/LAMMPS runs), long-range
electrostatics in CG models, ascg-agent's IBI pipeline (it stays independent on fastMD).

## 2. Decisions

| Date | Decision | Notes |
|---|---|---|
| 2026-12-20 | v2 is a rewrite in `WuGroup-XJTLU/DiffCG`; no v0.1 API compatibility | v0.1 is tagged `v0.1.0` at `f17ab82` |
| 2026-12-20 | m3md is a separate package; DiffCG depends on it (≥ 0.1.4) | `Chenghao-Wu/m3md` (Apache-2.0). The user will make it public; until then DiffCG's CI cannot install it |
| 2026-12-20 | FM, REM, IBI are required for v2.0 | IMC deferred |
| 2026-12-20 | ascg-agent stays independent | No shared code required; reference formats should stay convertible |
| 2026-12-20 | v2 replaces v0.1 on `main` | Fast-forward of `v2`; v0.1 stays reachable as the tag `v0.1.0` |
| 2026-12-20 | The IBI comparison with ascg-agent is not a v2.0 gate | Deferred by the user |
| 2026-12-20 | No v0.1 rerun for the polystyrene gate | The user compares with the JCTC 2024 numbers |
| 2026-12-20 | fastMD is the production engine for CG runs | It has no NN potentials, so NN models run in m3md only |
| 2026-12-20 | First targets: 1-bead liquids (incl. mixtures) and bonded polymers | Data model is multi-type + bonded from the start |
| 2026-12-20 | No third-party code in v2; methods are cited, not copied | Checked 2026-12-20: no `src/` line of v2 occurs in chemtrain, DiffTRe, JAX-MD (all Apache-2.0) or GradCG. Copying Apache-2.0 code later (incl. v0.1 `_core/interpolate.py`, a modified chemtrain `custom_interpolate.py`, and GradCG `custom_*.py`) needs its header kept, a note of the changes and `LICENSES/Apache-2.0.txt`; the Steffen option is to be written from Steffen (1990) instead. DiffTTC and the DiffCG-water/GradCG code are the group's own (no licence file): relicensing under MIT needs the authors' agreement |
| default | Python ≥ 3.11, JAX ≥ 0.10, MIT licence, GROMACS units | See §15 |
| default | Tabulated terms use a cubic spline that is linear in its knot values | FM becomes a linear solve; Steffen interpolation kept as an option (v0.1/JCTC 2024 compatibility) |

## 3. What is ported from where

| Source | Ported | Not ported |
|---|---|---|
| DiffCG v0.1 (JAX-MD) | Tabulated and analytic potential forms; type-pair maps; RDF/BDF/ADF/DDF kernels with inter/intra exclusions; IBI and REM logic; CoV weighting; LAMMPS data reader; fastMD subprocess sampler (fallback path); polystyrene and SPC/E fixtures | JAX-MD dependency and the `jax==0.4.23` pin; CMake build of GPUMD/fastMD in `pip install`; NEP (deferred); GPUMD backend |
| DiffCG-water scripts | Multistate DiffTRe loop; strain-derivative pressure (forward mode, ~4x a forward pass); chunked and checkpointed frame evaluation; NaN rollback with learning-rate halving; neighbour-capacity repair; reset-on-resample; `diffttc_core` (FEP, BAR with block bootstrap, offsets, residual, uncertainty weights with floors/ceilings); BAR bridging; CHILL+; NPT and coexistence protocols; DPA4C | argparse scripts, cluster paths, chemtrain (`jax_md_mod`) dependency |
| GradCG | Automatic and uncertainty weighted losses | chemtrain-style module layout |
| m3md | Used as a dependency, not copied | |

## 4. One loop for every method

All methods repeat the same four steps, and differ only in their data and update rule:

1. **Ensembles.** For each state point, hold frames: mapped AA frames (FM, REM's AA term) or CG frames sampled at
   parameters η (DiffTRe, REM, IBI, DiffTTC).
2. **Estimates.** Evaluate per-frame quantities at the current θ and average them, reweighted from η to θ when
   needed.
3. **Objective.** Compare estimates with references.
4. **Update.** A gradient step (optax), a linear solve (FM), or a fixed-point rule (IBI).

| Method | Ensembles | Objective / rule | Resample when |
|---|---|---|---|
| FM | Mapped AA frames with forces | Σ‖F_θ − F_map‖²; linear solve or SGD | never |
| REM | Mapped AA frames + CG frames at η | L = β⟨U_θ⟩_AA + log⟨e^{−β(U_θ−U_η)}⟩_η; gradient (or Newton for linear models) | ESS below threshold |
| IBI | CG frames at θ | V ← V + α kT ln(P_θ / P_ref), plus pressure ramp | every iteration |
| DiffTRe | CG frames at η | Σ λ (⟨O⟩_θ − O_ref)², reweighted; gradient | ESS below threshold |
| DiffTTC | CG frames per phase in fixed cells | (r_θ / s_μ)² with FEP and cumulative BAR offsets, plus retained DiffTRe terms | ESS below threshold in any phase |

REM written as above uses the same free-energy-perturbation estimator as DiffTTC, and its gradient is exactly
β(⟨∂U/∂θ⟩_AA − ⟨∂U/∂θ⟩_θ). So REM, DiffTRe and DiffTTC are objective terms on the same ensembles and can be
mixed in one loss.

## 5. Package layout

```
src/diffcg/
  units.py        constants and conversions (GROMACS units inside, conversion at IO boundaries)
  topology.py     Topology: types, masses, molecules, bonds/angles/dihedrals + their types, exclusions, make_whole
  statepoint.py   StatePoint: T, ensemble (NVT cell / NPT pressure), reference, targets, sampling settings
  reference.py    Reference data format (targets, uncertainties, mapped frames and forces, provenance)
  io/             LAMMPS data/dump, GROMACS via MDAnalysis (optional), v0.1 .tgt targets, npz
  mapping/        linear AA→CG maps (COM/COG/site), whole-molecule PBC unwrap, mapped forces
  models/         terms: tables (pair, bond, angle, dihedral), priors, DPA4C; Model = sum of terms; model spec JSON
  observables/    per-frame observables: RDF (type pair, inter/intra), BDF/ADF/DDF, neighbour ADF, pressure/stress,
                  density, energy; analysis-only: CHILL+, tetrahedral q, Rg
  sampling/       Sampler protocol -> Ensemble; backends m3md, fastmd; frame evaluator (chunked, cached edges)
  estimators/     reweighting weights, ESS, FEP, BAR (+ block bootstrap), offsets
  objectives/     ObservableMatch, ForceMatch, RelativeEntropy, PhaseCoexistence, regularisers; weighting schemes
  methods/        fm.py, rem.py, ibi.py, difftre.py, diffttc.py (presets of objective + rule + resample policy)
  train/          Trainer (loop, guards, rollback), checkpoint read/write, history, run directory layout
  thermo/         Δh integration, Gibbs–Helmholtz anchor, coexistence-bracket analysis
  validate/       NPT density/structure, direct-coexistence slabs, held-out state points
  export/         fastMD config + tables, model card
  config.py       YAML schema (pydantic) for runs and stages
  cli.py          diffcg run | resume | export | check-engines | validate | info  (all with --json)
```

Dependencies: core = `jax`, `numpy`, `scipy`, `optax`, `pydantic`, `pyyaml`, `m3md`. Optional extras:
`nn` (flax), `aa` (MDAnalysis), `fastmd` (fastMD Python module, built separately with CUDA), `plot` (matplotlib).

## 6. Data model

**Topology** (static, NumPy). Per bead: `type` index, `mass`, `molecule` id. Lists of `bonds [M,2]`, `angles [A,3]`,
`dihedrals [D,4]`, each with a type index. Type names and bonded type names are part of the topology, so tables
are keyed by names (`"A-B"`, `"A-A-B"`), not by indices. Non-bonded exclusions are derived from the bond graph
(1-2, 1-3, 1-4 switches). Read from LAMMPS data files (fastMD's input format) and built by the mapping layer.
Liquids and mixtures are the special case with no bonded lists.

**StatePoint**: name, topology, temperature, ensemble (NVT with a cell, or NPT with a pressure), initial
configuration, reference, targets (observables with weights and uncertainties), sampling settings (engine, dt,
friction, equilibration steps, frames, stride) and a resample policy (`continue` or `reset` to the initial
configuration; reset is needed for crystals that may melt early in training).

**Reference** (npz + JSON manifest): target observables on fixed grids with uncertainties, reference pressure and
density, and optionally mapped frames (positions, cells, mapped forces). The manifest records the source
trajectory, frames used, mapping version and tool versions. Converters read v0.1 `.tgt` files and
DiffCG-water `targets/*_osite.npz`.

**Ensemble** (frozen pytree): state-point name, positions `[F,N,3]`, cells `[F,3]`, kinetic energies `[F]` (or
per-axis kinetic terms), the sampling parameters η, `U_η [F]` evaluated by DiffCG's own JAX energy, cached
neighbour edges (parameter-independent), cached parameter-independent observables, and metadata (engine,
seed, steps, wall time, versions). Ensembles from fastMD are re-evaluated in JAX, so both engines produce the
same object.

## 7. Models

A model is a sum of named terms. Its parameters are a dict keyed by term and type name, e.g.
`params["pair"]["A-B"]`, so parameters can be frozen per term (priors are usually fixed).

**Tables.** Knots `x_k` on `[x_min, x_max]`; parameters are the values `y_k`. The default spline is a cubic
interpolating spline, U(x) = Σ_k y_k φ_k(x) with precomputed cardinal basis functions φ_k. It is linear in `y`,
which gives:
- FM is a linear least-squares problem;
- REM has an exact Newton step;
- IBI updates `y_k` directly.

Pair terms are multiplied by a smooth switch between `r_on` and `r_cut`. Below `x_min`, a fixed repulsive
prior controls the core. Steffen monotone interpolation (`interp="steffen"`) is available for compatibility with
v0.1 and the JCTC 2024 models; it is not linear, so FM falls back to SGD with it.

**Priors**: LJ, WCA, soft repulsion (LAMMPS `soft`), r^-n repulsion, harmonic and FENE bonds, harmonic and
cosine-harmonic angles. Each term has a `trainable` flag (tables True, priors False); `Model.trainable_mask`
gives the optax mask.

**NN**: DPA4C from DiffCG-water, with a type embedding added for mixtures. It runs in m3md only and cannot be
exported to fastMD.

**Model spec**: every model serialises to `model.json` (terms, types, grids, interpolation, cutoffs) plus a
parameter file. Together they are enough to rebuild the model, export it, or run it, without the training config.

## 8. Observables

Per-frame observables are of two kinds:
- **Parameter-independent** (RDF, BDF, ADF, DDF, density): computed once per ensemble and cached. Reweighting only
  changes their weights.
- **Parameter-dependent** (energy, pressure, stress): evaluated per frame at θ, inside the gradient. Pressure uses
  the forward-mode strain derivative dU/dε per axis, so the parameter gradient is reverse-over-forward.

Histograms use Gaussian smoothing on fixed bins. The RDF discretisation reproduces chemtrain's, so the
DiffCG-water targets can be reused unchanged. RDFs are resolved by type pair and by inter-/intra-molecular
selection with bonded exclusions; `norm="density"` divides by N_a N_b / V (chemtrain), `norm="pairs"` by the
number of counted pairs (DiffCG v0.1 inter-molecular RDF). Bonded distributions are densities in r, θ, φ with
unit integral, as the v0.1 targets; the Jacobians (r², sin θ) enter only Boltzmann inversion (IBI).

## 9. Estimators and free energies

- Weights `w = softmax(−β(U_θ − U_η))` and the entropy-based ESS `exp(−Σ w log w)`, computed in log space.
- FEP `δF(η→θ) = −kT log⟨e^{−β(U_θ−U_η)}⟩_η`.
- BAR with a moving-block bootstrap (NumPy, float64).
- Cumulative offsets `C_α` per phase. An offset is never reset when the sampling reference changes. When the BAR
  error per bead exceeds a limit, the step is bridged through midpoint parameters.

## 10. Objectives and weighting

An objective term has `value(params, ensembles) -> (loss, aux)`, an optional state that is checkpointed (such as
DiffTTC offsets or weighting statistics), and an optional `on_resample(old, new, params)` hook (where DiffTTC
runs BAR). Terms:
- `ObservableMatch(statepoint, observable, target, scale, weight)`
- `ForceMatch(statepoint)`
- `RelativeEntropy(statepoint)`
- `PhaseCoexistence(phases, anchor, s_mu)`
- `ParamDecay(θ_ref)`

Weighting schemes: fixed; linear ramp (warm-up); CoV (v0.1); AWL (GradCG); uncertainty with floors and
ceilings (DiffCG-water). All weighting state is checkpointed.

## 11. Methods

**Force matching.** Needs mapped AA frames with mapped forces, which are the sums of atomic forces per bead.
- Linear models: accumulate `GᵀG` and `Gᵀf` over frame batches (G = force derivative with respect to the knot
  values, from `jax.jacfwd` per batch), then solve with a second-difference smoothness regulariser. Prior forces
  are subtracted from the target first.
- Nonlinear models (NN, Steffen, analytic parameters): minibatch optax.
- Optional virial/pressure term.

Constraint and virtual-site forces must be handled correctly when the references are made; the reference manifest
records how this was done.

**REM.** The loss of §4 per state, summed over states with weights. The AA term is a fixed average over mapped
frames. The CG term is reweighted from η and resampled on low ESS. Adam by default; a Newton step
(H = β² Cov_θ(∇_y U)) is available for linear models.

**IBI.**
- Initial guess: Boltzmann inversion of the targets.
- Update: per distribution (pair by type pair, bond, angle, dihedral type), V ← V + α kT ln(P_θ / P_ref) on knots
  where both are above a threshold, then smoothing.
- Pressure correction: linear ramp ΔV = A(1 − r/r_c), with A capped as in VOTCA.
- Multistate: weighted average of the per-state updates.
- Resampling: every iteration, no reweighting.
- Convergence report: RDF NRMSE, bonded distribution errors, density.

**DiffTRe.** As in DiffCG-water, per state point: own temperature, sampler, ESS check and resample policy.
Losses are summed over states. Weighting schemes from §10. NPT ensembles reweight with exp(−β(U_θ − U_η)), since
the pV term is the same for every θ.

**DiffTTC.** As in DiffCG-water, made independent of the model and the system:
- Phases have arbitrary names.
- The normalisation N (per bead, per molecule or per monomer) is set by the user.
- Each phase has an identity check: a callable that returns the fraction of the phase present (CHILL+ for water,
  a crystallinity order parameter for polymers).
- The anchor Δμ_θ0(T*) comes from `thermo` (own coexistence temperature plus Gibbs–Helmholtz integration of Δh).
- Phases are sampled in fixed cells taken from the baseline's NPT averages.
- Checkpoints hold θ, η per phase, offsets with their BAR history, the anchor and the cells.

## 12. Sampling backends

`Sampler.sample(params, statepoint, start, key) -> (Ensemble, end_state)`.

**m3md** (in process). NVT Langevin (BAOAB). NPT is added to m3md (§17). Multiple state points can be packed with
`m3md.union`. Neighbour capacity is resized on the host between chunks. Required for NN models.

**fastMD.**
- Primary path: the resident `fastmd.Simulation` (pybind11). The fallback is the CLI binary with files (port of
  v0.1's `FastMDSampler`).
- The model is exported to fastMD tables and a config (`diffcg.export.fastmd`). Each sampling call equilibrates,
  then collects frames (positions, kinetic and potential energy) every `stride` steps.
- Tables are sampled from DiffCG's JAX energy (forces by autodiff) on uniform grids: pairs on
  [0.05 nm, r_cut] in 5e-4 nm steps, bonds in 5e-4 nm steps, angles and dihedrals in 0.1° steps. fastMD
  interpolates linearly, so the engines differ by second-order interpolation error.
- fastMD excludes only bonded (1-2) pairs. 1-3/1-4 exclusions are written as extra bonds of a zero-force type
  (a table of zeros; fastMD allows one bond style per run). Type pairs without a table get `lj a b 0 0`.
- `U_η` is always recomputed in JAX.
- Applies to tabulated models and priors (≤ 16 bead types), NVT Langevin only for now.
- Running JAX and fastMD in one process on one GPU requires turning off JAX's memory preallocation
  (`XLA_PYTHON_CLIENT_PREALLOCATE=false` or a memory fraction) before JAX starts; the backend checks it.

**Engine consistency contract.** For a given model and identical configurations, JAX and fastMD energies, forces
and virials must agree within tolerances set by the table resolution. `diffcg.engines.check_engines` tests this
(the `diffcg check-engines` CLI comes with the CLI in Phase 4). Each
fastMD resample also logs the spread of `U_fastMD − U_JAX` per frame in kT. A large spread means the sampled
ensemble is not the one being reweighted, so the run warns and then stops.

## 13. Trainer, guards and checkpoints

```
for update in range(n):
    for sp in state points:
        if policy(sp).needs_sample(ensembles[sp], params):
            new = sampler.sample(...); run identity and health checks
            objective.on_resample(sp, old, new, params)      # e.g. DiffTTC BAR offsets
    loss, grads, aux = objective.value_and_grad(params, ensembles)
    params = rule.update(params, grads, aux)                 # optax / linear solve / IBI
    if not finite: roll back, halve the learning rate (bounded), retry
    log history (JSONL); checkpoint every k updates
```

Guards ported from DiffCG-water: NaN/inf rollback, neighbour overflow repair, reset-on-resample, phase identity
checks, ESS logging per state.

Run directory:
```
run/
  config.yaml        resolved configuration (all defaults written out)
  env.json           package versions, git SHAs of diffcg / m3md / fastMD, devices
  history.jsonl      one line per update: losses, weights, ESS, observables, timings
  checkpoints/step_NNNNNN/
      params.npz  opt_state.npz  trainer.json (step, RNG, lr factor)
      objective_state.json (offsets, anchors, weighting state)
      states/<name>/{eta.npz, last_config.npz, meta.json}
  final/{model.json, params.npz, card.json, export/}
```
Pytrees are stored as npz keyed by tree path, so no serialisation library is needed. Restart: the latest checkpoint
is loaded and each state is resampled at its stored η first, so DiffTTC offset chains stay valid.

## 14. Configuration and CLI

The Python API is primary. A YAML config describes a whole run, so a run can be reproduced from config + seed.
Stages run in order and each starts from the previous stage's parameters.

```yaml
units: gromacs
topology: data/ps.data            # LAMMPS data file (Å input converted to nm)
model:
  pair:     {kind: table, r_min: 0.30, r_cut: 1.50, r_on: 1.30, n_knots: 80}
  bond:     {kind: table, x_min: 0.20, x_max: 0.80, n_knots: 45}
  angle:    {kind: table, n_knots: 55}
  repulsion: {kind: prior, form: r12, sigma: 0.40, epsilon: 1.0, trainable: false}
statepoints:
  - name: T500
    temperature: 500
    ensemble: {kind: nvt, cell: reference}
    reference: refs/T500
    targets:
      rdf:      {pairs: [A-A], selection: inter, weight: 1.0}
      bond:     {weight: 1.0}
      pressure: {target_bar: 1.0, weight: 1.0e-6}
    sampling: {engine: fastmd, dt: 0.005, equil_steps: 50000, frames: 500, stride: 200, seed: 1}
stages:
  - {method: ibi, iterations: 30}
  - {method: difftre, updates: 300, optimizer: {adam: {lr: 3.0e-3}}, resample: {ess_ratio: 0.9}}
```

CLI: `diffcg run cfg.yaml`, `diffcg resume run/`, `diffcg export run/ --to fastmd`,
`diffcg check-engines cfg.yaml`, `diffcg validate run/ --protocol npt|coexistence`, `diffcg info`. With
`--json` they print machine-readable results, so agents and workflow tools can drive them.

## 15. Units, precision, reproducibility

- Units inside DiffCG: nm, ps, amu, kJ/mol, K, e. Pressures are given in bar and stored internally in
  kJ mol⁻¹ nm⁻³ (1 kJ mol⁻¹ nm⁻³ = 16.6054 bar).
- LAMMPS `real` inputs (Å, kcal/mol, fs) are converted when read and written. fastMD runs in the same nm/kJ/mol
  units as DiffCG.
- Precision: float32 for MD and energy evaluation on GPU; float64 for BAR, bootstrap and the anchor (NumPy); x64 on
  CPU for tests.
- GPU float32 sums are not bitwise reproducible, so regression checks compare statistics, not bits.
- Every run records seeds, versions and git SHAs (`env.json`).

## 16. Testing

| Tier | Where | Content |
|---|---|---|
| Unit | CI (CPU, x64), every push | Gradients vs finite differences; virial vs dU/dε; reweighting at θ = η gives uniform weights and ESS = F; FEP/BAR on harmonic oscillators with known ΔF; spline linearity and basis; observables vs NumPy; topology and unit conversion; checkpoint round trip |
| Known-answer | CI (small) and workstation | Data generated from a known model, then recovered: binary LJ mixture (pair terms) and bead-spring chain (bond/angle tables) with FM, REM, IBI and DiffTRe |
| Engine | GPU workstation | m3md vs fastMD energies, forces, virials on identical configurations; sampled distributions agree |
| Regression | Cluster, before releases | Polystyrene 4-state (JCTC 2024 quality); water STR → STR+FE (T_m 208 → 270 ± 1 K, densities within 0.5 %) |

pytest markers: `slow`, `gpu`, `fastmd`, `regression`. CI runs `not (gpu or fastmd or regression)` on Python 3.11
and 3.12.

## 17. Work needed in m3md (separate package)

1. Done 2026-12-20: tag `v0.1.0` is the exact DiffCG-water version (source hash `474c85d6…`); `v0.1.1` on
   `main` lowers `requires-python` to 3.11 and adds CPU CI for Python 3.11–3.13.
2. Fixed-topology angle and dihedral potentials: done 2026-12-20 in `v0.1.3`. `bond_potential`, `angle_potential`,
   `dihedral_potential` take a kernel on r², θ or φ (IUPAC) and `resolve(params, types)`; forces and virial come
   from one gradient over the chain vectors. Array parameters of `harmonic_bonds`/`fene_bonds` are now indexed by
   bond type (they were indexed by particle).
3. Exclusions 1-3 and 1-4: done 2026-12-20 in `v0.1.2`. `exclusion_mask` accepts any pair list (DiffCG builds it
   with `Topology.excluded_pairs`); it previously kept all but one exclusion of a particle that was the lower
   index of several pairs (branch points, 1-3/1-4 lists). Per-type-pair table resolution stays in DiffCG.
4. NPT barostat (port of DiffCG-water `npt_m3md.py`), isotropic first.
5. Make the repository public before DiffCG's public release.
6. GPU speed: done 2026-12-20 in `v0.1.4`. `segment_sum` into few buckets (per-system energies, virials, kinetic
   energies) was a scatter-add, which XLA:GPU serialises on one address: 537 ms for 96k edge energies into one
   system on an RTX 3090 (JAX 0.10.2), so a 500-bead polystyrene step took 170–380 ms. Up to 32 segments it is
   now a masked reduction. Still open: the force scatter `at[i].add` with sorted senders costs ~2 ms there.
   The same pattern was in DiffCG itself (fixed 2026-12-20): per-pair lookups of spline knots and prior
   parameters differentiate to scatter-adds into a few entries (DiffTRe gradient 225 ms per PS frame against
   0.35 ms forward), and the observable histograms scatter-added 10^5 pairs into a few hundred bins (6.6 s per
   500-frame RDF). Non-trainable terms are now under `stop_gradient` (`Model.stop_untrained`), table lookups use
   `models.gather.take` (dense one-hot backward on GPU) and histograms a one-hot matrix product on GPU: the
   gradient is 0.69 ms per frame. Rule for new code: no `x.at[idx].add` or gather-gradient from many items into
   few entries on a GPU path.

## 18. Roadmap and gates

| Phase | Content | Gate |
|---|---|---|
| 0 Foundations | v2 skeleton, fixtures, CI, CLAUDE.md; m3md items 1 and 5-prep; local CPU env and a GPU env | m3md tests pass on CPU and a 4090; `pip install` works without nvcc; CI green |
| 1 Core + DiffTRe | Topology, StatePoint, Reference; tables + priors + model spec; m3md items 2–3; observables; frame evaluator; estimators; Trainer + checkpoints; m3md sampler; multistate DiffTRe; weighting schemes | DiffTRe recovers a binary LJ mixture from its RDFs and pressure; polystyrene 4-state reaches JCTC 2024 quality |
| 2 Systematic + fastMD | Mapping and AA readers; FM, REM, IBI; fastMD sampler, export, `check-engines` | Known-answer recovery for FM, REM, IBI (mixture and chain); m3md/fastMD consistency |
| 3 NN + phase equilibria | DPA4C port; FEP/BAR/offsets/bridging; thermo; DiffTTC; m3md NPT; NPT and coexistence validation | Water STR → STR+FE regression (T_m 270 ± 1 K); DiffTTC runs with a tabulated polymer model (diffcg-PE pilot) |
| 4 Release | CLI and config polish; docs site; tutorials (LJ mixture, 1-bead mixture, polymer melt, water DiffTTC); CHANGELOG, CITATION.cff | A group member builds a model for a new system without help → v2.0.0 (internal) |

Status on 2026-12-20:
- Phase 0: gate passed on a Xipu RTX 3090 (m3md 136 and DiffCG 123 tests with CUDA JAX). CI is green except for
  the m3md install, which waits for m3md to become public.
- Phase 1: all items in place. The LJ mixture gate passes (single and multistate). Polystyrene 4-state
  (`examples/polystyrene/difftre_4state.py`, 300 updates, CoV weighting as v0.1): pressure +1600…+2600 →
  −88…+39 bar; RDF rel. L2 0.03–0.06 (unchanged); bonded distributions slightly worse than the Boltzmann-inversion
  start (T300 bond/angle/dihedral rel. L2 0.48/0.50/0.56). Fixed weights give the same picture.
- Phase 2: mapping, LAMMPS dumps, FM (linear solve and SGD), REM (objective) and IBI are in place, with
  known-answer tests on mixtures and chains. fastMD export, `FastMDSampler` and `check_engines` are in place
  (fastMD 0.2.0, Xipu RTX 3090). `check_engines`: energy spread ≤ 0.005 kT, forces and virials within 3e-4
  relative (mixture, chains with 1-3/1-4 exclusions, PS). PS T600 sampled by both engines (200 frames): ⟨U⟩/N
  within 0.013 kT per bead, RDF rel. L2 0.006, bonded distributions within their noise. fastMD runs the
  500-bead PS melt at 0.053 ms/step (m3md 4.1 ms/step).

Downstream users that test the design early: diffcg-PE (crystallizable CG polyethylene: tables + DiffTTC + fastMD),
diffcg-ra, diffcgmap.

## 19. Risks

| Risk | Mitigation |
|---|---|
| fastMD tables differ from the JAX spline, so samples are not from exp(−βU_η) | Fine export grids; per-resample spread check; `check-engines` in CI on GPU |
| m3md too slow for large polymer melts during training | Sample with fastMD for tabulated models; m3md for small systems and NN models |
| GPU compile times (tens of seconds per function on an RTX 3090) | Cache every jitted function; neighbour capacities only grow, so shapes stay fixed between resamples |
| JAX and fastMD sharing one GPU | No JAX preallocation; option to run fastMD as a subprocess |
| Training robustness (2 of 3 water seeds diverged) | Guards, logged ESS, multi-seed regression runs |
| Three code lineages to merge | Port module by module with tests, behind the phase gates |
| m3md is private | Make it public (or publish to PyPI) before DiffCG is public |
