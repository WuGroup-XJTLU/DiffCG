# DiffCG 2.0

Rewrite of DiffCG, on `main` (branch `v2` was merged 2026-12-20; v0.1 is the `v0.1.0` tag). Read `docs/design.md` first: it holds the scope, the decisions (section 2), the
module layout, the roadmap with its phase gates, and the work needed in m3md. Update its decision table when a
decision changes.

## Commands

```bash
.venv/bin/python -m pytest                      # CPU tiers (x64 by default; DIFFCG_TEST_X64=0 for float32)
.venv/bin/python -m pytest -m "gpu or fastmd"   # needs a CUDA GPU / the fastmd module
.venv/bin/python -m ruff check src tests examples
(cd external/m3md && ../../.venv/bin/python -m pytest -q)   # m3md's own suite
```

`external/` holds development clones of dependencies (m3md now, fastMD later) and is not tracked.

## Conventions

- Units inside the code: nm, ps, amu, kJ/mol, K. Convert other units (LAMMPS `real`: Å, kcal/mol, fs) only in
  `io/`. Pressures in bar at the API, kJ mol⁻¹ nm⁻³ inside (`diffcg.units`).
- Parameters are passed explicitly to energy functions, never closed over, so `jax.grad` works for every model.
- No dependency on JAX-MD or chemtrain. m3md is the only MD engine dependency; fastMD and MDAnalysis are optional.
- Code ported from DiffCG v0.1, DiffCG-water or GradCG keeps a one-line note naming its source file, so results
  can be traced back.
- Do not copy code from chemtrain, DiffTRe, JAX-MD, v0.1 `diffcg/_core/interpolate.py` or GradCG `custom_*.py`
  (Apache-2.0, TU Munich / Google). Implement from the paper and cite it. If copying is unavoidable, keep the
  Apache header, state the changes and add `LICENSES/Apache-2.0.txt` (design section 2).
- Every numerical feature gets a CPU test: finite-difference gradients, analytic cases or known-answer recovery.
  GPU-only and published-result checks use the `gpu`, `fastmd` and `regression` markers.
- Regression comparisons are statistical (float32 GPU sums are not bitwise reproducible).
- GPU paths must not scatter-add many items into few entries (XLA:GPU serialises it): per-pair lookups of
  parameters go through `diffcg.models.gather.take`, histograms through `gaussian_histogram`; frozen terms are
  wrapped with `Model.stop_untrained` before differentiating (design section 17, item 6).

## Reference code

- DiffCG v0.1: `git show v0.1.0:<path>`.
- DiffCG-water (multistate DiffTRe, DiffTTC, DPA4C): https://github.com/Chenghao-Wu/DiffCG-water
- m3md: https://github.com/Chenghao-Wu/m3md (DiffCG needs >= 0.1.4), fastMD: https://github.com/Chenghao-Wu/fastMD
