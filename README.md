# DiffCG

Differentiable and systematic coarse-graining of molecular systems with JAX.

> **Status:** version 2 is a rewrite in progress on the `v2` branch and is not ready for use. The design is in
> [`docs/design.md`](docs/design.md). Version 0.1 (JAX-MD based) is the `v0.1.0` tag.

DiffCG 2.0 fits coarse-grained (CG) models of 1-bead liquids, their mixtures and bonded polymers with:

- **Bottom-up methods:** force matching, relative entropy minimisation, iterative Boltzmann inversion
- **Differentiable methods:** DiffTRe (structural and thermodynamic targets over several state points) and DiffTTC
  (phase coexistence)
- **Models:** tabulated pair, bond, angle and dihedral potentials for any number of bead types, analytic priors,
  and a many-body neural-network potential
- **Engines:** [m3md](https://github.com/Chenghao-Wu/m3md) (JAX) for training, and
  [fastMD](https://github.com/Chenghao-Wu/fastMD) (CUDA) for sampling and production runs of tabulated models

## Development install

m3md is not on PyPI yet. Install it from its repository first, then DiffCG:

```bash
python -m venv .venv && source .venv/bin/activate
pip install "jax[cuda12]"                 # or plain "jax" for CPU
pip install "m3md @ git+https://github.com/Chenghao-Wu/m3md.git@v0.1.1"
pip install -e ".[dev]"
pytest
```

## References

- W. Wang, Z. Wu, J. C. B. Dietschreit, R. Gómez-Bombarelli, Learning pair potentials using differentiable
  simulations, *J. Chem. Phys.* **158**, 044113 (2023), doi:10.1063/5.0126475.
- Z. Wu, T. Zhou, Structural coarse-graining via multiobjective optimization with differentiable simulation,
  *J. Chem. Theory Comput.* **20**, 2605–2617 (2024), doi:10.1021/acs.jctc.3c01348.
- Z. Wu, Differentiable coarse-graining of phase equilibria: learning a crystallizable water model, *ChemRxiv*
  (2026), doi:10.26434/chemrxiv.15012906/v1.

## Licence

MIT (see `LICENSE`).
