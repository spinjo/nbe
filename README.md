<div align="center">

## Neural Boltzmann Equations

[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

[![arXiv](http://img.shields.io/badge/paper-arxiv.2608.23022-B31B1B.svg)](https://arxiv.org/abs/2608.23022)

</div>

This repository contains `beans`, a framework for solving early-universe Boltzmann equations with
Neural Boltzmann Equations (NBEs). It combines three ingredients:
- neural distribution functions, which contain the equilibrium solutions and can be conditioned on
  model parameters, so one training covers a whole parameter scan
- Monte Carlo collision integrals, optionally importance-sampled with a MadNIS flow
- natural gradient training, which evolves the network parameters step by step in time

We use it for toy problems (equilibrium fits, the `phi phi <-> phi phi (phi)` collision operator and
evolution of the BEST benchmark) and for a precision calculation of N_eff in the Standard Model,
N_eff = 3.04392 +- 2e-6 (solver) +- 2e-5 (experiment). A single conditional training also scans
N_eff over the parameter plane of a new-physics model.

The repository is organized as follows:
- `beans/`: the generic framework (particles, collision baths, natural gradient solver, ODE stepper)
- `experiments/`: the physics problems built on it (`detbal`, `phi4`, `best`, `neff`)
- `config/`: hydra configs, one per experiment, for example `python run.py -cn neff_precision`
- `paper/`: the data behind every figure of the paper and the scripts that draw them
- `tests/`: unit tests, `pytest tests`

[REPRODUCE.md](REPRODUCE.md) explains how to reproduce the results of the paper. It covers
- setting up the code and the BEST reference solver
- the runs behind each figure and table, and whether they fit a laptop or need a cluster GPU
- the N_eff calculation, with its solver and experimental uncertainty studies

## Citation

If you find this code useful in your research, please cite our paper

```bibtex
@article{Spinner:2026nbe,
    author = "Spinner, Jonas and Shergold, Jack D.",
    title = "{Neural Boltzmann Equations}",
    eprint = "2608.23022",
    archivePrefix = "arXiv",
    month = "8",
    year = "2026"
}
```
