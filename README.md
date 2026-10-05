<div align="center">

## Neural Boltzmann Equations

[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

[![arXiv](http://img.shields.io/badge/paper-arxiv.2608.23022-B31B1B.svg)](https://arxiv.org/abs/2608.23022)

</div>

This repository contains `beans`, a framework for solving early-universe Boltzmann equations with neural distribution functions, Monte Carlo collision integrals, and natural gradient time stepping. We use it for toy problems, the BEST benchmark, and a precision calculation of N_eff in the Standard Model and beyond.

A complete explanation on how to reproduce the results of the paper is available in [REPRODUCE.md](REPRODUCE.md). This contains useful information on
- setting up the code and the BEST reference solver
- the runs behind each figure and table, and their compute cost
- the N_eff calculation and its uncertainty studies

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
