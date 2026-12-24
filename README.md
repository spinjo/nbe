<div align="center">

## Neural Boltzmann Equations

[![pytorch](https://img.shields.io/badge/PyTorch_2.7+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

[![arXiv](http://img.shields.io/badge/paper-arxiv.2608.23022-B31B1B.svg)](https://arxiv.org/abs/2608.23022)
[![arXiv](http://img.shields.io/badge/paper-arxiv.2612.37781-B31B1B.svg)](https://arxiv.org/abs/2612.37781)

</div>

This repository contains `nbe`, a framework for solving early-universe Boltzmann equations with neural distribution functions, Monte Carlo collision integrals, and natural gradient time stepping. Networks can be conditioned on masses and couplings, so that a single run covers a parameter scan. We used this repository for studies of neutrino decoupling (N_eff in the Standard Model, axion-like particles, low-scale reheating), leptogenesis, and dark matter production (sub-threshold annihilation, co-SIMPs, semiproduction, coscattering).

A complete explanation of how to reproduce the results of our papers is available in [REPRODUCE.md](REPRODUCE.md). This contains useful information on

- setting up the code
- the runs behind each figure and table, and their compute cost

## Computing your own model

The repository is prepared for coding agents. After the [setup](REPRODUCE.md#1-setup-environment), open it in an agent and describe the calculation, for example "Implement the model of arXiv:xxxx.xxxxx as a new experiment and reproduce its Figure 3". The agent works from two sources, which are written for human readers as well:

- [AGENTS.md](AGENTS.md): the layout, the vocabulary, the commands and the rules of the code
- the skill [new-experiment](.agents/skills/new-experiment/SKILL.md): how to map a model onto the code, how to check and tune a run, and the known limitations of the method

`experiments/template/` with `config/template.yaml` is the minimal experiment to start from.

Both sources follow open formats, [AGENTS.md](https://agents.md) and [Agent Skills](https://agentskills.io). `AGENTS.md` points to the skill, so an agent that reads `AGENTS.md` needs no further setup. An agent that lists skills from a folder of its own also shows the skill there once that folder links to it, for example for Claude Code
```bash
mkdir -p .claude/skills
ln -s ../../.agents/skills/new-experiment .claude/skills/new-experiment
```

## Citation

If you find this code useful in your research, please cite our papers

```bibtex
@article{Spinner:2026ytq,
    author = "Spinner, Jonas and Shergold, Jack D.",
    title = "{Neural Boltzmann Equations}",
    eprint = "2608.23022",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "8",
    year = "2026"
}

@article{Shergold:2026lyo,
    author = "Shergold, Jack D. and Spinner, Jonas",
    title = "{A universal Boltzmann solver for the early Universe}",
    eprint = "2612.37781",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "12",
    year = "2026"
}
```

## License

The code is released under the [MIT License](LICENSE). The license does not cover the `paper/` folder, which also contains digitised results of other authors, or the third-party g\*(T) tables `experiments/dof_*.dat`.
