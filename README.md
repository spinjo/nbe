<div align="center">

## Simulating the Early Universe with BEANs

[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)

</div>

## 1) Setup environment

```bash
git clone https://github.com/spinjo/beans
cd beans

python -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
pre-commit install
```

## 2) Run unit tests

The code is (or will be) covered with unit tests. You can run them with

```bash
pytest tests/beans -s
```

Advanced unit tests might follow in other subdirectories of `tests/`

## 3) Reproduce the paper

A complete explanation of how to reproduce the results of the paper is in
[REPRODUCE.md](REPRODUCE.md). It covers

- setting up the environment and the BEST reference solver
- which runs each figure needs, and whether they fit a laptop or need a cluster
- rebuilding every figure from the data shipped in `paper/`

`paper/README.md` describes what each figure claims and how it checks itself.

## 4) Run experiments

We use hydra for config management. More information will follow once we have proper experiments.

```bash
python run.py
```

Many options can be controlled via the command line. The `config/` files serve as a living reference for the options. For example:

```bash
python run.py -cn detbal\
	training.iterations=1000\
	training.nsamples=10000
	particle0.generator_kwargs.n_dist=50
```
