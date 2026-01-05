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
pytest tests/beans
```

Advanced unit tests might follow in other subdirectories of `tests/`

## 3) Run experiments

We use hydra for config management. More information will follow once we have proper experiments.

```bash
python run.py -cn fixtime
```
