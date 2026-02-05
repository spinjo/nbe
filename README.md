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
python run.py
```

Many options can be controlled via the command line. The `config/` files serve as a living reference for the options. For example:

```bash
python run.py \
	save=true \
	training.iterations=42 \
	physics.approach=naive \
	training.heteroscedastic=false \
	particle0.alpha_type=number_density \
	particle0.generator_type=gamma \
	particle0.net_momentum.hidden_layers=3
```

Finally, there is currently a memory bug in madevent7 that triggers on GPU with large batch sizes. To avoid that, run the code with

```bash
CUDA_LAUNCH_BLOCKING=1 python run.py
```
