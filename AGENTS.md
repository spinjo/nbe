# nbe

`nbe` solves early-universe Boltzmann equations with Neural Boltzmann Equations (NBEs):
distribution functions are represented by neural ansätze, collision integrals are evaluated by
Monte Carlo, and the system is evolved in time by natural-gradient updates. Phase space is sampled
with MadSpace, a library of phase-space mappings from collider event generation
(arXiv:2602.06895), optionally refined by MadNIS, neural importance sampling (arXiv:2212.06172).

## Papers

The two papers define the method, and the code uses their terms and notation. Read the relevant
section before changing anything in `nbe/`.

- **NBE1**: "Neural Boltzmann Equations", arXiv:2608.23022. Introduces the method and applies it
  to N_eff in the Standard Model.
- **NBE2**: "A universal Boltzmann solver for the early Universe", arXiv:2612.37781. The complete
  description of the method (Sec. 2), eight applications in neutrino decoupling, leptogenesis and
  dark matter production (Secs. 3-5), and the practical experience with it: precision and runtime,
  physics-dependent options, conditional training, limitations (Sec. 6), hyperparameters (App. B).

## Layout

- `nbe/`: the method, independent of any physics model. Distribution functions (`particle.py`,
  `generator.py`, `scalar.py`), collision terms (`bath.py`, `madnis.py`), conditioning on model
  parameters (`condition.py`), natural gradient (`natgrad/`), time stepping (`ode/`).
- `experiments/`: the concrete calculations. One folder per experiment, plus modules shared by all
  of them at the top level (`base_experiment.py`, `march_experiment.py` and helpers).
- `config/`: hyperparameters, as Hydra configs. One yaml per calculation; `march.yaml`,
  `default.yaml`, `particle/` and `training/` hold the shared defaults.
- `paper/`: the figures of the papers. `<name>.py` draws `<name>.pdf` from the data in `<name>/`,
  which also holds the scripts that make this data: `eval.py` (CPU) and `eval_gpu.py` from the
  runs, `reference_*.py` for reference results.
- `tests/`: unit tests.
- `run.py`: the entry point. It maps `exp_type` to an experiment class.
- `REPRODUCE.md`: setup, and the command behind every figure and table of the papers.

## Vocabulary

The code, the configs and the logs use these words. The papers' terms are in brackets.

- `learned`, `eq_mu`, `eq_muT`, `eq`: the kinds of species. A free distribution function (NBE_f);
  an equilibrium shape at the bath temperature with a fitted chemical potential (NBE_mu); the
  same with its own fitted temperature (NBE_mu,T); a prescribed equilibrium distribution.
- **clock**, `logx`: the time variable of a run. It is ln(m/T) at constant g\*, ln(x0 a) with a
  tabulated g\*(T), which is not ln(m/T), and the time itself in a static box.
- **pretrain**, **gate**: the fit of the initial condition, and the check of that fit before the
  evolution starts.
- **march**: the time evolution, one implicit step after the other.
- **Picard iteration**: the fixed-point iteration that solves one step (config block `picard`).
- **pin**: a constraint that fixes the number or energy density in an update (`pin_number`,
  `pin_energy`; the "moment trick").
- **backward**: test momenta and events generated from the other side of a reaction, to cover
  momenta that only its products reach (`collision.backward_*`; the "backward" option).
- **test momenta**, **samples**: the momenta at which the equation is fitted (B,
  `training.batchsize`), and the Monte Carlo events of the collision integral per test momentum
  (N_s, `collision.nsamples`).
- **conditional**, `_cond`, **condition row**: networks that take model parameters as input, so
  that one run covers a parameter scan. A row is one parameter point in a batch. A run at a
  single parameter point is **unconditional**.

## Commands

Run everything from the repository root.

```bash
pip install -e . && pip install -r requirements.txt   # setup, inside a virtual environment
python run.py -cn template evolution.logx_max=2.33    # check the environment: a few steps
python run.py -cn <config> [key=value ...]            # run; seed=<n> fixes the seed, gpus=0: CPU
python run.py -cn <config> --cfg job --resolve        # print the composed config without running
pytest tests                                          # unit tests
ruff check <files> && ruff format <files>             # lint and format
```

A run writes to `runs/<exp_name>/<run_name>/`: the log `out_0.log`, the composed `config.yaml`,
the saved states in `states/`, and in `plots_0/` the plots and the record of every step,
`telemetry.npz`. It refuses to start if that directory exists.

Runs use a GPU when there is one, and an old or small card is enough: most calculations in the
papers need 1-4 GB of GPU memory. A card that the installed MadSpace build does not support
fails with "no kernel image is available"; build MadSpace from source for it, or run on the
CPU. The CPU is enough for tests, short runs and the cheapest calculations. Set
`OMP_NUM_THREADS=4` there: the default of one thread per core can be several times slower.

## Rules

Each rule comes with its reason, so that you can judge the cases it does not spell out.

- **Keep the method and the models apart.** Code that any model could use belongs in `nbe/`.
  Everything specific to one model (species, amplitudes, readouts, plots) belongs in
  `experiments/<name>/`. Physics inputs shared by several experiments but not part of the method,
  such as the g\*(T) tables, sit at the top level of `experiments/`. Imports go one way: `nbe/`
  never imports from `experiments/`, `experiments/` never reads from `paper/`, and nothing
  imports a `paper/` script. Each layer then stays usable and testable without the ones above it.
  For the same reason `nbe/` takes plain arguments and imports neither Hydra nor OmegaConf, and
  a run reads no reference results: it writes its own, and the comparison happens afterwards.
- **Solve problems of the method in general, or not at all.** When a model exposes a weakness in
  `nbe/`, look for the formulation that removes it for any distribution function, stated in the
  terms of the papers. Do not add a clamp, a special case, a fallback or a new option for one
  model: method code outlives the experiment, and every extra option has to be understood and
  tuned by every later user. If no clean fix is in reach, narrow the study (window, parameter
  range) and report the limit.
- **Phase space goes through MadSpace**, with MadNIS on top where importance sampling is needed.
  A process that needs its own mapping gets one built from MadSpace's building blocks
  (`Reaction.mapping` in `nbe/bath.py`). Do not hand-write samplers or integration grids in an
  experiment, and do not patch MadSpace: collision terms stay uniform, and its mappings are the
  tested ones.
- **float64 only.** MadSpace computes in double precision, and the collision term is a
  cancellation of gain against loss that float32 does not resolve. There is no dtype option.
- **Declare every config key.** Each key the code reads exists in a yaml with its default, and is
  read by attribute (`cfg.evolution.dlogx_max`), never through `.get()` with a fallback. Hydra
  rejects an override of an undeclared key before the run has a log, and a fallback in the code
  hides the real default. A key that only a variant config sets is still declared in the base
  config. A renamed key is renamed everywhere, with no alias for the old name.
- **Existing configs keep their results.** The configs in `config/` reproduce the papers, and
  the shared defaults feed all of them. Put new settings in the new config; change a shared
  default or another experiment's config only when asked to, and then compare the composed
  configs of all experiments before and after.
- **Style.** `ruff check` and `ruff format`. Lines have at most 100 columns, also in comments and
  docstrings, which ruff neither wraps nor flags. Comments are short and describe what the code
  does now: no history, no alternatives that were tried, no restating of the line below.
- **Tests are fast and independent.** A unit test compares against something the code under test
  did not produce: an analytic result, a number printed in a paper, an exact identity. A test
  does not run an experiment (no pretrain, no march); end-to-end behaviour is checked by runs.
  Check a change in `nbe/` by comparing the rate of each process before and after
  (`get_collision_breakdown`), then by one short run.
- **Load data tables lazily.** A table that the code reads at run time sits next to the module
  that reads it and is loaded when needed, not at import: `run.py` imports every experiment, so
  one failing import breaks all of them.
- **Keep generated data out of git, except the figure data.** Run output (`runs/`) and `*.npz`
  files are ignored, apart from `paper/<name>/*.npz`. These hold only the arrays that the figure
  draws, compressed, and are written by the scripts next to them, never by hand. Commit them
  together with the PDF. Reference numbers worth keeping are stored as small csv files with a
  comment line naming their source.

## Adding an experiment

To implement a new model as an experiment, or to find out why a run of an experiment misbehaves,
read `.agents/skills/new-experiment/SKILL.md` first. It describes how to map a model onto the
code, how collision integrals are sampled, how to check and tune a run, and the known limitations
of the method. `experiments/template/` with `config/template.yaml` is the minimal experiment to
copy.
