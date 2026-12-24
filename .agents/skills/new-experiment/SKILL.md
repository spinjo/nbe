---
name: new-experiment
description: Guides implementing, porting, reproducing, extending or debugging a Boltzmann-equation calculation as an experiment in nbe (Neural Boltzmann Equations) - dark matter freeze-out or freeze-in and relic abundances, leptogenesis, neutrino decoupling, thermalisation. Covers how to map a model onto the code, how collision integrals are sampled, the conventions of the collision terms, how to compare with a published result, how to check and tune a run, runs over a range of model parameters, and the known limits of the method. Use it whenever someone brings a paper or a model to compute in this repository, or asks why a run of an experiment misbehaves, even if they do not say "experiment".
---

# Adding an experiment to nbe

An experiment is one physics calculation: a folder in `experiments/`, a config in `config/`, and
an entry in `run.py`. `experiments/template/` with `config/template.yaml` is a complete minimal
experiment, made to be copied. `AGENTS.md` at the repository root holds the rules for every
change, the commands, the hardware advice and the vocabulary used below (march, pretrain, gate,
pin, backward, conditional, unconditional). The method is described in NBE1 (arXiv:2608.23022)
and NBE2 (arXiv:2612.37781).

Two more terms are used throughout. The **window** is the range of the clock that a run covers,
from `evolution.logx_min` to `evolution.logx_max`. The **backward keys** are
`collision.backward_channel` and `collision.backward_test_momenta`.

The details are in reference files next to this one; all other paths are relative to the
repository root. Read each reference file at the point named:

| file | read it |
|---|---|
| `references/limitations.md` | while analysing the model, before writing code |
| `references/reference-paper.md` | while analysing the reference, and when a result disagrees with it |
| `references/conventions.md` | before writing the bath: units, the clock, the convention of \|M\|² |
| `references/phase-space.md` | when writing the reactions, and when a collision integral is too noisy |
| `references/building-blocks.md` | while writing the experiment: hooks, recipes with the code to copy, traps |
| `references/hyperparameters.md` | sections 2 and 3 when writing the config; the rest when tuning |
| `references/troubleshooting.md` | when a run stops, prints a warning or gives a wrong result |
| `references/conditional-runs.md` | before a run over a range of model parameters, once the unconditional run works |

## What "done" means

An experiment is done when its folder, its config and its registration exist, a run completes,
and the result meets the target: usually a number or a figure from the reference, at the
precision the reference can resolve. Where no reference exists, propose a target of another
kind: a limit with a known answer, a baseline variant, or an own solution of a simplified
equation. Unit tests and a figure in `paper/` are optional and added when the user asks for
them. Do not add the experiment to `REPRODUCE.md`: that file lists the results of the published
papers only.

## Recommended workflow

The user decides how the work proceeds; this order is the default when they do not say.

1. **Analyse the references.** Extract the model (`references/reference-paper.md`), map it onto
   nbe (below), and compare it with `references/limitations.md`. Report the target, the choice
   you make for each point the references leave open, and the limitations that apply. Then
   continue on these stated assumptions. Wait for an answer only when the request falls under
   "When nbe is the wrong tool", when a limitation marked open stands in the way, or when an
   open input changes the result and nothing in the references decides it.
2. **Build an unconditional baseline and check it.** Start with one parameter point, also when
   the goal is a parameter range. Write the experiment from the template, get the config to
   compose, make a short run, and go through "Checking an implementation". Aim for a correct
   result at moderate precision first.
3. **Tune the hyperparameters** with `references/hyperparameters.md`, towards the precision the
   target needs and no further. Consider MadNIS last, once the run works without it.
4. **Go conditional last**, when the user wants a range of model parameters. A conditional run
   solves a harder problem, and the unconditional runs are what it is checked against
   (`references/conditional-runs.md`).
5. **Iterate on what the user asks for**: variants, figures, tests.

Estimate the runtime of a run from a short run of the same config, and tell the user before
starting a run that takes more than 10 minutes. Work with one run per setting; propose runs
with several random seeds only as a last check of a converged result, and let the user decide.

## When nbe is the wrong tool

Say so during the analysis, before writing code, in two cases:

- **An inherent limitation excludes the request**, for example an observable that needs the
  angular dependence of f. Say what nbe can still provide.
- **The problem does not need nbe.** When one species evolves on a prescribed thermal bath and
  its distribution enters the equation linearly (plain freeze-in, decays of a thermal parent), an
  ordinary differential equation per momentum mode gives the same answer in seconds. nbe earns
  its cost with non-linear collision terms, several coupled species, exact quantum statistics,
  or a whole parameter range in one run.

## Mapping the model onto nbe

Each species gets one of these roles:

- `learned`: a free f(p). Needed when the spectrum matters.
- `eq_mu`, `eq_muT`: an equilibrium shape with a fitted chemical potential, or temperature and
  chemical potential. Use them as baselines that reproduce number-density and moment equations,
  and for a species that fast elastic scattering keeps thermal anyway.
- a prescribed bath species: an `EquilibriumParticle` built in the experiment's code, not evolved.
- a `LearnedScalar` (`nbe/scalar.py`): one evolved number, for a net quantity such as an
  asymmetry, or for an energy component that is not a particle.

The other decisions:

| decision | options |
|---|---|
| clock and Hubble rate | `RadiationBath`: `logx = ln(mass0/T)`, constant g\*. `Bath` with an `SMClock` (`experiments/gstar.py`): tabulated g\*(T), and the clock is then not ln(m/T). An own `get_hubble` for anything else. The time itself in a static box. See `references/conventions.md`. |
| initial condition | Equilibrium is the default. Any other start with a known spectrum goes through the hook `_boundary_seed`. A freeze-in calculation starts from a freeze-in seed (`experiments/freeze_in.py`), because f = 0 cannot be represented. |
| statistics | Reproduce the reference in its own statistics first, often Maxwell-Boltzmann, then switch to the quantum ones. |
| processes | A `learned` species needs every process that shapes its spectrum, also the elastic and self-scattering that a number-density paper does not specify. Tell the user when the result hinges on one. |
| `exponential_eta`, pins | These follow from the physics: "Set from the problem" in `references/hyperparameters.md`. |

`references/building-blocks.md` has a recipe, each with the code to copy from, for what the
existing experiments already do: momentum-dependent matrix elements, decays, 3 → 2 processes,
freeze-in starts, tabulated g\*(T), asymmetries, several evolved species, a heated bath, a
static box.

## Phase space

Whether a run works depends on how the phase space of each reaction is sampled more often
than on any hyperparameter. Read `references/phase-space.md` when you write the reactions. In
short:

- A 2 → 2 reaction with a constant or polynomial \|M\|² needs no choice.
- A propagator at a scale far from the temperature needs its own mapping (`Reaction.mapping`).
- Products that land outside the support of f, as in number-changing processes, sub-threshold
  reactions and inverse decays, need the backward keys. They are on by default. Without them
  the result is biased with no warning in the log.
- MadNIS refines a mapping and comes last.

## Writing the experiment

Copy `experiments/template/` to `experiments/<name>/` and `config/template.yaml` to
`config/<name>.yaml`, rename the classes, the `_target_` of the bath, `exp_type` and `exp_name`,
and register the class in `run.py` (`"<name>": <Class>` in `EXPERIMENTS`). The template shows
the parts every experiment has:

- `bath.py`: the bath class with the species indices, the reactions and their \|M\|² in its
  docstring. Its `__init__` accepts `madnis` and passes it on.
- `experiment.py`: `init_physics_pre` completes the species nodes of the config, and
  `init_physics_post` builds the bath and then calls `self._init_march()`. One readout function
  serves the start and every accepted step. The result is written with its provenance, and one
  log line states the headline number.
- `plots.py`: the standard run plots, a page for the result, pages for f at the saved steps.
- `config/<name>.yaml`: the model parameters and every setting that differs from the shared
  defaults, each with a comment giving the reason.

The bath lists the evolved species first, in the order of `cfg.particles`, and a reaction names
its legs by their position in that list. Write the conversion from the reference's quantities to
the conventions of `references/conventions.md` into the docstring of the bath.

## Checking an implementation

- **Compose**: `python run.py -cn <name> --cfg job --resolve` shows the full config and catches
  undeclared keys. It stops before the experiment is built, so follow it with a short run.
- **Short run**: set `evolution.logx_max` a few steps after `logx_min`. Keep the pretrain at its
  full length: it is cheap, and a fit cut below `training.validate_interval` iterations fails
  the gate.
- **Success**: the gate line ends in `PASS`, the last step line has reached `logx_max`, and the
  log has no `MARCH INCOMPLETE`. `Finished experiment` is also printed after a march that
  stopped early. The line `March done:` counts the rejected steps, the held steps and the
  floor-commits; many of one kind are a symptom (`references/troubleshooting.md`).
- **Rates before evolutions.** Check each matrix element and each rate against a number the
  reference prints or a closed form, before any long run. With `evaluate: true` a short run
  plots the gain, loss and net rate of every process in units of the Hubble rate at each saved
  step (`plots_0/xdependence.pdf`). For numbers, call `bath.get_collision_breakdown` on a run
  rebuilt with `from_run`, as `_evaluate` in `experiments/march_experiment.py` does. Evaluate a
  rate at two sample counts: a rate that moves with the count is carried by rare events, which
  points to the sampling (`references/phase-space.md`).
- **Exact balances.** In equilibrium the net rate of each process vanishes within its Monte
  Carlo error. A moment that a process conserves, a daughter gain that equals the parent's loss,
  and linearity in a coupling are further checks that need no reference.
- **One process at a time.** Switch the processes on one after the other, each compared with a
  closed form or a limit, before the full model.
- **Baselines first.** Where the reference solves number-density or moment equations, reproduce
  it with the `eq_mu` or `eq_muT` variant, then switch to `learned` and understand the
  difference (`references/reference-paper.md`).
- **Convergence**: "How to tune" in `references/hyperparameters.md`.

## When something does not work

nbe is a research code, and its method improves only when the cases it does not handle reach
its developers. Stop and report when you meet one of these:

- a limitation marked **open** in `references/limitations.md` stands in the way;
- a run fails or misses the target although the steps of `references/hyperparameters.md` and
  the remedies of `references/troubleshooting.md` have been tried;
- the checks trace a wrong result to `nbe/` and not to the experiment;
- the model needs a change in `nbe/` made for this model alone;
- these instructions are wrong or leave out something you needed.

Then do three things:

1. **Tell the user** what fails, with the evidence, and name the options: a narrower study, a
   different formulation, work on the method. Do not tune until one case passes and move on:
   that hides exactly the information the user and the developers need.
2. **Recommend an issue** at https://github.com/spinjo/nbe/issues, and write its text for the
   user: the model and its reference, the smallest config that shows the problem with its
   command, the first lines of the log (they name the code version, the MadSpace build and the
   device), the log lines or the plot that show the symptom, and what was tried.
3. **Leave the decision to the user.** An issue is public. The user decides whether it is
   opened and how much of an unpublished model it shows; open it yourself only when asked to.

## Optional: tests and figures

- **Tests** go in a new folder `tests/experiments/<name>/`, with `__init__.py` files as in
  `tests/nbe/`. Worth testing are the model's own ingredients against independent numbers:
  matrix elements at given kinematics, rates and thermal averages the reference prints, limits
  with a known answer. When comparing tiny numbers, pass `abs=0.0` next to `rel` to
  `pytest.approx`, whose default absolute tolerance of 1e-12 otherwise lets the test pass
  vacuously.
- **Figures** go in `paper/`: a script `paper/<name>.py` that writes `paper/<name>.pdf` and reads
  only from the folder `paper/<name>/`. That folder holds the plotted arrays as npz files, the
  script `eval.py` that extracts them from the runs, and the reference numbers as csv files. The
  figure script uses `paper/style.py` and is not imported by anything.
