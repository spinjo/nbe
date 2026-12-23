# Limitations of Neural Boltzmann Equations

Read this while analysing a new model, before writing code. It lists what is known to be hard,
to cost extra, or to be open in the method, so that a problem is raised with the user early
instead of being tuned around. The published account is NBE2 Sec. 6. The config keys named here
are explained in `hyperparameters.md`.

Each entry carries one of three marks:

- **inherent**: follows from how the method works. Plan the study around it.
- **open**: needs work that has not been done. Tell the user before investing in workarounds,
  and report it as "When something does not work" in `SKILL.md` describes.
- **handled**: an option, or code in the experiment, deals with it. You need to know to use it.

Contents: The distribution function · The collision integral · The training algorithm ·
Conditional runs · Physics beyond the plain Boltzmann equation · Cost · Where the existing
experiments show these

## The distribution function

- **The ansatz depends on the magnitude of the momentum only** (inherent). Homogeneity and
  isotropy are assumed.
- **Sharp features need many mixture components** (open). Peaks, edges and lines, such as the
  products of a two-body decay, come out smeared over about ten per cent in the momentum, while
  integrated quantities are usually still fine. More components (`generator_kwargs.n_dist`)
  help to a point.
- **The fit is weighted by the density** (inherent). Number and energy densities are far more
  accurate than the far tails or regions of low occupancy. An observable that depends on a tail
  needs its own convergence check.
- **Zero and strongly suppressed abundances** (handled). f = 0 cannot be represented, so a
  freeze-in calculation starts from a freeze-in seed (`experiments/freeze_in.py`). Abundances
  that move away from equilibrium by many orders of magnitude need `exponential_eta`.
- **Equilibrium shapes cannot follow spectral distortions** (handled). `eq_mu` and `eq_muT`
  are baselines that reproduce number-density and moment equations. Their step error
  also contains what the shape cannot represent, which disturbs the step control (`track_error`,
  a looser `rtol`). An `eq_mu` species cannot be followed arbitrarily far after freeze-out,
  because its equilibrium density underflows float64; `eq_muT` with `exponential_eta` can.
- **An equilibrium shape for a nearly massless boson close to chemical equilibrium** (open).
  The chemical potential is bounded by the mass, the fit sits on that boundary and stalls. Use
  the `learned` role there.

## The collision integral

`phase-space.md` describes how the collision integral is sampled and what to choose for each
kind of reaction. The limits:

- **Rates that are not built from a matrix element** (open). The collision term needs \|M\|²
  as a function of the momenta. Thermally averaged or resummed rates that exist only as tables
  do not fit, and neither does a source with a prescribed spectrum; a term with its own
  integrand can be added in the experiment (`Bath.add_term`).
- **Collision terms at next-to-leading order** (open). Not done so far, and not excluded by the
  method: a virtual correction changes \|M\|², and a real emission is one more reaction with
  an extra leg. With massless particles each of the two is infrared-divergent and only their
  sum is finite, which needs a subtraction as in collider calculations.
- **A narrow propagator peak in s** (open). The invariant mass of a reaction follows from
  momenta that are drawn from the distribution functions, and no mapping acts on it. A
  propagator that can go on shell is also the decay counted again, which the matrix element
  has to subtract.
- **Several peaks in one matrix element** (handled). A reaction takes one mapping. A
  multi-channel sum is built in the experiment, from one reaction per peak ("Several peaks in
  one matrix element" in `phase-space.md`). No published calculation uses it.
- **Infrared-sensitive processes** (inherent). With massless legs or soft bosons the variance of
  the integral grows without bound. The regulator is a physics input, usually a thermal mass,
  and has to come from the model.
- **Rates carried by a small part of phase space** (inherent). Near a threshold only a few test
  momenta contribute to a rate. The noise of the number density is then set by the batch size
  and the step size, not by the samples per test momentum.
- **Reaction products outside the support of f** (handled). Test momenta drawn from f miss
  regions that only the products reach, for example in number-changing processes. The backward
  keys cover them, at extra runtime. Without them the result is biased with no warning in the
  log.
- **High multiplicities** (handled). The thermalisation study evaluates collision integrals for
  processes with up to six particles (2 → 4, 3 → 3, 4 → 2), and their precision decreases only
  marginally with the multiplicity (NBE2 Fig. 4; `config/thermalisation_side_collision.yaml`).
  Cost and memory grow with every extra leg, and the published time evolutions go up to 2 ↔ 3.
- **MadNIS improves a mapping, it does not replace one** (inherent). It learns within the
  region the mapping generates and cannot find regions that are never drawn.
- **Rare events late in a run** (inherent). Deep in a non-relativistic tail single events can
  dominate a step. More samples make this rarer but do not remove it; end the window where the
  observable is frozen.

## The training algorithm

Where the ansatz can represent the solution, the main limitation is the training algorithm, the
update that advances the parameters in time (NBE2 Sec. 2.3 and Sec. 6). It involves many design
choices: the implicit scheme and its step control, the convergence test of the Picard iteration,
the damping of the natural-gradient solve, the pins, the error norm under Monte Carlo noise. With
this much freedom a given problem can almost always be made to work, and making one set of
choices robust and general is continued effort. So tuning the settings of `hyperparameters.md`
is expected, and a problem that no reasonable setting solves is the input this effort needs:
report it.

- **Fast number-conserving scattering next to a slow change of the number** (handled). The fit
  error of the fast process leaks into the slow one. The pins remove this.
- **A net rate that is a small difference of large rates** (open). When the products of a
  reaction are re-absorbed much faster than the species equilibrates with itself, the Picard
  iteration needs many more iterations and can fail to converge: the log shows growing
  iteration counts and steps rejected at the iteration limit. Estimate the ratio of the two
  rates from `plots_0/xdependence.pdf` before a long run. A ratio of a few works; several
  orders of magnitude do not, and the study has to move to parameters where the ratio is
  moderate. Where scattering is that fast, f is thermal anyway and the `eq_muT` role describes
  it.
- **Very rapid phases** (handled). A species that disappears very quickly can make the system too
  stiff to continue. End the run there and continue the remaining species in a second one, as
  `bimodal` does.
- **Every step is solved on noisy estimates** (inherent). The precision of a single run is
  limited by the spread between runs with different random seeds ("How to tune" in
  `hyperparameters.md`).
- **Exponential growth amplifies the noise** (inherent). A number that grows by many e-folds
  from a small initial value turns a small noise of the rate into a spread of several per cent
  in the result, and nothing damps it afterwards. Say that a single run carries this spread;
  an average over runs reduces it.

## Conditional runs

A conditional run learns the solution over a whole range of model parameters in one run. Set one
up only after the unconditional run works. `conditional-runs.md` has the set-up, the settings
and the failure modes.

- **The prior is part of the problem** (handled). The parameter points of a run are drawn from
  a prior that the experiment defines, and the network is accurate where the prior puts them.
  The prior need not be uniform or a box: the published runs use log-uniform axes, and bands
  around the surface on which the relic density is correct. Restricting the prior to the
  physically interesting region is the first remedy for the limits below.
- **Cost and convergence** (inherent). A conditional run typically takes 3 to 20 times longer
  than an unconditional run, and the same time in the limit where the parameters have no
  effect. It needs more expensive settings for the same precision. Difficult regions of the
  parameter space may not converge, which also makes a conditional run a useful indicator of
  such regions.
- **Parameters that shift when things happen** (open). A coupling that rescales a rate is
  easy. A parameter that moves the time of freeze-out across the range is hard: the error grows
  with the width of the range and does not go away with a larger budget. The remedies are
  partial: a narrower prior, or a reference mass of the clock chosen from the parameters, so
  that the same events happen at the same clock value everywhere.
- **Observables that amplify the number density** (open). The pin fixes the number averaged
  over the rows, not row by row. A quantity driven by n/n_eq − 1 close to equilibrium amplifies
  the remaining error of each row; cover such regions with unconditional runs.

The further limits of a conditional run are listed in `conditional-runs.md`, with what to do
about each: the ends of the range, a non-smooth dependence on a parameter, equilibrium-shape
variants, and a parameter that sets the starting time.

## Physics beyond the plain Boltzmann equation

- **Flavour oscillations and coherences** (open). The ansatz holds positive occupancies, not a
  density matrix. The neutrino-decoupling experiment contains an adiabatic treatment of
  oscillations among the active flavours (`experiments/neff/adiabatic_mixing.py`), built for
  that case. A problem whose oscillations average out to an ordinary production rate is a plain
  Boltzmann problem and is not affected.
- **Back-reaction on the thermal bath** (handled). Most experiments assume a prescribed bath. A
  bath that is heated or cooled by the evolved species has to be built into the experiment, as
  in `experiments/neff/`. Estimate the size of the effect before building it.
- **Non-standard expansion histories** (handled). Matter domination or entropy injection need
  their own clock and Hubble rate in the experiment.

## Cost

The runtimes and memory of the published calculations are in NBE2 Table 6: minutes for most
unconditional runs and up to a few hours for the hardest conditional ones, on one GPU, with 1-4 GB
of memory for all but the largest. A dedicated deterministic solver is faster where one exists
("When nbe is the wrong tool" in `SKILL.md`).

## Where the existing experiments show these

The config comments of each experiment give the details.

- `neff`: the settings for a precision of 1e-6 (`config/neff_precision.yaml`); with entropy
  injection, a step-error estimate that is far too pessimistic and very small first steps
  (`config/neff_reheating.yaml`); pins off in the conditional run with entropy injection.
- `neff_alp`: a scan over many decades of a coupling, with the pins off; one run per initial
  temperature.
- `vanilla_leptogenesis`: the t-channel mapping rescaled to the temperature; the asymmetry as a
  `LearnedScalar`; the step guard off for the `eq_mu` variant.
- `thermalisation`: collision integrals for processes with up to six particles.
- `subthreshold`: the backward keys are required; the kink at the threshold is rounded in the
  conditional run; the `eq_mu` variant ends earlier than the others.
- `cosimp`: the 3 → 2 products lie outside the thermal distribution, so the backward keys are
  required; rare events late in the run set the number of samples; weak self-scattering needs
  many more Picard iterations.
- `semiproduction`: the backward keys make no difference and are off; exponential growth from
  a small initial abundance sets the spread between runs.
- `coscattering`: the smallest step is far below window / 1000 through freeze-out; the
  equilibrium-shape partner is left out of the step error; two species that convert into each
  other quickly are evolved as one, with a common chemical potential; MadNIS with few samples
  per process.
- `bimodal`: several thousand samples and the most memory of all experiments; the sharp front
  of the decay products is smeared; the parent's rapid disappearance is handled by a second
  run.
