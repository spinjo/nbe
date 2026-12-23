# Hyperparameters

The config keys, sorted by what to do with them:

- **Tune** in every new experiment (section 2): the window, the step sizes, the tolerance, and
  the two Monte Carlo budgets.
- **Set** once from the problem (section 3): keys that follow from the physics or from whether
  the run is conditional.
- **MadNIS** (section 4) comes last, once the run works without it.
- **Leave** the rest at the default unless a symptom shows up (section 5 lists these keys,
  `troubleshooting.md` the symptoms).

Read sections 2 and 3 when writing the config, and the rest when tuning. The settings that only
conditional runs need are in `conditional-runs.md`.

The defaults, with a comment on each key, are in `config/march.yaml`, `config/default.yaml`,
`config/particle/*.yaml` and `config/training/*.yaml`. The values behind the published results
are in NBE2 Tables 6 and 7 and Appendix B, with the reasoning in NBE2 Sec. 6. They were chosen
for roughly percent-level precision without much tuning: working points, not optima.

Keys are written with their full path, as on the command line. A key of a species is written
without its slot: `exponential_eta` of the species in slot `particle0` is
`particle0.exponential_eta`.

Contents: 1 How to tune · 2 Tune in every experiment · 3 Set from the problem ·
4 MadNIS · 5 The remaining keys

## 1. How to tune

- **Know the target first.** The precision worth reaching is the one the reference data can
  resolve.
- **Start from a setting that works, then make it cheaper** until the target breaks. Going the
  other way takes more runs.
- **Judge a setting against a more converged run**, not against the previous setting: the
  difference to the better run is the error estimate.
- **One run per setting, one key at a time.** Do not interpret a difference between two
  settings that is small against the target precision. The spread between runs with different
  random seeds (`seed=<n>`) is a check for the end: once the result has converged and the
  settings are final, propose a few seeds to the user, who decides whether they are worth their
  cost. A small spread does not show that a result is right, since a setting can bias all seeds
  together.
- **Find the source of the noise before raising a budget.** Noise from the placement of the
  test momenta answers to `training.batchsize`, noise of the collision integral to
  `collision.nsamples`, and a loose `rtol` adds its own. Double one at a time: the one that
  moves the result is the source. The pages `ess` and `sigma_rel` of `plots_0/stepping.pdf`
  (`spec/ess` and `spec/sigma_rel` in `plots_0/telemetry.npz`) show the two Monte Carlo sources
  per step of a single run.
- **Judge the wall time, not the step count**, measured with a short run of the same config on
  the same device. Larger steps need more Picard iterations each and can be slower overall.
  Small runs on a GPU are bound by overhead, so fewer samples save little there. The first
  steps include compilation.
- **Test a late-time setting on a short window**, continued from a saved run with
  `evolution.resume`.
- **Afterwards, remove what never mattered.** Every override in the config has a reason in a
  comment, or goes back to the default.

## 2. Tune in every experiment

- **`evolution.logx_min`, `evolution.logx_max`**: the window. Start where the initial condition
  holds (equilibrium, or the regime in which the freeze-in seed is valid) and end where the
  observable is frozen. A window that ends too early biases the result without any warning: a
  freeze-out yield with a constant annihilation cross section lies above its final value by
  about x_f/x, which is still several per cent at x of a few hundred. Check by extending each
  end once. A start far inside equilibrium costs many iterations for nothing. Do not replace
  the end of the window by a number-density equation: after kinetic decoupling it is biased.
- **`evolution.dlogx_max`**: the largest step. Start from window / 100. Raise it when long
  featureless stretches run at the ceiling and the result does not move.
- **`evolution.dlogx_min`**: the smallest step, which is also the first step. Start from
  window / 1000, and lower it when the steps sit at the floor while the physics happens (the
  log shows `FLOOR-COMMIT`). The floor follows from how fast the solution changes, not from the
  length of the window: before a freeze-out the number density falls by x e-folds per unit of
  the clock, and the template needs window / 2000 for it. As a bound, keep λ × `dlogx_min`
  below about 0.3, with λ the fastest relaxation rate per unit of the clock while the
  observable still moves (a rate over H, read from `plots_0/xdependence.pdf`). Raise the floor
  for speed once the result is shown not to move.
- **`evolution.error_norm.rtol`** (default 3e-3): the relative tolerance on the error of a step.
  The convergence tests of the Picard iteration and of the pins are tied to it. Tighten it until
  the result changes by less than the target. Too tight puts every step at `dlogx_min` and
  multiplies the iterations; too loose shows first as noise and then as a drift of the result.
  A tolerance below the Monte Carlo noise cannot be met: tighten it together with the two
  budgets below. The published neutrino-decoupling runs go down to 1e-6. A species with an
  equilibrium shape (`eq_mu`, `eq_muT`) usually needs a looser value, 1e-2 in several published
  runs, because its step error also contains what the shape cannot represent; at the default
  nearly every step then ends as a `FLOOR-COMMIT`.
- **`training.batchsize`** (B, default 1000): the number of test momenta per fit. It sets the
  Monte Carlo noise of each fit, and the memory. When a rate is carried by a few test momenta,
  for example near a threshold, the noise of the number density is governed by the batch size
  and the step size, and more samples per test momentum do not help. Very small batches (a few
  hundred) bias the result. Conditional runs often need more (up to 4000 in the published runs).
- **`collision.nsamples`** (N_s, default 250): the samples of the collision integral per test
  momentum, shared among all processes. Raise it with the number of processes and with how
  peaked the integrands are. Too few shows as single steps that jump, or as a bias that shrinks
  as the number grows. When a run that works needs far more than 1000, look at the sampling
  first (`phase-space.md`), then at MadNIS (section 4).

Derive the two step bounds from the window (`logx_max` − `logx_min`) in every new config, as
above: the evolution then takes between 100 and 1000 steps. Do not copy the numbers in
`config/march.yaml`, which belong to no particular window. The published configs were made
coarser after tuning, some down to fewer than 100 steps (NBE2 Table 6). On a linear time clock
the same rule applies to the time interval.

## 3. Set from the problem

These are decided once, from the physics or from the kind of run. NBE2 Table 7 lists the choices
made for each published calculation.

- **`exponential_eta`** (per species, default false). On a `learned` species, set it to true
  when the number density moves away from its equilibrium value by orders of magnitude, as in
  freeze-out and freeze-in: most dark matter and leptogenesis problems. Leave it false for
  species that stay close to the equilibrium number, such as relativistic species in neutrino
  decoupling. See NBE2 Eq. (2.20).
  On an `eq_mu` or `eq_muT` species the key changes which quantity is fitted
  (`config/particle/eq.yaml`): set it to true for a species that is frozen out, or far below
  equilibrium, during most of the run. A Bose species that starts from a freeze-in seed is the
  exception and keeps it false (`config/semiproduction.yaml`).
- **`collision.backward_channel`, `collision.backward_test_momenta`** (default true, true).
  `phase-space.md` explains what they do, when they are needed and how to decide. Of the
  published dark matter calculations only three use them. See NBE2 Eq. (2.37).
- **`pin_number`, `pin_energy`** (per species, default true, true). Keep them on: fixing these
  moments in the update is essential for precision wherever a fast process conserves them, and
  the code works out per process which moment is conserved. Conditional runs have their own
  rule (`conditional-runs.md`). See NBE2 Sec. 2.3 and Sec. 6.
- **`picard.fixed_iters`** (default null). Leave it null for an unconditional run: the
  iteration then stops by its own convergence test. Every conditional run sets a number
  (`conditional-runs.md`).
- **The `training` group.** An unconditional run keeps the default, `natgrad`. A conditional
  run uses `override /training: natgrad_gram` in its defaults list (`conditional-runs.md`).

## 4. MadNIS

`collision.madnis.enabled` and `collision.madnis.pretrain.enabled` (both false by default) switch
on MadNIS, neural importance sampling of the collision integral (NBE2 Fig. 23). Consider it
last: once the run works with plain sampling, the mapping of each reaction is settled
(`phase-space.md`), and the keys of sections 2 and 3 are fixed. It is one more component to
train and to tune, and a problem is easier to find without it.

- **It pays where the matrix element has structure that the mapping does not follow**, such as
  the exchange of a light particle: the variance per sample then falls by orders of magnitude,
  and with it the samples and the memory needed.
- **It gains little for constant or polynomial matrix elements**, and it cannot supply test
  momenta that are missing.
- **It costs**: the training of the flows takes a sizeable share of the runtime, and a sample
  from a flow is more expensive than a plain one.
- **Decide on the observable**, by comparing the two at equal wall time, with
  `collision.nsamples` reduced on the MadNIS side. A variance gain per integrand does not help
  when the noise of the result comes from the placement of the test momenta (section 1).

Leave the rest of the `collision.madnis` block as it is: `backward`, the flow size (`bin_count`,
`subnet_hidden_dim`, `subnet_layers`), which follows the defaults of the MadNIS package, the
flow's training (`training.lr`, `training.train_nsamples`, `training.init_seed`) and its initial
training (`pretrain.iterations`, `pretrain.batchsize`, `pretrain.nsamples`).

## 5. The remaining keys

Each block names the keys that were worth changing in some calculation, then the ones to leave.

**Time stepping, `evolution.*`**

- `error_norm.atol` (3e-6): the absolute floor of the error tolerance, relative to the maximum
  of y² f. Lower it when the tails of the distribution matter.
- `max_holds` (5): the march stops after more than this many holds in a row. Find the cause
  first; a larger value is justified for holds confined to the first steps of a high-precision
  run.
- `cfl_guard` (0.5): the largest change of a distribution allowed in one step; a larger change
  holds the step. One published run of a species with a single fitted parameter (`eq_mu`)
  switches it off with null. Its value has not been studied systematically.
- `resume` (null): the directory of a finished run. The march continues from its last step
  in a new run directory, with the same model and a larger `logx_max`.
- Leave: `integrator` (bdf4), `step_control` (pi; `fixed` steps at `dlogx_min`), `shrink` (0.5),
  `error_norm.c_mc` (2.0), `pi.err_floor` (0; not studied systematically).

**Picard iteration, `picard.*`**

- `max_iters` (30): the iterations before a step is rejected. Raise it, up to 100 in the
  published runs, when the first steps or weakly coupled problems converge slowly.
- Leave: `min_iters` (0), `cap_commits` (false; true accepts a step at the limit instead of
  rejecting it).

**Collision integral**

- `collision.accumulate_nsamples` (1): the collision integral is evaluated this many times, with
  `collision.nsamples` samples each, and averaged. To save memory at the same statistics, divide
  `nsamples` by a factor and set this key to the same factor.
- Leave: `evaluation.grid_size` (1000). An experiment declares its own keys under `evaluation`,
  such as the rows of a conditional run.

**Natural-gradient fit, `training.*`**

- `natgrad.solver.diag_shift` (1e-5): the damping of the natural-gradient solve. Test it once
  per experiment, a factor of 10 in each direction, to confirm that the result sits on a
  plateau; the plateau can be as narrow as one decade. Too small lets poorly determined
  directions grow, so that the tails never converge; too large rounds off sharp features and
  slows fast phases. The pins make the choice much less critical. High-precision runs near
  equilibrium use smaller values (`config/neff_precision.yaml`).
- Leave: `iterations` (1500; the length of the pretrain, which can stop early by itself),
  `validate_interval`, `es_patience`, `es_min_delta`, `pin_rcond`, `lr`, `scheduler`, `mode`,
  `natgrad.chunk_size` (memory only). The group `training: gd` is plain gradient descent for
  studies of a single fit; the march requires `natgrad`.

**Gate, `pretrain.*`**

- `gate_tol` (1e-3): the largest allowed relative error of the fitted number density at the
  start. Loosen it only for a reason: a freeze-in seed that is known to be approximate, or an
  initial abundance that is a negligible part of the result.
- Leave: `gate_strict` (true; false continues after a failed gate with a warning),
  `gate_retries`, `reinit_on_retry`.

**Species, `config/particle/*.yaml`**

- `generator_kwargs.n_dist` (50): the number of mixture components of a learned f. Raise it
  (100) for spectra with several features. Fewer components save little time, and the spare ones
  ensure that the ansatz is not what limits the result.
- `generator_kwargs.rate_ceil` (1000): bounds how narrow a mixture component can become, and
  with it how cold a learned species can get relative to its reference temperature. A species
  followed over a very long window after kinetic decoupling reaches it; 0 switches it off.
- `track_error` (true): false leaves the species out of the step error. Use it for an
  equilibrium-shape species whose error only measures what its shape cannot represent, and then
  limit `evolution.dlogx_max`, because nothing else controls the steps of that species.
- `solver_diag_shift` of a `LearnedScalar` (1e-12): its own damping. Raise it when the rate of
  the scalar is a noisy Monte Carlo estimate, and in conditional runs (`conditional-runs.md`).
- `n_dist` of an equilibrium species (100): the terms of the series that represents a massive
  or μ ≠ 0 Bose distribution. Raise it when a rate is dominated by bosons far below the
  temperature.
- `net.hidden_channels`, `net.hidden_layers` (64, 3): the network of a conditional run
  (`conditional-runs.md`); unused in an unconditional run.
- Leave: `generator_kwargs.num_quad`, `quadrature`, `conc_ceil`, `rate_floor` (the moment
  quadrature and the bounds on the shape of one mixture component; fine until a problem is
  traced to them); `num_quad`, `quadrature` of an equilibrium species; `learn_temperature` and
  `learn_chemical_potential`, which the choice of `eq`, `eq_mu` or `eq_muT` sets; `value0` of a
  scalar. `statistics`, `mass`, `mass0`, `dofs`, `temperature` and `condition_dim` are physics,
  set by the experiment.

**Run control, `config/default.yaml`**

- `seed` (null: unseeded), `gpus` (0 forces the CPU), `run_name`, `base_dir`.
- `train`, `evaluate`, `plot`: switch `evaluate` and `plot` off for timing runs and large scans.
- Leave: `save`, `save_source`, `save_trajectory`, `save_madnis_trajectory`, `jobid`.
