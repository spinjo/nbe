# Troubleshooting

Read this when a run stops, prints a warning or gives a wrong result. The keys named here are
described in `hyperparameters.md`, the choices for the sampling in `phase-space.md`, and what
a run writes in `building-blocks.md`.

Contents: 1 The step lines of the log · 2 Error messages · 3 Symptoms and what to try ·
4 When nothing helps

## 1. The step lines of the log

A step line of the log reads

    logx=2.317 dt=0.00538 it=5 err=0.61 res=0.00075 ess=27% [lag] rej=err

- `logx` (`t` on a linear clock): the clock after the step. `dt`: the step size.
- `it`: the number of Picard iterations. 5 is the minimum of the default test, so a run that
  shows `it=5` throughout is not limited by the iteration.
- `err`: the step error in units of its tolerance; a step is accepted below 1. The first step
  has no estimate.
- `res`: the residual of the fit.
- `ess`: the effective number of test momenta that carry the rates, as a share of the batch,
  for the species where it is lowest. Low values mean that a few test momenta dominate.
- `[...]`: how the step ended. `[lag]` and `[fixed-iters]` are the regular endings.
- `rej=`: the reasons of the attempts that were rejected before this one.

A rejected attempt is retried with a smaller step, down to `evolution.dlogx_min`. At the floor a
step whose only fault is its error is accepted and marked `FLOOR-COMMIT`. A step that fails for
another reason at the floor is redrawn, and if it still fails it is `HELD`: rolled back and tried
again.

## 2. Error messages

Most error messages name their cause. These do not:

| message | cause |
|---|---|
| Hydra: `MissingMandatoryValue` for `statistics` | the species node was not completed in `init_physics_pre` |
| Hydra: `Error in call to target` for the bath | the bath's `__init__` does not accept an argument that `_make_bath` passes, often `madnis` |
| an `AssertionError` showing a list of process keys | two reactions of the same class with the same legs; give each its own subclass |
| `natgrad_constants vary over the condition rows: constants_per_row is not declared` | a per-row mass in a conditional run (`conditional-runs.md`) |

## 3. Symptoms and what to try

Find the symptom, read the likely cause, and try the remedies in the order given. Change one
thing at a time.

**At the start**

| what you see | likely cause | what to try |
|---|---|---|
| `Pretrain gate ... FAIL`, the run stops | the fit of the initial condition missed the number density | look at `plots_0/pretraining.pdf`; a pretrain cut short (keep `training.iterations` above `training.validate_interval`); a start the ansatz cannot represent (the seed, or `evolution.logx_min`); in a conditional run, a narrower range or a larger network. Do not loosen `pretrain.gate_tol` to get past it |
| the first steps are rejected or `HELD` | the first step, which is `evolution.dlogx_min`, is too large; the initial condition does not solve the equation at `logx_min`; a poor fit of the initial condition (compare the pretrain loss with that of another random seed) | a smaller `dlogx_min`; a start where the initial condition holds better; another random seed. If the result is unaffected and the holds stay in the first steps, a larger `evolution.max_holds` is legitimate |
| `[unstable]` or `[unphysical]` on the first step, with `ess` of a few per cent | the test momenta miss the region where the gain lands, so the pinned moments cannot be solved from the sampled rates | the backward keys, both on (`phase-space.md`) |
| many `rej=max-iters` in the first steps | a start far inside equilibrium, where nothing happens and the iteration converges slowly | a later `evolution.logx_min`, checked by moving it; a smaller `dlogx_min` |
| the result is off by a constant factor from the first steps on | a convention error in the matrix element | `conventions.md`: symmetry factors, sums over internal states, units; then section 5 of `reference-paper.md` |

**During the march**

| what you see | likely cause | what to try |
|---|---|---|
| many `FLOOR-COMMIT` lines | the step error stays above the tolerance at the smallest step: the floor binds, or the error estimate is pessimistic. The estimate is of first order for every integrator, so it overstates the error of the default scheme | rerun with a smaller `evolution.dlogx_min`. If the result moves, keep the smaller floor (`hyperparameters.md` has the rule for it). If it agrees, the estimate was pessimistic and a looser `evolution.error_norm.rtol` is justified |
| `HELD` with `[cfl]` | the distribution changes by more than `evolution.cfl_guard` in one step | early in the run: a smaller `dlogx_min`, then the initial condition and the first rates. Late, in a tail that decays quickly: the decay itself. End the window where the observable is frozen, or lower `dlogx_min` |
| `[max-iters]`, or `rej=max-iters` | the Picard iteration did not converge within `picard.max_iters` | a smaller `evolution.dlogx_min`, so that a retry can shrink further; a larger `picard.max_iters`. If `it=` keeps growing from step to step, see "A net rate that is a small difference of large rates" in `limitations.md` |
| `pin refused species=...`, `[pin-refused]` | an update could not meet a pinned moment within `rtol` | an occasional line is harmless. Many: a learned species far from equilibrium without `exponential_eta`; an iteration that has not converged (`picard.max_iters`); noisy rates |
| `[nonfinite]` | a nan or inf in an iterate | the steps before it usually show the cause. Events outside the allowed kinematics are masked by the code, so look for a division in `get_amplitude` that vanishes inside the allowed region (a massless propagator, an invariant computed by subtraction) |
| `MARCH INCOMPLETE: ... consecutive holds` | the same step was held more than `evolution.max_holds` times | the ending in brackets on the held lines is the symptom to look up here. A larger `max_holds` helps only when the holds are confined to the first steps |
| `MARCH INCOMPLETE: degenerate proposal` | test momenta could no longer be drawn from the distribution function | look at the last saved steps in `plots_0/` and at the log lines before the stop: the fit degraded earlier |

**In the result**

| what you see | likely cause | what to try |
|---|---|---|
| single steps jump, followed by an echo over the next few steps | one event dominates the collision integral at one test momentum; the echo is the memory of the multistep scheme | a mapping that follows the matrix element (`phase-space.md`); more `collision.nsamples`, which helps only slowly; MadNIS (section 4 of `hyperparameters.md`) |
| a smooth bias under a clean log that no setting moves, often an abundance that is too low after freeze-out | reaction products outside the test momenta | the backward keys, both on; then compare a rate at two sample counts |
| the result drifts as `collision.nsamples` grows | a heavy-tailed integrand | as for jumps |
| a large spread of the final number between random seeds | Monte Carlo noise, from one of three sources ("How to tune" in `hyperparameters.md`) | double `training.batchsize`, `collision.nsamples` and tighten `rtol` one at a time. A result that grows exponentially from a small initial value amplifies the noise of the rate, and its spread can only be quoted (`limitations.md`) |
| the abundance of a learned species stalls far above equilibrium, with `pin refused` lines | `exponential_eta` is off | set it |
| the result moves when the window is extended | the window is too short | an earlier `evolution.logx_min` or a later `logx_max` |
| the tails of f never settle, or the fit moves in many shortened updates | too little damping | a larger `training.natgrad.solver.diag_shift`; `step_scale` in `plots_0/stepping.pdf` shows the shortened updates |
| sharp features are rounded off, or the early phase stalls | too much damping | a smaller `diag_shift` |
| the temperature of a cold species stops falling late in the run | the bound on the width of a mixture component | `generator_kwargs.rate_ceil` |

**In a conditional run**: the table in section 5 of `conditional-runs.md`.

**Resources**

| what you see | likely cause | what to try |
|---|---|---|
| out of memory | the batch size times the samples of the process that receives most of them | halve `collision.nsamples` and set `collision.accumulate_nsamples: 2`; a smaller `training.batchsize` |
| out of memory after `March done:` | the evaluation pass | the march is complete, and its results and plots are written; set `evaluate: false` |
| the run is too slow | many steps, many iterations, or many samples | `step/wall_dt`, `step/wall_coll` and `step/wall_pin` in `plots_0/telemetry.npz` show where the time of each step goes; on a CPU, a limit on the threads (`AGENTS.md`); a later start if the first stretch is spent in equilibrium; the backward keys off if they change nothing (`phase-space.md`); a looser `rtol` or a larger `dlogx_min` if the result allows it |

## 4. When nothing helps

When no reasonable setting removes a symptom, stop tuning. Compare with `limitations.md`, and
report the case as "When something does not work" in `SKILL.md` describes: the cause may be a
limit of the method rather than a setting.
