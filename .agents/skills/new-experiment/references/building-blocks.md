# Building blocks

Read this while writing the experiment. It describes how a run proceeds and what it writes, the
hooks of the base class, recipes for features that several experiments share, each with the
code to copy from, and the traps a new experiment meets. The conventions of the collision term
are in `conventions.md`, the sampling of the collision integrals in `phase-space.md`.

Contents: 1 How a run proceeds and what it writes · 2 Hooks · 3 Recipes · 4 Traps

## 1. How a run proceeds and what it writes

`init_physics_pre` completes the config, the species are built from `cfg.particles`, and
`init_physics_post` builds the bath. The pretrain fits the initial condition at `logx_min`, and
the gate stops the run if the fitted number density misses `pretrain.gate_tol`. The march then
advances to `logx_max`; after every accepted step the experiment's readout is called and the
state is saved. With `evaluate: true` an evaluation pass finally walks the saved steps and
computes the rates of every process. `experiments/template/experiment.py` shows the methods of
a minimal experiment in this order.

The run directory holds:

- `out_0.log`: the settings, the gate line, one line per step (explained in
  `troubleshooting.md`), the summary line `March done:` with the numbers of steps, rejected
  steps, held steps and floor-commits, the result line of the experiment, and the total time
  with the peak memory.
- `config.yaml`, the composed config, and `states/`, the saved steps that `from_run` and
  `evolution.resume` read.
- `plots_0/pretraining.pdf`; `plots_0/stepping.pdf`, with a page per quantity of the step
  record (step size, error, Picard iterations, `ess`, `sigma_rel`, time, memory, how each step
  ended); the experiment's own pages; and with `evaluate: true` `plots_0/xdependence.pdf`.
- `plots_0/telemetry.npz`: the step record as arrays. Per step `clock`, `step/dt`, `step/err`,
  `step/iters`, `step/held`, `step/flag` (the names are in `legend/flag`), `step/wall_dt`,
  `step/wall_coll`, `step/wall_pin` and `step/gpu_peak_gb`; per step and species `spec/ess` and
  `spec/sigma_rel`. Read numbers from this file and not from the plots.
- the results that the experiment writes itself (`yields.npz` in the template).

## 2. Hooks

All are methods or class attributes of `MarchingExperiment` (`experiments/march_experiment.py`,
with its base class in `experiments/base_experiment.py`). An experiment overrides the first four
rows always and the others when it needs them. Read a hook in the code before overriding it.

| hook | purpose |
|---|---|
| `init_physics_pre` | complete the species nodes (`apply_species_spec`), switch the variant, set `self.condition_prior`, build the clock |
| `init_physics_post` | build the bath species, `self.bath = self._make_bath([...], **arguments)`, then `self._init_march()` |
| `_record_start`, `_append_march_curves(logx, dlogx, state)` | the readout at the start and after every accepted step; both call one function of the experiment |
| `train` | `super().train()`, then save the results |
| `init_particles` | changes to the species right after they are built, such as setting `.clock` |
| `_train_plotter`, `_training_plot_extra` | the plots of the run and the extra data they get; the default draws the standard pages only |
| `_boundary_seed(particle, condition)` | an initial condition other than equilibrium, such as a freeze-in seed or a chemical potential: returns the occupancy f/f_eq as a function of y and ln(n/n_eq) per row |
| `_pretrain_prepare` | work needed before the pretrain, for example building the freeze-in seed |
| `_clock_range` | the window, when it is not `evolution.logx_min`, `evolution.logx_max` |
| `_condition_counts` | conditional runs: the evaluation rows per axis |
| `_marched`, `_marched_ips` | the evolved objects and their indices in the bath, when they are not `self.particles` in bath order (a `LearnedScalar` has the index `None`) |
| `_trajectory_particles` | species that must be set to a saved step with the evolved ones, such as bath species with their own state |
| `_initial_state` | a start from something other than a fit at `logx_min`, such as the end of another run |
| `CLOCK`, `CLOCK_FMT`, `CLOCK_LABEL`, `LOG_CLOCK` | the name and format of the clock in logs and plots; `LOG_CLOCK = False` for a linear time |
| `RELIC_METER` | `False` when n/n_eq has no meaning (no equilibrium reference) |
| `_eval_plotter`, `_plot_extra` | the plots of the evaluation pass |

## 3. Recipes

Each recipe names the pattern and where it is implemented. Read the code there before copying:
it is tested, this text is a summary. The config of an experiment folder does not always carry
its name (`neff_alp` runs with `config/alp_lepton.yaml`): each config names its `exp_type`, and
`run.py` maps it to the class.

**Matrix elements.** A constant \|M\|² is a `ConstantAmplitude` (`experiments/template/`). A
momentum-dependent one is a subclass of `Reaction` with `get_amplitude` (`ChiChiE` in
`experiments/cosimp/bath.py`); for many processes read from a table see `Term` in
`experiments/coscattering/bath.py`. `conventions.md` has the normalisation.

**Variants with an equilibrium shape.** Declare `particle@eq_mu: eq_mu` and
`particle@eq_muT: eq_muT` next to `particle@particle0: learned` in the defaults list, and a key
`model.variant`. In `init_physics_pre`, assert the variant and replace `cfg.particle0` by the
chosen block under `open_dict` (`experiments/cosimp/experiment.py`). An equilibrium-shape
species at the bath temperature needs `.clock` set when a clock is used
(`init_particles` in `experiments/subthreshold/experiment.py`). Give each variant its
overrides in the config (`rtol`, `exponential_eta`). For a first check, an experiment with one
evolved species and no clock object also takes the variant from the command line, as the
template does: `particle@particle0=eq_mu evolution.error_norm.rtol=1e-2`.

**Bath species.** For a Maxwell-Boltzmann comparison, build the bath species with
`statistics: boltzmann` behind a key `model.mb_partners` (`partner_scalar` in
`experiments/subthreshold/bath.py`). For a prescribed chemical potential, subclass
`EquilibriumParticle` and override `get_chemical_potential` (`Electron` in
`experiments/cosimp/bath.py`). A mass that depends on time or on the condition is a shift of m²
through `mass_shift` (`partner_scalar`). A massive or μ ≠ 0 Bose species is evaluated as a
series with `n_dist` terms, which undershoots at energies far below the temperature; raise
`n_dist` when a rate is dominated by soft bosons.

**Tabulated g\*(T).** Build `self.clock = SMClock(x0=exp(logx_min), m=<mass in GeV>)` in
`init_physics_pre`, pass `clock=self.clock` to a `Bath`, and set `.clock` on every bath species
and on an evolved `eq_mu` or `eq_muT` species; a `learned` species needs none. Take the entropy
density for the yield from the clock (`experiments/subthreshold/`). `conventions.md` explains
what the clock then measures.

**Another expansion history, a heated bath, a static box.** A bath takes `mP` (H from the
energy density of its species) or a clock object with `hubble(logx, condition)` and
`tau(logx, condition)`. For anything else override `get_hubble` in the bath. `experiments/neff/`
evolves the temperature of the bath that the neutrinos heat (`PhotonParticle`,
`EnergyFluxCoupling`) and adds a decaying matter component. `experiments/thermalisation/bath.py`
returns 1 for a box without expansion, together with `LOG_CLOCK = False`, `CLOCK = "t"` and
`_clock_range` in the experiment.

**A sector with its own temperature.** Give the species `temperature: ξ` and do not set
`.clock`: it then keeps its own comoving temperature and is not tied to the bath. The `eq_muT`
role is the standard treatment of such a sector, `learned` the full one. The kinetic
temperature is read as P/n (`experiments/cosimp/experiment.py`).

**A freeze-in start.** Build the seed in `_pretrain_prepare` with
`FreezeInIC.from_terms(particle, terms, y, hubble, r)` and return its `occupancy` and
`log_number` from `_boundary_seed` (`_build_seed` in
`experiments/semiproduction/experiment.py`). Details that matter:

- `terms` are the production terms only, taken from `bath.process_list_by_particle`.
- `r` is the power of the scale factor with which C/H grows: 1 for a 2 → 2 process with a
  constant matrix element, 3 for the decay of a thermal parent (`DECAY_POWER` in
  `experiments/bimodal/experiment.py`). A wrong `r` puts the seed off by a factor of order one;
  check the seed's number in the log against a closed form.
- The seed is a Monte Carlo estimate and assumes that the production follows this power law
  before `logx_min`. Start early enough for that, and show that the result does not depend on
  the start.
- An equilibrium-shape variant cannot represent the seed's spectrum and needs it recast in its
  own shape (`KineticSeed` in `experiments/semiproduction/experiment.py`, to be copied).
- In a conditional run where the production rate is linear in a parameter, build one seed and
  scale it per row (`_seed_scale` there).

**Decays, 3 → 2 processes.** A decay is a `Reaction` with one leg on a side, for example
`Reaction((parent,), (a, b))`; `conventions.md` gives \|M\|² from the width
(`experiments/vanilla_leptogenesis/bath.py`, `experiments/bimodal/bath.py`). A number-changing
process has three legs on a side (`experiments/cosimp/bath.py`). Both need the backward keys
when seen from the side that receives the products (`phase-space.md`).

**A net quantity or an extra energy component.** A quantity many orders below the densities,
such as an asymmetry, cannot be the difference of two learned species. Evolve it as a
`LearnedScalar` with a `ScalarRate` that the experiment computes from the bath's own events,
return it from `_marched`, and give it the bath index `None` in `_marched_ips`
(`experiments/vanilla_leptogenesis/experiment.py`). Choose its unit so that its value is of
order one over the whole run and, in a conditional run, on every row. A CP-violating source is
written as the asymmetry parameter times (loss − gain) of the parent, on the same events as the
parent's collision term, so that it vanishes in equilibrium by construction. The same class
carries an energy density that is not a particle (`ClockScalar` in
`experiments/neff/experiment_reheating.py`). A conserved difference of two evolved species, such
as a charge carried by a particle and its antiparticle, is not enforced, because the pins act on
one species: record it in the readout and check its drift.

**Several evolved species.** List them in `particles.modules` (`config/bimodal.yaml`,
`config/coscattering.yaml`). Two states that convert into each other much faster than anything
else are better evolved as one species with a common chemical potential:
`set_reactions(..., species={...})` in `experiments/coscattering/bath.py`.

**A term that is not a reaction.** `Bath.add_term(ip, term)` adds a contribution with its own
integrand to a species (`experiments/neff/bath.py`). A linear source without a collision
integral is usually a sign that nbe is not needed ("When nbe is the wrong tool" in `SKILL.md`).

**A species that disappears, a second stage.** `evolution.resume=<run directory>` continues a
finished run with the same model in a new run directory, with a larger `logx_max`. A second
stage with a different set of species starts from the end state of the first one through
`_initial_state` (`model.start_from` in `experiments/bimodal/experiment.py`).

**Results and provenance.** Append the readouts to `self.curves` in one function used by
`_record_start` and `_append_march_curves`; after `super().train()` write them with
`save_npz(cfg.run_dir, name, arrays)` and `run_meta` (`experiments/provenance.py`), and log one
line with the headline number. Return early when no step was committed, so that the cause of a
failed march stays the last message.

**Plots.** `plot_common(cfg, plot_path, plot_dict, extra_pages=...)` draws `pretraining.pdf`
and `stepping.pdf` and takes a function for the experiment's own pages; `plot_setpoints`
draws f at the saved steps (`experiments/template/plots.py`).

**Readouts after a run.** `<Experiment>.from_run(run_dir)` rebuilds a finished run on the CPU,
and `overrides={"dotted.key": value}` changes config entries on the way. Scripts that draw
spectra from runs use it (`experiments/cosimp/export_spectra.py`).

## 4. Traps

- **Devices.** Species built in code need `.to(self.device, self.dtype)`. Species from the config
  are moved by the base class.
- **Config edits in code** go inside `with open_dict(self.cfg):`.
- **`prepare`.** A readout that prepares a species at other rows (`particle.prepare(c)`) has to
  restore the state before the march continues; use `set_logx` and `prepare(self.condition0)`
  as the template does.
- **A reloaded run holds the MadNIS flows of the end of the march.** For a readout at an
  earlier step, load with `overrides={"collision.madnis.enabled": False}`.
- **Old runs.** Renamed or removed keys have no aliases, so `from_run` and `evolution.resume`
  fail on a run made with an older version of the code until its `config.yaml` is adapted.
- **Plotting** imports matplotlib inside the plot functions, so that importing an experiment
  stays cheap.
