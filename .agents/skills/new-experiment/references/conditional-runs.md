# Conditional runs

Read this before setting up a run over a range of model parameters. In a conditional run the
distribution function is a network that takes the model parameters as input, so one march
covers the whole range. It solves a harder problem than an unconditional run: get the
unconditional run right first, and keep unconditional runs at a few parameter values as the
check of the conditional one.

Contents: 1 When to use one · 2 The prior · 3 Setting one up · 4 Settings · 5 Failure modes

## 1. When to use one

- **Use scaling first.** Where the result scales exactly with a parameter (a yield proportional
  to a coupling squared while the species is dilute), one run and a rescaling replace the axis.
  A dimensionless combination of parameters can replace two axes.
- **A few values** are cheaper as unconditional runs. A conditional run typically takes 3 to
  20 times longer than an unconditional one, so it pays for a dense scan or a fit.
- **Easy axes** rescale a rate without moving when things happen: a coupling in freeze-in or in
  decoupling. **Hard axes** move the time of freeze-out across the range, or cross a kinematic
  boundary: masses, mass ratios, couplings of a freeze-out.
- **Not as a conditional run**: the equilibrium-shape variants (`eq_mu`, `eq_muT`), which are
  much less accurate there than a learned f, and a parameter that sets the starting time, such
  as an initial temperature, because all rows start at the same clock value. Use one
  unconditional run per value.

## 2. The prior

The parameter points of a run, its rows, are drawn from a prior, and the network is accurate
where the prior puts them. The prior is the main design choice of a conditional run (NBE2
Sec. 6), and it need not be uniform or a box:

- **How it is defined.** The rows are drawn uniformly in c ∈ [−1, 1] per axis (`ConditionPrior`
  in `nbe/condition.py`), and the experiment maps c to the model parameters. `LinearAxis(lo, hi)`
  gives a uniform prior on a parameter, `LogAxis(width)` a log-uniform one over `width` decades
  on each side of the central value. A parameter can also be a function of the other axes,
  which places the rows on a surface.
- **Cover only the physically interesting region.** For a relic-density target this is a band
  around the surface on which the abundance is correct, built from an analytic estimate, and
  not a rectangle in the model parameters (`model.surface` in `config/semiproduction_cond.yaml`,
  `experiments/coscattering/surface.py`).
- **Pad the range** beyond the region of interest and read only the inner part: the fit is
  least accurate on the outermost rows (section 5).
- **Where a parameter moves the time of the events**, give every row its own clock units, so
  that the same events happen at similar clock values on all rows: `RowSMClock`
  (`experiments/semiproduction/experiment.py`, `experiments/coscattering/`).

## 3. Setting one up

The pieces, with `experiments/subthreshold/` and `config/subthreshold_cond.yaml` as the
smallest complete example:

- **Axes.** In `init_physics_pre` set
  `self.condition_prior = ConditionPrior(name=LinearAxis(lo, hi))` or `LogAxis(width)`. An axis
  set to `None` is absent, so the same code serves the unconditional run. Set `condition_dim` of
  every evolved species node to `self.condition_prior.dim`.
- **Rows.** `prior.value(name, condition)` gives the value of a `LinearAxis` and, for a
  `LogAxis`, the factor relative to the central value, which the experiment multiplies in. A
  parameter value of zero cannot sit on a logarithmic axis; it is a separate run.
  `self.condition0` is the centre of the range. Every Picard iteration draws new rows.
- **A parameter that rescales a matrix element**: pass a function of the condition rows as the
  amplitude of a `ConstantAmplitude`, or multiply inside `get_amplitude` using
  `particles[0].condition`. Scale the freeze-in seed by the same factor.
- **A mass per row**: a shift of m² through `mass_shift` on the species
  (`partner_scalar` in `experiments/subthreshold/bath.py`), and `constants_per_row = True` on
  an evolved species whose own constants depend on the row.
- **Evaluation rows.** Return `({axis: number}, None)` from `_condition_counts`, with the
  numbers declared as `evaluation.num_<axis>` in the config. They are odd, so that the centre is
  a row. The readouts are then evaluated on these rows.
- **Config.** A `_cond` config has the unconditional config in its defaults, followed by
  `override /training: natgrad_gram` and `_self_`; a new `exp_name`; the bounds of the axes in
  `model`; and the settings of section 4.

## 4. Settings

- **`training: natgrad_gram`.** With a network there are far more parameters than test momenta,
  and this variant solves the natural-gradient system in the smaller of the two dimensions.
- **`net.hidden_channels: 32`, `net.hidden_layers: 2`** per species, as in most published
  conditional configs. Enlarge the network only when the fit is visibly limited by it at one end
  of the range.
- **`picard.fixed_iters`.** Always set a number: the convergence test of the Picard iteration
  works on the average over the rows and does not see rows that lag. The number follows from
  how fast the iteration contracts. A species that only receives particles (freeze-in, decay
  products) settles in a few iterations, and 10 to 20 are enough. Stiff annihilation or elastic
  scattering next to the number change needs 50 to 60. Check by doubling.
- **`training.batchsize`.** The test momenta are shared among the rows. Hard axes need more of
  them (2000 to 4000 in the published runs).
- **`pin_number`, `pin_energy`.** The pins fix the moment averaged over the rows. Keep them on
  where the species needs them in the unconditional run. Switch them off where every fast
  process relaxes the moment towards a bath, as in a freeze-in or a decoupling without fast
  self-scattering: the pins then gain nothing, and the rows that differ most in their rates
  bias the others.
- **`evolution.dlogx_max`.** The step error is a root mean square over the rows, so rows at the
  edge are averaged out. Do not rely on the step control alone: limit the largest step.
- **`evolution.error_norm.rtol`** is often looser than in the unconditional run (1e-2).
- **`pretrain.gate_tol`.** The gate tests every row. A freeze-in seed that is scaled per row is
  off by its own Monte Carlo error on some rows; loosen the tolerance only when that share of
  the final result is negligible, and say so in the config.
- **`solver_diag_shift` of a `LearnedScalar`**: 1e-7 to 1e-6 with a network, far above the
  default of an unconditional run.

## 5. Failure modes

| what you see | likely cause | what to try |
|---|---|---|
| good in the middle of the range, poor at its ends | the fit is weakest at the edges, by up to tens of per cent on the outermost rows | extend the range beyond the region of interest and read only the inner part (half a decade on a logarithmic axis); unconditional runs at the ends |
| padding the range makes it worse, or fails the gate | the added rows are much stiffer or have a tiny freeze-in seed, and dominate the averaged quantities | pad less on that side (`config/subthreshold_cond.yaml`); narrow the range |
| off everywhere by a similar amount, or on the stiff side of the range | too few Picard iterations: rows that converge slowly are cut off | a larger `picard.fixed_iters` |
| a bias on the weakly coupled rows only, under a clean log | the pinned moment is dominated by the strongly coupled rows | pins off, if section 4 allows it |
| large errors after switching the pins off | the species needs its pin | pins on, and more `picard.fixed_iters` |
| a kink in the parameter dependence is rounded | a smooth network at a non-smooth point, such as a kinematic threshold | accept an error of a few per cent there; split the range at the kink into separate conditional runs (NBE2 Sec. 6), which does not remove a cusp at the kink itself; or unconditional runs at these values |
| the conditional run is far slower than expected | pins that fight in the Picard iteration; rows whose time scales differ by orders of magnitude | pins off, if section 4 allows it; a narrower range; clock units per row (section 2) |

Compare the conditional run with unconditional runs at the centre and near both ends before
reading anything from it.
