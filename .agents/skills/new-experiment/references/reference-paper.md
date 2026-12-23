# Working with a reference paper

Read this while analysing the paper or model the user brings, and again when a result disagrees
with it. In the calculations done with nbe so far, the agreement with the reference was limited
by the reference and its inputs more often than by the method, so the comparison needs the same
care as the implementation. For a model without a reference, sections 1, 2 and 4 still apply to
its inputs, and the own solution of section 4 takes the place of the published number.

Contents: 1 What to extract · 2 Inputs that papers leave unstated · 3 Reference data ·
4 Comparing like with like · 5 When the result disagrees · 6 Reporting a result

## 1. What to extract

- **Species**: mass, internal degrees of freedom, statistics; whether a particle and its
  antiparticle are counted as one species; which species are evolved and which form the bath.
- **Processes**, each with its matrix element: summed or averaged over internal states, with or
  without symmetry factors, given as \|M\|², a cross section, a thermal average or a width
  (`conventions.md` has the conversions). List the processes the paper neglects.
- **Regulators and masses**: vacuum or thermal masses, the infrared regulator of a massless
  exchange, running or fixed couplings. Implement the form the reference uses, also when
  another one seems better motivated.
- **Background, initial condition and window**: the Hubble rate, constant g\* or a table; where
  the paper starts, with what, and where the observable is read.
- **The equation the paper solves**: number densities, a few moments, the full f(p), or a
  linear production integral on a fixed bath. This decides the baseline variant (section 4).
- **The target**: the figure or number to reproduce, its axes and units, and the parameter
  point of every curve, also when it appears only in a legend or a caption.
- **Code and data**: a public code and what it reproduces, data files in the e-print source.
- **Gaps**: every place where the paper is silent or inconsistent, with a proposed resolution
  and its source.

Follow the conventions and inputs of the reference; where it is silent, those of the paper it
cites. Where its text and its public code disagree, the code that made the figure is the
reference.

## 2. Inputs that papers leave unstated

Each of these has shifted a comparison at the level of per cents or more:

- **The g\*(T) table.** Two ship with nbe (`conventions.md`); the Hubble rate differs by
  several per cent between them at some temperatures.
- **g\* in H against g\*s in the entropy**, and a constant against a tabulated value.
- **The reduced or the full Planck mass.**
- **Ωh² per unit yield**, and the value of Ωh² a "relic coupling" was tuned to.
- **Spin sum or spin average**, and the internal degrees of freedom: a factor of 2 in a rate.
- **What the number density counts**: one state, or particle plus antiparticle.
- **Statistics.** Most dark matter references use Maxwell-Boltzmann, sometimes only for the
  bath or only inside a thermally averaged rate.
- **Which moment closes a two-moment equation.** Published coupled-moment codes usually close on
  ⟨p²/E⟩, while `eq_muT` closes on number and energy. The two agree for non-relativistic species
  and differ at the per-cent level otherwise.
- **A coupling defined through the result** ("λ such that the number-density equation gives
  Ωh² = 0.12"). The comparison is then a ratio, and all of the above enter through it.

Printed formulae are sometimes inconsistent with the paper's own figures. Check a formula's
dimension and one limit before anchoring on it. If you conclude that a printed expression is
wrong, run with the corrected one and say so.

## 3. Reference data

- **In order of trust**: printed numbers, data files of the e-print, output of the public code,
  digitised curves (always marked as such).
- **Digitise from the vector figure in the arXiv source**, calibrated on the axis ticks. The
  path vertices are far more accurate than pixels, and they show the points the authors
  computed.
- **Know the resolution of the reference**: the line width of a digitised curve, the rounding
  of printed numbers, the scatter of a Monte Carlo reference against itself. Agreement beyond
  it shows nothing.
- **Compare at the same x, interpolating in the logarithm** (ln Y against ln x). A yield read
  before it is frozen differs from the asymptotic one, and linear interpolation of a steep
  curve between sparse points produces per-cent artefacts.
- **Near a sign change** a relative deviation is meaningless. Quote the deviation as a fraction
  of the peak, and the position of the sign change separately.

## 4. Comparing like with like

- **The paper's approximations first.** Reproduce the reference with its own statistics
  (`statistics: boltzmann`, usually through a `model.mb_partners` switch), its g\* and its list
  of processes, and only then switch on the full physics. Otherwise a difference cannot be
  attributed.
- **The baseline variant follows the equation the paper solves.** A number-density equation is
  reproduced by `eq_mu`; coupled number and temperature equations by `eq_muT`, which makes sense
  only if an elastic process holds a temperature; the full f(p) by `learned`. The difference
  between `learned` and the baseline is then the physics result, not an error.
- **A ladder of references** isolates one difference per rung: the printed number; an own
  solution of the paper's equation with its conventions; the same with the exact rate and
  statistics; the `eq_mu` run; the `learned` run. For number-density equations and for linear
  production on a fixed bath, the own solution is an ordinary differential equation that runs in
  seconds. Write it as a script outside `experiments/` (one worth keeping goes to
  `paper/<name>/` as `reference_<what>.py`), and reuse it to choose the window.
- **A constant \|M\|² is not a constant ⟨σv⟩** (`conventions.md`). An `eq_mu` run matches a
  rate-law reference only when the same thermal average is used on both sides.
- **The inverse process** is always present in nbe: it is generated from the reaction. Where
  the reference drops it, show that it is small, from the gain and the loss of the process in
  the evaluation pass.
- **The start.** A freeze-in seed or an equilibrium start instead of the reference's exact initial
  condition gives an early transient. Show that the observable has forgotten it by moving the
  start.
- **Estimate the lever arm before stating a target.** When the observable depends steeply on a
  rate, or is the residue of cancelling contributions, small differences in the inputs and small
  errors of the solution are amplified. This sets how exactly the inputs have to match and what
  the comparison can resolve.

## 5. When the result disagrees

| what you see | likely cause | check |
|---|---|---|
| a constant factor from the start | a convention: symmetry factor, sum or average, degrees of freedom, Planck mass | one rate against a closed form or a printed value, at fixed x |
| a factor of exactly 2, term by term | a counting convention (CP-conjugate channels, identical particles) | the paper's definition of the term |
| agreement only with Maxwell-Boltzmann statistics | the reference's statistics | this may be the physics result: report it as such |
| a gap that grows with x | g\*(T), a temperature-dependent mass or coupling, a thermal average taken as constant | the reference's inputs; the clock (`conventions.md`) |
| a gap late in the window only | the window, a late-time rate, a readout before the yield is frozen | a longer window; the same x on both sides |
| agreement of `eq_mu`, a gap of `learned` | the paper's kinetic-equilibrium assumption | this is the result. Check which thermalising processes it hinges on |
| a gap at one end of a parameter range | the edge of a conditional run | an unconditional run there (`conditional-runs.md`) |
| a bias that no setting moves, with the abundance too low after freeze-out | reaction products outside the test momenta | the backward keys (`phase-space.md`) |

The reference can be the weaker side: a table interpolated too coarsely, loose tolerances, a
normalisation slip. The evidence for this is an own deterministic solution of the same equation,
not the nbe run alone. A reference solution that shares your reading of the paper checks the
numerics and not the reading.

Bound the effort. When a curve cannot be reproduced after its inputs have been varied within
what the paper allows, compare against the own solution in the paper's conventions, show the
paper's curve with the offset stated, and tell the user. Do not rescale a result to test an
explanation: rerun with the change.

## 6. Reporting a result

What to report before writing code is step 1 of the workflow in `SKILL.md`. With a result,
report:

- every deviation from the paper, attributed to nbe, to the paper, to both or left open, each
  with its evidence;
- whether the quoted numbers come from a single run, or their spread between random seeds where
  it was measured;
- what the learned f changed against the `eq_mu` and `eq_muT` baselines, and where a simpler
  method does as well.
