# Conventions

Read this when planning the reactions and before writing the bath of an experiment. A wrong factor
in the collision term is the most common error in a new experiment, so convert the reference's
quantities to these conventions explicitly, write the conversion into the docstring of the bath,
and check one rate against the reference before any long run.

Contents: 1 Momenta, units and the clock · 2 The equation and \|M\|² · 3 Converting what a
paper gives · 4 Reactions · 5 Readouts

## 1. Momenta, units and the clock

- **Momenta.** y is the comoving momentum in units of the reference temperature T0, and the
  fitted quantity is y² f(y).
- **Species.** `temperature` is the species' own T0, normally 1. A species with `.clock` set to
  the bath's clock follows the bath temperature; without it the species keeps its own comoving
  temperature, so a decoupled sector at ξ times the bath temperature gets `temperature: ξ`.
  `mass0` is the mass that defines the clock, so that the mass in units of the temperature is
  `exp(logx) * mass / mass0`. `dofs` is g in n = g/(2π²) ∫ y² f dy. `statistics` is `bose`,
  `fermi` or `boltzmann` and has no default.
- **The clock at constant g\*.** With a `RadiationBath`, `logx = ln(mass0/T)`, and the
  evolution keys `logx_min` and `logx_max` are ln x.
- **The clock with tabulated g\*(T).** With an `SMClock`, `logx = ln(x0 a)`: the scale factor,
  normalised to a = 1 at the start, where x = x0. Entropy conservation makes this differ from
  ln(m/T) as g\* changes. Momenta are comoving in units of T_ref/a, and the bath temperature
  in these units is `clock.tau(logx)`, not 1. Convert a physical x = m/T with
  `clock.logx_of(x)` and back with `clock.x_phys(logx)`, also for `logx_max`, and store both
  in the readouts. Build the clock with `x0 = exp(logx_min)`, because the fit of the initial
  condition assumes the reference temperature there.
- **Two g\*(T) tables** ship with `experiments/gstar.py`: `drees` (the default) and `ss2018`.
  They differ by several per cent in places, so use the one the reference uses.
- **Planck mass.** `RadiationBath(mP, gstar)` takes the full Planck mass (1.22e19 GeV) in units
  of `mass0`. Many papers quote the reduced one, which is smaller by √(8π). The species are
  left out of H in a `RadiationBath`; a plain `Bath(mP, mass0)` computes H from the energy
  density of its species.
- **g\* in H and g\*s in the entropy** differ after e± annihilation. The bath takes the
  first, and the yield readout of the experiment uses the second.

## 2. The equation and |M|²

The run solves ∂f/∂logx = C[f]/H at fixed y, with

    C = count / (2 E₁ g₁) ∫ dΠ |M|² (gain − loss)

over the Lorentz-invariant phase space of the other legs.

- **\|M\|²** is summed over the internal states of every leg, the observed one included, and
  carries a factor 1/n! for n identical particles on one side (`Reaction` in `nbe/bath.py`,
  following Kolb & Turner Eq. 5.8). This is what `get_amplitude` returns.
- **The code supplies the rest**: 1/g₁, and `count`, the number of legs of the observed species
  on its side (2 for chi in chi chi → psi psi). The `dofs` of a leg that is not observed do not
  enter the collision term again: \|M\|² is already summed over them.
- **Particle and antiparticle in one species.** A species with `dofs` counting both carries
  both, and a particle and its antiparticle are distinct legs: no 1/2!. State in the docstring
  whether the number density is the total or per state, because the normalisation of \|M\|²
  from a cross section and the yield readout both depend on it.
- **Statistics factors are not part of \|M\|².** The 1 ± f factors follow from each species'
  `statistics`. A Maxwell-Boltzmann comparison uses `statistics: boltzmann` for the species
  concerned.
- **Amplitudes see comoving momenta.** `get_amplitude(p)` receives `p` with shape (..., legs, 4),
  incoming legs first, comoving and in the units of y. A matrix element of mass dimension d is
  multiplied by (`mass0`[GeV] / exp(logx))^(−d); this unit is the temperature only at constant
  g\* (`ScaledAmplitude` in `experiments/bimodal/bath.py`).
- **Invariants.** Build s, t and u from dot products of the momenta. u = Σm² − s − t cancels
  catastrophically in forward peaks.
- **Thresholds.** Events that are kinematically closed arrive with weight 0 and are masked by
  the code, so `get_amplitude` needs no threshold cut of its own.

## 3. Converting what a paper gives

| the paper gives | \|M\|² for the `Reaction` |
|---|---|
| a Lagrangian | the tree-level \|M\|², summed over all internal states, times 1/n! per identical set on a side. Examples: −λ/4 χ²ψ² gives λ²/4 for χχ ↔ ψψ and λ² for χψ ↔ χψ (`experiments/template/bath.py`); −λ/4! φ⁴ gives λ²/4 for φφ ↔ φφ |
| \|M\|² averaged over initial states | multiply by the number of initial internal states |
| a decay width Γ in the rest frame | \|M\|² = 16π g m Γ / β for a parent of mass m with g internal states, with β the two-body phase-space factor, 1 for massless products and √(1 − 4m_d²/m²) for two products of mass m_d. This value already contains the 1/2! of identical products (`decay_amplitude_sq` in `experiments/vanilla_leptogenesis/amplitudes.py`, `experiments/bimodal/experiment.py`) |
| a cross section σ(s) | fixes \|M\|² only when it depends on s alone (a contact interaction, an s-channel); otherwise the angular dependence is needed |
| a thermally averaged ⟨σv⟩ or ⟨σv²⟩, taken as constant | fix a constant \|M\|² from its low-temperature limit, as `amplitude_coefficient` and `self_amplitude` in `experiments/cosimp/bath.py` do. The reaction then carries the exact thermal average, which differs from the constant by a factor that approaches 1 only at large x. A number-density reference built on the constant is reproduced only with this factor put into its equation |
| a reduced Planck mass | multiply by √(8π) |

The existing experiments differ in details such as mass units and how symmetry factors are
written. When copying, read the docstring of the bath you copy from.

## 4. Reactions

- `set_reactions(reactions, observed=(...))` takes each reaction once. The inverse process and
  the contributions to every observed species are generated from it. An elastic reaction is
  viewed on its incoming side alone.
- A reaction names its legs by their index in the bath's species list.
- Two reactions of the same class with the same legs cannot coexist: the rates are labelled by
  class name and legs. Add them up in one amplitude, or give each its own subclass, as in the
  split of a matrix element with several peaks (`phase-space.md`).
- `set_reactions(..., species={bath index: evolved species})` declares several bath entries as
  states of one evolved species, for a multiplet in internal equilibrium
  (`experiments/coscattering/bath.py`).
- A `ConstantAmplitude` takes a number, or a function of the condition rows in a conditional run.

## 5. Readouts

- `state` in `_append_march_curves` holds the comoving number and energy densities in units of
  T0: `n`, `e`, and per species `n_species`, `e_species`. Other moments come from the particle,
  after `set_logx` and `prepare`: `get_number_density`, `get_energy_density`,
  `get_pressure_density`.
- A yield is Y = n/s(T0), because both scale as a⁻³. At constant g\*s the comoving entropy
  density is 2π²/45 g\*s; with a table it comes from the clock
  (`experiments/subthreshold/experiment.py`).
- Ωh² = `OMEGA_PER_Y` (m/GeV) Y, with `OMEGA_PER_Y` from `experiments/gstar.py`. The constant
  carries one set of cosmological parameters; a reference may use slightly different ones.
- The kinetic temperature of a species is its pressure over its number density, P/n
  (`experiments/cosimp/experiment.py`).
