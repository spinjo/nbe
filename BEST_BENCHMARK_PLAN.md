# BEST benchmark reproduction — design plan

Reproduce Figures 3 and 4 of **BEST** (Yoon, *Boltzmann Equation Solver for
Thermalization*, [arXiv:2603.28848](https://arxiv.org/abs/2603.28848);
code [github.com/best-hep/best](https://github.com/best-hep/best)) with the beans
method (natgrad solver + gamma-mixture parametrization + MC collision integral).

**Plan only — no implementation yet.** Status: **FINAL** (2026-07-04), ready to execute.
We reproduce their **experiment designs**, not their methodology (VEGAS/exprb); beans
already does the momentum-resolved MC collision integral, and better.

Decisions (2026-07-04):
- **Own package `experiments/best/`** — self-contained, hard-codes the sigmoid IC and
  the H=0 thermalization-in-a-box. Reuse `beans/` tools maximally; do **not** touch
  `experiments/phi4/`.
- Do **both** figures.
- Dedicated **static-box (H=0) march in physical time `t`** (see §2).
- Fig 4: only the correct **`2C₂+3C₃`** operator (skip their pedagogical C₃-only panel).

---

## 1. The two experiments (design specs)

Both live in BEST §V and share one setup: a single real scalar φ in **flat spacetime,
`H = 0`** (expansion off, to isolate collision relaxation — thermalization-in-a-box,
*not* freeze-out). Common parameters:

| quantity | value |
|---|---|
| mass | `m_φ = 1` |
| initial condition | `f₀(p) = 1 / (1 + e^{(p − p₀)/w})`, `p₀ = 3`, `w = 2` (non-thermal sigmoid) |
| momentum range | `p ∈ [0.1, 50]`, `N_grid = 272` log-spaced (paper); beans is meshless → eval grid + sampling bound only |
| time span | `t: 0 → 2×10⁴` (code units) |
| statistics | boson, full Bose `(1+f)` factors |

Confirmed from paper §V.A and `examples/2to2m1.py`/`2to3m1.py` (cached in
`scratchpad/best_repo/`). BEST uses explicit heun/euler for these (short relaxation,
`H=0`); exprb is only for expansion runs — so beans' explicit **ab2** default fits.

### Fig 3 — 2→2 thermalization (§V.C)
- Process **φφ → φφ**, constant `|M|² = λ² = 1`.
- Endpoint: Bose–Einstein `1/(e^{(E−μ)/T} − 1)` with **T ≈ 2.57, μ ≈ 0.63** (both fixed
  by the two conserved integrals N, E).
- **N and E both conserved to <1%** (right panel).
- Left panel: `f(p)` vs `|p|` (log-y), snapshots `t = 0, 5e3, 1e4, 1.5e4, 2e4`.

### Fig 4 — 2↔3 cannibal number-changing (§V.D)
- Process **φφ ↔ φφφ** (single reversible process → both 2→3 and 3→2), `|M|² = λ₅² = 1`.
- Endpoint: Bose–Einstein with **μ = 0** (chemical eq. forces 3μ=2μ), **T ≈ 2.75**.
- **E conserved <1%, but N is NOT — `N/N₀ → ~0.91`** (bottom-right panel).
- Energy conservation holds *only* with the identical-particle decomposition
  `C = 2C₂ + 3C₃` (observed leg pinned to the 2-side and 3-side, weighted by the
  multiplicities). We implement only this correct version.
- Left panels: `p²f(p)` vs `|p|`, snapshots `t = 0, 5e3, 1e4, 1.5e4, 2e4`.

---

## 2. What ODE are we solving at H=0? (the crux)

**Short answer: `df/dt = C_phys[f]`, a genuine autonomous ODE in physical time. The
Hubble factor never belonged in the RHS — it only appears because beans changes the
clock from `t` to `logx`, a change of variables that is invalid when `H=0`.**

The primitive momentum-resolved Boltzmann equation (fixed comoving momentum) is
```
∂f/∂t  −  H p ∂f/∂p   =   C_phys[f],        C_phys = (collision integral)/(2E).
        └── redshift ──┘
```
- The **redshift/Liouville term** `−H p ∂f/∂p` comes from momenta stretching as space
  expands. At `H=0` (a ≡ 1) it **vanishes** — momenta never move.
- So at `H=0` the equation is simply
  ```
  ∂f/∂t = C_phys[f].
  ```
  This is well-posed and non-degenerate: `C_phys` depends only on the current `f`
  (masses fixed), so it's **autonomous**; `C_phys[f]=0` (Bose–Einstein) is the
  attractor and `f` relaxes onto it. Nothing "drops."

**Where the confusion comes from — beans' `logx` form.** For a freeze-out beans
changes the clock to `logx = log(m/T)`. In radiation domination `T ∝ 1/a`, so
`dlogx/dt = dlog a/dt = H`, and by the chain rule `df/dt = H · df/dlogx`. Substituting
into `df/dt = C_phys` gives
```
H · df/dlogx = C_phys      ⇒      df/dlogx = C_phys / H.
```
That `/H` is exactly the division in `beans/bath.py:141`
(`get_collision_step_term` returns `integrand/(2E)/H`; comment at line 124:
`C/H = integrand/(2E)/H from H·df/dlogx = integrand/(2E)`).

**Setting `H=0` in `H·df/dlogx = C_phys` does NOT give `0 = C_phys`.** It means the
`logx` clock is degenerate — with no expansion `T` is constant, `x = m/T` is constant,
`logx` doesn't advance, so you *cannot* parametrize evolution by it. You go back to the
always-valid primitive form and integrate in `t`:
```
d(y²f)/dt  =  y² · C_phys[f]  =  y² · integrand/(2E),
```
i.e. **beans' collision-step term with the `/H` removed**, integrated `t: 0 → 2e4`
from the sigmoid IC. Same collision integral, same natgrad per-step fit, same
gamma-mixture state; only the clock and the `/H` change.

### Consequences for reuse
- **Drop `/H`.** Add a static-box path that returns `y² · integrand/(2E)` (no
  `get_hubble()` call, no division). Cleanest: a thin `Bath` subclass or a
  `hubble=None` branch in `get_collision_step_term`.
- **Freeze the clock state.** `mass_T = m/T = 1` (set code `T=1`, `m=1`). The stepper
  calls `p.set_logx(march_var)` every step (`stepper.py:388,399,611,640`) — the **only**
  place `logx` couples to physics (it sets `mass_T`, hence `E`). So the `best/` particle
  **overrides `set_logx` to be inert** (ignore the value, keep `mass_T=1`); then the
  stepper passing `t` cannot be misread as `log(m/T)` and nothing redshifts. The ODE is
  autonomous.
- **Reuse the stepper wholesale — verified.** A scan of `beans/ode/` confirms the schemes
  (`g_target = g_minus + dlogx·step_term`, `schemes.py`), controllers (`next_dlogx`,
  `controllers.py`), FSAL/BDF2 carries, and `dlogx = logx_new − logx_minus` are **pure
  ODE integration in an abstract march variable** — no `exp(logx)`, `m/T`, Hubble, or
  redshift anywhere. The sole `logx→physics` coupling is `set_logx` (neutralized above).
  So we feed the stepper `t` and the H-free RHS unchanged. Write a **lean static-box march
  loop in `experiments/best/`** (only `experiments/utils.py::run_march`'s logx/T
  bookkeeping is skipped; the stepper core is reused as-is). `trajectory.py` keys snapshots
  by the march var (fine as `t`); keep `interpolate: false` ([[phi4-plotting-overhaul]]).

### Notation & translation dictionary (translate carefully — this is easy to get wrong)

Comoving coordinates with `a ≡ 1`, so comoving = physical. **`y = p`** (beans momentum
variable = comoving momentum = physical momentum) and **`x = t`** (beans march variable
= time; no `logx`, because `T` is constant). All quantities in units where `m = 1` and
the momentum unit = 1.

| BEST (paper/besthep) | beans | notes / pitfalls |
|---|---|---|
| momentum `p` (phys = comoving) | `y` | `y = q = a·p = p` since `a≡1`. The grid `p∈[0.1,50]` is a beans **eval grid only** (beans is meshless; it importance-samples `y` from the mixture). |
| time `t` | `x` (march variable) | feed `t` as the stepper's independent variable; step size `dx = dt`. No `logx`, no `/H`. |
| `f(p)` | `g(y) = y²·f(y)` (the mixture represents `g`) | the `y²` is the phase-space measure `d³p = 4π p² dp`; it is **time-independent** here (no redshift), so `dg/dt = y²·df/dt` cleanly. |
| `m = 1`, `\|M\|² = 1` | `model.mass = 1`, `amp_LO = coupling²/sym` | **match BEST's symmetry-factor & (2π) convention** (besthep: 2→2 `\|M\|²=coupling²` "symmetry factors in coupling"; `subthreshold` divides by `1/(2!·2!)`). Sets the absolute rate ⇒ the `t`-axis (open Q1, §8). |
| `E = √(p²+m²)` | `get_energy(y) = √(y²+mass_T²) = √(y²+1)` | `mass_T = m/T = 1`. |
| bath temperature `T` | **there is none** | ⚠️ beans' `temperature = 1` is a **momentum unit**, *not* the gas temperature. The thermalized gas temperature (`T_eq≈2.57` Fig 3, `2.75` Fig 4) is **emergent**, appearing only in the post-hoc BE fit. **Never call `equilibrium_y2f`/`EquilibriumParticle`** — they would impose a `µ=0` BE at `T=1`, the wrong reference. |
| `n = (1/2π²)∫ p²f dp` | `∝ ∫ y²f dy = ∫ g dy` | the `1/2π²` (and dof) cancel in `N/N₀`. |
| `ρ = (1/2π²)∫ p²E f dp` | `∝ ∫ E·g dy`, `E=√(y²+1)` | energy density; cancels in `E/E₀`. |
| `∂f/∂t = C_phys`, `C_phys = 𝒞/(2E)` | `dg/dx = y²·integrand/(2E)` | `beans/bath.py:141` computes `integrand/(2E)` = `C_phys`; drop its `/H`. |

**The ODE, in beans variables**, integrated `x = t: 0 → 2×10⁴` from `g₀(y) = y²·f₀(y)`,
`f₀(y) = 1/(1+e^{(y−3)/2})`:
```
dg/dx  =  y² · integrand/(2E),     y = p,   x = t,   E = √(y²+1).
```
`integrand` is beans' MC estimate of the collision integral `𝒞` (amplitude · Λ · det),
with `Λ = Λ₊ − Λ₋ = f₁f₂(1+f₃)(1+f₄) − f₃f₄(1+f₁)(1+f₂)` for 2→2 (bosons; `get_Lambda`,
`beans/bath.py:315`), i.e. **gain − loss**, built from the *actual* learned `f`.

**Careful points when translating:**
- The gas is out of equilibrium and never has a well-defined `T` during the run — do not
  let any `T`-dependent equilibrium reference into the state, the target, or step control.
- Energy uses `√(y²+1)` throughout (`m=1`); the sigmoid IC and BE-fit `T` are all in the
  same `m=1` momentum unit as BEST.
- For the **2↔3** operator the density conversion is still `g=y²f` for the observed φ, but
  the collision integral gains a phase-space dimension and the `C = 2C₂ + 3C₃`
  multiplicity/leg-symmetry factors — translate BEST's Eq. (7) decomposition and the φφφ
  symmetry factor into beans' amplitude + leg handling explicitly (see §5, M3).

---

## 3. Package layout — `experiments/best/`

Self-contained; imports only from `beans/` (+ config/run.py wiring). Nothing from
`experiments/phi4/`.

```
experiments/best/
  __init__.py
  experiment.py     # BestThermalizationExperiment: H=0 static-box march in t,
                    #   hard-coded sigmoid IC, reuses beans ODEStepper/natgrad/pretrain
  collisions.py     # Elastic2to2 (reuse beans.bath.CollisionTerm) + Cannibal2to3 (new)
  bath.py           # StaticBox bath: RHS = y^2 * integrand/(2E) (no /H), get_hubble unused
  initial.py        # sigmoid f0(p) and the pretrain target/closure
  plots.py          # Fig 3 / Fig 4 reproduction figures
config/
  best_2to2.yaml    # H=0, sigmoid IC, 2->2,   t_max=2e4
  best_2to3.yaml    # H=0, sigmoid IC, 2<->3,  t_max=2e4
run.py              # add EXPERIMENTS["best_2to2"], ["best_2to3"]
```

Reused from `beans/` verbatim: `GammaMixture`/`RelativeKineticEnergyGenerator`
(`generator.py`), `LearnedParticle` (`particle.py`, with a fixed `logx` and the
sigmoid pretrain target instead of `equilibrium_y2f`; skip `use_equilibrium_self_energy`
and the equilibrium-partner/thermal-mass machinery), `CollisionTerm` base + phase-space
+ `get_Lambda` (`bath.py`, for 2→2), `ODEStepper`/schemes/controllers (`ode/`), the
whole `natgrad/` stack, and the pretrain closure pattern (`pretrain.py`).

---

## 4. Initial condition (hard-coded sigmoid)

`experiments/best/initial.py`: `f0(y) = 1/(1 + exp((y − 3)/2))` (with `T=1`, the
mixture variable `y` *is* physical momentum `p`). Pretrain target = `y²·f0(y)`,
mirroring `equilibrium_pretrain_closure` (`beans/pretrain.py:4`) but regressing onto
`f0` instead of the BE occupancy. The gamma mixture represents `f` directly, so a
non-thermal (and smoother-than-BE) shape should fit *easily*. **Gate on L2 to `f0`**,
not on `n_eq` (the µ=0 BE reference is meaningless here and for Fig 3's µ≠0 endpoint).

---

## 5. Collision operators

### 5.0 Follow BEST's normalization EXACTLY (this sets the `t`-axis)
Decision: reproduce BEST's collision-integral convention verbatim, so the literal
`t`-axis of Figs 3/4 matches. Confirmed against `besthep.py`:
- **Phase-space weight (Eq. A5 / `collision_integrand_batch`)**:
  `phase = g_dof · [∏_{integrated} q²sinθ] / (∏_{k=1}^{n_total} 2E_k · (2π)^{3(n_total−1)−4})`
  — note `∏ 2E_k` runs over **all** legs incl. the observed (that's the `1/2E_obs` flux
  factor), and the `−4` in the `(2π)` power is the removed `δ⁴`.
- **`|M|²` = the literal paper value**: `λ²=1` (2→2), `λ₅²=1` (2↔3). BEST's
  `matrix_element` returns `coupling²` **flat** — it does *not* divide by an
  identical-particle symmetry factor in these examples.
- **Multiplicity factor on the RATE** (`compute_rates`, lines 888-922): the observed-φ
  rate is scaled by the count of φ on the pinned side — **×2** for symmetric 2→2 (one
  pass ×`n_in_s=2`), and **`2C₂ + 3C₃`** for 2↔3 (`n_in_s=2` on the 2-side + `n_out_s=3`
  on the 3-side). This is a *rate* multiplicity, separate from any `|M|²` symmetry factor.

**Conservation of energy-momentum — beans is EXACT, and stays that way.** BEST fixes the
"conserved" particle's 3-momentum by momentum conservation but then relaxes **energy** with
a normalized Gaussian δ of width `σ_E = delta_width·(E_in+E_out)/2` (`besthep.py:590-597`)
— i.e. exact 3-momentum, approximate energy. beans' madspace mapping enforces the **full
4-momentum δ⁴ (energy AND momentum) exactly, on-shell, by construction** — it is exact in
the one component BEST approximates, so beans is strictly *more* accurate here. **We do NOT
match — and never implement — BEST's `delta_width` Gaussian** (much effort, strictly worse).
"Follow BEST's convention" therefore means: match `|M|²`, the multiplicity, and the
phase-space **measure** (Eq. A5) — but keep beans' exact conservation. Consequence for the
Fig. 2 check: beans reproduces the `delta_width→0` limit, so any residual gap to BEST's
*published* Fig. 2 is BEST's own `O(σ_E²)` width systematic, not a beans error — beans is
the more-correct reference.

⚠️ **Do NOT inherit `experiments/phi4`'s convention.** `Phi4CollisionTerm` uses
`amp_LO = coupling²/symmetry_factor` (`÷2` for identical finals) and applies **no**
multiplicity factor — i.e. a different overall constant than BEST (phi4's timescale was
never meant to match BEST's). The `best/` operators define their own `|M|²` (=1, flat) +
explicit multiplicity to match BEST. Validate the absolute rate against **BEST Fig. 2**
(`|C[f]|(p)` vs `p` for the sigmoid IC, massless & massive) — that figure *is* the
ground-truth normalization benchmark, so reproducing it (milestone below) certifies the
`t`-axis before any march.

### Fig 3 — reuse the beans 2→2 kinematics, BEST normalization
`Elastic2to2(CollisionTerm)`, `idxs_in=(0,0)`, `idxs_out=(0,0)`, `|M|²=λ²=1` flat,
**multiplicity ×2**. Reuse `sample_phase_space`, `get_Lambda`, the madspace 2→2 map from
`beans/bath.py` verbatim (kinematics are convention-independent); only the amplitude +
multiplicity are set to BEST's. Number is conserved automatically because the 2→2 *target*
conserves it (no solver constraint — see the eta-block note below).

### Fig 4 — generalize beans to n→m (the real work)
beans' `CollisionTerm` is **hard-wired to 2→2**: `assert len(idxs_in)==2 and
len(idxs_out)==2` (`beans/bath.py:198`) and a 2→2-only `sample_phase_space`
(`e_cm=get_mass(p1+p2)`, madspace to two finals, `p[...,2:,:]`). The user confirms
**madspace mappings support n-body final states** — so this is a small, natural
generalization of beans toward general `n→m` (a long-term goal), not a bolt-on:

- **Generalize `CollisionTerm`** to arbitrary `n_in`, `n_out`: drop the length asserts;
  parametrize `self.mapping` (`TPropagatorMapping`) by `n_out` and feed it `3·n_out−4`
  random numbers (2→2: 2; 2→3: 5); sample `n_in−1` free incoming momenta (not just one)
  and boost by the **total** incoming `P_in`; assemble `p_lab (B,N,n_total,4)`.
- **Generalize `get_Lambda`** to arbitrary legs:
  `Λ₊ = ∏_{in}f · ∏_{out}(1+σf)`, `Λ₋ = ∏_{out}f · ∏_{in}(1+σf)`, `Λ = Λ₊ − Λ₋`.
- **Generalize the det / `(2π)` powers** to match Eq. A5 for general `n_total`.

- **Express `C = 2C₂ + 3C₃` as two arrangements** sharing `|M|²=λ₅²=1`, using
  reversibility so the observed is always the pinned *initial* leg 1 (beans' native
  layout), which makes the two terms structurally identical to the 2→2 path:
  - **C₂** (observed on 2-side): `idxs_in=(0,0)`, `idxs_out=(0,0,0)`, **multiplicity 2**.
  - **C₃** (observed on 3-side): `idxs_in=(0,0,0)`, `idxs_out=(0,0)`, **multiplicity 3**.

  Verified this matches BEST's target-on-input/target-on-output evaluation: with `Λ=Λ₊−Λ₋`
  the 3→2 arrangement (observed initial) equals BEST's target-on-output pass (sign folded
  in), so `2·C₂ + 3·C₃` reproduces `compute_rates`'s `n_in_s·k_in + n_out_s·k_out`. Add a
  `multiplicity` attribute to `CollisionTerm` scaling its integrand; register both terms
  for particle 0 — the bath's `get_collision_step_term` already **sums over
  `process_list_by_particle[0]`**, so `∂f/∂t = 2C₂ + 3C₃` falls out with no stepper change.

This is the piece that restores energy conservation (BEST §V.D / Eq. 7) and is what Fig 4
tests.

**Number is NOT conserved — and nothing in beans needs disabling for that.** beans has
no hard n-conservation constraint (`project_n` was removed; the only n-related knob,
`norm_constraint_C`, is a trust-region budget, unrelated). Number conservation only ever
*emerges from the collision physics*: for 2→2 the target conserves `n`, for 2↔3 the
target carries the net 2→3/3→2 imbalance, so `n` falls to ~0.91 on its own.

**The `_eta_block_step` stays ON** (both figures). Despite the "n cannot leak" language in
its docstring, it is a **solver-conditioning trick**, not a conservation constraint: the
scale/eta direction `dg/dcorr` is a near-degenerate singular direction of the shape
Jacobian, so the joint Gauss-Newton can't move it and the *fit* (not the physics) would
leak number. `_eta_block_step` resolves that channel from its marginal curvature — its
boson closed form `a* = <g,t>_W/<g,g>_W = n̂[target]/n̂[model]` matches the fit to
**whatever number the target has**, conserving or not. So it is if anything *more*
important for Fig 4: it keeps the falling-`n` fit well-conditioned each step. This is the
same projection-leak machinery ([[picard-shortfall-hypothesis]],
[[fisher-metric-leak-theory]]), which applies identically to non-conserving targets —
it makes the fit faithful, it does not impose conservation.

---

## 6. Observables & plots (`experiments/best/plots.py`)

- `n(t) = ∫ y²f dy`, `e(t) = ∫ y² E f dy` via mixture `power_moment`/`general_moment`
  (`beans/generator.py:85`). Plot `N/N₀`, `E/E₀` vs `t`.
- `f(p)` (Fig 3) / `p²f(p)` (Fig 4) snapshots at `t = 0, 5e3, 1e4, 1.5e4, 2e4`.
- **Post-hoc BE fit** overlay: Fig 3 fit `(T, µ)` from conserved `(N, E)` → expect
  `T≈2.57, µ≈0.63`; Fig 4 fix `µ=0`, fit `T` → expect `T≈2.75`. Diagnostic only.

Acceptance: Fig 3 → `N/N₀, E/E₀` flat <1%, `f(p)` on BE(2.57, 0.63). Fig 4 → `E/E₀`
<1%, `N/N₀ → ~0.91`, `p²f(p)` on BE(2.75, µ=0).

---

## 7. Milestones (modular; each independently verifiable)

- **M0 — static-box infra**: `experiments/best/bath.py` (H-free RHS), lean march loop
  reusing `ODEStepper`, `BestThermalizationExperiment`, `config/best_2to2.yaml`,
  `run.py` entry. Verify: a BE-shaped IC stays put (`C_phys≈0`); a constant `f` holds.
- **M1 — sigmoid IC pretrain**: `initial.py` target + L2 gate. Verify: mixture fits `f0`.
- **M1.5 — BEST Fig. 2 rate benchmark** (`|C[f]|(p)` vs `p` for the sigmoid IC, massless
  & massive): the `Elastic2to2` operator with BEST's `|M|²=1` flat + ×2 multiplicity +
  Eq. A5 phase, beans' exact δ⁴. **Certifies the absolute normalization ⇒ the `t`-axis**
  before any march. Gate against the **semi-analytic** benchmark (Fig. 2 solid line,
  exact energy conservation — BEST's `compare_rates.py` / Ala-Mattinen) to few-percent;
  a small offset vs BEST's *Vegas* points is expected and fine (their finite-`delta_width`
  systematic, §5.0), not a beans error.
- **M2 — Fig 3 reproduction** (2→2, eta-block ON). Verify: `N/E` conserved <1%, endpoint
  BE(2.57, 0.63). ← first deliverable.
- **M3 — n→m generalization + `Cannibal` terms**: generalize `CollisionTerm`/
  `sample_phase_space`/`get_Lambda`/det to arbitrary `n_in,n_out` (madspace `n_out`-body
  map, sample `n_in−1` free incomings); build C₂ (`(0,0)→(0,0,0)`, ×2) and C₃
  (`(0,0,0)→(0,0)`, ×3). Verify: (a) the generalized 2→2 path reproduces M1.5 bitwise;
  (b) at a static BE with µ=0, `2C₂+3C₃ ≈ 0` (detailed balance).
- **M4 — confirm n-loss is physical, eta-block stays on**: nothing to toggle (no
  n-conservation constraint exists). Verify the 2↔3 target itself carries the net
  number loss and the well-conditioned fit (`_eta_block_step` ON) tracks **E**
  conservation on a short run; the C₃-only sub-rate would lose ~40% energy (BEST's
  wrong panel) — we don't plot it, but it's a useful internal check that `2C₂+3C₃`
  restores `E`.
- **M5 — Fig 4 reproduction** (`config/best_2to3.yaml`). Verify: `E/E₀` <1%,
  `N/N₀ → ~0.91`, endpoint BE(2.75, µ=0). ← second deliverable.
- **M6 — plots** matching Fig 3 / Fig 4 layout.

Validation is via manual drivers (M1.5 rate check, short marches), **not** the unit
suite ([[no-heavy-e2e-unit-tests]]).

---

## 8. Status of design questions

### Resolved (decisions locked)
- **H=0 dynamics** → autonomous ODE `dg/dt = y²·integrand/(2E)`, `t: 0→2e4` (§2).
- **`logx` vs `t`** → the stepper stack is march-variable-agnostic (verified: only
  `set_logx` couples `logx`→physics); use `t` in place of `logx`, neutralize `set_logx`
  in the `best/` particle (§2). No stepper changes.
- **Energy-momentum conservation** → keep beans' **exact δ⁴** (madspace); **never**
  implement BEST's Gaussian `delta_width` (strictly worse, wasted effort) (§5.0).
- **Absolute normalization / `t`-axis** → follow BEST's `|M|²=1` flat + multiplicity
  (×2, `2C₂+3C₃`) + Eq. A5 measure; certify via the M1.5 Fig. 2 semi-analytic benchmark.
  Do **not** inherit `experiments/phi4`'s `amp/2`-no-multiplicity convention (§5.0).
- **`_eta_block_step`** → solver conditioning, stays ON both figures; n-loss is physical,
  nothing to disable (§5).
- **n→m operator** → generalize `CollisionTerm` (madspace `n_out`-body); cannibal = two
  reversibility arrangements C₂/C₃ summed by the bath (§5).

### Remaining risks (watch during execution)
1. **`normalization` cached in `collision_contribution`** (`beans/bath.py:240-246`, built
   from `get_number_density()`/`Fdeg`) is **unused by the raw RHS** (`get_collision_step_term`
   reads only `results["integrand"]`). Confirm it stays out of the H=0 RHS; `_eta_block_step`
   uses only the live fit `g` and target `t`, not it.
2. **3-body MC variance.** BEST needs `neval=1e7` (vs `1e6` for 2→2); beans' `nsamples`
   (default 250 inner) likely needs raising for 2↔3 — watch the natgrad target noise floor
   (`~0.5–1.5%`, [[integrator-stepcontrol-study]]). madspace `invariant_power`/
   `integration_order` may need tuning for a good 3-body importance map.
3. **Expressivity.** Gamma mixture on the sigmoid IC and the `T_eq≈2.57` (in `T_unit=1`)
   BE endpoint — expected fine (mixture represents `f` directly), confirm at M1/M2.
4. **`LearnedParticle` without the equilibrium partner.** The `best/` particle skips the
   equilibrium-partner / self-energy machinery (`use_equilibrium_self_energy`); confirm it
   constructs and the natgrad fit runs without it.
