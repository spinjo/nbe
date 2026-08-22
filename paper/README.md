# `paper/`

Figure scripts and their data. Each `*.py` reads only npz files in this directory and writes one
`*.pdf` here; nothing in `tests/` imports them. Every figure prints the numbers behind it — read that
table, a bad run shows up there and not in the picture.

| figure | data |
|---|---|
| `equilibrium.pdf` | `bash paper/equilibrium_runs.sh` — local, ~21 min |
| `best_collision.pdf` + `best_collision.txt` | `bash paper/collision_runs.sh` — local, ~25 min (BEST's own solver + beans plain and MadNIS-sampled, 2→2 and 2→3) |
| `best_evolution.pdf` | copy `runs/<scan>/<run>/plots_0/coupling.npz` to `best_evolution.npz` — cluster (~4 h), `reproduce.sh` WAVE F |
| `neff_evolution.pdf` | p1: a `neff_runC` march with `evaluation.march_npz_dir=paper` — local, ~8 min. p2: `neff_spectra.npz`, cluster, ~11.6 GPU-h (see below) |
| `neff_bsm.pdf` | one amortized (m_phi, r) march over the scan grid — cluster; see `neff_iia/README.md` |
| `neff_table.tex` | none: hand-maintained, every cell's run named in its header comment |

`equilibrium.pdf`'s three pages come from three different run sets, and `equilibrium_runs.sh`
produces all of them. Page 1 is the *converged* fit: one 1500-iteration seed-0 run per case, kept as
`equi_<case>.mixture.npz`. Page 2 is the *convergence*, and the fit lands in a seed-dependent basin
(so a single seed would be a lottery ticket, not a result): ten independent seeds per case per
optimizer, each cut to just past the plotted 100-iteration window, kept as
`equi_seeds/<case>.s<seed>.[adam_]telemetry.npz`. The figure draws the geometric mean over seeds with
a ±1σ band, both taken in log space — on a log axis spanning six decades an arithmetic mean is just
the worst seed, and its band would reach below zero. A seed that *totally failed* (non-finite, or no
improvement on the untrained network — `FAIL_GAIN`) is dropped from its band and named in the console
table; as of 2026-08-20 none of the 40 runs is dropped.

Page 3 is page 2's Adam arms alone, out to 10000 iterations instead of 100 (`equi_seeds_long/`, same
optimizer settings, validated every 10th iteration; 2 x 10 runs, ~30 min). It reuses page 2's axes
and limits so the two can be read against each other: 100x the iterations buys Adam 84x on the boson
and 1.9x on the fermion (whose best is already reached before iteration 3000), leaving both at
~1.4e-4 -- still one (boson) to four (fermion) decades above where natural gradient already sat
inside page 2's 100-iteration window.

Both run scripts regenerate their npz in place and delete the run directory afterwards. They can do
that because neither figure marches: `equilibrium_runs.sh` sets `logx_max == logx_min` and
`best_2to2_collision`/`best_2to3_collision` set `t_max: 0`, so both only pretrain and evaluate at
t = 0.

`best_collision.pdf` plots NBE at one budget in two sampling modes — plain, and the same budget drawn
through the trained MadNIS flow — so the pair is a precision ladder at fixed N. Both come from the
same config, run twice: `madnis_pretrain` sits *before* `_march`'s `t_max <= t0` return, so a
`t_max: 0` config trains its flow at the boundary state and `_eval_collision` then samples the
benchmark through it. The second leg only adds `collision.madnis.{enabled,pretrain.enabled}=true` and
its own `collision_npz_prefix`. `best_collision.py` hard-errors if the two legs disagree on the
physics or on `pretrain_rel_l2` (rtol 1e-9) — the accuracy columns divide by the plain leg's
learned-f curve, so a mismatched pair would be measuring two different systems against each other.

The npz name carries the budget, so changing `evaluation.nsamples_collision` does *not* overwrite the
old files; `collision_runs.sh` deletes `paper/beans_collision_*.npz` before it copies. Those budgets
are TOTAL phase-space points, split evenly across a bath's processes — 2→3 draws 5e5 per process at
`n1000000` — so the quoted N means the same thing on both processes and `sqrt(N)*sigma_bar` compares
them directly.

`best_collision.txt` is the console tables behind `best_collision.pdf`, plus a 2→3 block that has no
figure. Both quote the same precision meter, `sigma_bar` = ∫y²σ_C dy / ∫y²|C| dy: each series' own
MC error over its own rate, which every solver can report for every process. 2→3 has no
semi-analytical reference (`experiments/best/analytic.py` covers 2→2 only), so the 2→2 block's
remaining columns — `err/quoted` and the two pull columns — are what check that `sigma_bar` is an
honest error bar, and the NBE-vs-BEST pull line carries that check onto 2→3 without a reference.

`best_evolution.py` has no run script. It needs a coupling-conditional 2↔3 march to `t = 2e4` at
production budget — 4 h on an a30, 6.24 GB peak — and the budget is the point: laptop budget misses
the asymptote by ~1e-2 where this reaches it to ~1e-3. `--npz <path>` reads a run's `coupling.npz` in
place, without copying. The recipe (`log_coupling_width=0.25` with `dlogx`/`dlogx_min` scaled by
10^-w off `best_2to2`'s 25/5, i.e. 14.1/2.8) is `reproduce.sh`'s WAVE F, which is where the shipped
`runs/reproduce/F_b23rho` came from.

Read its printed table by the **collapse** column first. That is the figure's own claim — the
conditional curves on the rescaled clock against the λ = 1 march — and it needs no reference of any
kind, so it is the one number that cannot be gamed by picking a lucky arm. The shipped run holds it
to 6.8e-4. The `vs exact` column is the weaker check: it ran +1.1e-6 … +1.1e-3 on the predecessor
(`runs/scan19/b23rho_w025_s0`, July, MadNIS off) against −7.6e-4 … +1.4e-3 here, but that predecessor
was the flattering pick of a five-arm scan whose collapse spanned 5.1e-4 … 2.5e-3, and this is one
unselected draw. Both sit inside that ensemble; an arm selected on its endpoint is not evidence about
endpoints. If you re-run WAVE F, expect the endpoint column to move by ~1e-3 and the collapse column
not to.

`neff_evolution.pdf` page 2 is page 1's bottom panel resolved in momentum: that panel integrates the
heating, page 2 shows where in `y` it sits and what the literature's momentum-averaged ansatz makes
of it. It needs a PAIR of Run C marches at identical physics differing only in `model.neutrino_fd` —
`neff_sm_final.sh`'s arms C (spectral) and B (ansatz), ten seeds each, because a one-seed gap of
0.1% could be the ansatz or the draw. `scripts/neff_spectra_drop.py` collects the two ensembles'
`plots_0/endpoint_spectra.npz` into `neff_spectra.npz` and hard-errors if the arms disagree on
anything but `neutrino_fd`.

Both arms report `f` on the same comoving grid without any rescaling on our part: `setpoint_vals`
evaluates at `y = z * particle.temperature`, and `temperature` is the *fixed* boundary `T0 = 1` for
`LearnedParticle` and `EquilibriumParticle` alike (the learned `T` lives in
`_temperature_per_condition`). Both the drop script and `check_spectra` re-assert that by requiring
`f_equilibrium` to be literally `1/(exp(y)+1)`.

Read the printed page-2 table by its two marked rows. `N_eff` agrees between the arms to 3e-5 — the
ansatz is safe for the observable — while the spectra part company by up to 1.1 percentage points in
the `nu_e` tail, which is the ratio panel. That contrast is page 2's claim, and it is the one a
momentum-averaged code cannot make about itself. The `lit` row is a sanity anchor, not a
like-for-like reference: Akita's `delta f/f` at `y = 5` is a no-QED number and these arms run
`qed_order=3`.

The two pages are different runs and do not share a QED order (page 1 is one laptop-budget
`qed_order=0` march, page 2 a ten-seed cluster pair at `qed_order=3` and shipped precision). Each
page's claim survives that — page 1 is a shape, page 2 a ratio between two arms that are
like-for-like with *each other* — but do not read an `N_eff` across them. `check_spectra` does
enforce that the two npz share the march window, the process set, and the species.

`neff_evolution.py` has no run script either, but for the opposite reason: one command is enough.
Neutrino decoupling is a full march from x = 0.01 to x ~ 148, and the figure is a shape, not a
precision claim, so it does not need production budget —

```
venv/bin/python run.py --config-name=neff_runC exp_type=neff seed=0 run_name=paper_ph \
    save_source=false evaluate=false plot=false training.iterations=400 \
    training.batchsize=300 collision.nsamples=128 \
    evaluation.march_npz_dir=paper evaluation.march_npz_name=neff_evolution
```

is 158 committed steps in ~8 min on one laptop GPU (0.6 GB; production's 2000x2000 is what OOMs
there, not the march). Only the MC budget is cut — `rtol` stays at the config's own 1e-4, which is
what makes the endpoint quotable: N_eff 3.034306 against the 3.0341(2) target, per-species
1.00957/1.00397 against the literature's 0.94%/0.43%.

That the cut is safe is measured, not assumed. The same march at production budget (`batchsize` 1000,
`collision.nsamples` 5000 — 39x the inner MC here) on three seeds reads N_eff 3.034506 / 3.034493 /
3.034478, a spread of 3e-5 about 3.034492 (scan38's `Y_nC`; `reproduce.sh` WAVE P is the same recipe
and read 3.034396 before quad-flux). The laptop command lands 1.9e-4 below that ensemble, inside the
2e-4 the target itself carries.

**Read one laptop march to ~3e-4, no better.** At `nsamples=128` that is the run-to-run floor:
scan38's `E_r10_s0` is this exact recipe at this exact seed on an A30 and reads 3.034606, 3.0e-4 from
the laptop's 3.034306, because GPU scalar arithmetic is not bit-exact across devices. The 1.9e-4 gap
to the production ensemble is therefore scatter, not a measured cost of the reduced budget — buying
39x the MC does not demonstrably move N_eff at all. The figure stays a laptop command; the cluster
ensemble is the cross-check, not the artefact.

**Do not cut `rtol` to 1e-3 to make it a 5-min run.** That is what the shipped npz used to do, and
runC's whole rtol dependence is EM-sector time truncation: at 1e-3 the march takes 57 steps instead
of 156, T_EM comes out ~1.5e-4 too low and `dN_eff = -12 dT_EM/T_EM` inflates the answer to 3.0357,
1.6e-3 off target. The two tolerances agree on the physics and disagree on the truncation.

The npz shipped before 2026-08-15 came from `e883461` (2026-07-28), two days before the EMParticle
partner-bug fix — `EMParticle.sample()` was a moment-level dummy that `bath.sample_phase_space` used
for the free incoming electron leg of neutrino-electron scattering, so that channel delivered ~18% of
its flux. It read N_eff 3.031967. Bisected on the same command, the fix alone is worth **+2.66e-3**
and moves runC from 2.4e-3 below the target to 2.5e-4 above it; the per-species heating moves
0.914%/0.358% → 0.961%/0.393%, i.e. toward the literature, not away.

`evaluation.march_npz_dir` is off in every neff config; set it (with
`evaluation.march_npz_name` when several arms share a directory) and the march writes its curves there,
see `experiments/neff/export.py`. The figure's own reference line is derived in-script from the initial
condition, so only the marched curves come from the run. `neff_table.tex` sits next to it and compares
N_eff limit by limit against the literature.

`neff_bsm.pdf` is one marched plane per run and its data is tens of cluster GPU-hours, so it is
not carried here — `neff_iia/README.md` says what it needs, where the current scan npz live, and why
`--prior` is mandatory once a directory holds more than one. The instantaneous-decoupling limit
(entropy degrees of freedom, no solver output) is not on the figure; it lives in
`scripts/neff_iia_reference.py`, which is also the target the `neff_iia_emonly` validation runs are
measured against — a marched point must sit ~0.9% above it, the post-decoupling neutrino heating that
limit drops.

The 1-D cut at fixed r had its own figure until 2026-08-16 (`neff_iia_mass.py`, in `668fa26`). It
carried the per-point truth band, the FD-ansatz comparison and that dashed reference; the plane
script reads none of those — it skips `neutrino_fd` and per-point runs by design — so recover it from
git rather than re-deriving it if that comparison is wanted again.

beans-produced npz carry `beans_git_sha` in their json `meta`, so a figure is only reproducible from
the tree at that sha. Two trees are in play as of 2026-08-16: the laptop figures (`equi_*`,
`beans_collision_*`, `neff_evolution`) were regenerated on `500cea7`, and `best_evolution.npz` is
`runs/reproduce/F_b23rho` on `aa1be63`, which is the tree the cluster array ran. That split is
cosmetic rather than a caveat — the whole `march_experiment.py` unification landed between `bc90ee0`
and `500cea7`, and re-running the neff command across it reproduced all 157 steps **bit-identically**,
arrays and endpoint alike. `best_baseline.npz` is the exception to the sha rule: it is the official
BEST solver's output (`best_baseline.py`, needs <https://github.com/best-hep/best> at `../best` or
`BEST_DIR=`) and is the reference the collision figure is measured against.

`coupling.npz` did not stamp a sha until 2026-08-16, so `best_evolution.npz`'s was recovered from the
sibling arms of its own sbatch array — all ten share a byte-identical `source.zip` and the neff arms
stamp `aa1be63-dirty` themselves. `experiments/best/plots.py::_plot_coupling` now writes it directly,
so the next WAVE F needs no such reconstruction.

The `equi_seeds/*.telemetry.npz` still carry no sha, and deliberately: they come from
`beans/telemetry.py`, which is generic solver code, and `git_sha` is an `experiments/` helper. They
are written by the same script and in the same pass as the `equi_*.mixture.npz` files, which do carry
one — read the tree off those.

`bbox_inches="tight"` is banned here — it sizes each page to its own labels. Scripts declare
`PAGE`/`MARGINS` and a `_save` helper instead. `best_evolution.py` takes `best_collision.py`'s
constants verbatim, so that pair is one rectangle set twice.

**Whichever dimension a group is included at, that dimension sets the type size** — not `FONTSIZE`
alone. Figures included at a common `\includegraphics` *width* are scaled by page-width, so declaring
one an inch wider renders its labels proportionally smaller than its neighbour's; figures included at
a common *height* are scaled by page-height instead, and then the widths are free. Decide which
before touching `PAGE`.

`neff_evolution.pdf` (both pages) and `neff_bsm.pdf` page 1 are the **one-row group**. They are
included at `width=0.24, 0.24, 0.49\textwidth` — widths *proportional to their own* (2.49 / 2.49 /
5.05 in), which is what makes the scale factor common and so the rendered type identical. They share
`FONTSIZE`, `AXES_H` and `PAD_V`; equal `AXES_H + PAD_V` is what puts the three axes boxes on one top
and one bottom line. Change one file's `AXES_H` and you must change the other's.

`AXES_H` is the axes height alone, and `PAD_V` (the type gutters) deliberately does NOT scale with
it: at fixed `FONTSIZE` the x-label and tick labels need the same inches whatever the axes does. So
taking `AXES_H` to 80% takes the page to 84%, not 80% — quote the axes number, not the page number,
when someone asks for a height change.

**Shrinking `AXES_H` breaks legends before it breaks anything else.** A key is sized in points, so it
claims a larger share of a shorter panel — `LEGEND_KW` is one shared, hard-trimmed style precisely so
that share is a single number, and `RHO_YLIM`/`G_YLIM` in `neff_evolution.py` are set by where the
key's lower edge lands, not by the curves. Re-check them after any `AXES_H` change, and re-check them
against the curve under the key's *x*-range, not the curve's global maximum. Their widths are deliberately different: `neff_evolution.py` compresses its x axis to
`AXES_W = 1.48` in because both its panels are one curve against one reference, while `neff_bsm.py`
keeps `BLOCK_W = 4.07` in because that page is a 2-D plane and narrowing it would drop cells rather
than white space.

Within that group the horizontal margins are **measured, in inches, not fractions**
(`GUTTER`, `YLABEL_IN`): each side gets the artist that lands in it plus ~0.02 in, so the gap between
two adjacent figures is their labels and nothing else. A fractional margin rescales the gutter with
the page, which is how narrowing a figure silently clips its y-label instead of its axes. Ink outside
the page is dropped without an error, so re-measure after any change:

```python
fig.get_tightbbox(fig.canvas.get_renderer())   # inches, artists only; all four slacks must be > 0
```

The gutters differ between the two files on purpose — `"1.000"` is a wider y tick than `"2.0"`, and
`neff_bsm.py`'s right side has to hold a colorbar's tick labels and axis label, which sit *outside*
`BLOCK_W`. Copying one file's `GUTTER` into the other reintroduces the white space this removed.
