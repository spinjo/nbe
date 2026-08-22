# `paper/neff_iia/` — the BSM N_eff npz drop

Empty on purpose. This is the default `--npz-dir` of `paper/neff_bsm.py`; the figure is one
marched plane per run, and a full wave is tens of cluster GPU-hours, so the npz are not carried in
the repo the way the rest of `paper/`'s data is. Drop them here — or point `--npz-dir` at wherever
they landed, which is what the scan directories make easy:

```
venv/bin/python paper/neff_bsm.py --npz-dir runs/scan33/npz --prior 9,0
```

The script reads every `neff_evolution`-format npz in the directory (`experiments/neff/export.py`; a
run writes them with `evaluation.march_npz_dir=<dir> evaluation.march_npz_name=<arm>`) and picks what
it needs out of the `meta`. Short-window, incomplete, `neutrino_fd` and per-point arms are skipped, so
a mixed scan directory is safe to point at — but note that a per-point wave is then invisible to it,
see below.

**`--prior` is not optional once a directory holds more than one.** It is
`<mass_support>,<r_support>`, and the script REFUSES to pool two priors: two amortized marches can
report the same (m_phi, r) and still be different estimators, so pooling them would turn an estimator
difference into a fake seed spread. `9,0` is the shipped production prior.

What the figure needs:

| figure | data |
|---|---|
| `neff_bsm.pdf` | one amortized (m_phi, r) march over the scan grid, e.g. `scan38.sh`'s `P_plane_s0/s1/s2` or `scan_neff_bsm.sh`'s 10-seed extension, `P_plane_s0..s9`. `runs/scan38/npz` and `runs/scan_neff_bsm/npz` are current (prior tag `0,0`); `runs/scan33/npz` (`9,0`) is the previous generation and a DIFFERENT estimator — the ν→EM flux was a stratified MC ratio there, which is what `QUAD_FLUX_PLAN.md` replaced. The script refuses to pool them, correctly |

## The eval grid is a read-out knob, not a march cost

The figure draws one flat cell per evaluated point, so `evaluation.num_masses` / `num_r` set its
resolution — and they are decoupled from the flux strata (`model.bsm.mass_support`, what the march
was conditioned on) and from the pretrain gate (`evaluation.gate_points`). A denser picture is the
same march read at more points, not a new march.

**Building the drop: use `scripts/neff_bsm_paper_drop.py`, not the regrid by hand.** It reads each
arm's own frozen config for the overrides, `--verify`s every arm before writing anything, regrids all
the plane seeds to ONE grid and copies the r-fixed arms through at theirs, then refuses to leave a
drop that would mislead the figure:

```
venv/bin/python scripts/neff_bsm_paper_drop.py runs/scan38 \
    --planes P_plane_s0 P_plane_s1 P_plane_s2 --fixed P_1d_r2p70 \
    --num-masses 201 --num-r 101
cp runs/scan39/npz/P_1d_r2p01.npz runs/scan39/npz/P_1d_r2p35.npz paper/neff_iia/  # the other two r ends
venv/bin/python paper/neff_bsm.py --prior 0,0     # this directory is the default --npz-dir
```

The trap it closes is real and was hit on scan38: `on_one_grid` keeps only the **finest** grid in a
group and drops the rest by name, so a directory holding three baseline seeds at 39 × 25 plus one
`num_r=49` ablation arm draws the **ablation alone** — and the figure's seed-spread meter then prints
`0.0000`, which reads as agreement and is actually an empty measurement. Curated, the same three
seeds print `0.0026`. **If the seed-spread line says 0.0000 and you passed more than one arm, the
drop is wrong.**

The shipped `neff_bsm.pdf` uses that. `C_plane` marched on a 39 × 25 grid; the surface it draws
is `C_plane_fine.npz`, a **201 × 101** re-read of the same saved state, made with

```
venv/bin/python scripts/neff_iia_regrid.py runs/scan33/C_plane \
    --npz runs/scan33/npz/C_plane.npz --out runs/scan33/npz/C_plane_fine.npz \
    --num-masses 201 --num-r 101
```

That took 82 s on a laptop GPU against the run's own ~2 h. Both npz can sit in the same directory:
`on_one_grid` keeps the finer one and drops the coarser by name, out loud.

**Run `--verify` first on any state that old.** The script composes the config from *today's* tree
(the run's frozen `config.yaml` predates option renames and no longer loads), so `--verify` re-reads
at the run's own grid and diffs against the npz the run wrote. On `C_plane` that agreed to `5e-15`
across every eval-grid array, which is what licenses the finer one; `--drift` lists the config keys
that moved in between. One consequence to expect: a finer grid reaches closer to the prior bounds, so
the mass axis widened from 1.09–27.6 to 1.02–29.5 MeV. Same prior, more of it read.

## The drawn mass range is clipped to where an anchor validates it

`clip_mass` holds the figure to **m_phi in [1.08875, 20] MeV**. The two ends are set by different
arguments, and only the top one is a failure:

* the **floor is the prior's own lowest anchor**, not a failure boundary. The old floor of 2 MeV
  existed because the pre-quad-flux surface drooped *under* the instantaneous-decoupling reference,
  which a spectral march cannot do; this one sits +0.024..+0.032 above it with no droop, and at
  1.08875 MeV it matches the per-point chord to 0.002. The 201-point read-out reaches 1.017 MeV, but
  nothing measures the surface below 1.08875 — so the figure stops where the grading stops.
* the **ceiling stays at 20 MeV**, and scan39 WAVE N is why. The chord at 27.55454 MeV says the
  r-slope is dead (+0.0002 between r = 2.01 and 2.7, as a heavy A' that decouples long before the
  neutrinos demands); the surface says +0.003..+0.007 and its r-mean sits **+0.005 above the chord
  in all three seeds, same sign** — twice the 0.0026 seed spread, the largest error in the grade,
  and past ~28 MeV enough to carry the r = 2.7 corner over beans' own SM value 3.043789. At
  21.35 MeV the error is −0.003..−0.004, comparable to the seed spread, so 20 has room to spare.

Pass `--mass-limit LO HI` to override. The graders are `scripts/neff_iia_rslope.py` (pointed at a
directory holding scan38's and scan39's per-point chords — they share a tree AND a Picard policy,
which is the condition for pooling) and `paper/neff_bsm.py`'s own amortization-gap line, which now
reads −0.03 / −0.02 / −0.00 MeV at r = 2.01 / 2.355 / 2.7. That line is itself good to **±0.013 MeV**:
the r-fixed checks sit on 39 masses (0.96 MeV cells near the crossing) against the surface's 201.
Regridding all three off their states would sharpen it, and they must be regridded TOGETHER — a
finer grid on one alone makes `on_one_grid` drop the other two.

Note this figure plots **raw N_eff**. scan23 drew its money plot as `3.0434 + dN_eff` against the SM
arm at the same seed, which cancels the EM-truncation, finite-x0 and pretrain-basin systematics the
two arms share; nothing here does that, and the deleted `neff_iia_mass.py` was also where the
acceptance gates lived (SM anchor, monotonicity, r-ordering, never below the reference). This script
has no gates.

The companion 1-D figure, `paper/neff_iia_mass.py`, was deleted on 2026-08-16 (last in `668fa26`).
It read the per-point band (`scan23.sh` wave B, ~63 GPU-h), the FD-ansatz arms (`scan23_fd.sh`) and
the instantaneous-decoupling reference — three things the plane script skips by construction, so a
scan whose collect line still names it has to be recovered from git, not re-pointed.

This directory is deliberately outside `reproduce.sh`, which covers the paper's settled results; the
BSM direction is still moving and its data comes from whichever scan is current.

## Page 2: the seed-spread check

`neff_bsm.pdf` carries a second page, `draw_std` in `neff_bsm.py` -- the same grid, coloured by
`std(N_eff)` across seeds (white -> red, log scale, ranged off the data) instead of the mean. It is
read straight off the `meta["wall_s"]` each shipped `P_plane_s*_fine.npz` carries from its own
pre-regrid march: 8572-9024 s across the 10 seeds (mean 8720 s), i.e. **~2.4 GPU-h per seed** on
`cuda:0`, ~280 committed steps at the 975-point pre-regrid grid (the 201x101 regrid onto that saved
state is a separate, much cheaper read-out -- see above). `scan_neff_bsm.sh` is the recipe (scan38's
WAVE P, seed varied 0-9); ten full marches for ten seeds is what page 2 now costs -- there is no way
to shrink the seed spread it draws without another march, since MC/Picard noise WITHIN one march says
nothing about scatter BETWEEN marches. With 10 seeds, std(N_eff) over the grid runs
1.44e-4 .. 1.11e-3, so of `STD_LEVELS`' five dashed levels (1e-4, 2e-4, 5e-4, 1e-3, 1e-2) only 2e-4,
5e-4 and 1e-3 are ever crossed; 1e-4 and 1e-2 stay off the surface -- the grid's own range sits
entirely above 1e-4 and entirely below 1e-2, so neither level is ever reached.
