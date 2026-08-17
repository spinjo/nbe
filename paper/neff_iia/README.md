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
| `neff_bsm.pdf` | one amortized (m_phi, r) march over the scan grid, e.g. `scan33.sh`'s `C_plane`. `runs/scan33/npz` is current; `runs/scan31/npz` is the previous generation and no longer has a full-window arm the script will take |

## The eval grid is a read-out knob, not a march cost

The figure draws one flat cell per evaluated point, so `evaluation.num_masses` / `num_r` set its
resolution — and they are decoupled from the flux strata (`model.bsm.mass_support`, what the march
was conditioned on) and from the pretrain gate (`evaluation.gate_points`). A denser picture is the
same march read at more points, not a new march.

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

## The drawn mass range is clipped to where the amortization is validated

`clip_mass` holds the figure to **m_φ ∈ [2, 20] MeV**, graded against the per-point Run C arms
(scan23 wave B; scan36 WAVE T adds 2.77 / 15.19 / 21.35 MeV on the current tree) and against
`scripts/neff_iia_reference.py`. Outside it the amortized surface fails in opposite directions —
above ~20 MeV it keeps an r-dependence that must die (per-point says +0.0001 between r = 2.01 and 2.7
at 30 MeV, this surface says +0.048, which pushed its r = 2.7 corner to 3.073, above beans' own SM
value 3.0437); below ~1.5 MeV it droops *under* the instantaneous-decoupling reference (the floor is set at 2 MeV, clear of it), which a
spectral march can never do. Inside the limits the r = 2.01 column matches per-point to ≤0.022 and
the 2.81 crossing lands at 10.92 MeV against 10.71. Pass `--mass-limit LO HI` to override.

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
