# `paper/`

Figure scripts and their data. Each `*.py` reads only npz files in this directory and writes one
`*.pdf` here; nothing in `tests/` imports them. Every figure prints the numbers behind it — read that
table, a bad run shows up there and not in the picture.

| figure | data |
|---|---|
| `equilibrium.pdf` | `bash paper/equilibrium_runs.sh` — local, ~5 min |
| `best_collision.pdf` + `best_collision.txt` | `bash paper/collision_runs.sh` — local, ~35 min (BEST's own solver + beans plain and MadNIS-sampled, 2→2 and 2→3) |
| `best_evolution.pdf` | copy `runs/<scan>/<run>/plots_0/coupling.npz` to `best_evolution.npz` |
| `neff_evolution.pdf` | a `neff_runC` march with `evaluation.march_npz_dir=paper` — local, ~5 min (see below) |
| `neff_iia_mass.pdf` | `sbatch scan23.sh`, then copy `runs/scan23/npz/` to `paper/neff_iia/` — cluster, ~63 GPU-h |
| `neff_table.tex` | none: hand-maintained, every cell's run named in its header comment |

Both run scripts regenerate their npz in place and delete the run directory afterwards. They can do
that because neither figure marches: `equilibrium_runs.sh` sets `logx_max == logx_min` and
`best_2to2_collision`/`best_2to3_collision` set `t_max: 0`, so both only pretrain and evaluate at
t = 0.

`best_collision.pdf` plots NBE at one budget in two sampling modes — plain, and the same budget drawn
through the trained MadNIS flow — so the pair is a precision ladder at fixed N. The MadNIS curves are
a separate run by construction: `best_2to2_collision`/`best_2to3_collision` set `t_max: 0`, and
`madnis_pretrain` lives inside `_march` past its `t_max <= t0` return, so those configs can only ever
sample through an identity flow. `collision_runs.sh` therefore produces them with
`scripts/madnis_sigma_driver.py`, which runs the same production path with the march stubbed out and
then calls the same `_eval_collision` + npz writer on the pretrained flow. `best_collision.py`
hard-errors if the two runs disagree on the physics or on `pretrain_rel_l2` — the accuracy columns
divide by the plain run's learned-f curve.

`best_collision.txt` is the console tables behind `best_collision.pdf`, plus a 2→3 block that has no
figure. Both quote the same precision meter, `sigma_bar` = ∫y²σ_C dy / ∫y²|C| dy: each series' own
MC error over its own rate, which every solver can report for every process. 2→3 has no
semi-analytical reference (`experiments/best/analytic.py` covers 2→2 only), so the 2→2 block's
remaining columns — `err/quoted` and the two pull columns — are what check that `sigma_bar` is an
honest error bar, and the NBE-vs-BEST pull line carries that check onto 2→3 without a reference.

`best_evolution.py` has no run script. It needs a coupling-conditional 2↔3 march to `t = 2e4` at
production budget — hours on a cluster — and the budget is the point: the figure claims the curves
reach the exact asymptote to ~1e-4, which laptop budget misses by ~1e-2. `--npz <path>` reads a run's
`coupling.npz` in place, without copying. The shipped one is `runs/scan19/b23rho_w025_s0`; see
`COUPLING_CONDITIONAL_PLAN.md`.

`neff_evolution.py` has no run script either, but for the opposite reason: one command is enough.
Neutrino decoupling is a full march from x = 0.01 to x ~ 148, and the figure is a shape, not a
precision claim, so it does not need production budget —

```
venv/bin/python run.py --config-name=neff_runC exp_type=neff seed=0 run_name=paper_ph \
    save_source=false evaluate=false plot=false training.iterations=400 \
    training.batchsize=300 collision.nsamples=128 evolution.error_norm.rtol=1e-3 \
    evaluation.march_npz_dir=paper evaluation.march_npz_name=neff_evolution
```

is 60 committed steps in ~4.5 min on one laptop GPU (1 GB; production's 2000x2000 is what OOMs there,
not the march). It lands on the production `runs/scan20/nC_base_s0` endpoint anyway: N_eff 3.031967 vs
3.031972, T_EM/T0 1.3992058 vs 1.3992076, per-species 1.00914/1.00358 vs 1.00891/1.00370 — the ~1e-4
per-species spread is the reduced-budget MC, and it is invisible at the panel's scale. Drop `rtol` to
1e-4 and raise the batch for the table's numbers, not for this figure.
`evaluation.march_npz_dir` is off in every neff config; set it (with
`evaluation.march_npz_name` when several arms share a directory) and the march writes its curves there,
see `experiments/neff/export.py`. The figure's own reference line is derived in-script from the initial
condition, so only the marched curves come from the run. `neff_table.tex` sits next to it and compares
N_eff limit by limit against the literature.

`neff_iia_mass.py` is one point per run, so it needs all of `scan23.sh`'s wave B: 8 masses × two A′
mass ratios × 2 seeds plus anchors, each a full Run C. `--npz-dir` reads them wherever they landed.
Its dashed reference is the instantaneous-decoupling limit, derived in-script from the entropy degrees
of freedom (the same closed form `scripts/neff_iia_reference.py` prints, and the target the
`neff_iia_emonly` validation runs are measured against); the marched points must sit ~0.9% above it,
which is the post-decoupling neutrino heating that limit drops.

beans-produced npz carry `beans_git_sha` in their json `meta`, so a figure is only reproducible from
the tree at that sha. `best_baseline.npz` is the exception: it is the official BEST solver's output
(`best_baseline.py`, needs <https://github.com/best-hep/best> at `../best` or `BEST_DIR=`) and is the
reference the collision figure is measured against.

`bbox_inches="tight"` is banned here — it sizes each page to its own labels. Scripts declare
`PAGE`/`MARGINS` and a `_save` helper instead; `best_evolution.py` repeats `best_collision.py`'s
constants so the two pages are identical rectangles side by side.
