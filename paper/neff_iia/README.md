# `paper/neff_iia/` — the BSM N_eff npz drop

Empty on purpose. This is the default `--npz-dir` of `paper/neff_iia_mass.py` and
`paper/neff_iia_plane.py`; both figures are one marched point (or one marched plane) per run, and a
full wave is tens of cluster GPU-hours, so the npz are not carried in the repo the way the rest of
`paper/`'s data is. Drop them here — or point `--npz-dir` at wherever they landed, which is what the
scan directories make easy:

```
venv/bin/python paper/neff_iia_mass.py  --npz-dir runs/scan23/npz
venv/bin/python paper/neff_iia_plane.py --npz-dir runs/scan33/npz --prior 9,0
```

Both scripts read every `neff_evolution`-format npz in the directory (`experiments/neff/export.py`;
a run writes them with `evaluation.march_npz_dir=<dir> evaluation.march_npz_name=<arm>`) and pick
what they need out of the `meta`. Short-window and incomplete arms are skipped with a printed reason,
so a mixed scan directory is safe to point at.

**`--prior` is not optional once a directory holds more than one.** It is
`<mass_support>,<r_support>`, and both scripts REFUSE to pool two priors: two amortized marches can
report the same (m_phi, r) and still be different estimators, so pooling them would turn an estimator
difference into a fake seed spread. `9,0` is the shipped production prior.

What each figure needs:

| figure | data |
|---|---|
| `neff_iia_mass.pdf` | `scan23.sh` wave B — 8 masses x 2 A' mass ratios x 2 seeds plus the SM anchor, each a full Run C (~63 GPU-h). `runs/scan23/npz` |
| `neff_iia_plane.pdf` | one amortized (m_phi, r) march over the scan grid, e.g. `scan33.sh`'s `C_plane`. `runs/scan33/npz` is current; `runs/scan31/npz` is the previous generation and no longer has a full-window arm the script will take |

This directory is deliberately outside `reproduce.sh`, which covers the paper's settled results; the
BSM direction is still moving and its data comes from whichever scan is current.
