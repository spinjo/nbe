# `paper/`

The paper's figure scripts and their data. Each `*.py` reads only npz files in this directory and
writes one `*.pdf` here, so a figure rebuilds without the solver:

```bash
python paper/equilibrium.py
```

Every script also prints the numbers behind its figure — read that table, a bad run shows up there
and not in the picture. The commands that produce the npz are in [`../REPRODUCE.md`](../REPRODUCE.md).

| figure | script | data |
|---|---|---|
| `equilibrium.pdf` | `equilibrium.py` | `equi_<case>.mixture.npz`, `equi_seeds/`, `equi_seeds_long/` |
| `best_collision.pdf`, `best_collision.txt` | `best_collision.py` | `best_baseline*.npz`, `beans_collision_*.npz` |
| `best_evolution.pdf` | `best_evolution.py` | `best_evolution.npz` |
| `neff_evolution.pdf` | `neff_evolution.py` | `neff_evolution.npz`, `neff_spectra.npz` |
| `neff_bsm.pdf` | `neff_bsm.py` | `neff_iia/*.npz`, see that directory's README |
| `neff_table.tex` | — | hand-maintained; each cell's run is named in the header comment |

`best_baseline.py` produces the BEST reference the collision figure is measured against;
`equilibrium_runs.sh` and `collision_runs.sh` produce the two laptop figures' data end to end.

Two conventions to keep when editing a script. `bbox_inches="tight"` is banned — it sizes each page
to its own labels; scripts declare `PAGE`/`MARGINS` and a `_save` helper instead, with horizontal
gutters measured in inches rather than fractions. And `neff_evolution.pdf` (both pages) and
`neff_bsm.pdf` page 1 are set in one row, so they share `FONTSIZE`, `AXES_H` and `PAD_V`: change one
file's and change the other's.
