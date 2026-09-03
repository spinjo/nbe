# `paper/neff_iia/`

The npz drop `paper/neff_bsm.py` reads by default. `../REPRODUCE.md` §7 has the commands that build
it.

* `P_plane_s0..s9_fine.npz` — ten amortized (m_phi, r) marches, regridded to one 201 x 101 grid.
  Page 1 draws their mean, page 2 their seed spread.
* `P_1d_r2p01/r2p35/r2p70.npz` — r-fixed per-point chords at their own grid. They are the
  independent check behind the printed amortization-gap line, and are not drawn.

`--prior <mass_support>,<r_support>` is not optional once a directory holds more than one: two
amortized marches can report the same (m_phi, r) and still be different estimators, so pooling them
would turn an estimator difference into a fake seed spread. Every current run tags `0,0`.

Two things worth knowing before rebuilding the drop. The regrid keeps only the finest grid in a
group and drops the rest by name, so a directory mixing grid resolutions silently draws one arm —
if the figure's seed-spread line reads `0.0000` and you passed more than one arm, the drop is wrong.
And the figure is clipped to `m_phi in [1.08875, 20] MeV` (`clip_mass`, `--mass-limit` to override):
the floor is the prior's own lowest anchored mass, while the ceiling is a real limit, above which
the surface keeps an r-slope the per-point chords say must have died.
