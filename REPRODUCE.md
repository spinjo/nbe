## Reproducing our results

This file lists the commands behind every figure in the paper. Run them from the repository root
with the venv active. Some figures fit one laptop GPU; the rest are cluster jobs, one GPU each, and
their data is shipped in `paper/` so the figures can be rebuilt without re-running the physics.
Each figure script reads one directory named after it (`paper/<figure>/`) and writes its pdf beside
it, so the data a figure needs is exactly the folder next to it.

### 1) Setup

```bash
git clone https://github.com/spinjo/beans
cd beans

python -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

The collision figure is measured against the official BEST solver, which it expects next to this
repository (or at `BEST_DIR`):

```bash
git clone https://github.com/best-hep/best ../best
```

Quick check that the environment works:

```bash
pytest tests/beans -s
python run.py -cn detbal training.iterations=100
```

We use hydra for config management; `config/` is the reference for the available options. An
override naming an undeclared key is silently dropped, so `--cfg job --resolve` is worth a look
before submitting anything expensive.

### 2) Overview

| figure | script | cost |
|---|---|---|
| `paper/equilibrium.pdf` | `paper/equilibrium.py` | laptop, ~40 min |
| `paper/best_collision.pdf` + `.txt` | `paper/best_collision.py` | laptop, ~25 min |
| `paper/best_evolution.pdf` | `paper/best_evolution.py` | 1 GPU-job, ~4 h |
| `paper/neff_evolution.pdf` | `paper/neff_evolution.py` | 10 GPU-jobs, ~4-5 h each |
| `paper/neff_bsm.pdf` | `paper/neff_bsm.py` | 10 GPU-jobs, ~2.4 h each |

Each script prints the numbers behind its figure and redraws it from the data shipped in `paper/`
without any of the runs below.

### 3) Equilibrium pretraining

The fitted `y^2 f` against the analytic BE/FD distribution, and natural gradient against a tuned
Adam. One script produces all three pages and draws the figure:

```bash
bash paper/equilibrium_runs.sh
```

~40 min on one laptop GPU. The runs are sequential on purpose: the printed ms/it columns are
wall-clock, so a shared GPU would corrupt them.

### 4) Collision integrals

The collision integral against BEST, for `phi phi -> phi phi` (the figure) and
`phi phi <-> phi phi phi` (`best_collision.txt` only):

```bash
bash paper/collision_runs.sh
```

~25 min on one laptop GPU. Each config is run twice, once sampling plainly and once through its own
trained MadNIS flow; that pair is the precision ladder the figure plots. The BEST reference alone,
which is the slow half, is `python paper/best_baseline.py [--process 2to3]`.

### 5) Cannibal evolution

The 2<->3 cannibal's number and energy density against the exact asymptote, one curve per coupling
from a single coupling-conditional network. This needs a full march at production budget (~4 h,
6.24 GB peak), which is what puts it on a cluster and not a laptop:

```bash
python run.py --config-name=best_2to3_rho seed=0 exp_name=best_evolution run_name=coupling \
    model.log_coupling_width=0.25 evolution.dlogx=14.1 evolution.dlogx_min=2.8
cp runs/best_evolution/coupling/plots_0/coupling.npz paper/best_evolution/
python paper/best_evolution.py
```

The prior width and the step floor move together: `dlogx`/`dlogx_min` scale by `10^-w` off
`best_2to2`'s 25/5, so `w = 0.25` gives 14.1/2.8.

### 6) Neutrino decoupling and N_eff

Page 1 is the EM sector's heating and the neutrinos' share of it; page 2 resolves that in momentum
against the literature's momentum-averaged ansatz. Both are the same ATAO-(V,0) march with flavour
oscillations on, five seeds:

```bash
for s in 0 1 2 3 4; do
  python run.py --config-name=neff_atao seed=$s exp_name=neff_osc run_name=D_osc_s$s \
      model.background.qed_order=3 \
      evaluation.march_npz_dir=runs/neff_osc/npz evaluation.march_npz_name=D_osc_s$s
done
python scripts/neff_evolution_drop.py runs/neff_osc --arm D_osc
```

Page 2 additionally needs the ansatz twin — identical physics, each species collapsed to a trainable
(T, mu) Fermi-Dirac — as a matched five-seed battery:

```bash
for s in 0 1 2 3 4; do
  python run.py --config-name=neff_atao_fd seed=$s exp_name=neff_osc_fd run_name=E_osceq_s$s \
      model.background.qed_order=3 \
      evaluation.march_npz_dir=runs/neff_osc_fd/npz evaluation.march_npz_name=E_osceq_s$s
done
python scripts/neff_spectra_drop.py runs/neff_osc --spectral D_osc \
    --ansatz E_osceq --ansatz-run runs/neff_osc_fd
python paper/neff_evolution.py
```

Leave plotting on in both batteries: page 2 reads `plots_0/endpoint_spectra.npz`, which the plotting
stage writes. Both drop scripts refuse to build a drop whose arms disagree on anything but the knob
under study, and both carry the seed ensemble into the npz, which is where the figure's `±` come
from.

A reduced-budget no-mixing march reproduces page 1's shape in ~8 min on a laptop GPU. It is a check
rather than the shipped file, since it has neither the mixing sector nor the MC budget (it does
carry the QED EoS: `neff_nomix` inherits the family's qed_order=4 since 2026-09-07, so this run
sits ~4.5e-5 above an archived one and `model.background.qed_order=3` recovers that):

```bash
python run.py --config-name=neff_nomix seed=0 exp_name=neff_check run_name=shape \
    evaluate=false plot=false training.iterations=400 training.batchsize=300 \
    collision.nsamples=128 evaluation.march_npz_dir=runs/neff_check/npz
```

Only the MC budget is cut; `rtol` stays at the config's 1e-4, which is what keeps the endpoint
quotable (`N_eff` 3.0343 against the 3.0341(2) no-mixing/no-QED target). Do not cut `rtol` to 1e-3
to make it faster — the march then takes 57 steps instead of 156, and the EM-sector time truncation
inflates `N_eff` by 1.6e-3.

### 7) The BSM plane

N_eff over the (m_phi, r) plane of scenario iia. One amortized march per seed, ten seeds, regridded
onto one fine evaluation grid:

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  python run.py --config-name=neff_iia_rho2d seed=$s exp_name=neff_bsm run_name=P_plane_s$s \
      training.batchsize=2000 collision.nsamples=2000 \
      evaluation.num_masses=39 evaluation.num_r=25 evaluation.gate_points=5 \
      picard.min_iters=15 picard.max_iters=60 picard.cap_commits=true \
      evaluation.march_npz_dir=runs/neff_bsm/npz evaluation.march_npz_name=P_plane_s$s
done
python scripts/neff_bsm_paper_drop.py runs/neff_bsm \
    --planes P_plane_s0 P_plane_s1 P_plane_s2 P_plane_s3 P_plane_s4 \
             P_plane_s5 P_plane_s6 P_plane_s7 P_plane_s8 P_plane_s9 \
    --num-masses 201 --num-r 101
python paper/neff_bsm.py --prior 0,0
```

The evaluation grid is a read-out knob, not a march cost: the regrid reads the same saved state at
more points, which is why the runs scan 39 x 25 and the figure draws 201 x 101. It reads
`states/state_run<N>.pt`, so keep that when copying results off a cluster.

The shipped drop is `paper/neff_bsm/`: `P_plane_s0..s9_fine.npz` are the ten regridded marches, page
1 drawing their mean and page 2 their seed spread, and `P_1d_r2p01/r2p35/r2p70.npz` are r-fixed
per-point chords (`--fixed`, copied through as-is) that are not drawn but back the printed
amortization-gap line. Three things to know before rebuilding it:

* `--prior <mass_support>,<r_support>` is not optional once the directory holds more than one arm.
  Two amortized marches can report the same (m_phi, r) and still be different estimators, so pooling
  them would turn an estimator difference into a fake seed spread. Every current run tags `0,0`.
* The regrid keeps only the finest grid in a group and drops the rest by name, so a directory mixing
  resolutions silently draws one arm — a seed-spread line reading `0.0000` for more than one arm
  means the drop is wrong.
* The figure is clipped to `m_phi in [1.08875, 20] MeV` (`--mass-limit` to override). The floor is
  the prior's own lowest anchored mass; the ceiling is real, above it the surface keeps an r-slope
  the per-point chords say must have died.
