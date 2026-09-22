## Reproducing our results

The commands behind every figure and table in the paper, run from the repository root with the
venv active. The data of every figure is shipped in `paper/<figure>/`, so each figure script
redraws its pdf and prints the numbers behind it without any of the runs below.

### 1) Setup

```bash
git clone https://github.com/spinjo/beans
cd beans
python -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
git clone https://github.com/best-hep/best ../best   # the reference solver for section 4
```

Quick check:

```bash
pytest tests/beans -s
python run.py -cn detbal training.iterations=100
```

Configs live in `config/` (hydra). An override naming an undeclared key is silently dropped, so
check `--cfg job --resolve` before anything expensive.

### 2) Overview

| result | script | cost |
|---|---|---|
| `paper/equilibrium.pdf` | `paper/equilibrium.py` | laptop GPU, ~40 min |
| `paper/best_collision.pdf` + `.txt` | `paper/best_collision.py` | laptop GPU, ~25 min |
| `paper/best_evolution.pdf` | `paper/best_evolution.py` | 1 A30 job, ~2.5 h |
| `paper/neff_evolution.pdf` | `paper/neff_evolution.py` | 2 A30 jobs, ~0.5 h each |
| `paper/neff_bsm.pdf` | `paper/neff_bsm.py` | 1 A30 job, ~3-6 h |
| N_eff effects table | section 8 | 13 A30 jobs, ~3.5-4.5 h each |

Every result is one training (seed 0), except the table's FD row, a six-seed mean. On a SLURM
cluster, `nbe16.sh` submits all A30 jobs as one array and `NBE16_GRADE=1 bash nbe16.sh` prints the
table once they are back.

### 3) Equilibrium pretraining

```bash
bash paper/equilibrium_runs.sh
```

The runs are sequential on purpose: the printed ms/it columns are wall-clock.

### 4) Collision integrals

The collision integral against BEST, for `phi phi -> phi phi` (the figure) and
`phi phi <-> phi phi phi` (`best_collision.txt`), each sampled plainly and through its trained
MadNIS flow:

```bash
bash paper/collision_runs.sh
```

### 5) Cannibal evolution

The 2<->3 cannibal against the exact asymptote, one curve per coupling from one
coupling-conditional network:

```bash
python run.py --config-name=best_2to3_rho seed=0 exp_name=best_evolution run_name=coupling \
    model.log_coupling_width=0.25 evolution.dlogx=14.1 evolution.dlogx_min=2.8
cp runs/best_evolution/coupling/plots_0/coupling.npz paper/best_evolution/best_evolution.npz
python paper/best_evolution.py
```

`dlogx`/`dlogx_min` scale by `10^-w` off `best_2to2`'s 25/5, so the prior width `w = 0.25` gives
14.1/2.8.

### 6) Neutrino decoupling

Page 1 is one ATAO-(V,0) march with flavour oscillations; page 2 compares its spectra with the
twin that collapses each species to a (T, mu) Fermi-Dirac:

```bash
python run.py --config-name=neff_atao seed=0 exp_name=neff_osc run_name=D_osc_s0 \
    model.background.qed_order=3 \
    evaluation.march_npz_dir=runs/neff_osc/npz evaluation.march_npz_name=D_osc_s0
python run.py --config-name=neff_atao_fd seed=0 exp_name=neff_osc run_name=E_osceq_s0 \
    model.background.qed_order=3 \
    evaluation.march_npz_dir=runs/neff_osc/npz evaluation.march_npz_name=E_osceq_s0
python scripts/neff_evolution_drop.py runs/neff_osc --arm D_osc
python scripts/neff_spectra_drop.py runs/neff_osc --spectral D_osc --ansatz E_osceq
python paper/neff_evolution.py
```

Keep plotting on: page 2 reads each run's `plots_0/endpoint_spectra.npz`.

### 7) The BSM plane

N_eff over the (m_phi, r) plane of scenario iia, m_phi in [1, 20] MeV and r in [2.01, 2.7], from
one amortized march, re-read on a 201 x 101 grid from its saved state (`states/`; keep it when
copying results off a cluster):

```bash
python run.py --config-name=neff_bsm_cond seed=0 run_name=P_plane_s0 \
    evaluation.march_npz_dir=runs/neff_bsm_cond/npz evaluation.march_npz_name=P_plane_s0
git rm -q paper/neff_bsm/*.npz    # the drop refuses to write next to files it did not produce
python scripts/neff_bsm_paper_drop.py runs/neff_bsm_cond --plane P_plane_s0 \
    --num-masses 201 --num-r 101
python paper/neff_bsm.py
```

The plane's error is its amortization gap, not a seed spread: against per-point marches with the
same physics and settings (`neff_bsm`, e.g. `model.bsm.m_phi=10 model.bsm.r=2.01`) it is off by up
to ~1.5e-3 in N_eff, while seeds scatter by 2-4e-4.

### 8) The N_eff effects table

Each row adds one effect to `neff_precision`, the paper's configuration, by switching the later ones
off: the FD (T, mu) ansatz without QED (six seeds), the full spectrum, finite-temperature QED,
flavour oscillations. Three more runs split the QED step by order, and one uses Bennett et al.'s
inputs:

```bash
NULL="model.mixing.sin2_th12=0 model.mixing.sin2_th13=0 model.mixing.sin2_th23=0"
NOTM="model.background.thermal_mass=false"
FD="model.neutrino_fd=true training.pin_tol=1.0e-8"
Q="model.background.qed_order"
run() { python run.py --config-name=$1 seed=$2 exp_name=neff_table run_name=$3 evaluate=false \
          evaluation.march_npz_dir=runs/neff_table/npz evaluation.march_npz_name=$3 "${@:4}"; }
for s in 0 1 2 3 4 5; do run neff_precision $s L1_fd_s$s $NULL $FD $Q=0 $NOTM; done  # nu-e int.
run neff_precision 0 L1s   $NULL $Q=0 $NOTM                                     # + spectrum
run neff_precision 0 L2    $NULL                                                # + finite-T QED
run neff_precision 0 L3                                                         # + oscillations
run neff_precision 0 q2    $NULL $Q=2 $NOTM                                     # QED: O(e^2)
run neff_precision 0 q3    $NULL $Q=3 $NOTM                                     #      O(e^3)
run neff_precision 0 q3_tm $NULL $Q=3                                           #      thermal mass
run neff_bennett2020 0 B21
```

Each run prints its N_eff. The QED split reads `q2 - L1s`, `q3 - q2`, `q3_tm - q3` and `L2 - q3_tm`.
