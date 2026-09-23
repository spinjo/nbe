## Reproducing our results

Run every command from the repository root with the venv active. Each N_eff run prints its result
as `Final: N_eff=...` in `runs/<exp_name>/<run_name>/out_0.log`, so a whole study is collected with
one `grep`. The data behind each figure ships in `paper/`, and `python paper/<figure>.py` redraws
it without any of the runs below.

### 1) Setup environment

```bash
git clone https://github.com/spinjo/beans
cd beans
```

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

Only the collision figure needs the BEST reference solver (Yoon 2026). Put it next to this
repository, or point `BEST_DIR` at it:

```bash
git clone https://github.com/best-hep/best ../best
pip install -r ../best/requirements.txt
```

Quick checks, both take under a minute:

```bash
pytest tests
python run.py -cn detbal training.iterations=100
```

Configs live in `config/` and are managed by hydra; any key can be overridden from the command line.
Hydra silently drops an override of an undeclared key, so check the composed config with
`--cfg job` before an expensive run. The main configs:

- `phi4_1`: a single scalar species, used for equilibrium pretraining
- `best_2to2_collision`, `best_2to3_collision`, `best_2to3_rho`: the BEST benchmark, as collision
  integrals and as a coupling-conditional evolution
- `neff_precision`: the N_eff calculation of Eq. (17), about 4 h on an A30. `neff_fast` is the
  cheaper setting of App. D.3 (about 1 h), and `neff_rapid` a ~1e-4 setting for quick tests
- `neff_bennett2020`: `neff_precision` with the inputs of Bennett et al. (2021)
- `neff_bsm_cond`: the dark-photon model of Escudero et al., amortized over the (m_phi, r) plane

### 2) Overview

| paper | config | runs |
|---|---|---|
| Fig. 1 | `phi4_1` | laptop GPU, ~40 min in total |
| Fig. 2 left | `best_2to2_collision`, `best_2to3_collision` | laptop GPU, ~25 min in total |
| Fig. 2 right | `best_2to3_rho` | 1 A30 job, ~2.5 h |
| Eq. (17), Table 1 | `neff_precision` | 13 A30 jobs, ~4 h each |
| Eq. (73), Tables 3, 5, 6 | `neff_precision` | 74 jobs, ~4 h each |
| Eq. (76), Tables 5, 6 | `neff_fast` | 74 A30 jobs, ~1 h each |
| Table 4, Eq. (75) | `neff_precision`, `neff_bennett2020` | 10 A30 jobs, ~4 h each |
| Fig. 3 left, middle | `neff_atao` | 2 A30 jobs, ~0.5 h each |
| Fig. 3 right | `neff_bsm_cond` | 1 A30 job, ~7 h |

The N_eff sections below share one helper. It skips the evaluation walk, which the N_eff result
does not need:

```bash
run() { python run.py --config-name=$1 seed=$2 exp_name=$EXP run_name=$3 evaluate=false "${@:4}"; }
```

### 3) Equilibrium distributions (Fig. 1)

Four fits to Bose-Einstein and Fermi-Dirac distributions, then natural gradient against Adam over
ten seeds, all on `phi4_1`:

```bash
bash paper/equilibrium_runs.sh
```

The runs are sequential on purpose because the printed ms/it columns are wall-clock times.

### 4) Thermalisation (Fig. 2)

The collision operator for `phi phi -> phi phi` (the figure) and `phi phi <-> phi phi phi`
(`paper/best_collision.txt`), computed with BEST and with beans, each sampled plainly and through a
trained MadNIS flow:

```bash
bash paper/collision_runs.sh
```

The 2<->3 thermalization, one curve per coupling from one coupling-conditional network. It should
approach n/n0 = 0.900272:

```bash
python run.py --config-name=best_2to3_rho seed=0 exp_name=best_evolution run_name=coupling \
    model.log_coupling_width=0.25 evolution.dlogx=14.1 evolution.dlogx_min=2.8
```

`dlogx` and `dlogx_min` are `best_2to2`'s 25 and 5 scaled by `10^-w`, so the prior width `w = 0.25`
gives 14.1 and 2.8.

### 5) N_eff precision calculation (Eq. 17, Table 1)

The main result is one `neff_precision` run:

```bash
EXP=neff_table
run neff_precision 0 L3        # N_eff = 3.04392
```

Table 1 adds one effect per row by switching the later ones off. The FD row keeps a (T, mu)
Fermi-Dirac shape for the neutrinos and averages six seeds. Three more runs split the QED step by
order, as quoted in App. C.3:

```bash
NULL="model.mixing.sin2_th12=0 model.mixing.sin2_th13=0 model.mixing.sin2_th23=0"
NOTM="model.background.thermal_mass=false"
FD="model.neutrino_fd=true training.pin_tol=1.0e-8"
Q="model.background.qed_order"
for s in 0 1 2 3 4 5; do run neff_precision $s L1_fd_s$s $NULL $FD $Q=0 $NOTM; done  # 3.03414
run neff_precision 0 L1s   $NULL $Q=0 $NOTM     # + spectral distortions       3.03407
run neff_precision 0 L2    $NULL                # + finite-temperature QED     3.04336
run neff_precision 0 q2    $NULL $Q=2 $NOTM     # QED at O(e^2)
run neff_precision 0 q3    $NULL $Q=3 $NOTM     # + O(e^3)
run neff_precision 0 q3_tm $NULL $Q=3           # + electron thermal mass
grep -H "Final: N_eff" runs/neff_table/*/out_0.log
```

The last row of Table 1 is `L3`. The QED split reads `q2 - L1s` (O(e^2)), `q3 - q2` (O(e^3)),
`L2 - q3_tm` (O(e^4) + O(e^5)) and `q3_tm - q3` (thermal mass).

### 6) Solver uncertainty (Eq. 73, Tables 3, 5, 6; Eq. 76)

The solver study reruns the default configuration on n = 20 seeds (Eq. 73). It then refines one
setting at a time on m = 6 seeds each, following Table 5:

```bash
nq() { echo particle{0,1,2}.generator_kwargs.num_quad=$1; }
declare -A ROW=(
  [bs]="training.batchsize=8000"                                  # MC sampling (batch size)
  [ns]="collision.nsamples=8000"                                  # MC sampling (collision integral)
  [q]="$(nq 64) electron_particle.num_quad=128 electron_particle.n_dist=2000
       model.background.qed_num_quad_2d=64"                       # moment quadrature
  [x0]="evolution.logx_min=-6.908"                                # evolution starting point
  [ce]="evolution.dlogx_max=0.00625"                              # step size controller ...
  [fl]="evolution.dlogx_min=6.25e-4"
  [rt]="evolution.error_norm.rtol=4e-7"
  [at]="evolution.error_norm.atol=2.5e-9"
  [pic]="picard.eta_plateau=0.0125 picard.max_iters=60"          # fixed-point convergence
)
study() {
  for s in $(seq 0 19); do run $1 $s def_s$s; done
  s=20
  for r in bs ns q x0 ce fl rt at pic; do
    for k in 1 2 3 4 5 6; do run $1 $s ${r}_s$s ${ROW[$r]}; s=$((s + 1)); done
  done
}
EXP=neff_solver study neff_precision
```

The `bs`, `ns` and `rt` rows need a GPU with at least 40 GB. For each row i, Eq. (74) compares the
row mean with the mean of the `def` runs. Seed statistics is `sd(def) / sqrt(20)`. The step size
controller line combines `ce`, `fl`, `rt` and `at` in quadrature, and all lines together give the
2.0e-6 total.

App. D.3 repeats the study for `neff_fast`, whose defaults differ in three settings (the `fast`
column of Table 5):

```bash
ROW[bs]="training.batchsize=1000"
ROW[fl]="evolution.dlogx_min=1.25e-3"
ROW[rt]="evolution.error_norm.rtol=1.5625e-6"
EXP=neff_solver_fast study neff_fast
```

Its N_eff = 3.043915 +- 1.0e-5 should cover the precision result of Eq. (76).

### 7) Experimental uncertainty (Table 4, Eq. 75)

Each NuFIT-6.1 input (no-SK table) is moved to both ends of its 3 sigma range, one seed each. The
line in Table 4 is the mean of the two shifts against `L3` from section 5. The mass ordering is a
single run with NuFIT's inverted-ordering row:

```bash
EXP=neff_inputs
M=model.mixing
run neff_precision 0 th12_lo $M.sin2_th12=0.2893
run neff_precision 0 th12_hi $M.sin2_th12=0.3295
run neff_precision 0 th13_lo $M.sin2_th13=0.02070
run neff_precision 0 th13_hi $M.sin2_th13=0.02420
run neff_precision 0 dm21_lo $M.dm2_21=7.236e-17    # MeV^2
run neff_precision 0 dm21_hi $M.dm2_21=7.823e-17
run neff_precision 0 IO $M.inverted_ordering=true $M.sin2_th13=0.02261 $M.sin2_th23=0.555
```

Eq. (75) repeats the calculation with the inputs of Bennett et al. Its experimental uncertainty
comes from their sin2_th12 = 0.318 +- 0.016 at 3 sigma:

```bash
run neff_bennett2020 0 B21                          # N_eff = 3.04390
run neff_bennett2020 0 B21_th12_lo $M.sin2_th12=0.270
run neff_bennett2020 0 B21_th12_hi $M.sin2_th12=0.366
```

### 8) Neutrino decoupling and new physics (Fig. 3)

The left and middle panels come from one march with flavour oscillations and its twin with (T, mu)
Fermi-Dirac neutrinos. Both keep plotting on, because the middle panel reads their endpoint spectra:

```bash
FD="model.neutrino_fd=true training.pin_tol=1.0e-8"
python run.py --config-name=neff_atao seed=0 exp_name=neff_osc run_name=D_osc_s0 \
    model.background.qed_order=3 \
    evaluation.march_npz_dir=runs/neff_osc/npz evaluation.march_npz_name=D_osc_s0
python run.py --config-name=neff_atao seed=0 exp_name=neff_osc run_name=E_osceq_s0 \
    model.background.qed_order=3 $FD \
    evaluation.march_npz_dir=runs/neff_osc/npz evaluation.march_npz_name=E_osceq_s0
python paper/neff_evolution_drop.py runs/neff_osc --arm D_osc
python paper/neff_spectra_drop.py runs/neff_osc --spectral D_osc --ansatz E_osceq
```

The right panel is one amortized march over m_phi in [1, 20] MeV and r in [2.01, 2.7]. The drop
re-reads it on a 201 x 101 grid from its saved `states/`:

```bash
python run.py --config-name=neff_bsm_cond seed=0 run_name=P_plane_s0 \
    evaluation.march_npz_dir=runs/neff_bsm_cond/npz evaluation.march_npz_name=P_plane_s0
rm paper/neff_bsm/*.npz    # the drop refuses to write next to files it did not produce
python paper/neff_bsm_drop.py runs/neff_bsm_cond --plane P_plane_s0
```
