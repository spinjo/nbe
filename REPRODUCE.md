## Reproducing our results

Section, figure, table and equation numbers refer to the paper,
[arXiv:2608.23022](https://arxiv.org/abs/2608.23022). Sections 2 to 4 below follow the results in
Section 5 of the paper, with the related appendix results folded in.

Run all commands from the repository root. Each `paper/<name>.py` draws `paper/<name>.pdf`, from the
data in `paper/<name>/` where it needs any. Each `paper/*_runs.sh` runs the trainings, copies their
outputs to `paper/`, deletes the run directories and draws the figure. The equilibrium fits and the
collision operator at t = 0 run in minutes on a laptop GPU. The time evolutions take hours and are
meant for a cluster. The commands pin `collision.reverse_sampling=false` (the config default is
true): the paper's runs draw their outer rows from the outer law and their inner events forward,
and the neutrino-decoupling configs have it off already. Wall times of the long runs on one A30 GPU:

| paper | config | runs |
|---|---|---|
| Figure 2 right | `best_2to3_rho` | 1 job, 2.4 h |
| Figure 7 | `best_2to2`, `best_2to3` | 8 jobs, ~0.9 h (2to2) and ~0.4 h (2to3) each |
| Table 1, Eq. (17) | `neff_precision` | 9 jobs, ~4 h (Fermi-Dirac row) to ~4.5 h |
| Figure 3 left, middle | `neff_precision` | `L3` of Table 1 + 1 job, ~4 h |
| Figure 3 right | `neff_thermalscalar_cond` | 1 job, 5.2 h |
| Table 3, Eq. (66) | `neff_precision` | 74 jobs, 4.5 h or longer each; 18 of them need a 40 GB GPU |
| Table 4, Eq. (68) | `neff_precision`, `neff_bennett2020` | 10 jobs, ~4.5 h each |
| Table 6, Eq. (69) | `neff_fast` | 74 jobs, ~0.7 h each (up to 1.3 h) |

### 1) Setup environment

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

`requirements.txt` builds MadSpace (Heimel et al. 2026) from the `improve-streams` branch of our
fork, with its CUDA backend and our changes to the CUDA handling; the PyPI `madspace` does not work
with this code. The build needs a C++20 compiler and the CUDA toolkit. To build only for the local
GPU, append `--config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=native` to its line in
`requirements.txt`.

The BEST baseline of Figure 2 left needs the BEST code (Yoon 2026) next to this repository, or at
`$BEST_DIR`
```bash
git clone https://github.com/best-hep/best ../best
pip install -r ../best/requirements.txt
```

Quick check
```bash
python run.py -cn detbal training.iterations=100
```

### 2) Equilibrium distributions (Section 5.1)

Figure 1 and Figure 6 left (Appendix D.2): equilibrium fits, natural gradient vs Adam over ten
seeds, and a long Adam training over ten seeds
```bash
bash paper/equilibrium_runs.sh
```

Figure 4 (Appendix D.1): truncated gamma mixture series for massless bosons, analytic
```bash
python paper/boson_ndist.py
```

Figure 5 (Appendix D.1): fits with different numbers of mixture components M
```bash
bash paper/equilibrium_ndist_runs.sh
```

Comments:

- `paper/equilibrium.pdf` holds Figure 1 left, Figure 1 right and Figure 6 left on three pages.

### 3) Thermalisation (Section 5.2)

Figure 2 left: collision operator at t = 0 from BEST, NBE and NBE+MadNIS, and the semi-analytic rate
```bash
bash paper/collision_runs.sh
```

Figure 2 right: one coupling-conditional training
```bash
python run.py -cn best_2to3_rho seed=0 exp_name=best_evolution run_name=coupling collision.reverse_sampling=false
mkdir -p paper/best_evolution
cp runs/best_evolution/coupling/plots_0/coupling.npz paper/best_evolution/best_evolution.npz
python paper/best_evolution.py
```

Figure 6 right (Appendix D.3): gain from neural importance sampling with MadNIS
```bash
python paper/best_madnis_run.py -cn best_2to3 seed=0 exp_name=best_madnis run_name=march evaluate=false \
    collision.reverse_sampling=false
python paper/best_madnis_eval.py runs/best_madnis/march
python paper/best_madnis.py
```

Figure 7 (Appendix D.4): conserved moments ψ = (1, E), (1), (E) and (), i.e. both, one or neither of
the number and energy pins, for `best_2to2` (left) and `best_2to3` (right)
```bash
OFF=collision.reverse_sampling=false
RUN="python run.py seed=0 exp_name=best_pins evaluate=false $OFF"
for p in 2to2 2to3; do
  $RUN -cn best_$p run_name=${p}_pin_NE particle0.pin_number=true particle0.pin_energy=true
  $RUN -cn best_$p run_name=${p}_pin_N particle0.pin_number=true particle0.pin_energy=false
  $RUN -cn best_$p run_name=${p}_pin_E particle0.pin_number=false particle0.pin_energy=true
  $RUN -cn best_$p run_name=${p}_pin_off particle0.pin_number=false particle0.pin_energy=false
done
python paper/best_pins.py --install
```

Comments:

- `best_madnis_run.py` is the `best_2to3` training, saving the MadNIS flow at every step;
  `best_madnis_eval.py` then compares plain and flow sampling along that training and needs a GPU.
- `best_pins.py --install` collects the run outputs into `paper/best_pins/`; without it the script
  redraws `paper/best_pins.pdf` from the stored data.

### 4) Neutrino decoupling (Section 5.3)

Each N_eff run prints its result as `Final: N_eff=...` in `runs/<exp_name>/<run_name>/out_0.log`.

Table 1 and Eq. (17): each row adds one effect to the one above, `L3` gives the central value of
Eq. (17); the first row, instantaneous decoupling, needs no run
```bash
# + nu-e interactions (Fermi-Dirac neutrinos), mean over six seeds
for s in 0 1 2 3 4 5; do
  python run.py -cn neff_precision seed=$s exp_name=neff_table run_name=L1_fd_s$s evaluate=false \
      model.mixing.sin2_th12=0 model.mixing.sin2_th13=0 model.mixing.sin2_th23=0 \
      model.background.qed_order=0 model.background.thermal_mass=false \
      particle@particle0=equilibrium_fd particle@particle1=equilibrium_fd \
      particle@particle2=equilibrium_fd
done
# + spectral distortions
python run.py -cn neff_precision seed=0 exp_name=neff_table run_name=L1s evaluate=false \
    model.mixing.sin2_th12=0 model.mixing.sin2_th13=0 model.mixing.sin2_th23=0 \
    model.background.qed_order=0 model.background.thermal_mass=false
# + finite-temperature QED
python run.py -cn neff_precision seed=0 exp_name=neff_table run_name=L2 evaluate=false \
    model.mixing.sin2_th12=0 model.mixing.sin2_th13=0 model.mixing.sin2_th23=0
# + flavour oscillations = Eq. (17)
python run.py -cn neff_precision seed=0 exp_name=neff_table run_name=L3 evaluate=false \
    evaluation.march_npz_dir=runs/neff_table/npz evaluation.march_npz_name=L3

grep -H "Final: N_eff" runs/neff_table/*/out_0.log
```

Figure 3 left and middle: the `L3` run above and its twin with Fermi-Dirac neutrinos
```bash
python run.py -cn neff_precision seed=0 exp_name=neff_table run_name=L3_fd evaluate=false \
    particle@particle0=equilibrium_fd particle@particle1=equilibrium_fd \
    particle@particle2=equilibrium_fd
python paper/neff_evolution_drop.py runs/neff_table L3
python paper/neff_spectra_drop.py runs/neff_table --spectral L3 --ansatz L3_fd
python paper/neff_evolution.py
```

Figure 3 right (Appendix C.3): one training conditioned on the new physics parameters (m_φ, r)
```bash
python run.py -cn neff_thermalscalar_cond seed=0 exp_name=neff_thermalscalar run_name=plane \
    evaluate=false evaluation.march_npz_dir=runs/neff_thermalscalar/npz \
    evaluation.march_npz_name=plane
python paper/neff_thermalscalar_drop.py runs/neff_thermalscalar plane
python paper/neff_thermalscalar.py
```

Table 3 and Eq. (66) (Appendix C.3): solver uncertainty, the defaults on 20 seeds, then the settings
of Table 5 refined in nine groups of 6 seeds
```bash
for s in $(seq 0 19); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=def_s$s evaluate=false; done
for s in $(seq 20 25); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=bs_s$s evaluate=false training.batchsize=8000; done
for s in $(seq 26 31); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=ns_s$s evaluate=false collision.nsamples=8000; done
for s in $(seq 32 37); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=q_s$s evaluate=false \
    particle0.generator_kwargs.num_quad=64 particle1.generator_kwargs.num_quad=64 particle2.generator_kwargs.num_quad=64 \
    electron_particle.num_quad=128 electron_particle.n_dist=2000 model.background.qed_num_quad_2d=64; done
for s in $(seq 38 43); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=x0_s$s evaluate=false evolution.logx_min=-6.908; done
for s in $(seq 44 49); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=ce_s$s evaluate=false evolution.dlogx_max=0.00625; done
for s in $(seq 50 55); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=fl_s$s evaluate=false evolution.dlogx_min=6.25e-4; done
for s in $(seq 56 61); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=rt_s$s evaluate=false evolution.error_norm.rtol=4e-7; done
for s in $(seq 62 67); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=at_s$s evaluate=false evolution.error_norm.atol=2.5e-9; done
for s in $(seq 68 73); do python run.py -cn neff_precision seed=$s exp_name=neff_solver run_name=pic_s$s evaluate=false picard.eta_plateau=0.0125 picard.max_iters=60; done

grep -H "Final: N_eff" runs/neff_solver/*/out_0.log
```

Table 4 (Appendix C.3): experimental uncertainty, each NuFIT-6.1 input at both ends of its 3σ band,
and the inverted ordering
```bash
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=th12_lo evaluate=false model.mixing.sin2_th12=0.2893
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=th12_hi evaluate=false model.mixing.sin2_th12=0.3295
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=th13_lo evaluate=false model.mixing.sin2_th13=0.02070
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=th13_hi evaluate=false model.mixing.sin2_th13=0.02420
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=dm21_lo evaluate=false model.mixing.dm2_21=7.236e-17
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=dm21_hi evaluate=false model.mixing.dm2_21=7.823e-17
python run.py -cn neff_precision seed=0 exp_name=neff_inputs run_name=IO evaluate=false \
    model.mixing.inverted_ordering=true model.mixing.sin2_th13=0.02261 model.mixing.sin2_th23=0.555
```

Eq. (68) (Appendix C.3): the inputs of Bennett et al. (2021), with sin2_th12 at both ends of its 3σ
band
```bash
python run.py -cn neff_bennett2020 seed=0 exp_name=neff_inputs run_name=B21 evaluate=false
python run.py -cn neff_bennett2020 seed=0 exp_name=neff_inputs run_name=B21_th12_lo evaluate=false model.mixing.sin2_th12=0.270
python run.py -cn neff_bennett2020 seed=0 exp_name=neff_inputs run_name=B21_th12_hi evaluate=false model.mixing.sin2_th12=0.366

grep -H "Final: N_eff" runs/neff_inputs/*/out_0.log
```

Table 6 and Eq. (69) (Appendix D.5): the study of Table 3 for the fast solver, with
`-cn neff_fast exp_name=neff_solver_fast` in every command of Table 3, except for three settings
```bash
for s in $(seq 20 25); do python run.py -cn neff_fast seed=$s exp_name=neff_solver_fast run_name=bs_s$s evaluate=false training.batchsize=1000; done
for s in $(seq 50 55); do python run.py -cn neff_fast seed=$s exp_name=neff_solver_fast run_name=fl_s$s evaluate=false evolution.dlogx_min=1.25e-3; done
for s in $(seq 56 61); do python run.py -cn neff_fast seed=$s exp_name=neff_solver_fast run_name=rt_s$s evaluate=false evolution.error_norm.rtol=1.5625e-6; done
```

Comments:

- m_e, G_F and m_Pl of Table 2 are set under `model` in `config/neff.yaml`, the other inputs of
  Table 2 in `experiments/neff/`. The NuFIT-6.1 inputs of Eq. (65) sit under `model.mixing` in
  `config/neff_atao.yaml`, which `neff_precision` and `neff_fast` inherit; `neff_bennett2020`
  replaces them with the inputs of Bennett et al. (2021) and truncates the QED equation of state at
  O(e^3).
- `neff_thermalscalar_drop.py` evaluates the trained network of the `plane` run on the finer grid
  drawn in Figure 3 right.
- Table 3: the `def` runs give Eq. (66) and the seed statistics row. `bs`, `ns`, `q`, `x0` and `pic`
  each give one row, and `ce`, `fl`, `rt` and `at` together give the step size controller row. `q`
  refines the four quadrature and truncation settings of Table 5 at once, `pic` both fixed-point
  settings. `bs`, `ns` and `rt` need a 40 GB GPU.
- Each row of Table 3 follows Eq. (67) after subtracting the mean shift c of the nine settings from
  every setting; the step size controller row also includes |c|, and all rows add in quadrature.
- Table 4: each row is the mean of its two shifts against `L3`, the ordering row the single `IO`
  shift. The totals of Tables 3 and 4 are the uncertainties of Eq. (17).
- Table 6 is built like Table 3, and Eq. (69) is the mean of the `def` runs of each study with the
  total of Table 6.
