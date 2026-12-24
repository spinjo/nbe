## Reproducing our results

This file lists the commands behind the results of our papers. Figure, table and equation numbers refer to

- **NBE1**: Neural Boltzmann Equations, [arXiv:2608.23022](https://arxiv.org/abs/2608.23022)
- **NBE2**: A universal Boltzmann solver for the early Universe, [arXiv:2612.37781](https://arxiv.org/abs/2612.37781)

Run all commands from the repository root, in bash. Runtimes are for one NVIDIA A30 GPU unless stated otherwise. Curves taken from the literature or from other codes are not covered, and neither are analytic curves (NBE1 Figure 5; NBE2 Figure 2 top left and Figure 8).

### 1) Setup environment

```bash
git clone https://github.com/spinjo/nbe
cd nbe
```

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

`requirements.txt` installs MadSpace, part of MadGraph7, from PyPI. Its Linux wheel includes the CUDA backend and needs the CUDA 12 version of cuBLAS, which `requirements.txt` adds because the default PyTorch wheels ship CUDA 13. The MadSpace wheels cover Linux (x86_64) and macOS (arm64) with Python 3.11 to 3.14.

Quickly test your environment with a few steps of the template experiment
```bash
python run.py -cn template evolution.logx_max=2.33
```

To contribute code, set up the pre-commit hooks with `pre-commit install`; `pre-commit` comes with `requirements.txt`. The hooks run `ruff check` and `ruff format` on every commit. To run ruff by hand, install it with `pip install ruff`.

Comments:

- Each run writes to `runs/<config>/<run_name>/`: the log `out_0.log`, the full config `config.yaml`, plots and `.npz` files in `plots_0/`, and the distribution functions at every time step in `states/`. Many experiments also write their main result to an `.npz` file directly in the run directory, e.g. `yields.npz`.
- `run_name` is random by default. The commands below only set it if a later command reads the run. A run does not start if its directory already exists.
- The files in `config/` contain the settings used in the papers, with one config per calculation. The commands below only override what differs between the runs of a figure or table. `config/march.yaml` holds the shared defaults for the time evolution.
- Some commands appear for several results, e.g. `python run.py -cn neff_precision`. These have to be run only once.
- Runs are not seeded by default. We use a single run with `seed=0`, or `seed=0`, `seed=1`, ... where several seeds are mentioned.
- `_cond` configs train one network conditioned on model parameters, i.e. they cover a parameter scan with a single run.
- The dark matter and leptogenesis configs select the distribution function with `model.variant`: `learned` is NBE_f (default), `eq_mu` is NBE_mu, and `eq_muT` is NBE_mu,T. Some NBE_mu runs use different time stepping settings than NBE_f.
- Runs use the GPU if there is one; use `gpus=0` to run on the CPU. CPU runs are fastest with a few threads, e.g. `OMP_NUM_THREADS=4`; the default of one thread per core can be several times slower.

### 2) Equilibrium distributions

These fits take seconds to minutes on a laptop GPU.

NBE1 Figure 2 left / NBE2 Figure 2 right: Learned distribution functions
```bash
python run.py -cn equilibrium
python run.py -cn equilibrium model.mass=1
python run.py -cn equilibrium model.statistics=fermi
python run.py -cn equilibrium model.statistics=fermi model.mass=1

# mixture components (NBE2 Figure 2 top right)
python run.py -cn equilibrium particle0.generator_kwargs.n_dist=10
```

NBE1 Figure 6 / NBE2 Figure 2 bottom left: Number of mixture components
```bash
python run.py -cn equilibrium training.iterations=300 particle0.generator_kwargs.n_dist=3
python run.py -cn equilibrium training.iterations=300 particle0.generator_kwargs.n_dist=5
python run.py -cn equilibrium training.iterations=300 particle0.generator_kwargs.n_dist=10
python run.py -cn equilibrium training.iterations=300 particle0.generator_kwargs.n_dist=50
# Repeat for the different masses and statistics like above
```

NBE1 Figure 2 right and Figure 7 / NBE2 Figure 5: Natural gradient vs Adam
```bash
python run.py -cn equilibrium training.iterations=110
python run.py -cn equilibrium training.iterations=110 training=gd training.lr=0.03 training.betas=[0.9,0.99]
python run.py -cn equilibrium training.iterations=10000 training=gd training.lr=0.03 training.betas=[0.9,0.99]
# Repeat with model.statistics=fermi
# Repeat for ten seeds
```

### 3) Scalar thermalisation

NBE1 Figure 3 left: Collision operator for 2->2, about one minute per run
```bash
python run.py -cn thermalisation_2to2_collision
python run.py -cn thermalisation_2to2_collision collision.madnis.enabled=true
```

NBE1 Figure 8: Collision operator for n->m
```bash
python run.py -cn thermalisation_side_collision bath.n_in=3 bath.n_out=2
python run.py -cn thermalisation_side_collision bath.n_in=3 bath.n_out=2 collision.madnis.enabled=true
# Repeat for 2->3, 4->2, 3->3, 2->4 and 5->5 by changing bath.n_in and bath.n_out
# 5->5 also needs collision.nsamples=2000 to save memory
```

NBE2 Figure 4: Collision operator with neural importance sampling and the backward channel, on a larger momentum range
```bash
python run.py -cn thermalisation_2to2_collision evaluation.collision_p_max=100
python run.py -cn thermalisation_2to2_collision evaluation.collision_p_max=100 collision.madnis.enabled=true
python run.py -cn thermalisation_2to2_collision evaluation.collision_p_max=100 collision.backward_test_momenta=true collision.backward_channel=true
python run.py -cn thermalisation_2to2_collision evaluation.collision_p_max=100 collision.backward_test_momenta=true collision.backward_channel=true collision.madnis.enabled=true collision.madnis.backward=true
# Repeat for 3->2, 2->3, 4->2, 3->3 and 2->4 with -cn thermalisation_side_collision bath.n_in=... bath.n_out=...
```

NBE1 Figure 3 right / NBE2 Figure 6: Coupling-conditional evolution, 1.4h
```bash
python run.py -cn thermalisation_2to3_cond
```

NBE1 Figure 10: Number and energy conservation in the natural gradient update, 0.4h to 0.9h per run
```bash
python run.py -cn thermalisation_2to2
python run.py -cn thermalisation_2to2 particle0.pin_energy=false
python run.py -cn thermalisation_2to2 particle0.pin_number=false
python run.py -cn thermalisation_2to2 particle0.pin_number=false particle0.pin_energy=false
# Repeat with -cn thermalisation_2to3
```

Comments:

- The collision operator runs save their curves as `.npz` files if `evaluation.collision_npz_dir` is set to a folder.
- If a collision operator run exceeds the GPU memory, reduce `collision.nsamples`. It only sets the chunk size of these runs, not the total number of samples.

### 4) Bimodal freeze-in

NBE2 Figure 7: Two runs per curve, one until the heavy scalar has decayed and one that continues with the light scalar alone; 46min in total per curve, 16GB of GPU memory
```bash
# quantum statistics
python run.py -cn bimodal run_name=quantum
python run.py -cn bimodal run_name=quantum_late model.phi2=none model.start_from=runs/bimodal/quantum evolution.logx_max=9.546813 evaluation.snapshot_x=[14000]

# Boltzmann statistics
python run.py -cn bimodal run_name=boltzmann model.mb_partners=true
python run.py -cn bimodal run_name=boltzmann_late model.mb_partners=true model.phi2=none model.start_from=runs/bimodal/boltzmann evolution.logx_max=9.546813 evaluation.snapshot_x=[14000]

# lower panels: contributions to the test momentum density
python -m experiments.bimodal.diagnostics runs/bimodal/test_momenta.npz runs/bimodal/quantum:13,220 runs/bimodal/quantum_late:14000
```

### 5) Neutrino decoupling

Each run prints its result as `Final: N_eff=...` in `out_0.log`.

NBE1 Eq. (17) and Eq. (69) / NBE2 Eq. (3.10): N_eff in the Standard Model for the three solver settings
```bash
python run.py -cn neff_precision  # 91min
python run.py -cn neff_default  # 18min
python run.py -cn neff_fast  # 4min, or 8min on a laptop CPU with gpus=0
```

NBE1 Figure 4 left and middle / NBE2 Figure 9: Learned distribution functions, and equilibrium distributions for the neutrinos (NBE_mu,T)
```bash
python run.py -cn neff_precision
python run.py -cn neff_precision particle@particle{0,1,2}=eq_muT particle{0,1,2}.num_quad=32
```

NBE1 Figure 4 right: Dark photon and scalar dark matter, conditioned on the scalar mass and the mass ratio, 2h
```bash
python run.py -cn neff_thermalscalar_cond
```

NBE1 Table 1: Individual contributions to N_eff, on top of N_eff=3 for instantaneous decoupling
```bash
# + neutrino-electron interactions, averaged over six seeds
python run.py -cn neff_precision model.mixing.sin2_th{12,13,23}=0 model.background.qed_order=0 model.background.thermal_mass=false particle@particle{0,1,2}=eq_muT particle{0,1,2}.num_quad=32
# + spectral distortions
python run.py -cn neff_precision model.mixing.sin2_th{12,13,23}=0 model.background.qed_order=0 model.background.thermal_mass=false
# + finite-temperature QED
python run.py -cn neff_precision model.mixing.sin2_th{12,13,23}=0
# + flavour oscillations
python run.py -cn neff_precision
```

NBE1 Tables 3, 5, 6 / NBE2 Tables 2 and 3: Solver uncertainty
```bash
# precision
python run.py -cn neff_precision
python run.py -cn neff_precision training.batchsize=8000
python run.py -cn neff_precision collision.nsamples=800
python run.py -cn neff_precision particle{0,1,2}.generator_kwargs.num_quad=64 electron_particle.num_quad=128 electron_particle.n_dist=2000 model.background.qed_num_quad_2d=64
python run.py -cn neff_precision evolution.logx_min=-5.298
python run.py -cn neff_precision evolution.dlogx_max=0.0125 evolution.dlogx_min=0.01
python run.py -cn neff_precision evolution.dlogx_min=0.01
python run.py -cn neff_precision evolution.error_norm.rtol=5e-7
python run.py -cn neff_precision evolution.error_norm.atol=5e-9
python run.py -cn neff_precision picard.min_iters=10

# default
python run.py -cn neff_default
python run.py -cn neff_default training.batchsize=2000
python run.py -cn neff_default collision.nsamples=800
python run.py -cn neff_default particle{0,1,2}.generator_kwargs.num_quad=64 electron_particle.num_quad=128 electron_particle.n_dist=2000 model.background.qed_num_quad_2d=64
python run.py -cn neff_default evolution.logx_min=-3.693
python run.py -cn neff_default evolution.dlogx_max=0.05 evolution.dlogx_min=0.05
python run.py -cn neff_default evolution.dlogx_min=0.03
python run.py -cn neff_default evolution.error_norm.rtol=5e-6
python run.py -cn neff_default evolution.error_norm.atol=5e-9
python run.py -cn neff_default picard.min_iters=10

# fast
python run.py -cn neff_fast
python run.py -cn neff_fast training.batchsize=400
python run.py -cn neff_fast collision.nsamples=2000
python run.py -cn neff_fast particle{0,1,2}.generator_kwargs.num_quad=32 electron_particle.num_quad=64 electron_particle.n_dist=2000 model.background.qed_num_quad_2d=32
python run.py -cn neff_fast evolution.logx_min=-3.193
python run.py -cn neff_fast evolution.dlogx_max=0.05 evolution.dlogx_min=0.05
python run.py -cn neff_fast evolution.error_norm.rtol=5e-4
python run.py -cn neff_fast picard.min_iters=10

# Repeat for ten seeds (first line of each block) or six seeds (all other lines)
```

NBE1 Table 4 / NBE2 Eq. (3.11) and Table 4: Experimental uncertainty
```bash
python run.py -cn neff_precision
python run.py -cn neff_precision model.mixing.sin2_th12=0.2893
python run.py -cn neff_precision model.mixing.sin2_th12=0.3295
python run.py -cn neff_precision model.mixing.sin2_th13=0.02070
python run.py -cn neff_precision model.mixing.sin2_th13=0.02420
python run.py -cn neff_precision model.mixing.dm2_21=7.236e-17
python run.py -cn neff_precision model.mixing.dm2_21=7.823e-17
python run.py -cn neff_precision model.mixing.inverted_ordering=true model.mixing.sin2_th13=0.02261 model.mixing.sin2_th23=0.555
```

NBE1 Eq. (68) / NBE2 Eq. (3.12): Inputs of Bennett et al. (2021)
```bash
python run.py -cn neff_bennett2020
python run.py -cn neff_bennett2020 model.mixing.sin2_th12=0.270
python run.py -cn neff_bennett2020 model.mixing.sin2_th12=0.366
```

Comments:

- Set `evaluation.march_npz_dir` to a folder to save the evolution of the temperatures, energy densities and N_eff as an `.npz` file.
- `save_madnis_trajectory=false` skips saving the normalising flows, which saves up to 0.25GB per run.
- In the solver tables, `dlogx_max`, `dlogx_min`, `rtol` and `atol` are combined into 'step size controller'. `neff_fast` uses a constant step size, so a single run varies the minimum and maximum step size together, and the absolute tolerance has no effect.
- The oscillation parameters are defined in `config/atao.yaml`, the other experimental inputs in `config/neff.yaml` and `experiments/neff/`.

### 6) Axion-like particles

NBE2 Figure 10: Conditioned on the coupling, 8min per run on average
```bash
# left: coupling to leptons
python run.py -cn alp_lepton_cond model.alp_coupling.channel=e
python run.py -cn alp_lepton_cond model.alp_coupling.channel=mu
python run.py -cn alp_lepton_cond model.alp_coupling.channel=tau

# right: Primakoff production for different initial temperatures
python run.py -cn alp_photon_cond model.alp_coupling.t_in_gev=0.1
python run.py -cn alp_photon_cond model.alp_coupling.t_in_gev=1
python run.py -cn alp_photon_cond model.alp_coupling.t_in_gev=10
python run.py -cn alp_photon_cond model.alp_coupling.t_in_gev=100
python run.py -cn alp_photon_cond model.alp_coupling.t_in_gev=1000
```

### 7) Low-scale reheating

NBE2 Figure 11: Conditioned on the reheating temperature, 2.3h per run on average
```bash
# left: without oscillations
python run.py -cn neff_reheating_cond
python run.py -cn neff_reheating_cond model.processes=electron  # no neutrino self-interactions

# right: with oscillations
python run.py -cn neff_reheating_atao_cond
```

### 8) Vanilla leptogenesis

NBE2 Figures 12 and 13: Vanishing and thermal initial abundance, 3min per run
```bash
# NBE_f
python run.py -cn vanilla_leptogenesis bath.K=0.1
python run.py -cn vanilla_leptogenesis bath.K=0.1 model.thermal_ic=true

# NBE_mu
python run.py -cn vanilla_leptogenesis bath.K=0.1 model.variant=eq_mu evolution.cfl_guard=null evolution.error_norm.rtol=1e-2
python run.py -cn vanilla_leptogenesis bath.K=0.1 model.variant=eq_mu evolution.cfl_guard=null evolution.error_norm.rtol=1e-2 model.thermal_ic=true

# Repeat for bath.K=10
```

NBE2 Figure 14: Conditioned on K, 49min per run
```bash
# NBE_f
python run.py -cn vanilla_leptogenesis_cond
python run.py -cn vanilla_leptogenesis_cond model.thermal_ic=true asymmetry.unit_power=0

# NBE_mu
python run.py -cn vanilla_leptogenesis_cond model.variant=eq_mu evolution.cfl_guard=null evolution.error_norm.rtol=1e-2
python run.py -cn vanilla_leptogenesis_cond model.variant=eq_mu evolution.cfl_guard=null evolution.error_norm.rtol=1e-2 model.thermal_ic=true asymmetry.unit_power=0
```

### 9) Sub-threshold annihilation

NBE2 Figure 15: 7min per unconditional run, 1.8h for the conditional run
```bash
python run.py -cn subthreshold model.r=0.90
# Repeat for model.r=0.91, 0.92, ..., 1.20

python run.py -cn subthreshold_cond
```

### 10) Co-SIMP dark matter

NBE2 Figure 16: 9min per run
```bash
python run.py -cn cosimp run_name=f
python run.py -cn cosimp run_name=muT model.variant=eq_muT
python run.py -cn cosimp run_name=mu model.variant=eq_mu

# right: distribution functions
python -m experiments.cosimp.export_spectra runs/cosimp/f runs/cosimp/muT runs/cosimp/mu runs/cosimp/spectra.npz
```

### 11) Semiproduction

NBE2 Figure 17: 5min per run
```bash
python run.py -cn semiproduction run_name=f
python run.py -cn semiproduction model.variant=eq_muT
python run.py -cn semiproduction model.variant=eq_mu
python run.py -cn semiproduction model.variant=eq_mu model.mb_partners=true

# right: distribution functions
python -m experiments.semiproduction.export_spectra runs/semiproduction/f runs/semiproduction/spectra.npz
```

NBE2 Figure 18: Conditioned on the dark matter mass and the transformation coupling, 34min
```bash
python run.py -cn semiproduction_cond
```

### 12) Coscattering

NBE2 Figure 19 left: Simplified treatment, 12min per run
```bash
SIMPLIFIED="model.x_end=400 model.g2=0.65 model.boson_channels=false model.top_channels=false model.annihilation=s_wave model.psi2_split=false"
python run.py -cn coscattering $SIMPLIFIED
python run.py -cn coscattering $SIMPLIFIED model.mb_partners=true
python run.py -cn coscattering $SIMPLIFIED model.variant=eq_mu evolution.error_norm.rtol=1e-2
```

NBE2 Figure 19 right and Figure 20: Full treatment, 76min per run
```bash
python run.py -cn coscattering run_name=f
python run.py -cn coscattering model.variant=eq_mu evolution.error_norm.rtol=1e-2
python run.py -cn coscattering run_name=mu_boltzmann model.variant=eq_mu evolution.error_norm.rtol=1e-2 model.mb_partners=true

# Figure 20 left: distribution functions
python -m experiments.coscattering.export_spectra runs/coscattering/f runs/coscattering/mu_boltzmann/yields.npz runs/coscattering/spectra.npz
```

NBE2 Figure 21: Conditioned on both masses and the mixing angle, 3.6h per run
```bash
python run.py -cn coscattering_cond
python run.py -cn coscattering_cond model.variant=eq_mu evolution.dlogx_min=0.001 model.mb_partners=true
```

### 13) Noble gases

NBE1 Figure 11: Relaxation of a two-component and a four-component mixture
```bash
python run.py -cn noble_gas gpus=0  # 4min on a laptop CPU
python run.py -cn noble_gas_mixture  # 3min on a laptop GPU
```

### 14) Solver diagnostics

These results use the output of the runs above.

- NBE2 Table 6: Steps, iterations, memory and runtime are in the logs.
- NBE2 Figure 22: The fitting error per step is in `plots_0/telemetry.npz`.
- NBE1 Figure 9 / NBE2 Figure 23: The gain from neural importance sampling is evaluated on the normalising flows, which each run saves in `states/` at about 100 time steps. NBE1 uses the runs `thermalisation_2to3` (left) and `neff_precision` (right). NBE2 uses `neff_precision`, `thermalisation_2to3_cond`, `neff_reheating_cond`, `coscattering` (simplified and full treatment, NBE_f), and `coscattering_cond` (NBE_f).
