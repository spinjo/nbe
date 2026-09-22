# parked/

Modules that are complete and rot-guarded by tests, but that no shipped config can reach. They live
here rather than in `beans/` / `experiments/` so those packages contain only code a run can execute.

Not listed in `pyproject.toml`'s `packages.find`, so `parked` is importable from the repo root
(like `tests/`) but is not installed.

| module | what it is | what it needs to come back |
|---|---|---|
| `signed_particle.py` | `SignedLearnedParticle`: a signed off-diagonal flavour component sharing a frozen Gamma-mixture dictionary with its diagonal donor. | Only reachable through `mixing_march.py`. The five `AbstractParticle` hooks it overrides (`weight_quantity`, `limits_step`, `number_floor`, `energy_floor`, `in_energy_budget`) and the explicit-component-table moments in `beans/generator.py` have been removed from the live tree; its own docstring lists them. |
| `mixing_march.py` | `NeffMixingSector`: marches all nine flavour components as one coupled sector, instead of the shipped adiabatic closure. | Framework hooks that were removed after it was parked, now including the matrix-`kappa` branch of `beans/ode/schemes.py`. Its own module docstring lists all of them. |
| `stream_pools.py` | `Task` + the three CPU-thread / CUDA-stream pools the per-process collision loop used to run through. | Nothing: the loop is serial now and no `execute` call site survived. Kept because a bath with many independent processes (neff mixing) is the case that would want it. Its own docstring has the reinstatement steps. |
| `madnis_natgrad.py` | `FlowMirror` (a plain-torch mirror of a madspace `Flow`'s inverse pass) + `FlowScoreJacobian` + `MadnisNatgradTrainer`: MadNIS flow training by natural gradient. The shipped trainer is Adam-only. | The `CollisionTerm` / `FlowTrainer` / `config` surface its own docstring lists. The mirror exists because madspace's backward sums gradients over the batch, so per-sample scores are only reachable through a torch graph `vmap` can differentiate. |

## Retired configs

`neff_bsm_rho.yaml` -- the archived BSM plane: scenario iia amortized over (m_phi, r) on the
NO-MIXING leg at qed_order 3, the config every arm of the 10-plane `paper/neff_bsm/` drop ran
(scan38 WAVE P, `scan_neff_bsm.sh`). Superseded 2026-09-20 by `config/neff_bsm_cond.yaml`,
which moved the plane onto the ATAO mixing leg and the screening rung. Hydra cannot reach a config
here, so this is an archive, and there is no supported way to reproduce that drop from the live
tree; REPRODUCE.md section 7 builds its single-plane replacement from `neff_bsm_cond`. Too much has
moved underneath it: the leg (no-mixing -> ATAO), the rung, `qed_order`, `thermal_mass`, the
hardcoded gV/gA couplings (2026-09-16) and `training.batchsize`. Reading it tells you what the
shipped drop ran; rerunning it would need the tree of that date, which is what each run's own
`source.zip` is for.

Rot guards: `tests/beans/test_signed_particle.py`, `tests/experiments/test_neff_mixing_march_parked.py`,
`tests/beans/test_madnis_natgrad_parked.py` (the mirror's value contract against live madspace).
`stream_pools.py` has none — it is an archive, not a rot-guarded module.
