# parked/

Modules that are complete and rot-guarded by tests, but that no shipped config can reach. They live
here rather than in `beans/` / `experiments/` so those packages contain only code a run can execute.

Not listed in `pyproject.toml`'s `packages.find`, so `parked` is importable from the repo root
(like `tests/`) but is not installed.

| module | what it is | what it needs to come back |
|---|---|---|
| `signed_particle.py` | `SignedLearnedParticle`: a signed off-diagonal flavour component sharing a frozen Gamma-mixture dictionary with its diagonal donor. | Only reachable through `mixing_march.py`. It is also the sole reason for five default-inert hooks on `AbstractParticle` (`weight_quantity`, `limits_step`, `number_floor`, `energy_floor`, `in_energy_budget`) and their wrappers in `beans/ode/stepper.py`; every default there is the pre-hook arithmetic bit-for-bit. |
| `mixing_march.py` | `NeffMixingSector`: marches all nine flavour components as one coupled sector, instead of the shipped adiabatic closure. | Framework hooks that were removed after it was parked. Its own module docstring lists them. The matrix-`kappa` branch in `beans/ode/schemes.py` is the entry point it needs; that branch is inert for a scalar kappa and is kept for this. |
| `stream_pools.py` | `Task` + the three CPU-thread / CUDA-stream pools the per-process collision loop used to run through. | Nothing: the loop is serial now and no `execute` call site survived. Kept because a bath with many independent processes (neff mixing) is the case that would want it. Its own docstring has the reinstatement steps. |
| `madnis_natgrad.py` | `FlowMirror` (a plain-torch mirror of a madspace `Flow`'s inverse pass) + `FlowScoreJacobian` + `MadnisNatgradTrainer`: MadNIS flow training by natural gradient. The shipped trainer is Adam-only. | The `CollisionTerm` / `FlowTrainer` / `config` surface its own docstring lists. The mirror exists because madspace's backward sums gradients over the batch, so per-sample scores are only reachable through a torch graph `vmap` can differentiate. |

Rot guards: `tests/beans/test_signed_particle.py`, `tests/experiments/test_neff_mixing_march_parked.py`,
`tests/beans/test_madnis_natgrad_parked.py` (the mirror's value contract against live madspace).
`stream_pools.py` has none — it is an archive, not a rot-guarded module.
