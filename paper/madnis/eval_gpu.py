"""<name>.npz for madnis.py: the MC error of each species' collision step term along one march per
experiment, plain vs the flows the march had at x (a run with save_madnis_trajectory=true).

At every step with saved flows, the run's f and flows are restored and both arms draw the step term
through the march's own stepper (ODEStepper.draw_test_momenta / step_term) on the same test momenta
and conditions, at the run's nsamples split uniformly over the processes, plain with the flows
switched off. Per arm, repeat, species and process var_proc = N_p sum_y (w std)^2, the variance per
sample the bath allocates by, so independent of the split (NaN: no such process); scale = sum_y |w
step_term| (does not cancel), w the rows' 1/density, std the step term's MC std per row. x is the
march clock, for coscattering m/T (in the box at its central m), for SM N_eff m_e/T with the
photons' T; for reheating the clock a m_e. Needs a GPU, ~3 h on an A30, most of it SM N_eff.
Usage: eval_gpu.py [name ...] (default: all).
"""

import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from run import EXPERIMENTS  # noqa: E402

ARMS = ("plain", "flow")
BATCH = 200  # test momenta per draw
REPEATS = 2
SEED = 0
RUNS = {  # name: run dir with save_madnis_trajectory=true
    "neff_precision": "runs/reproduce1/neff_precision",
    "coscattering_simplified_f": "runs/reproduce1/coscattering_simplified_f",
    "coscattering_f": "runs/reproduce1/coscattering_f",
    "thermalisation_2to3_cond": "runs/reproduce1/thermalisation_2to3_cond",
    "neff_reheating_cond": "runs/reproduce1/neff_reheating_cond",
    "coscattering_cond_f": "runs/reproduce1/coscattering_cond_f",
}
OUT = "paper/madnis"


def build(run_dir):
    """The run's experiment at its last state, with the march's stepper, on the GPU."""
    exp_type = OmegaConf.load(os.path.join(run_dir, "config.yaml")).exp_type
    overrides = {
        "save_madnis_trajectory": False,  # nothing recorded here
        "collision.madnis.pretrain.enabled": False,  # every step's flows come from the run
        "gpus": -1,
    }
    exp = EXPERIMENTS[exp_type].from_run(run_dir, overrides)
    exp.telemetry = None  # no step recorder
    exp._init_optimizer()
    exp._build_stepper()
    return exp


def prepare(stepper, logx, cond):
    """Every species at logx and these condition rows, as ODEStepper._assemble before its draws."""
    for prt in stepper.all_particles:
        prt.set_logx(logx)
        prt.prepare(cond)


def evaluate(name):
    run_dir = RUNS[name]
    exp = build(run_dir)
    stepper, bath = exp.stepper, exp.bath
    snaps, flow_snaps = exp.trajectory.params.snaps, exp.trajectory.flows.snaps
    steps = sorted(flow_snaps)
    species = [
        j
        for j, ip in enumerate(stepper.ips)
        if ip is not None and bath.process_list_by_particle[ip]
    ]
    nsamples, accumulate = stepper.nsamples, stepper.accumulate_nsamples

    def restore(logx):
        exp._state_modules().load_state_dict(snaps[min(snaps, key=lambda s: abs(s - logx))])
        prepare(stepper, logx, stepper.sample_condition(BATCH))
        bath.madnis.build(exp.device)
        bath.madnis.load_state_dict(flow_snaps[logx])
        bath._shares, bath._backward_alpha = {}, {}  # the allocation from uniform

    def use(arm):
        bath.madnis.enabled = arm == "flow"  # no lazy rebuild in the plain arm
        for proc in bath.process_list:
            proc.madnis = flows[id(proc)] if arm == "flow" else None

    procs = [bath.process_list_by_particle[stepper.ips[j]] for j in species]
    scale = np.zeros((len(steps), len(ARMS), REPEATS, len(species)))
    var_proc = np.full(scale.shape + (max(map(len, procs)),), np.nan)
    t_em = np.ones(len(steps))  # a T of the photons
    for i, logx in enumerate(steps):
        restore(logx)
        if exp.cfg.exp_type == "neff_atao":
            t_em[i] = exp.electron.get_temperature()[0].item() / exp.electron.temperature
        flows = {id(proc): proc.madnis for proc in bath.process_list}
        for r in range(REPEATS):
            torch.manual_seed(SEED + r)
            prepare(stepper, logx, stepper.sample_condition(BATCH))
            for k, j in enumerate(species):
                y, rows = stepper.draw_test_momenta(j)
                y = y.reshape(-1)
                for a, arm in enumerate(ARMS):
                    use(arm)
                    torch.manual_seed(SEED + 1000 + r)
                    bath._pending_var.pop(stepper.ips[j], None)
                    term = stepper.step_term(j, y, nsamples, accumulate, rows)
                    per = bath._pending_var.pop(stepper.ips[j], None)  # None: one process
                    w = term.row_weight
                    if w is None:
                        w = 1.0 / stepper.particles[j].skewed_log_prob(y).reshape(-1).exp()
                    scale[i, a, r, k] = float((w * term.step_term).abs().sum())
                    if per is None:
                        var_proc[i, a, r, k, 0] = (
                            float((w * term.std).square().sum()) * nsamples * accumulate
                        )
                    else:
                        var_proc[i, a, r, k, : len(per)] = per.cpu().numpy()
        use("flow")
    x = np.exp(steps) / t_em if exp.LOG_CLOCK else np.asarray(steps)
    if exp.cfg.exp_type == "coscattering":
        x = np.array([exp.clock0.x_phys(q) for q in steps])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/{name}.npz", x=x, var_proc=var_proc, scale=scale)


def main():
    torch.set_default_dtype(torch.float64)
    for name in sys.argv[1:] or list(RUNS):
        evaluate(name)


if __name__ == "__main__":
    main()
