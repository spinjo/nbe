"""f_chi(y) of a finished unconditional fbe march at chosen x_psi, from its saved trajectory (save_trajectory: true).
ln f is linear in logx between the two committed steps around each x, at fixed comoving q = y tau(x). Also writes x_phys
and s/T^3 per x; each exported f must reproduce its run's Y readout.

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.semiproduction.export_spectra <run dir> <out.npz>
"""

import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from .experiment import SemiProductionExperiment

X_PSI = (0.01, 0.03, 0.3, 1.0, 3.0, 10.0, 20.0)  # x_psi = m_psi/T, freeze-in through growth to frozen
Y_GRID = np.geomspace(1e-3, 200.0, 6000)  # y = p/T


def load(run_dir):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.gpus = 0
        cfg.save = False
        cfg.collision.madnis.enabled = False
        cfg.collision.madnis.pretrain.enabled = False
    exp = SemiProductionExperiment(cfg)
    exp._init_backend()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    state = torch.load(os.path.join(run_dir, "states", "state_run0.pt"), map_location="cpu", weights_only=False)
    bad = exp.trajectory.module.load_state_dict(state["particles"], strict=False)
    assert not bad.missing_keys and not bad.unexpected_keys, bad
    exp.trajectory.load_state_dict(state["trajectory"])
    return exp


@torch.no_grad()
def f_at_snapshot(exp, logx, tau):
    """chi's f at the committed step logx, at q = Y_GRID tau (tau = tau(x) of the target x, so y = Y_GRID there)."""
    exp.trajectory.params.restore_nearest(logx)
    chi = exp.particles[0]
    chi.set_logx(logx)
    chi.prepare(exp.condition0)
    q = torch.as_tensor(Y_GRID * tau, device=exp.device, dtype=exp.dtype)
    return chi.get_f(q.reshape(1, -1)).reshape(-1).cpu().numpy()


def main(run_dir, out):
    torch.set_default_dtype(torch.float64)
    exp = load(run_dir)
    run = np.load(os.path.join(run_dir, "yields.npz"))
    m = json.loads(str(run["meta"]))
    assert m["variant"] == "fbe" and m["lm_bounds"] is None, "an unconditional fbe run"
    r_psi = float(exp.cfg.model.m_mediator)  # x_psi = r_psi x
    dofs = float(exp.particles[0].dofs)
    logxs = np.array(exp.trajectory.logxs)
    fs, used, x_phys, s_t3, y_run = [], [], [], [], []
    for x_psi in X_PSI:
        lx = exp.clock.logx_of(x_psi / r_psi)
        if 0 < lx - logxs[-1] < 1e-5:  # the last x sits on logx_max up to round-off
            lx = float(logxs[-1])
        k = int(np.clip(np.searchsorted(logxs, lx), 1, len(logxs) - 1))
        la, lb = logxs[k - 1], logxs[k]
        assert la - 1e-12 <= lx <= lb + 1e-12, (x_psi, la, lb)
        w = (lx - la) / (lb - la)
        tau = exp.clock.tau(lx)
        fa, fb = f_at_snapshot(exp, la, tau), f_at_snapshot(exp, lb, tau)
        f = np.exp((1 - w) * np.log(fa) + w * np.log(fb))
        st3 = float(exp.entropy[0]) / tau**3  # s/T^3 = s_comoving/tau^3
        y_f = dofs / (2 * math.pi**2) * np.trapezoid(Y_GRID**2 * f, Y_GRID) / st3
        y_r = float(np.exp(np.interp(math.log(x_psi / r_psi), np.log(run["x_phys"]), np.log(run["Y_dm"]))))
        assert abs(y_f / y_r - 1) < 2e-3, (x_psi, y_f / y_r)
        fs.append(f)
        used.append((float(la), float(lb)))
        x_phys.append(exp.clock.x_phys(lx))
        s_t3.append(st3)
        y_run.append(y_r)
        print(f"x_psi {x_psi:6.3g}: logx {la:.4f} / {lb:.4f} (w {w:.3f}), x_phys {x_phys[-1]:.6g}, s/T^3 {st3:.5g}, "
              f"Y(f) / Y run {y_f / y_r:.5f}")
    meta = dict(
        run_name=m["run_name"],
        exp_name=m["exp_name"],
        source=m["beans_source_hash"],
        seed=m["seed"],
        variant=m["variant"],
        mb_partners=m["mb_partners"],
        lambda_tr=m["lambda_tr"],
        lambda_fi=m["lambda_fi"],
        m_chi_gev=m["m_chi_gev"],
        m_mediator=m["m_mediator"],
        dofs=dofs,
        logx_steps=used,
        method="the run's learned chi at its trajectory snapshots, ln f linear in logx between the bracketing committed "
        "steps at fixed comoving q = y tau(x); y = p/T = q/tau",
    )
    np.savez(out, x_psi=np.array(X_PSI), x_phys=np.array(x_phys), s_over_t3=np.array(s_t3), y=Y_GRID, f_nbe=np.array(fs),
             Y_run=np.array(y_run), meta=json.dumps(meta))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
