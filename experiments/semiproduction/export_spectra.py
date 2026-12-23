"""f_phi1(y) of a finished unconditional learned march at chosen x_phi2, from its saved trajectory
(save_trajectory: true). ln f is linear in logx between the two committed steps around each x, at
fixed comoving q = y tau(x). Also writes x_phys and s/T^3 per x; each exported f must reproduce its
run's Y readout.

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.semiproduction.export_spectra \
      <run dir> <out.npz>
"""

import json
import math
import os
import sys

import numpy as np
import torch

from .experiment import SemiproductionExperiment

X_PHI2 = (
    0.001,
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    20.0,
)  # x_phi2 = m_phi2/T, freeze-in through growth to frozen
Y_GRID = np.geomspace(1e-3, 200.0, 6000)  # y = p/T


@torch.no_grad()
def f_at_snapshot(exp, logx, tau):
    """phi1's f at the committed step logx, at q = Y_GRID tau (tau = tau(x) of the target x, so
    y = Y_GRID there)."""
    exp.trajectory.params.restore_nearest(logx)
    phi1 = exp.particles[0]
    phi1.set_logx(logx)
    phi1.prepare(exp.condition0)
    q = torch.as_tensor(Y_GRID * tau, device=exp.device, dtype=exp.dtype)
    return phi1.get_f(q.reshape(1, -1)).reshape(-1).cpu().numpy()


def main(run_dir, out):
    torch.set_default_dtype(torch.float64)
    exp = SemiproductionExperiment.from_run(run_dir)
    run = np.load(os.path.join(run_dir, "yields.npz"))
    m = json.loads(str(run["meta"]))
    assert m["variant"] == "learned" and m["lm_bounds"] is None, (
        "an unconditional run of variant learned"
    )
    r_phi2 = float(exp.cfg.model.m_mediator)  # x_phi2 = r_phi2 x
    dofs = float(exp.particles[0].dofs)
    logxs = np.array(exp.trajectory.logxs)
    fs, x_phys, s_t3, y_run = [], [], [], []
    for x_phi2 in X_PHI2:
        lx = exp.clock.logx_of(x_phi2 / r_phi2)
        assert logxs[0] - 1e-5 < lx < logxs[-1] + 1e-5, (x_phi2, lx)  # the end x up to round-off
        lx = float(np.clip(lx, logxs[0], logxs[-1]))
        k = int(np.clip(np.searchsorted(logxs, lx), 1, len(logxs) - 1))
        la, lb = logxs[k - 1], logxs[k]
        w = (lx - la) / (lb - la)
        tau = exp.clock.tau(lx)
        fa, fb = f_at_snapshot(exp, la, tau), f_at_snapshot(exp, lb, tau)
        f = np.exp((1 - w) * np.log(fa) + w * np.log(fb))
        st3 = float(exp.entropy[0]) / tau**3  # s/T^3 = s_comoving/tau^3
        y_f = dofs / (2 * math.pi**2) * np.trapezoid(Y_GRID**2 * f, Y_GRID) / st3
        y_r = float(
            np.exp(np.interp(math.log(x_phi2 / r_phi2), np.log(run["x_phys"]), np.log(run["Y_dm"])))
        )
        assert abs(y_f / y_r - 1) < 2e-3, (x_phi2, y_f / y_r)
        fs.append(f)
        x_phys.append(exp.clock.x_phys(lx))
        s_t3.append(st3)
        y_run.append(y_r)
        print(
            f"x_phi2 {x_phi2:6.3g}: logx {la:.4f} / {lb:.4f} (w {w:.3f}), x_phys {x_phys[-1]:.6g}, "
            f"s/T^3 {st3:.5g}, Y(f) / Y run {y_f / y_r:.5f}"
        )
    kept = (
        "run_name",
        "exp_name",
        "seed",
        "variant",
        "mb_partners",
        "lambda_tr",
        "lambda_fi",
        "m_phi1_gev",
        "m_mediator",
    )
    meta = {k: m[k] for k in kept} | dict(source=m["nbe_source_hash"], dofs=dofs)
    np.savez(
        out,
        x_phi2=np.array(X_PHI2),
        x_phys=np.array(x_phys),
        s_over_t3=np.array(s_t3),
        y=Y_GRID,
        f_learned=np.array(fs),
        Y_run=np.array(y_run),
        meta=json.dumps(meta),
    )
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
