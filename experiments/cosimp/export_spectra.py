"""f_chi(q), q = p/T, of finished cosimp marches (save_trajectory: true) at Z_TARGETS: one run
per variant at the same point, ln f linear in ln z between the two committed steps bracketing
each z. Each exported f must reproduce its run's own Y readout.

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.cosimp.export_spectra \
      <learned run> <eq_muT run> <eq_mu run> <out.npz>
"""

import json
import math
import os
import sys

import numpy as np
import torch

from .bath import M_Y_RELIC
from .experiment import CosimpExperiment

Z_TARGETS = (10.0, 12.0, 14.0, 17.0, 20.0, 30.0, 45.0, 60.0)
Q = np.geomspace(1e-2, 400.0, 6000)  # z 60: the 2 -> 3 inverse threshold sits at q ~ 2.2 z = 132
VARIANTS = ("learned", "eq_muT", "eq_mu")  # the run directories' order
PHYSICS = ("m_gev", "sigma_v2", "kappa_self")


@torch.no_grad()
def f_at_snapshot(exp, logx):
    exp.trajectory.params.restore_nearest(logx)
    chi = exp.particles[0]
    chi.set_logx(logx)
    chi.prepare(exp.condition0)
    y = torch.as_tensor(Q, device=exp.device, dtype=exp.dtype)
    return chi.get_f(y.reshape(1, -1)).reshape(-1).cpu().numpy()


def yield_of(f, dofs, entropy):
    return dofs / (2 * math.pi**2) * np.trapezoid(Q * Q * f, Q) / entropy


def main(learned_dir, eq_mut_dir, eq_mu_dir, out):
    torch.set_default_dtype(torch.float64)
    out_arrays, meta = {}, {}
    physics = None
    run_dirs = (learned_dir, eq_mut_dir, eq_mu_dir)
    for variant, run_dir in zip(VARIANTS, run_dirs, strict=True):
        exp = CosimpExperiment.from_run(run_dir)
        run = np.load(os.path.join(run_dir, "yields.npz"))
        m = json.loads(str(run["meta"]))
        assert m["variant"] == variant, (run_dir, m["variant"])
        this = {k: m[k] for k in PHYSICS}
        assert physics is None or this == physics, (run_dir, this, physics)
        physics = this
        dofs, entropy = float(exp.particles[0].dofs), exp.entropy
        logxs = np.array(exp.trajectory.logxs)
        fs = []
        for z in Z_TARGETS:
            lx = math.log(z)
            k = int(np.clip(np.searchsorted(logxs, lx), 1, len(logxs) - 1))
            la, lb = logxs[k - 1], logxs[k]
            assert la - 1e-12 <= lx <= lb + 1e-12, (z, la, lb)
            w = (lx - la) / (lb - la)
            fa, fb = f_at_snapshot(exp, la), f_at_snapshot(exp, lb)
            f = np.exp((1 - w) * np.log(fa) + w * np.log(fb))
            y_f = yield_of(f, dofs, entropy)
            y_run = float(np.exp(np.interp(lx, np.log(run["z"]), np.log(run["Y"]))))
            assert abs(y_f / y_run - 1) < 2e-3, (variant, z, y_f / y_run)
            fs.append(f)
            print(
                f"{variant} z {z:5.1f}: steps {math.exp(la):.3f} / {math.exp(lb):.3f} "
                f"(w {w:.3f}), Y(f) / Y run {y_f / y_run:.5f}"
            )
        out_arrays[f"f_{variant}"] = np.array(fs)
        meta[f"{variant}_run"] = m["run_name"]
        meta[f"{variant}_source"] = m["nbe_source_hash"]
        meta[f"{variant}_seed"] = m["seed"]
    meta.update(physics, dofs=dofs)
    np.savez(out, z=np.array(Z_TARGETS), q=Q, meta=json.dumps(meta), **out_arrays)
    print("wrote", out, "M Y_relic", M_Y_RELIC)


if __name__ == "__main__":
    main(*sys.argv[1:5])
