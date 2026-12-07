"""f_chi(q), q = p/T, of finished cosimp marches (save_trajectory: true) at Z_TARGETS: one run
per variant at the same point, ln f linear in ln z between the two committed steps bracketing
each z. Each exported f must reproduce its run's own Y readout.

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.cosimp.export_spectra \
      <fbe run> <cbe run> <nbe run> <out.npz>
"""

import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from . import reference
from .experiment import CosimpExperiment

Z_TARGETS = (10.0, 12.0, 14.0, 17.0, 20.0, 30.0, 45.0, 60.0)
Q = np.geomspace(1e-2, 400.0, 6000)  # z 60: the 2 -> 3 inverse threshold sits at q ~ 2.2 z = 132
VARIANTS = ("fbe", "cbe", "nbe")
PHYSICS = ("m_gev", "sigma_v2", "kappa_self", "gstar", "gstar_s")


def load(run_dir):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.gpus = 0
        cfg.save = False
        cfg.collision.madnis.enabled = False  # no collisions are evaluated
        cfg.collision.madnis.pretrain.enabled = False
    exp = CosimpExperiment(cfg)
    exp._init_backend()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    state_path = os.path.join(run_dir, "states", "state_run0.pt")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    bad = exp.trajectory.module.load_state_dict(state["particles"], strict=False)
    assert not bad.missing_keys and not bad.unexpected_keys, bad
    exp.trajectory.load_state_dict(state["trajectory"])
    return exp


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


def main(fbe_dir, cbe_dir, nbe_dir, out):
    torch.set_default_dtype(torch.float64)
    out_arrays, meta = {}, {"z_steps": {}}
    physics = None
    for variant, run_dir in zip(VARIANTS, (fbe_dir, cbe_dir, nbe_dir), strict=True):
        exp = load(run_dir)
        run = np.load(os.path.join(run_dir, "yields.npz"))
        m = json.loads(str(run["meta"]))
        assert m["variant"] == variant, (run_dir, m["variant"])
        this = {k: m[k] for k in PHYSICS}
        assert physics is None or this == physics, (run_dir, this, physics)
        physics = this
        dofs, entropy = float(exp.cfg.model.dofs), exp.entropy
        logxs = np.array(exp.trajectory.logxs)
        fs, used = [], []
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
            used.append((math.exp(la), math.exp(lb)))
            print(
                f"{variant} z {z:5.1f}: steps {used[-1][0]:.3f} / {used[-1][1]:.3f} "
                f"(w {w:.3f}), Y(f) / Y run {y_f / y_run:.5f}"
            )
        out_arrays[f"f_{variant}"] = np.array(fs)
        meta[f"{variant}_run"] = m["run_name"]
        meta[f"{variant}_source"] = m["beans_source_hash"]
        meta[f"{variant}_seed"] = m["seed"]
        meta["z_steps"][variant] = used
    meta.update(
        physics,
        dofs=dofs,
        method="each variant's own chi at its run's trajectory snapshots, ln f linear in ln z "
        "between the bracketing committed steps; q = p/T",
    )
    np.savez(out, z=np.array(Z_TARGETS), q=Q, meta=json.dumps(meta), **out_arrays)
    print("wrote", out, "M Y_relic", reference.M_Y_RELIC)


if __name__ == "__main__":
    main(*sys.argv[1:5])
