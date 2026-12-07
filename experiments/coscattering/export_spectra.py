"""f_chi(q), q = p/T, of a finished coscattering march at chosen x, from its saved trajectory (save_trajectory: true).
f_nbe: the learned chi, ln f linear in logx between the two committed steps around each x; f_eq: FD at the bath T with
the fugacity of an equilibrium run's Y_chi(x).

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.coscattering.export_spectra <learned run dir> <equilibrium run yields.npz> <out.npz>
"""

import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from scipy.optimize import brentq
from scipy.special import expit, log_expit, logsumexp

from . import amplitudes as amp
from .experiment import CoscatteringExperiment

X_TARGETS = (10.0, 30.0, 100.0, 300.0)  # x = m/T
Q = np.linspace(0.02, 150.0, 7500)  # q = p/T, past the equilibrium tail at x 400


def load(run_dir):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.gpus = 0
        cfg.save = False
        cfg.collision.madnis.enabled = False
        cfg.collision.madnis.pretrain.enabled = False
    exp = CoscatteringExperiment(cfg)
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
def f_at_snapshot(exp, logx):
    exp.trajectory.params.restore_nearest(logx)
    chi = exp.bath.particles[0]
    chi.set_logx(logx)
    chi.prepare(exp.condition0)
    y = torch.as_tensor(Q * exp.clock.tau(logx), device=exp.device, dtype=exp.dtype)  # comoving momenta in T_ref/a
    return chi.get_f(y.reshape(1, -1)).reshape(-1).cpu().numpy()


def f_equilibrium(exp, x, y_chi):
    """FD at T = m/x with the fugacity a such that g/(2 pi^2) T^3 int q^2 f dq / s = y_chi."""
    T = exp.point[0] / x
    s = exp.clock.dof.entropy(T)
    eps = np.sqrt(x * x + Q * Q)

    lw = np.log(Q * Q * np.gradient(Q))  # q^2 dq (uniform grid)

    def excess(a):  # in logs: the fugacity grows huge late
        return math.log(amp.G_CHI / (2 * math.pi**2) * T**3 / s) + logsumexp(lw + log_expit(a - eps)) - math.log(y_chi)

    a = brentq(excess, -2 * x - 50, x + 20, xtol=1e-12)
    return expit(a - eps)


def mean_q(f):
    return np.trapezoid(Q**3 * f, Q) / np.trapezoid(Q**2 * f, Q)


def main(run_dir, eq_npz, out):
    torch.set_default_dtype(torch.float64)
    exp = load(run_dir)
    logxs = np.array(exp.trajectory.logxs)
    run, eq = np.load(os.path.join(run_dir, "yields.npz")), np.load(eq_npz)
    meta_run, meta_eq = json.loads(str(run["meta"])), json.loads(str(eq["meta"]))
    run_y = run["x_phys"], run["Y_chi"]
    assert (meta_run["variant"], meta_eq["variant"]) == ("learned", "equilibrium"), (meta_run["variant"], meta_eq["variant"])
    for k in ("point", "mb_partners", "gstar", "g2", "boson_channels", "top_channels", "annihilation", "psi_split"):
        assert meta_run[k] == meta_eq[k], k
    f_nbe, f_eq, used = [], [], []
    for x in X_TARGETS:
        lx = exp.clock.logx_of(x)
        k = int(np.clip(np.searchsorted(logxs, lx), 1, len(logxs) - 1))
        la, lb = logxs[k - 1], logxs[k]
        assert la - 1e-12 <= lx <= lb + 1e-12, (x, la, lb)
        w = (lx - la) / (lb - la)
        fa, fb = f_at_snapshot(exp, la), f_at_snapshot(exp, lb)
        f_nbe.append(np.exp((1 - w) * np.log(fa) + w * np.log(fb)))
        y_c = float(np.exp(np.interp(math.log(x), np.log(eq["x_phys"]), np.log(eq["Y_chi"]))))
        f_eq.append(f_equilibrium(exp, x, y_c))
        used.append((exp.clock.x_phys(la), exp.clock.x_phys(lb)))
        T = exp.point[0] / x  # the exported f_nbe must reproduce the run's own Y_chi readout
        y_f = amp.G_CHI / (2 * math.pi**2) * T**3 * np.trapezoid(Q * Q * f_nbe[-1], Q) / exp.clock.dof.entropy(T)
        y_run = float(np.exp(np.interp(math.log(x), np.log(run_y[0]), np.log(run_y[1]))))
        assert abs(y_f / y_run - 1) < 2e-3, (x, y_f / y_run)
        print(f"x {x:6.1f}: steps at x {used[-1][0]:.3f} / {used[-1][1]:.3f} (w {w:.3f}), n(f) / Y run {y_f / y_run:.5f}, "
              f"<q> NBE / eq {mean_q(f_nbe[-1]) / mean_q(f_eq[-1]):.4f}")
    meta = dict(
        run=meta_run["run_name"], beans_source_hash=meta_run["beans_source_hash"], variant=meta_run["variant"],
        eq_run=meta_eq["run_name"], eq_beans_source_hash=meta_eq["beans_source_hash"], point=meta_run["point"],
        mb_partners=meta_run["mb_partners"], gstar=str(exp.cfg.model.gstar), steps_x=used,
        method="f_nbe: trajectory snapshots, ln f linear in logx between the bracketing committed steps; f_eq: FD at T with "
        "the equilibrium run's Y_chi",
    )
    np.savez(out, x=np.array(X_TARGETS), q=Q, f_nbe=np.array(f_nbe), f_eq=np.array(f_eq), meta=json.dumps(meta))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
