"""<page>.npz for loss.py: the loss L(theta) and the abundance N at each committed step of every run
behind one row of the cost table. L is the step's last Picard reading in the run's telemetry.npz,
r^T W r / B on a fresh draw at the committed theta, worst unknown. Held slots are left out. N = int
dy h = 2 pi^2 n / dofs of the most abundant species, so that L / N is the h-weighted mean of (r /
h)^2; a conditional march weighs its rows by max_c N(c) / N(c), so there N is the largest over
CONDITIONS draws of the condition prior and L / N the plain mean over the conditions. N comes from
the run's saved trajectory; the runs without a saved state take it from yields.npz (bimodal, its
second part from the first one's end and n/n_0) or as the massless fermion's (SM N_eff). x is the
page's m/T: the march clock, mapped to the physical m/T through the run's yields.npz (coscattering,
sub-threshold, semiproduction), its clock (ALP, x_e = m_e/T for every channel) or the photon
temperature of the precision march (SM N_eff, the same T(a) to 1e-4 in every setting); reheating: a
m_e; scalar thermalisation: t. CPU, ~30 min, most of it reheating and coscattering_cond. Usage:
eval.py [page ...] (default: all).
"""

import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.special import zeta

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from run import EXPERIMENTS  # noqa: E402

RUNS = "runs/reproduce1"
OUT = "paper/loss"
PAGES = {  # page -> (its runs, x, N)
    "bimodal": (("bimodal_quantum", "bimodal_boltzmann"), "clock", "yields"),
    "neff": (("neff_fast", "neff_default", "neff_precision"), "photon", "fermi"),
    "vanilla_leptogenesis": (
        [f"vanilla_f_{start}_k{K}" for start in ("zero", "thermal") for K in ("0.1", "10")],
        "clock",
        "trajectory",
    ),
    "cosimp": (("cosimp_mu", "cosimp_muT", "cosimp_f"), "clock", "trajectory"),
    "semiproduction": (
        ("semiproduction_mu", "semiproduction_muT", "semiproduction_f"),
        "yields",
        "trajectory",
    ),
    "coscattering": (("coscattering_mu", "coscattering_f"), "yields", "trajectory"),
    "thermalisation_cond": (("thermalisation_2to3_cond",), "clock", "trajectory"),
    "neff_alp": (
        ("alp_e", "alp_mu", "alp_tau", "alp_photon_t0.1", "alp_photon_t10", "alp_photon_t1000"),
        "alp",
        "trajectory",
    ),
    "neff_reheating": (
        ("neff_reheating_atao_cond", "neff_reheating_cond"),
        "clock",
        "trajectory",
    ),
    "subthreshold_cond": (("subthreshold_cond",), "yields", "trajectory"),
    "semiproduction_cond": (("semiproduction_cond",), "yields", "trajectory"),
    "coscattering_cond": (
        ("coscattering_cond_mu_boltzmann", "coscattering_cond_f"),
        "yields",
        "trajectory",
    ),
}
PARTS = {"bimodal": ("", "_late")}  # a march in parts: the run-name suffixes
NEFF_MARCH = f"{RUNS}/npz/neff_precision.npz"  # T_EM(x) of the SM N_eff march
M_E = 0.51099895e-3  # GeV
CONDITIONS = 1000  # draws of the condition prior, the marches' batch size
SEED = 0
N_FERMI = 1.5 * zeta(3)  # int dy y^2 f of a massless fermion in equilibrium
GSTAR_S_BIMODAL = 3.91  # the bimodal model's constant g_*s, as in bimodal.py


def committed(run_dir):
    """(clock, L, n/n_0) per committed step."""
    d = np.load(os.path.join(run_dir, "plots_0", "telemetry.npz"))
    ends = np.cumsum(d["picard/sval_lens"]) - 1
    keep = d["step/held"] != 1
    return d["clock"][keep], d["picard/sval_vals"][ends][keep], d["step/n_over_n0"][keep]


@torch.no_grad()
def trajectory_abundance(run_dir):
    """N per committed step from the run's saved trajectory, on one draw of conditions."""
    exp_type = OmegaConf.load(os.path.join(run_dir, "config.yaml")).exp_type
    exp = EXPERIMENTS[exp_type].from_run(run_dir)
    torch.manual_seed(SEED)
    cond = exp.condition0
    if exp.condition_prior.dim:
        cond = exp.condition_prior.sample(CONDITIONS, device=exp.device, dtype=exp.dtype)
    out = []
    for logx in exp.trajectory.logxs[1:]:  # the start, then one snapshot per committed step
        exp.trajectory.params.restore_nearest(logx)
        for particle in exp._trajectory_particles():
            particle.set_logx(logx)
            particle.prepare(cond)
        mass = [
            2 * math.pi**2 / p.dofs * p.get_number_density().max().item() for p in exp.particles
        ]
        out.append(max(mass))
    return np.array(out)


def abundance(run_dir, source, n_rel, previous):
    """N per committed step; previous: the march's earlier part, or None."""
    if source == "trajectory":
        return trajectory_abundance(run_dir)
    if source == "fermi":
        return N_FERMI * n_rel
    if previous is not None:  # a restart: n_0 is the earlier part's end
        return previous[-1] * n_rel
    d = np.load(os.path.join(run_dir, "yields.npz"))
    s_over_t3 = 2 * math.pi**2 / 45 * GSTAR_S_BIMODAL
    Y = np.maximum(d["Y_phi1"], d["Y_phi2"])[1:]  # after the start
    return 2 * math.pi**2 * s_over_t3 * Y  # dofs 1


def physical_x(run_dir, clock, x):
    if x == "clock":
        return clock
    if x == "photon":  # the march clock is a m_e
        d = np.load(NEFF_MARCH)
        return clock / np.interp(np.log(clock), np.log(d["x"]), d["T_EM_over_T0"])
    if x == "yields":  # conditional rows: their median
        d = np.load(os.path.join(run_dir, "yields.npz"))
        phys = d["x_phys"] if d["x_phys"].ndim == 1 else np.median(d["x_phys"], axis=1)
        return np.exp(np.interp(np.log(clock), np.log(d["x_clock"]), np.log(phys)))
    from experiments.neff_alp.experiment import NeffAlpExperiment

    c = NeffAlpExperiment.from_run(run_dir).clock
    return np.array([c.x_phys(math.log(v)) for v in clock]) * M_E / c.m


def main(page):
    runs, x, source = PAGES[page]
    out = {}
    for run in runs:
        xs, ls, ns = [], [], []
        for part in PARTS[page] if page in PARTS else ("",):
            d = f"{RUNS}/{run}{part}"
            clock, loss, n_rel = committed(d)
            xs.append(physical_x(d, clock, x))
            ls.append(loss)
            ns.append(abundance(d, source, n_rel, ns[-1] if ns else None))
        for key, parts in zip("xLN", (xs, ls, ns), strict=True):
            out[f"{key}_{run}"] = np.concatenate(parts)
    np.savez_compressed(f"{OUT}/{page}.npz", **out)


if __name__ == "__main__":
    for page in sys.argv[1:] or PAGES:
        main(page)
