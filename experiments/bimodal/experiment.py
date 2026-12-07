"""Bimodal freeze-in of Kahlhoefer & Wesener 2611.25812 (impl/bimodal-decay-rho-2to3.md): rho (learned f, particle0)
from phi -> rho rho, reshaped by rho rho <-> rho rho rho (model.m23). model.phi: cbe = phi marched with its own (T, mu)
(particle1) against psi psi <-> phi phi; thermal = phi at the bath T (the in-equilibrium decay check, Fig. 5).
Marched in logx = ln(m_phi/T) from x0 = 0.1. rho starts on its freeze-in power law (experiments.freeze_in) from the
decays of the thermal phi. model.phi none (with model.start_from, a cbe run's directory): the handover once phi has
decayed (its number falls as e^(-x^2/2 x_dec^2), which a march in ln x cannot follow); rho alone with its
self-interactions, from that run's last committed rho state (an exact parameter copy, no pretrain). Readouts per step: Y = n/s and T_kin/T = P/n of rho and phi; after the march, rho's f(y)
at evaluation.snapshot_x (the nearest committed step; past the march's end f(y) is frozen, D8)."""

import json
import math
import os

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from beans.particle import EquilibriumParticle
from experiments.freeze_in import FreezeInIC
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz

from . import reference as R
from .bath import PHI, RHO
from .plots import eval_plotter, train_plotter

SEED_Y = (-3.0, 2.0, 61)  # log10 y nodes of the rho seed's kappa table
SNAPSHOT_Y = (-2.0, 4.0, 601)  # log10 y grid of the saved f(y)
DECAY_POWER = 3  # decays of a relativistic thermal phi at fixed y: C ~ (m/T)(Gamma/T) ~ a^2, H/T ~ 1/a


def thermal_scalar(mass):
    """A real Maxwell-Boltzmann scalar at the bath T, mu = 0, not marched."""
    return EquilibriumParticle(mass=mass, mass0=1.0, temperature=1.0, dofs=1, statistics="boltzmann")


class BimodalExperiment(MarchingExperiment):
    RELIC_METER = False  # rho far from equilibrium
    PHI_VARIANTS = ("cbe", "thermal", "none")
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.phi in self.PHI_VARIANTS, f"model.phi must be one of {self.PHI_VARIANTS}"
        assert (m.phi == "none") == (m.start_from is not None), "model.phi none <=> model.start_from (the handover)"
        if m.phi != "cbe" and len(self.cfg.particles.modules) > PHI:  # a saved run's config has it removed
            with open_dict(self.cfg):
                del self.cfg.particles.modules[PHI]
        self.m_gev = float(m.m_phi_gev)
        self.start = None
        if m.start_from is not None:  # (logx, rho's state) of the cbe run's last committed step
            path = os.path.join(self.cfg.base_dir, m.start_from, "states", "state_run0.pt")
            snaps = torch.load(path, map_location="cpu", weights_only=False)["trajectory"]["snaps"]
            logx = max(snaps)
            self.start = logx, {k.removeprefix(f"{RHO}."): v for k, v in snaps[logx].items() if k.startswith(f"{RHO}.")}

    def init_physics_post(self):
        m = self.cfg.model
        extra = {"thermal": [thermal_scalar(1.0)], "cbe": [thermal_scalar(0.0)], "none": []}[m.phi]  # phi | psi
        self.bath = self._make_bath(
            [*self.particles, *(p.to(self.device, dtype=self.dtype) for p in extra)],
            mP=R.MP_BEANS / self.m_gev,
            gstar=R.GSTAR,
            m_gev=self.m_gev,
            amp_decay=0.0 if m.phi == "none" else R.decay_amplitude(self.m_gev, float(m.gamma_gev)),
            amp_annihilation=float(m.amp_annihilation),
            m23=float(m.m23),
            m22=float(m.m22),
            phi_marched=m.phi == "cbe",
        )
        self._init_march()
        self.entropy = R.entropy(1.0)
        self.curves = {k: [] for k in ("x", "Y_rho", "Y_phi", "T_rho", "T_phi")}
        LOGGER.info(
            f"bimodal: phi {m.phi}, m_phi {self.m_gev:.4g} GeV, m_rho {self._m_rho_gev():.4g} GeV, Gamma "
            f"{float(m.gamma_gev):.4g} GeV (x_dec {R.x_decay(self.m_gev, float(m.gamma_gev)):.4g}), |M_ann|^2 "
            f"{float(m.amp_annihilation):.4g}, |M23|^2 {float(m.m23):.4g} GeV^-2, |M22|^2 {float(m.m22):.4g}"
        )

    def _clock_range(self):
        lo, hi = super()._clock_range()
        return (lo if self.start is None else self.start[0]), hi

    def _m_rho_gev(self):
        return float(self.cfg.particle0.mass) * self.m_gev

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        self._build_seed()

    @torch.no_grad()
    def _build_seed(self):
        """FreezeInIC of rho at x0 from the decay gain alone (rho rho <-> phi, phi thermal at x0)."""
        bath, c0 = self.bath, self.condition0
        for p in bath.particles:
            p.set_logx(self.logx0)
            p.prepare(c0)
        y = torch.logspace(*SEED_Y, device=c0.device, dtype=c0.dtype)
        terms = [t for t in bath.process_list_by_particle[RHO] if tuple(t.idxs_out) == (PHI,)]
        hubble = float(bath.get_hubble().reshape(-1)[0])
        rho = self.particles[RHO]
        self.seed = FreezeInIC.from_terms(rho, terms, y, hubble, r=DECAY_POWER)
        rho.prepare(c0)
        log_n = float(self._boundary_log_n(rho, c0[:1]))
        LOGGER.info(f"rho seed at x0: n/n_eq {math.exp(log_n):.4e}, Y {math.exp(log_n) * R.n_mb(0) / self.entropy:.4e}")

    def _boundary_seed(self, particle, condition):
        if particle is not self.particles[RHO]:
            return None  # phi in equilibrium
        s = condition.new_ones(condition.shape[0])
        return (lambda y: self.seed.occupancy(y, s)), self.seed.log_number(s)

    @torch.no_grad()
    def _append_readout(self, logx):
        self.curves["x"].append(math.exp(logx))
        for name, particle in zip(("rho", "phi"), self.bath.particles[:2], strict=False):
            particle.set_logx(logx)
            particle.prepare(self.condition0)
            n = float(particle.get_number_density().reshape(-1)[0])
            P = float(particle.get_pressure_density().reshape(-1)[0])
            self.curves[f"Y_{name}"].append(n / self.entropy)
            self.curves[f"T_{name}"].append(P / n if n > 0 else math.nan)

    def _record_start(self):
        self._append_readout(self.logx_start)

    def _append_march_curves(self, logx, dlogx, state):
        self._append_readout(logx)

    def _snapshot_logxs(self):
        """The committed clock nearest each evaluation.snapshot_x."""
        logxs = self.trajectory.logxs
        return [min(logxs, key=lambda lx: abs(lx - math.log(x))) for x in self.cfg.evaluation.snapshot_x]

    def _eval_logxs(self):
        return sorted(set(self._snapshot_logxs()))

    @torch.no_grad()
    def _snapshots(self):
        """rho's f(y) at the snapshot clocks."""
        rho, c0 = self.particles[RHO], self.condition0
        y = torch.logspace(*SNAPSHOT_Y, device=c0.device, dtype=c0.dtype)
        logxs = self._snapshot_logxs()
        f = []
        for lx in logxs:
            self.trajectory.restore_nearest(lx)
            f.append(rho.get_f(y.unsqueeze(0)).reshape(-1).cpu().numpy())
        self.trajectory.restore_nearest(self.trajectory.logxs[-1])
        return dict(snap_x_target=np.asarray(self.cfg.evaluation.snapshot_x, dtype=float),
                    snap_x=np.exp(logxs), snap_y=y.cpu().numpy(), snap_f=np.stack(f))

    def train(self):
        if self.start is None:
            super().train()
        else:  # the handover: rho's state as it was, the x0 references, the march
            self.particles[RHO].load_state_dict(self.start[1])
            self.post_pretrain()
            self.trajectory.snapshot(self.logx0)
            LOGGER.info(f"Handover from {self.cfg.model.start_from} at x = {math.exp(self.logx0):.5g}")
            self._march()
        self._save_yields()

    def _save_yields(self):
        cfg, m = self.cfg, self.cfg.model
        if not cfg.save or not self.curves["Y_rho"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()} | self._snapshots()
        y_end = arrays["Y_rho"][-1]
        omega = R.OMEGA_H2_PER_Y_GEV * self._m_rho_gev() * y_end
        ref = R.yield_decay_eq(self.m_gev, float(m.gamma_gev), arrays["x"][-1]) if m.phi == "thermal" else None
        phi = f", Y_phi = {arrays['Y_phi'][-1]:.4e}" if arrays["Y_phi"].size else ""
        LOGGER.info(f"x = {arrays['x'][-1]:.5g}: Y_rho = {y_end:.6e}, Omega h^2 = {omega:.4g}, T_rho/T = "
                    f"{arrays['T_rho'][-1]:.5g}{phi}"
                    + (f"; Eq. (3.30) {ref:.6e}, ratio {y_end / ref:.5f}" if ref else ""))
        meta = dict(run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
                    model=OmegaConf.to_container(m), m_rho_gev=self._m_rho_gev(), gstar=R.GSTAR, gstar_s=R.GSTAR_S, m_pl=R.M_PL)
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves)
