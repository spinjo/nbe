"""Bimodal freeze-in of Kahlhoefer & Wesener 2611.25812: phi1 (learned f, particle0) from
phi2 -> phi1 phi1, reshaped by phi1 phi1 <-> phi1 phi1 phi1 (model.m23). model.phi2 eq_muT: phi2
marched with its own (T, mu) (particle1) against phi3 phi3 <-> phi2 phi2, from x0 = 0.1 with phi1 on
its freeze-in power law. model.phi2 none: the handover once phi2 has decayed (its number falls as
e^(-x^2/2 x_dec^2), which a march in ln x cannot follow), phi1 alone from the last committed phi1
state of the run at model.start_from. Readouts: Y = n/s and T_kin/T = P/n of phi1 and phi2 per step,
phi1's f(y) at evaluation.snapshot_x."""

import json
import math
import os

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from experiments.base_experiment import apply_species_spec
from experiments.freeze_in import FreezeInIC
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz
from nbe.particle import EquilibriumParticle

from .bath import PHI1, PHI2
from .plots import train_plotter

SEED_Y = (-3.0, 2.0, 61)  # log10 y nodes of the phi1 seed's kappa table
SNAPSHOT_Y = (-3.0, 4.0, 701)  # log10 y grid of the saved f(y), below 2611 Fig. 12's lowest bin
DECAY_POWER = 3  # thermal phi2 decays at fixed y: C ~ (m/T)(Gamma/T) ~ a^2, H/T ~ 1/a
# 2611 Sec. 3.3: constant g*, g*S and reduced M_pl 2.4e18 GeV; RadiationBath's mP is the full one
GSTAR, GSTAR_S = 3.36, 3.91
MP_GEV = math.sqrt(8 * math.pi) * 2.4e18
OMEGA_H2_PER_Y_GEV = 2.744e8  # Omega h^2 per (m / GeV) Y


class BimodalExperiment(MarchingExperiment):
    RELIC_METER = False  # phi1 far from equilibrium
    _train_plotter = staticmethod(train_plotter)

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.phi2 in ("eq_muT", "none"), "model.phi2 must be eq_muT or none"
        assert (m.phi2 == "none") == (m.start_from is not None), "model.phi2 none <=> start_from"
        # a saved handover run's config has phi2 removed already
        if m.phi2 == "none" and len(self.cfg.particles.modules) > PHI2:
            with open_dict(self.cfg):
                del self.cfg.particles.modules[PHI2]
        self.statistics = "boltzmann" if m.mb_partners else "bose"
        for module in self.cfg.particles.modules:
            apply_species_spec(module, {}, statistics=self.statistics)
        self.m_gev = float(m.m_phi2_gev)
        self.start = None
        if m.start_from is not None:  # (logx, phi1's state) of the eq_muT run's last committed step
            run1 = os.path.join(self.cfg.base_dir, m.start_from)
            run1_mb = OmegaConf.load(os.path.join(run1, "config.yaml")).model.mb_partners
            assert run1_mb == m.mb_partners, f"mb_partners {m.mb_partners} != run 1's {run1_mb}"
            path = os.path.join(run1, "states", "state_run0.pt")
            snaps = torch.load(path, map_location="cpu", weights_only=False)["trajectory"]["snaps"]
            logx = max(snaps)
            prefix = f"{PHI1}."
            state = snaps[logx]
            phi1 = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
            self.start = logx, phi1

    def init_physics_post(self):
        m = self.cfg.model
        with_phi2 = m.phi2 == "eq_muT"
        bath_particles = list(self.particles)
        if with_phi2:
            phi3 = EquilibriumParticle(
                mass=0.0, mass0=1.0, temperature=1.0, dofs=1, statistics=self.statistics
            )
            bath_particles.append(phi3.to(self.device, dtype=self.dtype))
        self.bath = self._make_bath(
            bath_particles,
            mP=MP_GEV / self.m_gev,
            gstar=GSTAR,
            m_gev=self.m_gev,
            # Gamma = |M|^2 / (32 pi m), the identical pair's 1/2 included
            amp_decay=32 * math.pi * self.m_gev * float(m.gamma_gev) if with_phi2 else 0.0,
            amp_annihilation=float(m.amp_annihilation),
            m23=float(m.m23),
        )
        self._init_march()
        self.entropy = 2 * math.pi**2 / 45 * GSTAR_S  # s at T = 1
        self.curves = {k: [] for k in ("x", "Y_phi1", "Y_phi2", "T_phi1", "T_phi2")}
        LOGGER.info(
            f"bimodal: phi2 {m.phi2}, m_phi2 {self.m_gev:.4g} GeV, "
            f"m_phi1 {self._m_phi1_gev():.4g} GeV, Gamma {float(m.gamma_gev):.4g} GeV, "
            f"|M_ann|^2 {float(m.amp_annihilation):.4g}, |M23|^2 {float(m.m23):.4g} GeV^-2"
        )

    def _clock_range(self):
        lo, hi = super()._clock_range()
        return (lo if self.start is None else self.start[0]), hi

    def _m_phi1_gev(self):
        return float(self.cfg.particle0.mass) * self.m_gev

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        self._build_seed()

    @torch.no_grad()
    def _build_seed(self):
        """FreezeInIC of phi1 at x0 from the decay gain alone (phi2 thermal at x0)."""
        bath, c0 = self.bath, self.condition0
        for p in bath.particles:
            p.set_logx(self.logx0)
            p.prepare(c0)
        y = torch.logspace(*SEED_Y, device=c0.device, dtype=c0.dtype)
        terms = [t for t in bath.process_list_by_particle[PHI1] if tuple(t.idxs_out) == (PHI2,)]
        hubble = float(bath.get_hubble().reshape(-1)[0])
        phi1 = self.particles[PHI1]
        self.seed = FreezeInIC.from_terms(phi1, terms, y, hubble, r=DECAY_POWER)
        phi1.prepare(c0)
        log_n = float(self._boundary_log_n(phi1, c0[:1]))
        LOGGER.info(f"phi1 seed at x0: n/n_eq {math.exp(log_n):.4e}")

    def _boundary_seed(self, particle, condition):
        if particle is not self.particles[PHI1]:
            return None  # phi2 in equilibrium
        s = condition.new_ones(condition.shape[0])
        return (lambda y: self.seed.occupancy(y, s)), self.seed.log_number(s)

    @torch.no_grad()
    def _append_readout(self, logx):
        self.curves["x"].append(math.exp(logx))
        for name, particle in zip(("phi1", "phi2"), self.bath.particles[:2], strict=False):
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
        snapshot_x = self.cfg.evaluation.snapshot_x
        return [min(logxs, key=lambda lx: abs(lx - math.log(x))) for x in snapshot_x]

    def _eval_logxs(self):
        return sorted(set(self._snapshot_logxs()))

    @torch.no_grad()
    def _snapshots(self):
        """phi1's f(y) at the snapshot clocks."""
        phi1, c0 = self.particles[PHI1], self.condition0
        y = torch.logspace(*SNAPSHOT_Y, device=c0.device, dtype=c0.dtype)
        logxs = self._snapshot_logxs()
        f = []
        for lx in logxs:
            self.trajectory.restore_nearest(lx)
            f.append(phi1.get_f(y.unsqueeze(0)).reshape(-1).cpu().numpy())
        self.trajectory.restore_nearest(self.trajectory.logxs[-1])
        return dict(
            snap_x_target=np.asarray(self.cfg.evaluation.snapshot_x, dtype=float),
            snap_x=np.exp(logxs),
            snap_y=y.cpu().numpy(),
            snap_f=np.stack(f),
        )

    def _initial_state(self):
        if self.start is None:
            super()._initial_state()
            return
        # the handover: phi1's saved state, no pretrain
        self.particles[PHI1].load_state_dict(self.start[1])
        self.post_pretrain()
        x0 = math.exp(self.logx0)
        LOGGER.info(f"Handover from {self.cfg.model.start_from} at x = {x0:.5g}")

    def train(self):
        super().train()
        self._save_yields()

    def _save_yields(self):
        cfg = self.cfg
        if not cfg.save or not self.curves["Y_phi1"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()} | self._snapshots()
        y_end = arrays["Y_phi1"][-1]
        omega = OMEGA_H2_PER_Y_GEV * self._m_phi1_gev() * y_end
        phi2 = f", Y_phi2 = {arrays['Y_phi2'][-1]:.4e}" if arrays["Y_phi2"].size else ""
        LOGGER.info(
            f"x = {arrays['x'][-1]:.5g}: Y_phi1 = {y_end:.6e}, Omega h^2 = {omega:.4g}, "
            f"T_phi1/T = {arrays['T_phi1'][-1]:.5g}{phi2}"
        )
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            model=OmegaConf.to_container(cfg.model),
            m_phi1_gev=self._m_phi1_gev(),
        )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves)
