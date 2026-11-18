"""2602.11100 Fig. 6 on 2602's fixed SM bath (bath.py): one lepton's c_l = 1 (alp_lepton.yaml) or
g_agamma (alp_photon.yaml); model.alp_coupling.log_width > 0 marches the coupling curve as condition
rows (alp_*_cond.yaml)."""

import json
import math

import numpy as np
import torch

from beans.condition import ConditionPrior, LogAxis
from beans.particle import EquilibriumParticle
from experiments.freeze_in import FreezeInIC
from experiments.gstar import DOF, SMClock
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.plots import plot_common, plot_xdependence
from experiments.provenance import run_meta, save_npz

from .bath import (
    ALPHA,
    LEPTONS,
    QUARKS,
    T_F,
    T_QUARK,
    LeptonAnnihilation,
    LeptonCompton,
    PhotonMass,
    Primakoff,
)

SEED_Y = (-2.5, 2.0, 19)  # log10 y nodes of the seed's kappa table


def delta_neff(rho_a, tau, T_gev):
    """2602 (2.20) of rho_a (a float or rows) at the comoving bath T tau, physical T_gev, redshifted
    to T_F on h_eff: F is frozen once the partners are gone."""
    h = float(DOF.h_eff(T_F) / DOF.h_eff(T_gev))
    return 8 / 7 * (11 / 4) ** (4 / 3) * rho_a / (math.pi**2 / 15 * tau**4) * h ** (4 / 3)


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        p = {k: plot_dict[k] for k in ("clock_label", "log_clock")}
        plot_xdependence(plot_path, plot_dict["eval_x"], plot_dict["xdependence"], **p)


class NeffAlpExperiment(MarchingExperiment):
    """model.alp_coupling.channel: e | mu | tau (fa_gev) or primakoff (g_gev, t_in_gev)."""

    _train_plotter = staticmethod(plot_common)  # pretraining.pdf, stepping.pdf
    _eval_plotter = staticmethod(eval_plotter)

    def init_physics_pre(self):
        a = self.cfg.model.alp_coupling
        w = float(a.log_width)
        self.condition_prior = ConditionPrior(coupling=LogAxis(w) if w > 0.0 else None)
        self.cfg.particle0.condition_dim = self.condition_prior.dim
        self.channel = str(a.channel)
        assert self.channel in (*LEPTONS, "primakoff"), f"channel {self.channel!r}"
        self.power = 2 if self.channel == "primakoff" else -2  # |M|^2 ∝ g^2, f_a^-2

    def _condition_counts(self):
        return {"coupling": int(self.cfg.evaluation.num_coupling)}, None

    def _row_factor(self, condition):
        """(rows,) rate of each row's coupling against the centre's, (coupling/centre)^power."""
        if "coupling" not in self.condition_prior:
            return condition.new_ones(condition.shape[0])
        return self.condition_prior.value("coupling", condition).reshape(-1) ** self.power

    def _eval_couplings(self, conditions=None):
        """The coupling of each condition row (default: the eval rows)."""
        conditions = self.eval_conditions if conditions is None else conditions
        a = self.cfg.model.alp_coupling
        c = float(a.g_gev if self.channel == "primakoff" else a.fa_gev)
        if "coupling" not in self.condition_prior:
            return [c] * conditions.shape[0]
        return [c * float(v) for v in self.condition_prior.value("coupling", conditions)]

    def init_physics_post(self):
        a, pc = self.cfg.model.alp_coupling, self.cfg.partner
        primakoff = self.channel == "primakoff"
        self.m_gev = LEPTONS["e" if primakoff else self.channel]  # the clock mass: x = m/T
        if primakoff:  # x0 from T_in, F = 0 there
            assert self.cfg.evolution.logx_min is None, (
                "primakoff starts from model.alp_coupling.t_in_gev"
            )
            x0 = self.m_gev * math.exp(float(a.seed_efolds)) / float(a.t_in_gev)
        else:
            x0 = math.exp(float(self.cfg.evolution.logx_min))
        self.clock = SMClock(x0, self.m_gev)

        def partner(m_gev, dofs, is_boson, **kw):
            p = EquilibriumParticle(
                mass=m_gev, mass0=self.m_gev, temperature=1.0, dofs=dofs, is_boson=is_boson,
                n_dist=int(pc.n_dist), num_quad=int(pc.num_quad), **kw,
            )  # fmt: skip
            p.clock = self.clock
            return p.to(self.device, dtype=self.dtype)

        if primakoff:
            targets = [(m, 1.0, 1, False) for m in LEPTONS.values()]
            if self.clock.T_ref >= T_QUARK:
                targets += [(m, q * q, 3, True) for m, q in QUARKS.values()]
        else:
            targets = [(self.m_gev, 1.0, 1, False)]
        # fermions cross m/T ~ 0.1 inside the window: hermgauss throughout (beans/particle.py)
        self.partners = [partner(0.0, 2, True)] + [
            partner(m, 4 * n_c, False, quadrature="hermgauss") for m, _, n_c, _ in targets
        ]
        particles = [*self.particles, *self.partners]
        if primakoff:
            mg = PhotonMass()
            terms = [
                Primakoff(
                    (0, 2 + k),
                    (1, 2 + k),
                    particles,
                    g_gev=float(a.g_gev),
                    m_gev=m,
                    q2=q2,
                    n_c=n_c,
                    quark=quark,
                    clock=self.clock,
                    photon_mass=mg,
                    row_factor=self._row_factor,
                )  # fmt: skip
                for k, (m, q2, n_c, quark) in enumerate(targets)
            ]
        else:
            c = 4 * math.pi * ALPHA * self.m_gev**2 / (2 * float(a.fa_gev) ** 2)
            terms = [
                LeptonAnnihilation((0, 1), (2, 2), particles, c, self._row_factor),
                LeptonCompton((0, 2), (1, 2), particles, c, self._row_factor),
            ]
        self.bath = self._make_bath(particles, clock=self.clock, terms=terms)
        self._init_march()
        self.curves = {k: [] for k in ("x_clock", "T_gev", "dneff")}
        T0, T1 = (self.clock.temperature(lx) for lx in (self.logx0, self.logx_max))
        cs = self._eval_couplings()
        LOGGER.info(
            f"ALP channel {self.channel}: T {T0:.4g} -> {T1:.4g} GeV, logx {self.logx0:.4f} -> "
            f"{self.logx_max:.4f}, {len(cs)} coupling rows {cs[0]:.4g} .. {cs[-1]:.4g}"
        )

    def _clock_range(self):
        """To x_end = m/T on the SM plan; evolution.logx_max, when set, cuts it."""
        ev = self.cfg.evolution
        lo = math.log(self.clock.x0)
        if ev.logx_max is not None:
            return lo, float(ev.logx_max)
        return lo, self.clock.logx_of(float(self.cfg.model.alp_coupling.x_end))

    def _trajectory_particles(self):
        return [*self._trajectory_modules(), *self.partners]

    def _pretrain_prepare(self):
        """The freeze-in seed at x0: a lepton run from F = 0 at T -> inf (C/H ∝ 1/T), a Primakoff
        run seed_efolds below T_in from F = 0 there (C/H ∝ T, yield kappa (e^d - 1))."""
        super()._pretrain_prepare()
        bath, c0 = self.bath, self.condition0
        for p in bath.particles:
            p.set_logx(self.logx0)
            p.prepare(c0)
        y = torch.logspace(*SEED_Y, device=c0.device, dtype=c0.dtype)
        hubble = self.clock.hubble(self.logx0)
        self.seed = FreezeInIC.from_terms(self.particles[0], bath.process_list, y, hubble)
        d = float(self.cfg.model.alp_coupling.seed_efolds)
        self.seed_scale = math.expm1(d) if self.channel == "primakoff" else 1.0
        log_n = float(self._boundary_log_n(self.particles[0], c0))
        LOGGER.info(
            f"ALP seed at x0: kappa(y=1) {float(self.seed.kappa(y.new_ones(1))):.3e}, scale "
            f"{self.seed_scale:.4g}, n/n_eq {math.exp(log_n):.4e}"
        )

    def _boundary_seed(self, particle, condition):
        s = self.seed_scale * self._row_factor(condition)  # kappa ∝ the row's rate
        return lambda y: self.seed.occupancy(y, s), self.seed.log_number(s)

    @torch.no_grad()
    def dneff_rows(self, logx, conditions):
        """Delta N_eff per condition row at logx."""
        alp = self.particles[0]
        alp.set_logx(logx)
        alp.prepare(conditions)
        rho = alp.get_energy_density().reshape(-1).cpu().numpy()
        alp.prepare(self.condition0)
        return delta_neff(rho, self.clock.tau(logx), self.clock.temperature(logx))

    def _readout(self, logx):
        """Delta N_eff per eval row at a committed logx."""
        c = self.curves
        c["x_clock"].append(math.exp(logx))
        c["T_gev"].append(self.clock.temperature(logx))
        c["dneff"].append(self.dneff_rows(logx, self.eval_conditions).tolist())

    def _record_start(self):
        self._readout(self.logx0)

    def _append_march_curves(self, logx, dlogx, state):
        self._readout(logx)

    def _step_line_extra(self, state, held):
        c = self.curves
        return [
            *super()._step_line_extra(state, held),
            f"T={c['T_gev'][-1]:.4g}GeV dNeff={c['dneff'][-1][len(c['dneff'][-1]) // 2]:.5e}",
        ]

    def train(self):
        super().train()
        self._save_npz()

    def _save_npz(self):
        cfg, a = self.cfg, self.cfg.model.alp_coupling
        if not cfg.save or not self.curves["dneff"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}  # dneff: (commits, rows)
        arrays["coupling"] = np.asarray(self._eval_couplings())
        coupling = (
            {"g_gev": float(a.g_gev), "t_in_gev": float(a.t_in_gev)}
            if self.channel == "primakoff"
            else {"fa_gev": float(a.fa_gev)}
        )
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            channel=self.channel,
            m_gev=self.m_gev,
            x0=self.clock.x0,
            seed_efolds=float(a.seed_efolds),
            log_width=float(a.log_width),
            **coupling,
        )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(
            f"Delta N_eff ({coupling}): {arrays['dneff'][-1][len(arrays['coupling']) // 2]:.6e}"
        )
        LOGGER.info(f"Wrote npz {save_npz(cfg.run_dir, 'alp', arrays)}")
