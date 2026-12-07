"""Semi-production freeze-in of Bringmann et al. 2103.16572: chi marched against a thermal psi from a freeze-in seed.
model.variant fbe learns chi's f(p); nbe / cbe make chi a (T, mu) species at the bath T / at its own T. With
model.lm_bounds and model.u_bounds one march covers the (lm, u) plane, lm = log10 m_chi/GeV, u = log10 lambda_tr - lm/2,
each row in its own units (RowSMClock)."""

import copy
import json
import math

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from scipy.optimize import brentq

from beans.condition import ConditionPrior, LinearAxis
from beans.particle import EquilibriumParticle
from experiments.base_experiment import apply_species_spec
from experiments.forbidden_dm.bath import partner_scalar
from experiments.forbidden_dm.experiment import (
    OMEGA_PER_Y as OMEGA_PER_Y_100,  # Omega h^2 per Y at m 100 GeV
)
from experiments.freeze_in import FreezeInIC
from experiments.gstar import DOF, RowSMClock, SMClock
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz

from .bath import CHI, PSI
from .plots import eval_plotter, train_plotter

SEED_Y = (-2.5, 2.0, 73)  # log10 y nodes of the seed's kappa tables


class KineticSeed:
    """A freeze-in seed in a (T, mu) species' own shape c e^{-E/T0}, carrying the seed's number. T0 is the bath T, or
    for a species with a learned T the T at which this shape has the seed's mean energy."""

    def __init__(self, particle, seed):
        self.particle, self.seed = particle, seed
        yq, w = seed.quad
        self.T0 = float(particle.temperature)
        if particle.learn_temperature:
            self._match_energy(yq, w)
        n_shape = (w * self._ratio(yq)).sum()
        self.c = float(seed.log_number(yq.new_ones(())).exp() / n_shape)

    def _match_energy(self, yq, w):
        e = self.particle.get_energy(yq)

        def mean_e(occupancy):
            return float((w * occupancy * e).sum() / (w * occupancy).sum())

        target, T = mean_e(self.seed.occupancy(yq, 1.0)), self.T0

        def miss(ln_t0):
            self.T0 = math.exp(ln_t0)
            return mean_e(self._ratio(yq)) - target

        self.T0 = math.exp(brentq(miss, math.log(0.05 * T), math.log(20 * T), xtol=1e-14))

    def _ratio(self, y):
        p = self.particle
        return (-p.get_energy(y) / self.T0).exp() / p._equilibrium_f(y)

    def occupancy(self, y, s):  # the variants are unconditional: s is 1
        return self.c * self._ratio(y)

    def log_number(self, s):
        return self.seed.log_number(s)


class SemiProductionExperiment(MarchingExperiment):
    RELIC_METER = False  # chi far from equilibrium
    VARIANTS = ("fbe", "nbe", "cbe")
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)

    def init_physics_pre(self):
        cfg, m = self.cfg, self.cfg.model
        assert m.variant in self.VARIANTS, f"model.variant must be one of {self.VARIANTS}"
        assert len(cfg.particles.modules) == 1, "chi is the one marched species"
        if m.variant != "fbe":
            with open_dict(cfg):
                cfg.particle0 = apply_species_spec(copy.deepcopy(cfg[m.variant]), cfg.particle0)
        self.m_gev = float(m.m_chi_gev)
        x0 = math.exp(float(cfg.evolution.logx_min))
        self.cond = m.lm_bounds is not None
        assert self.cond == (m.u_bounds is not None), "model.lm_bounds and model.u_bounds go together"
        if not self.cond:
            self.clock = SMClock(x0=x0, m=self.m_gev)
            return
        assert m.variant == "fbe", "the (lm, u) march is fbe only"
        self.condition_prior = ConditionPrior(lm=LinearAxis(*m.lm_bounds), u=LinearAxis(*m.u_bounds))
        with open_dict(cfg):
            cfg.particles.modules[0].condition_dim = self.condition_prior.dim
        self.lm_mid = self.condition_prior.axes["lm"].mid
        assert abs(math.log10(self.m_gev) - self.lm_mid) < 1e-9, "model.m_chi_gev is the lm axis centre"
        self.clock = RowSMClock(x0, self._lm, m.lm_bounds)

    def _condition_counts(self):
        e = self.cfg.evaluation
        return ({"lm": int(e.num_lm), "u": int(e.num_u)} if self.cond else {}), None

    def _lm(self, condition):
        return self.condition_prior.value("lm", condition)

    def _u(self, condition):
        return self.condition_prior.value("u", condition)

    def _lambda_tr(self, condition):
        return 10.0 ** (self._u(condition) + self._lm(condition) / 2)

    def _lambda_fi(self, condition):
        """lambda_fi0(m) e^(-G_S(u)/2): each row near the Omega h^2 = 0.12 surface (model.surface)."""
        sf = self.cfg.model.surface
        ln_g, du = condition.new_zeros(()), self._u(condition) - float(sf.u0)
        for c in sf.ln_g:  # Horner, highest power first
            ln_g = ln_g * du + float(c)
        lfi0 = float(self.cfg.model.lambda_fi) * 10.0 ** (float(sf.m_power) * (self._lm(condition) - self.lm_mid))
        return lfi0 * (-ln_g.exp() / 2).exp()

    def _r(self, condition):  # m_psi / m_chi(c)
        return float(self.cfg.model.m_mediator) * 10.0 ** (self.lm_mid - self._lm(condition))

    def init_particles(self):
        super().init_particles()
        for particle in self.particles:
            if isinstance(particle, EquilibriumParticle):
                particle.clock = self.clock
        if self.cond:  # the reference eta at tau(c) varies over the rows
            self.particles[0].constants_per_row = True

    def init_physics_post(self):
        m = self.cfg.model
        r_of = self._r if self.cond else None
        psi = partner_scalar(float(m.m_mediator), self.clock, bool(m.mb_partners), r_of=r_of)
        rows = dict(lambda_tr=self._lambda_tr, lambda_fi=self._lambda_fi) if self.cond else {}
        self.bath = self._make_bath([*self.particles, psi.to(self.device, dtype=self.dtype)], clock=self.clock, **rows)
        self._init_march()
        self.curves = {k: [] for k in ("x_clock", "x_phys", "Y_dm", "T_dm")}
        m_rows = np.array([self.m_gev])  # the readout rows' clock masses
        if self.cond:
            e = self.eval_conditions
            self.rows = {k: f(e).reshape(-1) for k, f in (("lm", self._lm), ("u", self._u), ("lambda_tr", self._lambda_tr),
                                                          ("lambda_fi", self._lambda_fi), ("r", self._r))}
            m_rows = 10.0 ** self.rows["lm"].cpu().numpy()
        # comoving s per row in its own units T_ref(c) = m(c)/x0
        like = dict(device=self.device, dtype=self.dtype)
        self.entropy = torch.as_tensor(2 * math.pi**2 / 45 * DOF.h_eff(m_rows / self.clock.x0), **like)
        self.m_rows = torch.as_tensor(m_rows, **like)
        c0, box = self.condition0, ""
        r, l_tr, l_fi = float(m.m_mediator), float(m.lambda_tr), float(m.lambda_fi)
        if self.cond:
            r, l_tr, l_fi = (float(f(c0)) for f in (self._r, self._lambda_tr, self._lambda_fi))
            box = f"; (lm, u) box {list(m.lm_bounds)} x {list(m.u_bounds)}, values at its centre"
        LOGGER.info(f"semiproduction: {m.variant}, m_chi {self.m_gev:.4g} GeV, m_psi/m_chi {r:.4g}, lambda_tr {l_tr:.4g}, "
                    f"lambda_fi {l_fi:.4g}, {'MB' if m.mb_partners else 'Bose'} psi{box}")

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        self._build_seed()

    @torch.no_grad()
    def _build_seed(self):
        """FreezeInIC of chi at x0 from psi psi -> chi chi alone."""
        bath, c0 = self.bath, self.condition0
        for p in bath.particles:
            p.set_logx(self.logx0)
            p.prepare(c0)
        y = torch.logspace(*SEED_Y, device=c0.device, dtype=c0.dtype)
        chi = self.particles[CHI]
        terms = [t for t in bath.process_list_by_particle[CHI] if tuple(t.idxs_out) == (PSI, PSI)]
        self.seed = FreezeInIC.from_terms(chi, terms, y, self.clock.hubble(self.logx0, c0))
        if isinstance(chi, EquilibriumParticle):
            self.seed = KineticSeed(chi, self.seed)
        chi.prepare(c0)
        log_n = float(self._boundary_log_n(chi, c0[:1]))
        t0 = f", T0/T {self.seed.T0:.4f}" if isinstance(self.seed, KineticSeed) else ""
        LOGGER.info(f"chi seed at x0: n/n_eq {math.exp(log_n):.4e}{t0}")

    def _seed_scale(self, condition):
        """(B,) the seed's rate per row relative to the centre row: lambda_fi^2 / H at x0."""
        if not self.cond:
            return condition.new_ones(condition.shape[0])
        c0, lx = self.condition0, self.logx0
        h = self.clock.hubble(lx, condition) / self.clock.hubble(lx, c0)
        return (self._lambda_fi(condition).reshape(-1) / self._lambda_fi(c0).reshape(-1)) ** 2 / h

    def _boundary_seed(self, particle, condition):
        s = self._seed_scale(condition)
        return lambda y: self.seed.occupancy(y, s), self.seed.log_number(s)

    @torch.no_grad()
    def _append_readout(self, logx):
        """Per eval row: Y = n/s, T [GeV] = P/n m(c)/x_clock, x_phys = x_clock/tau(c)."""
        c, x = self.curves, math.exp(logx)
        e = self.eval_conditions if self.cond else self.condition0
        chi = self.particles[CHI]
        chi.set_logx(logx)
        chi.prepare(e)
        n = chi.get_number_density().reshape(-1)
        P = chi.get_pressure_density().reshape(-1)
        chi.prepare(self.condition0)
        x_phys = x / torch.as_tensor(self.clock.tau(logx, e), device=n.device, dtype=n.dtype).reshape(-1)
        c["x_clock"].append(x)
        for k, v in (("x_phys", x_phys), ("Y_dm", n / self.entropy), ("T_dm", P / n * self.m_rows / x)):
            c[k].append(v.tolist() if self.cond else float(v[0]))

    def _record_start(self):
        self._append_readout(self.logx_start)

    def _append_march_curves(self, logx, dlogx, state):
        self._append_readout(logx)

    def train(self):
        super().train()
        self._save_yields()

    def _save_yields(self):
        cfg = self.cfg
        if not cfg.save or not self.curves["Y_dm"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}
        omega_per_y = OMEGA_PER_Y_100 * self.m_gev / 100.0
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            **OmegaConf.to_container(cfg.model, resolve=True),
            x0=self.clock.x0,
            omega_per_Y=omega_per_y,
        )
        if self.cond:
            arrays.update({k: v.cpu().numpy() for k, v in self.rows.items()})
            arrays["m_chi_gev"] = 10.0 ** arrays["lm"]
            arrays["omega_per_Y_rows"] = OMEGA_PER_Y_100 * arrays["m_chi_gev"] / 100.0
            meta.update(num_lm=int(cfg.evaluation.num_lm), num_u=int(cfg.evaluation.num_u))
            k = arrays["Y_dm"].shape[1] // 2
            LOGGER.info(f"x_phys {arrays['x_phys'][-1].min():.4g}..{arrays['x_phys'][-1].max():.4g}: centre Y_dm = "
                        f"{arrays['Y_dm'][-1][k]:.6e}, rows {arrays['Y_dm'][-1].min():.4e}..{arrays['Y_dm'][-1].max():.4e}")
        else:
            y = arrays["Y_dm"][-1]
            LOGGER.info(f"x_phys = {arrays['x_phys'][-1]:.4g}: Y_dm = {y:.6e}, Omega h^2 = {omega_per_y * y:.4g}")
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves, m_rows=self.m_rows.cpu().numpy())
