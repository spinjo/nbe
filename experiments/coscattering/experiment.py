"""Singlet-triplet coscattering of 1910.01549: psi1 and the triplet psi2 against the SM bath,
marched from equilibrium at x0 to x_phys = model.x_end. One point (model.m_gev, M_gev, theta), or
the box around the Omega h^2 = 0.12 surface (model.box), every row in its own units."""

import json
import math

import numpy as np
import torch
from omegaconf import open_dict

from experiments.base_experiment import apply_species_spec
from experiments.gstar import RowSMClock, SMClock, degrees_of_freedom
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz
from nbe.condition import ConditionPrior, LinearAxis

from . import amplitudes as amp
from . import surface
from .bath import Psi2Sector, Psi2State, partner, rows, set_row_mass
from .plots import train_plotter
from .processes import names, processes

VARIANTS = ("learned", "eq_mu")


class CoscatteringExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.variant in VARIANTS, f"model.variant must be one of {VARIANTS}"
        self.psi2_split = bool(m.psi2_split)
        self.setup = dict(
            g2=float(m.g2),
            boson_channels=bool(m.boson_channels),
            top_channels=bool(m.top_channels),
            annihilation=str(m.annihilation),
            psi2_split=self.psi2_split,
        )
        self.point = (float(m.m_gev), float(m.M_gev), float(m.theta))
        dof, box = degrees_of_freedom(m.gstar), None
        if m.box is not None:
            m_range = [float(v) for v in m.box.m_range]
            box = surface.Box(
                m_range,
                float(m.box.dm_min),
                float(m.box.dm_frac),
                m.box.u_range,
                dof=dof,
                **self.setup,
            )
            self.point = box.centre()
            LOGGER.info(
                f"box: theta_S {box.theta_s_nodes.min():.4g}..{box.theta_s_nodes.max():.4g}"
            )
        self.box = box
        with open_dict(self.cfg):
            if m.variant == "eq_mu":
                self.cfg.particle0 = self.cfg.eq_mu
            mass = self.point[1] / self.point[0]  # psi2_0's, at the centre row
            apply_species_spec(
                self.cfg.psi2, {}, statistics=amp.DARK_STATISTICS, mass=mass, dofs=amp.G_PSI2
            )
        apply_species_spec(
            self.cfg.particles.modules[0],
            {},
            statistics=amp.DARK_STATISTICS,
            mass=1.0,
            dofs=amp.G_PSI1,
        )
        self.condition_prior = ConditionPrior(
            lm=None if box is None else LinearAxis(*box.lm_range),
            v=None if box is None else LinearAxis(0.0, 1.0),
            u=None if box is None else LinearAxis(*box.u_range),
        )
        for module in self.cfg.particles.modules:  # psi1, psi2
            module.condition_dim = self.condition_prior.dim
        x0 = math.exp(float(self.cfg.evolution.logx_min))
        if box is not None:  # the clock mass is the row's m
            self.clock = RowSMClock(x0, self._lm, box.lm_range, dof)
            self.clock0 = self.clock.at(0.5 * sum(box.lm_range))
            self.m_of = lambda condition: 10.0 ** self._lm(condition)
        else:
            self.clock = self.clock0 = SMClock(x0=x0, m=self.point[0], dof=dof)
            self.m_of = self.point[0]

    def _clock_range(self):
        """evolution.logx_max null: the clock of x_phys = model.x_end, in the box the latest over
        the m nodes."""
        ev = self.cfg.evolution
        if ev.logx_max is not None:
            return float(ev.logx_min), float(ev.logx_max)
        clocks = (
            [self.clock] if self.box is None else [self.clock.at(lm) for lm in self.box.lm_nodes]
        )
        return float(ev.logx_min), max(
            clock.logx_of(float(self.cfg.model.x_end)) for clock in clocks
        )

    def init_particles(self):
        super().init_particles()
        for particle in self.particles:
            particle.clock = self.clock
            particle.constants_per_row = particle.constants_per_row or self.box is not None

    def _condition_counts(self):
        ev = self.cfg.evaluation
        return {"lm": int(ev.num_lm), "v": int(ev.num_dm), "u": int(ev.num_u)}, None

    def _axis(self, name, condition):
        return self.condition_prior.value(name, condition).reshape(-1)

    def _lm(self, condition):
        """log10(m / GeV) per row of the box."""
        return self._axis("lm", condition)

    def dm_of(self, condition):
        """dm = M - m [GeV] per row of the box."""
        return self.box.dm(self._lm(condition), self._axis("v", condition))

    def theta_of(self, condition):
        """theta per row of the box."""
        return self.box.theta(
            self._lm(condition), self._axis("v", condition), self._axis("u", condition)
        )

    def _psi2_0_mass(self, condition):
        """psi2_0's mass [GeV]: the point's, or per row of the box M = m + dm."""
        if self.box is None:
            return self.point[1]
        return rows(self.m_of, condition) + self.dm_of(condition)

    def _temperature(self, logx, condition):
        """The bath T [GeV]: a float, or (B,) in the box."""
        return self.clock.tau(logx, condition) * rows(self.m_of, condition) / math.exp(logx)

    def init_physics_post(self):
        m_of, m0 = self.m_of, self.point[0]
        self.sector = Psi2Sector(self._psi2_0_mass, self._temperature, self.psi2_split)
        psi1, psi2 = self.particles
        named = {"psi1": psi1, "psi2": psi2}
        if self.psi2_split or self.box is not None:
            set_row_mass(psi2, m_of, self.sector.mass)
        if self.psi2_split:  # psi2's states, at their own masses with psi2's mu
            for name, (mass, dofs) in amp.psi2_species(self.point[1], True).items():
                state = Psi2State(psi2, self.clock, mass=mass / m0, dofs=dofs).to(
                    self.device, dtype=self.dtype
                )
                if self.box is not None:
                    set_row_mass(
                        state, m_of, lambda c, logx, name=name: self.sector.states(c)[name][0]
                    )
                named[name] = state
        mb = bool(self.cfg.model.mb_partners)
        bath_names = names(processes(**self.setup))
        for name in bath_names:
            if name not in named:
                named[name] = partner(name, self.clock, m0, mb).to(self.device, dtype=self.dtype)
                if (
                    self.box is not None and amp.PARTNERS[name][1] > 0
                ):  # its mass in the row's units
                    set_row_mass(
                        named[name], m_of, lambda c, logx, mass=amp.PARTNERS[name][1]: mass
                    )
        self.bath = self._make_bath(
            [named[name] for name in bath_names],
            clock=self.clock,
            m_of=m_of,
            theta=self.point[2] if self.box is None else self.theta_of,
            **self.setup,
        )
        self._init_march()
        self.centre = len(self.eval_conditions) // 2  # odd counts: the condition0 row
        self.entropy = self._entropy(self.eval_conditions)
        row_curves = ("Y_psi1_rows", "Y_psi2_rows", "x_phys_rows") if self.box is not None else ()
        self.curves = {k: [] for k in ("x_clock", "x_phys", "Y_psi1", "Y_psi2", *row_curves)}
        m, point = self.cfg.model, ", ".join(f"{v:.4g}" for v in self.point)
        setup = ", ".join(
            f"{k} {v}" for k, v in (self.setup | {"mb_partners": m.mb_partners}).items()
        )
        LOGGER.info(f"coscattering: {m.variant}; (m, M, theta) = ({point}); {setup}")

    def _entropy(self, conditions):
        """Comoving s in T_ref^3, per row in the box."""
        T_ref = (
            self.point[0] if self.box is None else rows(self.m_of, conditions).cpu().numpy()
        ) / self.clock.x0
        return torch.as_tensor(
            2 * math.pi**2 / 45 * self.clock.dof.h_eff(T_ref),
            device=conditions.device,
            dtype=conditions.dtype,
        )

    @torch.no_grad()
    def _yields_at(self, logx, conditions, entropy, chunk=None):
        """(Y_psi1, Y_psi2) per row of conditions at the clock logx, in row chunks; the particles
        back on condition0."""
        n, out = chunk or len(conditions), []
        entropy = entropy.reshape(-1).expand(len(conditions)) if entropy.numel() == 1 else entropy
        for c, s in zip(conditions.split(n), entropy.split(n), strict=True):
            dens = []
            for particle in self.particles:  # psi1, psi2
                particle.set_logx(logx)
                particle.prepare(c)
                dens.append(particle.get_number_density().reshape(-1) / s)
            out.append(torch.stack(dens))
        for particle in self.particles:
            particle.prepare(self.condition0)
        return torch.cat(out, dim=1)

    @torch.no_grad()
    def _append_readout(self, logx):
        rows = self._yields_at(logx, self.eval_conditions, self.entropy).tolist()
        self.curves["x_clock"].append(math.exp(logx))
        self.curves["x_phys"].append(self.clock0.x_phys(logx))
        self.curves["Y_psi1"].append(rows[0][self.centre])
        self.curves["Y_psi2"].append(rows[1][self.centre])
        if self.box is not None:
            self.curves["Y_psi1_rows"].append(rows[0])
            self.curves["Y_psi2_rows"].append(rows[1])
            self.curves["x_phys_rows"].append(
                (math.exp(logx) / self.clock.tau(logx, self.eval_conditions)).tolist()
            )

    def _record_start(self):
        self._append_readout(self.logx_start)

    def _append_march_curves(self, logx, dlogx, state):
        self._append_readout(logx)

    def train(self):
        super().train()
        self._save_yields()

    def _save_yields(self):
        cfg = self.cfg
        if not cfg.save or not self.curves["Y_psi1"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}
        if self.box is not None:
            e = self.eval_conditions
            arrays["theta_rows"] = self.theta_of(e).reshape(-1).cpu().numpy()
            arrays["dm_rows"], arrays["u_rows"] = (
                self.dm_of(e).cpu().numpy(),
                self._axis("u", e).cpu().numpy(),
            )
            arrays["m_rows"] = self.m_of(e).cpu().numpy()
        x = arrays["x_phys"]
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            variant=str(cfg.model.variant),
            point=dict(zip(("m", "M", "theta"), self.point, strict=True)),
            box=None if self.box is None else self.box.meta(),
            mb_partners=bool(cfg.model.mb_partners),
            gstar=str(cfg.model.gstar),
            **self.setup,
        )
        LOGGER.info(
            f"x_phys = {x[-1]:.4g}: Y_psi1 = {arrays['Y_psi1'][-1]:.6e}, "
            f"Y_psi2 = {arrays['Y_psi2'][-1]:.6e}"
        )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves, variant=self.cfg.model.variant)
