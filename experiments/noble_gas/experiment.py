"""Non-relativistic noble gas mixture in a flat box (App. E, Munafo et al. 2014 Sec. 5.1):
hard-sphere elastic scattering from Maxwell-Boltzmann initial conditions, marched in time t in
logx's place.

Inputs are SI (kg, m, kg/m^3, K, s). The classical NR equation depends only on m_a/m_b, T_a/T_b and
n_b sigma_ab sqrt(T/m) t, so the run uses code units (hbar = c = k_B = 1) with
  T_1(0) = 1, n_1 = 1, m_1 = m_over_T,  time unit t0 = 1/(n_1 pi d_1^2 sqrt(k_B T_1(0)/m_1)),
i.e. a fictitious speed of light at m_1 c^2 = m_over_T k_B T_1(0). Corrections are O(T/m)."""

import json
import math

import numpy as np
import torch
from omegaconf import OmegaConf

from experiments.base_experiment import BaseExperiment
from experiments.march_experiment import MarchingExperiment
from experiments.noble_gas.plots import eval_plotter, train_plotter
from experiments.pretrain import enforce_pretrain_gate
from experiments.provenance import run_meta

K_B = 1.380649e-23  # J/K
K_MAX = 40.0  # moment grid reaches kinetic energy K_MAX * max T_a(0)
N_GRID = 4000


def maxwell_f(y, mass, temperature, density):
    """Eq. (75): n (2 pi/(m T))^(3/2) exp(-y^2/(2 m T)), per degree of freedom."""
    norm = density * (2 * math.pi / (mass * temperature)) ** 1.5
    return norm * torch.exp(-(y**2) / (2 * mass * temperature))


def code_units(masses, diameters, mass_densities, temperatures, m_over_T):
    """SI species -> code (mass, T, n, d) per species and the time unit t0 [s]; species 1 sets
    the reference. n_code sigma_code v_code = n sigma v t0 for every pair."""
    m, d = np.asarray(masses, float), np.asarray(diameters, float)
    T, n = np.asarray(temperatures, float), np.asarray(mass_densities, float) / m
    t0 = 1 / (n[0] * math.pi * d[0] ** 2 * math.sqrt(K_B * T[0] / m[0]))
    code = dict(
        mass=m_over_T * m / m[0],
        T=T / T[0],
        n=n / n[0],
        d=d / d[0] * m_over_T**0.25 / math.sqrt(math.pi),
    )
    return code, dict(t0=t0, T=T[0], n=n[0])


class NobleGasExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    CLOCK = "t"
    CLOCK_LABEL = r"$t/t_0$"
    LOG_CLOCK = False
    RELIC_METER = False

    def init_physics_pre(self):
        m = self.cfg.model
        code, self.unit = code_units(
            m.masses, m.diameters, m.mass_densities, m.temperatures, float(m.m_over_T)
        )
        self.diameters = [float(x) for x in code["d"]]
        # (m_a, T_a(0), n_a(0)) in code units; T_a(0) is also species a's momentum unit
        self.species = [
            (float(a), float(b), float(c))
            for a, b, c in zip(code["mass"], code["T"], code["n"], strict=True)
        ]
        for mass, T0, _ in self.species:
            p = OmegaConf.to_container(self.cfg.particle0, resolve=True)
            p["mass"], p["temperature"] = mass, T0
            self.cfg.particles.modules.append(OmegaConf.create(p))

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles, diameters=self.diameters)
        self._init_march()
        T_hi = max(T0 for _, T0, _ in self.species)
        self.moment_grids = [
            torch.linspace(0.0, math.sqrt(2 * mass * K_MAX * T_hi), N_GRID + 1)[1:].to(
                self.device, dtype=self.dtype
            )
            for mass, _, _ in self.species
        ]
        self.curves = {"t": [], "n": [], "T": []}

    def _clock_range(self):
        return 0.0, float(self.cfg.model.t_max) / self.unit["t0"]

    def _index(self, particle):
        return next(i for i, p in enumerate(self.particles) if p is particle)

    def _boundary_target(self, particle, y):
        return particle.g_weight(y) * maxwell_f(y, *self.species[self._index(particle)])

    @torch.no_grad()
    def _moments(self):
        """Per species (n_a, T_a), T_a = <y^2>/(3 m_a) of Eq. (75), on the prepared B=1 state."""
        ns, Ts = [], []
        for particle, y, (mass, _, _) in zip(
            self.particles, self.moment_grids, self.species, strict=True
        ):
            g = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
            ns.append(particle.get_number_density().item())
            Ts.append(float(torch.trapezoid(y**2 * g, y) / torch.trapezoid(g, y)) / (3 * mass))
        return ns, Ts

    def _check_pretrain_gate(self):
        def evaluate():
            for particle in self.particles:
                particle.prepare(self.condition0)
            ns, Ts = self._moments()
            rels = [
                max(abs(n / n0 - 1), abs(T / T0 - 1))
                for n, T, (_, T0, n0) in zip(ns, Ts, self.species, strict=True)
            ]
            worst = max(rels)
            desc = (
                f"Pretrain gate at t=0: max|n/n0-1|,|T/T0-1| {worst:.2%} "
                f"(per species {' '.join(f'{r:.2%}' for r in rels)}), "
                f"tol {float(self.cfg.pretrain.gate_tol):.2%}"
            )
            return worst, desc

        enforce_pretrain_gate(
            self,
            evaluate,
            lambda: BaseExperiment.train(self),
            fail_hint="boundary condition missed the Maxwell-Boltzmann IC; refusing to march",
        )

    def _record_curve(self, t):
        ns, Ts = self._moments()
        self.curves["t"].append(t)
        self.curves["n"].append(ns)
        self.curves["T"].append(Ts)

    def _record_start(self):
        for particle in self.particles:
            particle.set_logx(self.logx_start)
            particle.prepare(self.condition0)
        self._record_curve(self.logx_start)

    def _append_march_curves(self, t, dt, state):
        self._record_curve(t)  # _march_moments left the committed state prepared at B=1

    def _training_plot_extra(self):
        m = self.cfg.model
        meta = run_meta(self.cfg, device=self.device, wall_s=self.march_wall_s)
        u = self.unit
        curves = {  # SI
            "t": np.array(self.curves["t"]) * u["t0"],  # s
            "n": np.array(self.curves["n"]).T * u["n"],  # m^-3, (species, steps)
            "T": np.array(self.curves["T"]).T * u["T"],  # K
            "species": np.array(list(m.species)),
            "masses": np.array(m.masses, dtype=float),
            "diameters": np.array(m.diameters, dtype=float),
            "mass_densities": np.array(m.mass_densities, dtype=float),
            "temperatures": np.array(m.temperatures, dtype=float),
            "m_over_T": float(m.m_over_T),
            "t0": u["t0"],
            "meta": json.dumps(meta),
        }
        return dict(curves=curves)
