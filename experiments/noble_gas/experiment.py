"""Noble gas mixture in a flat box (2608.23022 App. E, Munafo et al. 2014 Sec. 5.1), marched in time
t. SI inputs; code units T_1(0) = n_1 = 1, m_1 = m_over_T (a fictitious c, corrections O(T/m)) and
time unit t0 = 1/(n_1 pi d_1^2 sqrt(k_B T_1(0)/m_1))."""

import json
import math

import numpy as np
import torch
from omegaconf import OmegaConf

from experiments.base_experiment import BaseExperiment
from experiments.march_experiment import MarchingExperiment
from experiments.noble_gas.plots import train_plotter
from experiments.pretrain import enforce_pretrain_gate
from experiments.provenance import run_meta

K_B = 1.380649e-23  # J/K
K_MAX = 40.0  # moment grid reaches kinetic energy K_MAX * max T_a(0)
N_GRID = 4000


def maxwell_f(y, mass, temperature, density):
    """2608.23022 Eq. (75): n (2 pi/(m T))^(3/2) exp(-y^2/(2 m T)), per degree of freedom."""
    norm = density * (2 * math.pi / (mass * temperature)) ** 1.5
    return norm * torch.exp(-(y**2) / (2 * mass * temperature))


def code_units(masses, diameters, mass_densities, temperatures, m_over_T):
    """SI -> per-species code (m_a, T_a(0), n_a(0)), code diameters, and the SI units (t0, T, n);
    n_code sigma_code v_code = n sigma v t0 for every pair."""
    m, d = np.asarray(masses, float), np.asarray(diameters, float)
    T, n = np.asarray(temperatures, float), np.asarray(mass_densities, float) / m
    t0 = 1 / (n[0] * math.pi * d[0] ** 2 * math.sqrt(K_B * T[0] / m[0]))
    species = np.stack([m_over_T * m / m[0], T / T[0], n / n[0]], axis=1).tolist()
    code_d = (d / d[0] * m_over_T**0.25 / math.sqrt(math.pi)).tolist()
    return species, code_d, dict(t0=t0, T=T[0], n=n[0])


class NobleGasExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    CLOCK = "t"
    CLOCK_LABEL = r"$t/t_0$"
    LOG_CLOCK = False
    RELIC_METER = False

    def init_physics_pre(self):
        m = self.cfg.model
        # T_a(0) is also species a's momentum unit
        self.species, self.diameters, self.unit = code_units(
            m.masses, m.diameters, m.mass_densities, m.temperatures, float(m.m_over_T)
        )
        p0 = OmegaConf.to_container(self.cfg.particle0, resolve=True)
        self.cfg.particles.modules = [
            dict(p0, mass=mass, temperature=T0) for mass, T0, _ in self.species
        ]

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

    def _boundary_target(self, particle, y):
        species = self.species[list(self.particles).index(particle)]
        return particle.g_weight(y) * maxwell_f(y, *species)

    @torch.no_grad()
    def _temperatures(self):
        """Per species T_a = <y^2>/(3 m_a) of Eq. (75), on the prepared B=1 state."""
        Ts = []
        for particle, y, (mass, _, _) in zip(
            self.particles, self.moment_grids, self.species, strict=True
        ):
            g = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
            Ts.append(float(torch.trapezoid(y**2 * g, y) / torch.trapezoid(g, y)) / (3 * mass))
        return Ts

    def _check_pretrain_gate(self):
        def evaluate():
            ns = self._march_moments(self.logx0)["n_species"]
            rels = [
                max(abs(n / n0 - 1), abs(T / T0 - 1))
                for n, T, (_, T0, n0) in zip(ns, self._temperatures(), self.species, strict=True)
            ]
            worst, per = max(rels), " ".join(f"{r:.2%}" for r in rels)
            tol = float(self.cfg.pretrain.gate_tol)
            desc = f"max|n/n0-1|,|T/T0-1| {worst:.2%} ({per}), tol {tol:.2%}"
            return worst, f"Pretrain gate at t=0: {desc}"

        enforce_pretrain_gate(self, evaluate, lambda: BaseExperiment.train(self))

    def _record_start(self):
        self._append_march_curves(self.logx_start, None, self._march_moments(self.logx_start))

    def _append_march_curves(self, t, dt, state):
        self.curves["t"].append(t)
        self.curves["n"].append(state["n_species"])
        self.curves["T"].append(self._temperatures())  # _march_moments left the state at B=1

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
