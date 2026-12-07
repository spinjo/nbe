"""Scenario iia of arXiv:2603.22391: an equilibrium scalar phi + dark photon A' in the EM bath.

The pair has no collision terms, so it enters only through the EM equation of state.
"""

import math

import torch
from omegaconf import open_dict

from beans.condition import ConditionPrior, LinearAxis, LogAxis
from beans.particle import kseries_moments
from experiments.neff.analytic import neff_from_densities
from experiments.neff.experiment import NeffATAOExperiment, neutrino_fd
from experiments.neff.particle import EMParticle

PHI_DOFS, AP_DOFS = 2, 3


class ThermalScalarEMParticle(EMParticle):
    """EMParticle plus massive mu=0 bosons {dofs, mass, r_scaled}, sharing T_EM."""

    def __init__(self, extra_species, extra_n_dist: int = 100, **kwargs):
        super().__init__(**kwargs)
        # "mass" scales every species mass; "r" retunes the r_scaled ones from the mid r to r(c)
        self._r_mid = self.condition_prior.axes["r"].mid if "r" in self.condition_prior else None
        me = float(self._mass)  # a species' comoving mass is the electron's times m_i/m_e
        species = []
        for spec in extra_species:
            assert float(spec["mass"]) > 0.0, "a massless species belongs in photon_dofs"
            species.append((float(spec["dofs"]), float(spec["mass"]) / me, bool(spec["r_scaled"])))
        # plain floats: a buffer read would sync inside every natgrad forward
        self._extra_species = tuple(species)
        assert self._r_mid is None or any(r_scaled for *_, r_scaled in self._extra_species), (
            "an r axis is conditioned on but no species is r_scaled"
        )
        self.register_buffer(
            "_extra_k", torch.arange(1, extra_n_dist + 1).double(), persistent=False
        )

    def extra_mass_factors(self, control):
        """(mass-prior factor, r(c)/r_mid) per control row, a plain 1.0 where that axis is off."""
        prior = self.condition_prior
        scale = prior.value("mass", control) if "mass" in prior else 1.0
        r_factor = 1.0 if self._r_mid is None else prior.value("r", control) / self._r_mid
        return scale, r_factor

    def extra_rho_P(self, T, mass, scale=1.0, r_factor=1.0):
        """(rho, P) summed over the extra species."""
        rho_tot = P_tot = torch.zeros_like(T)
        for dofs, ratio, r_scaled in self._extra_species:
            m_i = mass * ratio * scale * (r_factor if r_scaled else 1.0)
            _, _, rho_i, P_i = kseries_moments(T, torch.zeros_like(T), m_i, dofs, self._extra_k)
            rho_tot, P_tot = rho_tot + rho_i, P_tot + P_i
        return rho_tot, P_tot

    def extra_reference(self):
        """extra_rho_P at condition0 as a (T, mass) callable on this particle's device."""
        dev = self._extra_k.device
        return lambda T, mass: self.extra_rho_P(T.to(dev), mass.to(dev))

    def _eos(self, T, mass, control):
        rho, trace = super()._eos(T, mass, control)
        rho_x, P_x = self.extra_rho_P(T, mass, *self.extra_mass_factors(control))
        return rho + rho_x, trace + rho_x - 3 * P_x

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        # eta/number stay the ideal electron's: the extra species are separate
        rho_x, P_x = self.extra_rho_P(
            self.get_temperature(), self.mass_vac, *self.extra_mass_factors(condition)
        )
        self.energy_density = self.energy_density + rho_x
        self.pressure_density = self.pressure_density + P_x


class NeffThermalScalarExperiment(NeffATAOExperiment):
    """The ATAO neff march with phi and A' in the EM bath, optionally conditioned on (m_phi, r).

    The matter term never sees phi/A'. mixing=false zeros the angles: the bath's no-mixing limit.
    """

    def neff_expected(self):
        # no closed form with phi/A' in the bath, so the results page gets no reference line
        return None, None

    def _condition_counts(self):
        # gate_points decouples the grids: the gate walks its points in a loop and stays small
        ev = self.cfg.evaluation
        return {"mass": int(ev.num_masses), "r": int(ev.num_r)}, ev.gate_points

    def init_physics_pre(self):
        ts = self.cfg.model.thermalscalar
        if not ts.mixing:
            mix = self.cfg.model.mixing
            mix.sin2_th12 = mix.sin2_th13 = mix.sin2_th23 = 0.0
        super().init_physics_pre()
        # m_phi(c) = m_phi * 10**(width*c); width=0 drops the axis for a per-point march
        mass_width = float(ts.log_mass_width)
        mass = LogAxis(mass_width) if mass_width > 0.0 else None
        r = None if ts.r_bounds is None else LinearAxis(*ts.r_bounds)
        assert r is None or mass is not None, "thermalscalar.r_bounds needs log_mass_width > 0"
        self.condition_prior = ConditionPrior(mass=mass, r=r)
        if self.condition_prior.dim:
            assert not neutrino_fd(self.cfg), "equilibrium_fd neutrinos have no condition channel"
            for mod in self.cfg.particles.modules:
                mod.condition_dim = self.condition_prior.dim

        # the A' mass is baked at the centre r; the particle rescales it to r(c)
        self.r_centre = float(ts.r) if r is None else r.mid
        m_phi = float(ts.m_phi)
        species = [
            {"dofs": PHI_DOFS, "mass": m_phi, "r_scaled": False},
            {"dofs": AP_DOFS, "mass": self.r_centre * m_phi, "r_scaled": True},
        ]
        e = self.cfg.electron_particle
        with open_dict(e):
            e._target_ = "experiments.neff.experiment_thermalscalar.ThermalScalarEMParticle"
            e.extra_species = species
            e.condition_dim = self.condition_prior.dim

    def init_physics_post(self):
        super().init_physics_post()
        m = self.cfg.model
        # the reference must share the march's EoS and its k-truncation
        self._ref_extra = self.electron.extra_reference()
        self.T_EM_asymptote = self._asymptote()

        prior, c = self.condition_prior, self.eval_conditions
        scales = prior.value("mass", c).tolist() if "mass" in prior else [1.0] * c.shape[0]
        self.eval_masses = [float(m.thermalscalar.m_phi) * s for s in scales]
        self.eval_r = prior.value("r", c).tolist() if "r" in prior else None

        T0 = float(self.electron.temperature)
        T_start = T0 * float(m.electron.mass0) / math.exp(self.logx0)  # T at x0, in m_e's units
        assert T_start > 10.0, f"x0 at T = {T_start:.3g} MeV is past weak freeze-out"

    @torch.no_grad()
    def _endpoint_neff(self):
        """N_eff per eval control point; ends at condition0."""
        for p in (self.electron, self.photon, *self.particles):
            p.prepare(self.eval_conditions)
        rho_em = self.photon.get_energy_density() + self.electron.qed_energy_density
        e_tot = sum(nu.get_energy_density() for nu in self.particles)
        neff = neff_from_densities(e_tot, rho_em).tolist()
        for p in (self.electron, self.photon, *self.particles):
            p.prepare(self.condition0)
        return neff

    def npz_arrays_extra(self):
        if not self.condition_prior.dim:
            return {}
        arrays = {"m_phi": self.eval_masses, "neff_by_mass": self._endpoint_neff()}
        if self.eval_r is not None:
            arrays["r_by_point"] = self.eval_r
        return arrays

    def npz_meta_extra(self):
        ts = self.cfg.model.thermalscalar
        return dict(
            **super().npz_meta_extra(),
            thermalscalar_m_phi=float(ts.m_phi),
            # the centre r under r conditioning; per-point r is in r_by_point
            thermalscalar_r=self.r_centre,
            thermalscalar_r_bounds=None if ts.r_bounds is None else [float(v) for v in ts.r_bounds],
            thermalscalar_log_mass_width=float(ts.log_mass_width),
        )
