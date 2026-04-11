"""Collision operator for fixed-time systems."""

import math

import torch
from madspace import TPropagatorMapping

from beans.bath import Bath
from beans.physics.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from experiments.phi4.amplitude import get_amp_NLO


class SingleParticle(Bath):
    def __init__(
        self,
        particle,
        coupling,
        mP,
        mass0,
        include_NLO=False,
        cfg_NLO=None,
        normalize=False,
    ):
        super().__init__()
        self.particle = particle
        self.coupling = coupling
        self.mP = mP
        self.mass0 = mass0
        self.include_NLO = include_NLO
        self.cfg_NLO = cfg_NLO
        self.normalize = normalize

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

        if self.include_NLO:

            def thermal_mass(cache: str = "default"):
                return self.coupling * self.particle.get_eta_density(cache=cache).detach()

            self.particle.set_thermal_mass_func(thermal_mass)

    def clear_cache(self, cache=None):
        self.particle.clear_cache(cache=cache)

    def fill_cache(self, x, cache="default"):
        self.particle.fill_cache(x, cache=cache)

    def get_boltzmann_violation(self, nsamples, cache="default", diagnostics=False):
        y1, _ = self.particle.sample(nsamples=1, cache=cache)
        logprob_outer = self.particle.get_log_prob(y1, cache=cache)

        df_dx = self.get_df_dx(y1, cache=cache)
        integrand, logprob_inner, integrand_pls, integrand_mns = self.get_collision_operator(
            y1, nsamples, cache=cache
        )
        hubble_x = self.get_hubble_x(cache=cache)
        violation = df_dx - integrand / hubble_x

        importance_weight = self._get_importance_weight(y1, cache=cache)
        eta_mean = self.particle.get_eta_density(cache=cache).unsqueeze(-1)
        Gamma_mean = torch.mean(
            importance_weight * (integrand_pls + integrand_mns), dim=-1, keepdim=True
        )
        normalization = eta_mean.sqrt() / Gamma_mean.clamp(min=self.particle.tiny)
        violation = violation * importance_weight
        if self.normalize:
            violation = violation * normalization

        diagnostics_dict = {}
        if diagnostics:
            diagnostics_dict["df_dx"] = torch.mean(importance_weight * df_dx, dim=-1, keepdim=True)
            diagnostics_dict["1/H_x"] = torch.mean(
                importance_weight / hubble_x, dim=-1, keepdim=True
            )
            diagnostics_dict["C"] = torch.mean(importance_weight * integrand, dim=-1, keepdim=True)
            diagnostics_dict["Gamma_pls"] = torch.mean(
                importance_weight * integrand_pls, dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_mns"] = torch.mean(
                importance_weight * integrand_mns, dim=-1, keepdim=True
            )
            diagnostics_dict["normalization"] = normalization
            diagnostics_dict["Delta"] = torch.mean(violation, dim=-1, keepdim=True)

        return violation, logprob_inner, logprob_outer, diagnostics_dict

    @torch.enable_grad()
    def get_df_dx(self, y1, cache="default"):
        x = self.particle.cache[cache]["x"].clone()
        x.requires_grad_()
        self.fill_cache(x, cache="df/dx")
        f = self.particle.get_f(y1, cache="df/dx")
        f = f.squeeze(dim=-1)

        df_dx = torch.autograd.grad(
            outputs=f,
            inputs=x,
            grad_outputs=torch.ones_like(f),
            create_graph=True,
            retain_graph=True,
        )[0]
        df_dx = df_dx.unsqueeze(-1)
        return df_dx

    def get_hubble_x(self, cache="default"):
        # Note: mP is non-comoving and we compute the comoving hubble constant, so the factors of x are correct
        mP = self.mP / self.mass0  # comoving modulo factor of x
        grav = 1 / mP**2
        rho_total = self.particle.get_energy_density(cache).unsqueeze(-1)
        hubble = (8 * math.pi / 3 * grav * rho_total) ** 0.5
        return hubble

    def get_collision_operator(self, y1, nsamples, cache="default"):
        p, det = self._sample_phase_space(y1, nsamples, cache=cache)
        Lambda, Lambda_pls, Lambda_mns = self._get_Lambda(p, cache=cache)
        amplitude = self._get_amplitude(p, cache=cache)
        energy_factor = 1 / (2 * self.particle.get_energy(y1, cache=cache))
        integrand = amplitude * Lambda * det * energy_factor
        integrand_pls = amplitude * Lambda_pls * det * energy_factor
        integrand_mns = amplitude * Lambda_mns * det * energy_factor

        # score function required for extra loss term that ensures correct gradients
        y2 = p[..., 1, 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        logprob = self.particle.get_log_prob(y2, cache=cache)
        return integrand, logprob, integrand_pls, integrand_mns

    def _sample_phase_space(self, y1, nsamples, cache="default"):
        # generate initial state (in lab frame)
        y2, log_prob_y2 = self.particle.sample(nsamples=nsamples, cache=cache)
        phi1, theta1, _ = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particle.get_energy(y1, cache=cache)
        E2 = self.particle.get_energy(y2, cache=cache)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # generate final state (in madspace 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [self.particle.get_mass(cache).unsqueeze(-1).expand(*e_cm.shape)] * 2
        r1, r2 = torch.rand((*e_cm.shape, 2), device=y1.device).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1) for x in inputs]
        p, det_out = self._madspace_map(inputs, y1.device)
        p = p.view(y1.shape[0], nsamples, 4, 4)
        det_out = det_out.view(p.shape[0], nsamples)
        det_out *= (2 * math.pi) ** -2  # madspace convention

        # boost from madspace 'z-aligned' frame back to lab frame
        _, trafo_inv = trafo_to_z_axis(p1, p2)
        mask = (det_out < self.particle.tiny).unsqueeze(-1).unsqueeze(-1).expand_as(p)
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        p_lab[..., 0, :] = p1  # overwrite initial states because madspace assumes mass=0
        p_lab[..., 1, :] = p2
        p_lab[mask] = 0.0

        # collect determinant
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in2 = log_prob_y2.exp() * prob_angles2
        det = det_out * diff_in2 / prob_in2.clamp(min=self.particle.tiny)
        return p_lab, det

    def _madspace_map(self, inputs, device):
        on_cuda = device.type == "cuda"

        if on_cuda:
            torch.cuda.synchronize(device)
        p_list, det = self.mapping.map_forward(inputs)
        if on_cuda:
            torch.cuda.synchronize(device)

        p = torch.stack(p_list, dim=-2)
        det = det.clone()

        # e_cm<1e-80 and e_cm>1e39 yield nonzero values, but don't contribute physically, so set them to zero
        det = torch.where(torch.isfinite(det), det, torch.zeros_like(det))

        if on_cuda:
            torch.cuda.current_stream(device).synchronize()
        return p, det

    def _get_Lambda(self, p, cache="default"):
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        ys = ys.clamp(min=self.particle.y_min).unbind(dim=-1)
        fs = [self.particle.get_f(y, cache=cache) for y in ys]
        f1, f2, f3, f4 = fs

        sign = self.particle.sign
        Lambda_pls = f1 * f2 * (1 + sign * f3) * (1 + sign * f4)
        Lambda_mns = f3 * f4 * (1 + sign * f1) * (1 + sign * f2)

        Lambda = Lambda_pls - Lambda_mns
        return Lambda, Lambda_pls, Lambda_mns

    def _get_importance_weight(self, y1, cache="default"):
        # d3y1 differential
        diff_y1 = y1**2 / (2 * math.pi**2)
        logprob_y1 = self.particle.get_log_prob(y1, cache=cache)
        importance_weight = diff_y1 / logprob_y1.exp().clamp(min=self.particle.tiny)
        return importance_weight

    def _get_amplitude(self, p, cache: str = "default"):
        # polarization summed amplitude
        amp_LO = self.coupling**2 / 2  # symmetry factor for identical particles
        if self.include_NLO:
            mu2 = self.particle.temperature**2
            couplings = {(0, 0): self.coupling**2}
            amp_NLO = get_amp_NLO(
                p, "self", couplings, [self.particle], 0, 0, mu2, cache, cfg_NLO=self.cfg_NLO
            )
        else:
            amp_NLO = 0.0
        amp = amp_LO + amp_NLO
        return amp

    @torch.no_grad()
    def get_fluid_violation(self, nsamples, cache="default"):
        # LHS: moments of the distribution function (standard 'fluid equation')
        x = self.particle.cache[cache]["x"].clone()
        with torch.enable_grad():
            x.requires_grad_()
            self.fill_cache(x, cache="drho/dx")
            rho = self.particle.get_energy_density(cache="drho/dx")
            drho_dx = torch.autograd.grad(
                outputs=rho,
                inputs=x,
                grad_outputs=torch.ones_like(rho),
            )[0]
        rho = self.particle.get_energy_density(cache=cache)
        pressure = self.particle.get_pressure_density(cache=cache)
        fluid_violation = drho_dx - (rho - 3 * pressure) / x.clamp(min=self.particle.tiny)

        # RHS: energy density transfer
        y1, _ = self.particle.sample(nsamples=1, cache=cache)
        integrand, _, _, _ = self.get_collision_operator(y1, nsamples, cache=cache)
        hubble_x = self.get_hubble_x(cache=cache)
        importance_weight = self._get_importance_weight(y1, cache=cache)
        moment = self.particle.get_energy(y1, cache=cache)
        energy_transfer = importance_weight * moment * integrand / hubble_x
        energy_transfer = energy_transfer.mean(dim=-1, keepdim=True)
        return fluid_violation, energy_transfer

    def get_boundary_condition_naive(self, nsamples, cache="boundary"):
        y, _ = self.particle.sample(nsamples=nsamples, cache=cache)
        Phi = self.particle.get_Phi(y, cache=cache)
        energy = self.particle.get_energy(y, cache=cache)
        Phi_expected = (energy - self.particle.chem_pot) / self.particle.temperature
        violation = Phi / Phi_expected - 1
        penalties = [violation.mean(dim=-1)]
        return penalties

    def get_boundary_condition_minimal(self, cache="boundary"):
        eta_ratio = self.particle.get_eta_density(cache=cache) / self.particle.eta_density_equi(
            cache=cache
        )
        energy_ratio = self.particle.get_energy_density(
            cache=cache
        ) / self.particle.energy_density_equi(cache=cache)
        eta_penalty = eta_ratio - 1
        energy_penalty = energy_ratio - 1
        penalties = [eta_penalty, energy_penalty]
        return penalties
