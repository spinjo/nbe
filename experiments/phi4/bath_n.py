"""Collision operator for fixed-time systems."""

import math
import random

import torch
from madspace import TPropagatorMapping

from beans.bath import Bath
from beans.physics.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from experiments.phi4.matrix_element import get_M2_NLO


class NParticles(Bath):
    def __init__(
        self,
        particles,
        coupling_mean,
        coupling_std,
        coupling_seed,
        mP,
        mass0,
        include_NLO=False,
        gamma_scale=False,
    ):
        super().__init__()
        assert not include_NLO
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.include_NLO = include_NLO
        self.gamma_scale = gamma_scale

        self.couplings = {}
        rng = random.Random(coupling_seed)
        for i in range(len(self.particles)):
            for j in range(i, len(self.particles)):
                coupling = max(0, rng.gauss(coupling_mean, coupling_std))
                self.couplings[(i, j)] = coupling
                self.couplings[(j, i)] = coupling

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

        if self.include_NLO:
            for particle in self.particles:

                def thermal_mass(cache: str = "default", particle=particle):
                    return self.coupling * particle.get_eta_density(cache=cache).detach()

                particle.set_thermal_mass_func(thermal_mass)

        self.processes = {}
        idxs = [(i, i, i, i) for i in range(len(self.particles))]
        self.processes["self"] = {"idxs": idxs}
        idxs = [
            (i, i, j, j)
            for i in range(len(self.particles))
            for j in range(len(self.particles))
            if i != j
        ]
        idxs = [
            (i, j, i, j)
            for i in range(len(self.particles))
            for j in range(len(self.particles))
            if i != j
        ]

    def clear_cache(self, cache=None):
        for particle in self.particles:  # TODO: parallelize
            particle.clear_cache(cache=cache)

    def fill_cache(self, x, cache="default"):
        for particle in self.particles:  # TODO: parallelize
            particle.fill_cache(x, cache=cache)

    def get_boltzmann_violation(self, nsamples, cache="default", diagnostics=False):
        y1, _ = self.particle.sample(nsamples=1, cache=cache)
        score_outer = self.particle.get_log_prob(y1, cache=cache)

        df_dx = self.get_df_dx(y1, cache=cache)
        assert torch.isfinite(df_dx).all()
        integrand, score_inner, integrand_pls, integrand_mns = self.get_collision_operator(
            y1, nsamples, cache=cache
        )
        hubble_x = self.get_hubble_x(cache=cache)
        assert torch.isfinite(hubble_x).all()
        violation = df_dx - integrand / hubble_x

        differential = self._get_differential(y1, cache=cache)
        violation = violation * differential

        Gamma_scale = 1 / torch.mean(
            differential * (integrand_pls + integrand_mns), dim=-1, keepdim=True
        ).clamp(min=1e-10)
        if self.gamma_scale:
            violation = violation * Gamma_scale

        diagnostics_dict = {}
        if diagnostics:
            diagnostics_dict["df_dx"] = torch.mean(differential * df_dx, dim=-1, keepdim=True)
            diagnostics_dict["1/H_x"] = torch.mean(differential / hubble_x, dim=-1, keepdim=True)
            diagnostics_dict["C"] = torch.mean(differential * integrand, dim=-1, keepdim=True)
            diagnostics_dict["Gamma_pls"] = torch.mean(
                differential * integrand_pls, dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_mns"] = torch.mean(
                differential * integrand_mns, dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_scale"] = Gamma_scale
            diagnostics_dict["Delta"] = torch.mean(violation, dim=-1, keepdim=True)

        return violation, score_inner, score_outer, diagnostics_dict

    @torch.enable_grad()
    def get_df_dx(self, particle, y1, cache="default"):
        x = particle.cache[cache]["x"].clone()
        x.requires_grad_()
        self.fill_cache(x, cache="df/dx")
        f = particle.get_f(y1, cache="df/dx")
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
        mP = self.mass0 * self.mP
        grav = 1 / mP**2
        rho_total = 0.0
        for particle in self.particles:
            rho_total += particle.get_energy_density(cache).unsqueeze(-1)
        hubble = (8 * math.pi / 3 * grav * rho_total) ** 0.5
        return hubble

    def get_collision_operator(self, y1, nsamples, cache="default"):
        p, det = self._sample_phase_space(y1, nsamples, cache=cache)
        Lambda, Lambda_pls, Lambda_mns = self._get_Lambda(p, cache=cache)
        assert torch.isfinite(Lambda).all()
        matrix_element = self._get_matrix_element(p, cache=cache)
        energy_factor = 1 / (2 * self.particle.get_energy(y1, cache=cache))
        integrand = matrix_element * Lambda * det * energy_factor
        integrand_pls = matrix_element * Lambda_pls * det * energy_factor
        integrand_mns = matrix_element * Lambda_mns * det * energy_factor

        # score function required for extra loss term that ensures correct gradients
        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        ys_inner = ys[1:2]
        log_prob_inner = torch.stack(
            [self.particle.get_log_prob(y, cache=cache) for y in ys_inner], dim=-1
        )
        score_inner = log_prob_inner.sum(dim=-1)
        return integrand, score_inner, integrand_pls, integrand_mns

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
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        p_lab[..., 0, :] = p1  # overwrite initial states because madspace assumes mass=0
        p_lab[..., 1, :] = p2

        # collect determinant
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in2 = log_prob_y2.exp() * prob_angles2
        det = det_out * diff_in2 / prob_in2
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

        if on_cuda:
            torch.cuda.current_stream(device).synchronize()
        return p, det

    def _get_Lambda(self, p, cache="default"):
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        ys = ys.clamp(min=self.particle.generator.generator.eps).unbind(dim=-1)
        fs = [self.particle.get_f(y, cache=cache) for y in ys]
        f1, f2, f3, f4 = fs

        sign = self.particle.sign
        Lambda_pls = f1 * f2 * (1 + sign * f3) * (1 + sign * f4)
        Lambda_mns = f3 * f4 * (1 + sign * f1) * (1 + sign * f2)

        Lambda = Lambda_pls - Lambda_mns
        return Lambda, Lambda_pls, Lambda_mns

    def _get_differential(self, particle, y1, cache="default"):
        # d3y1 differential
        diff_y1 = y1**2 / (2 * math.pi**2)
        logprob_y1 = particle.get_log_prob(y1, cache=cache)
        differential = diff_y1 / logprob_y1.exp()
        return differential

    def _get_matrix_element(self, p, cache: str = "default"):
        # polarization summed matrix element
        M2_LO = self.coupling**2
        if self.include_NLO:
            mu2 = self.particle.temperature
            M2_NLO = get_M2_NLO(p, self.coupling, self.particle, mu2, cache)
        else:
            M2_NLO = 0.0
        result = M2_LO + M2_NLO
        return result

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
        fluid_violation = drho_dx - (rho - 3 * pressure) / x.clamp(min=1e-50)

        # RHS: energy density transfer
        y1, _ = self.particle.sample(nsamples=1, cache=cache)
        integrand, _, _, _ = self.get_collision_operator(y1, nsamples, cache=cache)
        hubble_x = self.get_hubble_x(cache=cache)
        differential = self._get_differential(y1, cache=cache)
        moment = self.particle.get_energy(y1, cache=cache)
        energy_transfer = differential * moment * integrand / hubble_x
        energy_transfer = energy_transfer.mean(dim=-1, keepdim=True)
        return fluid_violation, energy_transfer

    def get_boundary_condition_naive(self, nsamples, cache="boundary"):
        penalties = 0.0
        for particle in self.particles:
            y, _ = particle.sample(nsamples=nsamples, cache=cache)
            Phi = particle.get_Phi(y, cache=cache)
            energy = particle.get_energy(y, cache=cache)
            Phi_expected = (energy - particle.chem_pot) / particle.temperature
            violation = Phi / Phi_expected - 1
            penalty = [violation.mean(dim=-1)]
            penalties += penalty
        return penalties

    def get_boundary_condition_minimal(self, cache="boundary"):
        penalties = 0.0
        for particle in self.particles:
            eta_ratio = particle.get_eta_density(cache=cache) / particle.eta_density_equi(
                cache=cache
            )
            number_ratio = particle.get_number_density(cache=cache) / particle.number_density_equi(
                cache=cache
            )
            eta_penalty = eta_ratio - 1
            number_penalty = number_ratio - 1
            penalty = eta_penalty + number_penalty
            penalties += penalty
        return penalties
