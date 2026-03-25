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
from experiments.phi4.matrix_element import get_M2_NLO


class SingleParticle(Bath):
    def __init__(self, particle, coupling, mP, mass0, include_NLO=False, x_lhs=True):
        super().__init__()
        self.particle = particle
        self.coupling = coupling
        self.mP = mP
        self.mass0 = mass0
        self.include_NLO = include_NLO
        self.x_lhs = x_lhs

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

    def clear_cache(self, cache=None):
        self.particle.clear_cache(cache=cache)

    def fill_cache(self, x, cache="default"):
        self.particle.fill_cache(x, cache=cache)

    def get_boltzmann_violation(self, nsamples, cache="default", diagnostics=False):
        y1, _ = self.particle.sample(nsamples=1, cache=cache)
        score_outer = self.particle.get_log_prob(y1, cache=cache)

        df_dlogx = self.get_df_dlogx(y1, cache=cache)
        assert torch.isfinite(df_dlogx).all()
        integrand, score_inner, integrand_pls, integrand_mns = self.get_collision_operator(
            y1, nsamples, cache=cache
        )
        hubble = self.get_hubble(cache=cache)
        assert torch.isfinite(hubble).all()
        violation = df_dlogx - integrand / hubble

        prefactor = self._get_global_prefactor(y1, cache=cache)
        assert torch.isfinite(prefactor).all()
        violation = violation * prefactor

        diagnostics_dict = {}
        if diagnostics:
            diagnostics_dict["df_dlogx"] = torch.mean(prefactor * df_dlogx, dim=-1, keepdim=True)
            diagnostics_dict["H"] = torch.mean(prefactor * hubble, dim=-1, keepdim=True)
            diagnostics_dict["C"] = torch.mean(prefactor * integrand, dim=-1, keepdim=True)
            diagnostics_dict["Gamma_pls"] = torch.mean(
                prefactor * integrand_pls, dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_mns"] = torch.mean(
                prefactor * integrand_mns, dim=-1, keepdim=True
            )

        return violation, score_inner, score_outer, diagnostics_dict

    @torch.enable_grad()
    def get_df_dlogx(self, y1, cache="default"):
        logx = self.particle.cache[cache]["x"].log()
        logx.requires_grad_()
        self.fill_cache(logx.exp(), cache="df/dlogx")
        f = self.particle.get_f(y1, cache="df/dlogx")
        f = f.squeeze(dim=-1)

        df_dlogx = torch.autograd.grad(
            outputs=f,
            inputs=logx,
            grad_outputs=torch.ones_like(f),
            create_graph=True,
            retain_graph=True,
        )[0]
        df_dlogx = df_dlogx.unsqueeze(-1)
        return df_dlogx

    def get_hubble(self, cache="default"):
        x = self.particle.cache[cache]["x"].clone().unsqueeze(-1)
        mP = self.mass0 * self.mP
        grav = 1 / mP**2
        rho_total = self.particle.get_energy_density(cache).unsqueeze(-1)
        hubble = (8 * math.pi / 3 * grav * rho_total) ** 0.5 / x.clamp(min=1e-10)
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

        # generate final state (in madevent7 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [self.particle.get_mass(cache).unsqueeze(-1).expand(*e_cm.shape)] * 2
        r1, r2 = torch.rand((*e_cm.shape, 2), device=y1.device).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1) for x in inputs]
        p, det_out = self._madspace_map(inputs, y1.device)
        p = p.view(y1.shape[0], nsamples, 4, 4)
        det_out = det_out.view(p.shape[0], nsamples)
        det_out *= (2 * math.pi) ** -2  # madevent7 convention

        # boost from madevent7 'z-aligned' frame back to lab frame
        _, trafo_inv = trafo_to_z_axis(p1, p2)
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        p_lab[..., 0, :] = p1  # overwrite initial states because madevent7 assumes mass=0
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
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=0).sqrt().unbind(dim=-1)
        fs = [self.particle.get_f(y, cache=cache) for y in ys]
        f1, f2, f3, f4 = fs

        sign = self.particle.sign
        Lambda_pls = f1 * f2 * (1 + sign * f3) * (1 + sign * f4)
        Lambda_mns = f3 * f4 * (1 + sign * f1) * (1 + sign * f2)

        Lambda = Lambda_pls - Lambda_mns
        return Lambda, Lambda_pls, Lambda_mns

    def _get_global_prefactor(self, y1, cache="default", eps=1e-10):
        # d3y1 differential
        diff_y1 = y1**2 / (2 * math.pi**2)
        logprob_y1 = self.particle.get_log_prob(y1, cache=cache)
        differential = diff_y1 / logprob_y1.exp()

        if not self.x_lhs:
            # prefactor from LHS of Boltzmann equation (x * df/dlogx)
            x = self.particle.cache[cache]["x"].unsqueeze(-1).clamp(min=min)
            differential /= x
        return differential

    def _get_matrix_element(self, p, cache: str = "default"):
        # polarization summed matrix element
        M2_LO = self.coupling**2
        M2_NLO = get_M2_NLO(p, self.coupling, self.particle, cache) if self.include_NLO else 0.0
        result = M2_LO + M2_NLO
        return result

    @torch.no_grad()
    def get_fluid_violation(self, nsamples, cache="default"):
        # LHS: moments of the distribution function (standard 'fluid equation')
        logx = self.particle.cache[cache]["x"].log()
        with torch.enable_grad():
            logx.requires_grad_()
            self.fill_cache(logx, cache="drho/dlogx")
            rho = self.particle.get_energy_density(cache="drho/dlogx")
            drho_dlogx = torch.autograd.grad(
                outputs=rho,
                inputs=logx,
                grad_outputs=torch.ones_like(rho),
            )[0]
        rho = self.particle.get_energy_density(cache=cache)
        pressure = self.particle.get_pressure_density(cache=cache)
        fluid_violation = drho_dlogx - (rho - 3 * pressure)

        # RHS: energy density transfer
        y1, _ = self.particle.sample(nsamples=1, cache=cache)
        integrand, _, _, _ = self.get_collision_operator(y1, nsamples, cache=cache)
        hubble = self.get_hubble(cache=cache)
        prefactor = self._get_global_prefactor(y1, cache=cache)
        prefactor2 = self.particle.get_energy(y1, cache=cache)
        energy_transfer = prefactor * prefactor2 * integrand / hubble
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
        number_ratio = self.particle.get_number_density(
            cache=cache
        ) / self.particle.number_density_equi(cache=cache)
        eta_penalty = eta_ratio - 1
        number_penalty = number_ratio - 1
        penalties = [eta_penalty, number_penalty]
        return penalties
