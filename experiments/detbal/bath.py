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
from beans.utils.utils import monte_carlo_estimate


class SingleParticleBath(Bath):
    def __init__(self, particle, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.particle = particle

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

    def clear_cache(self):
        self.particle.clear_cache()

    def fill_cache(self, u):
        self.particle.fill_cache(u)

    def get_collision_operator(self, u, nsamples, *args, **kwargs):
        # Compute plus and minus contributions seperately (using the same samples).
        # Currently this doesn't do anything, because forward/inverse is symmetric anyways.
        # But with different particles we have to be more careful here.
        integrand_pls, score_pls = self._get_collision_operator(u, nsamples, *args, **kwargs)
        integrand_mns, score_mns = self._get_collision_operator(u, nsamples, *args, **kwargs)
        integrand = torch.cat([integrand_pls, -integrand_mns], dim=-1)
        score = torch.cat([score_pls, score_mns], dim=-1)

        integral, std = monte_carlo_estimate(integrand)
        return integral, std, integrand.detach(), score

    def _get_collision_operator(self, u, nsamples, *args, **kwargs):
        p, det = self._sample_phase_space(u, nsamples)
        Lambda = self._get_Lambda(u, p)
        prefactor = self._get_prefactor(u)
        matrix_element = self._get_matrix_element(u, p)
        integrand = prefactor * matrix_element * Lambda * det

        # score function required for extra loss term that ensures correct gradients
        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        ys_in = ys[:2]
        log_prob_in = torch.stack([self.particle.get_log_prob(y) for y in ys_in], dim=-1)
        score_function = log_prob_in.sum(dim=-1)

        return integrand, score_function

    def _sample_phase_space(self, u, nsamples):
        # generate initial state (in lab frame)
        y1, log_prob_y1 = self.particle.sample_y(nsamples=nsamples)
        y2, log_prob_y2 = self.particle.sample_y(nsamples=nsamples)
        phi1, theta1, prob_angles1 = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particle.get_energy(y1)
        E2 = self.particle.get_energy(y2)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # generate final state (in madevent7 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [self.particle.get_mass(u).unsqueeze(-1).expand(*e_cm.shape)] * 2
        r1, r2 = torch.rand((*e_cm.shape, 2), device=u.device).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1) for x in inputs]
        p, det_out = self.mapping.map_forward(inputs)
        p = torch.stack(p, dim=-2)
        p = p.view(u.shape[0], nsamples, 4, 4)
        det_out = det_out.view(u.shape[0], nsamples)
        det_out *= (2 * math.pi) ** -2  # madevent7 convention

        # boost from madevent7 'z-aligned' frame back to lab frame
        _, trafo_inv = trafo_to_z_axis(p1, p2)
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        p_lab[..., 0, :] = p1  # overwrite initial states because madevent7 assumes mass=0
        p_lab[..., 1, :] = p2

        # collect determinant
        diff_in1 = y1**2 / ((2 * math.pi) ** 3 * 2 * E1)
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in1 = log_prob_y1.exp() * prob_angles1
        prob_in2 = log_prob_y2.exp() * prob_angles2
        det = det_out * diff_in1 * diff_in2 / prob_in1 / prob_in2
        torch.cuda.synchronize()  # avoid 'use after free' memory access bug from pytorch/madspace communication
        return p_lab, det

    def _get_Lambda(self, u, p):
        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        fs = [self.particle.get_f(y) for y in ys]
        f1, f2, f3, f4 = fs

        sign = self.particle.sign
        Lambda_pls = f1 * f2 * (1 + sign * f3) * (1 + sign * f4)
        Lambda_mns = f3 * f4 * (1 + sign * f1) * (1 + sign * f2)

        Lambda = Lambda_pls - Lambda_mns
        return Lambda

    def _get_prefactor(self, u):
        # simple for now
        return 1

    def _get_matrix_element(self, u, p):
        # polarization summed matrix element
        return 1

    def get_boundary_condition_naive(self, nsamples):
        y, _ = self.particle.sample_y(nsamples=nsamples)
        Phi = self.particle.get_Phi(y)
        energy = self.particle.get_energy(y)
        Phi_expected = (energy - self.particle.chem_pot) / self.particle.temperature
        violation = Phi / Phi_expected - 1
        penalty = violation.square().mean(dim=-1)
        return penalty

    def get_boundary_condition_minimal(self):
        eta_ratio = self.particle.get_eta_density() / self.particle.eta_density_equi
        number_ratio = self.particle.get_number_density() / self.particle.number_density_equi
        eta_penalty = (eta_ratio - 1) ** 2
        number_penalty = (number_ratio - 1) ** 2
        penalty = eta_penalty + number_penalty
        return penalty
