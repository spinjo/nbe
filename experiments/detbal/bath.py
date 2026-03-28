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


class SingleParticleBath(Bath):
    def __init__(self, particle):
        super().__init__()
        self.particle = particle

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

    def clear_cache(self, cache=None):
        self.particle.clear_cache(cache=cache)

    def fill_cache(self, x, cache="default"):
        self.particle.fill_cache(x, cache=cache)

    def get_collision_operator(self, nsamples):
        p, det = self._sample_phase_space(nsamples)
        Lambda = self._get_Lambda(p)
        prefactor = self._get_prefactor()
        matrix_element = self._get_matrix_element(p)
        integrand = prefactor * matrix_element * Lambda * det

        # score function required for extra loss term that ensures correct gradients
        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        ys_in = ys[:2]
        log_prob_in = torch.stack([self.particle.get_log_prob(y) for y in ys_in], dim=-1)
        score_function = log_prob_in.sum(dim=-1)
        return integrand, score_function

    def _sample_phase_space(self, nsamples):
        # generate initial state (in lab frame)
        y1, log_prob_y1 = self.particle.sample(nsamples=nsamples)
        y2, log_prob_y2 = self.particle.sample(nsamples=nsamples)
        phi1, theta1, prob_angles1 = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particle.get_energy(y1)
        E2 = self.particle.get_energy(y2)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # generate final state (in madevent7 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [self.particle.get_mass().unsqueeze(-1).expand(*e_cm.shape)] * 2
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
        diff_in1 = y1**2 / ((2 * math.pi) ** 3 * 2 * E1)
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in1 = log_prob_y1.exp() * prob_angles1
        prob_in2 = log_prob_y2.exp() * prob_angles2
        det = det_out * diff_in1 * diff_in2 / prob_in1 / prob_in2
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

    def _get_Lambda(self, p):
        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        fs = [self.particle.get_f(y) for y in ys]
        f1, f2, f3, f4 = fs

        sign = self.particle.sign
        Lambda_pls = f1 * f2 * (1 + sign * f3) * (1 + sign * f4)
        Lambda_mns = f3 * f4 * (1 + sign * f1) * (1 + sign * f2)

        Lambda = Lambda_pls - Lambda_mns
        return Lambda

    def _get_prefactor(self):
        # expectation for collision integral result without any cancellation
        expectation = self.particle.temperature**4 / (18432 * math.pi)
        expectation *= 4 if self.particle.is_boson else 1
        return 1 / expectation

    def _get_matrix_element(self, p):
        # polarization summed matrix element
        return 1

    def get_boundary_condition_naive(self, nsamples, cache="default"):
        y, _ = self.particle.sample(nsamples=nsamples, cache=cache)
        Phi = self.particle.get_Phi(y, cache=cache)
        energy = self.particle.get_energy(y, cache=cache)
        Phi_expected = (energy - self.particle.chem_pot) / self.particle.temperature
        violation = Phi / Phi_expected - 1
        penalties = [violation.mean(dim=-1)]
        return penalties

    def get_boundary_condition_minimal(self, cache="default"):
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
