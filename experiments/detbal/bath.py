"""Collision operator for fixed-time systems."""

import math

import torch

from beans import phasespace
from beans.bath import CollisionTerm
from beans.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)


class SingleParticleBath(CollisionTerm):
    """One species scattering off itself, 2<->2, at fixed time (no logx clock, no Hubble).

    A CollisionTerm with every leg on particle 0, so the madspace mapping, the sqrt/f_eval guards,
    the determinant masking and the gain/loss assembly are the shared ones. It differs from a march
    term in one deliberate way: BOTH incoming legs are drawn here, rather than one observed leg plus
    free partners, so the estimator is the fully-integrated operator.
    """

    def __init__(self, particle):
        super().__init__(idxs_in=(0, 0), idxs_out=(0, 0), particles=[particle])
        self.particle = particle

    def prepare(self, condition):
        self.particle.prepare(condition)

    def get_collision_operator(self, nsamples):
        p, det = self._sample_phase_space(nsamples)
        Lambda, _pls, _mns, _ = self.get_Lambda(p)
        return self._get_prefactor() * self._get_matrix_element() * Lambda * det

    def _sample_phase_space(self, nsamples):
        # generate initial state (in lab frame); sample_partner is the documented draw for a free
        # incoming collision leg (identical to sample() for a LearnedParticle)
        y1, log_prob_y1 = self.particle.sample_partner(nsamples=nsamples)
        y2, log_prob_y2 = self.particle.sample_partner(nsamples=nsamples)
        phi1, theta1, prob_angles1 = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particle.get_energy(y1)
        E2 = self.particle.get_energy(y2)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # generate final state (in madspace 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [self.particle.mass.unsqueeze(-1).expand(*e_cm.shape)] * 2
        r1, r2 = torch.rand((*e_cm.shape, 2), device=y1.device, dtype=y1.dtype).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1) for x in inputs]
        p, det_out = phasespace.map_forward(self.mapping, inputs, y1.device)
        p = p.view(y1.shape[0], nsamples, 4, 4)
        det_out = det_out.view(p.shape[0], nsamples)
        det_out *= (2 * math.pi) ** -2  # madspace convention

        # boost from madspace 'z-aligned' frame back to lab frame
        _, trafo_inv = trafo_to_z_axis(p1, p2)
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        p_lab[..., 0, :] = p1  # overwrite initial states because madspace assumes mass=0
        p_lab[..., 1, :] = p2
        # unphysical (underflowed) rows carry no weight; zero them before get_Lambda reads them,
        # as CollisionTerm.sample_phase_space does
        p_lab = p_lab.masked_fill((det_out < self.tiny).unsqueeze(-1).unsqueeze(-1), 0.0)

        # collect determinant; the proposal densities are clamped, as CollisionTerm's are
        diff_in1 = y1**2 / ((2 * math.pi) ** 3 * 2 * E1)
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in1 = (log_prob_y1.exp() * prob_angles1).clamp(min=self.tiny)
        prob_in2 = (log_prob_y2.exp() * prob_angles2).clamp(min=self.tiny)
        det = det_out * diff_in1 * diff_in2 / prob_in1 / prob_in2
        return p_lab, det

    def _get_prefactor(self):
        # expectation for collision integral result without any cancellation
        expectation = self.particle.temperature**4 / (18432 * math.pi)
        expectation *= 4 if self.particle.is_boson else 1
        return 1 / expectation

    def _get_matrix_element(self):
        # flat |M|^2 = 1, momentum-independent; _get_prefactor is normalized to the same convention
        # (no identical-final-state divisor, unlike experiments/phi4)
        return 1
