"""Collision operator for fixed-time systems."""

import torch
from madevent7 import TPropagatorMapping

from beans.collision import CollisionOperator
from beans.physics.kinematics import trafo_to_z_axis
from beans.utils.utils import monte_carlo_estimate


class SingleParticleCollisionOperator(CollisionOperator):
    def __init__(self, particle, nsamples, *args, momentum_importance_sampling=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.particle = particle
        self.nsamples = nsamples

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

        self.momentum_importance_sampling = momentum_importance_sampling
        if not self.momentum_importance_sampling:
            # sample from Gamma(3,1) distribution, i.e. p(y) = y^2 * exp(-y)
            self.momentum_generator = torch.distributions.Gamma(
                torch.tensor([3.0]), torch.tensor([1.0])
            )

    def get_collision_operator(self, x, *args, **kwargs):
        # Compute forward and inverse collision integrals seperately (using the same samples).
        # Currently this doesn't do anything, because forward/inverse is symmetric anyways.
        # But with different particles we have to be more careful here.
        fwd_grad, fwd_naive = self._get_collision_operator(x, *args, **kwargs)
        inv_grad, inv_naive = self._get_collision_operator(x, *args, **kwargs)
        inv_grad, inv_naive = -inv_grad, -inv_naive  # trick for now
        integrand_naive = torch.cat([fwd_naive, inv_naive], dim=-1)
        integrand_grad = torch.cat([fwd_grad, inv_grad], dim=-1)

        integral_naive, std_naive = monte_carlo_estimate(integrand_naive)
        integral_grad, std_grad = monte_carlo_estimate(integrand_grad)

        self.particle.reset_cache()
        return integral_naive.detach(), std_naive.detach(), integral_grad, std_grad

    def _get_collision_operator(self, x, *args, **kwargs):
        p, prob_ys, prob_angles, jac_mapping = self._sample_phase_space(x)
        prob = prob_ys * prob_angles * jac_mapping
        llambda = self._get_Lambda(x, p)
        prefactor = self._get_prefactor(x)
        matrix_element = self._get_matrix_element(x, p)
        integrand_naive = prefactor * matrix_element * llambda / prob

        # second loss term required for correct gradients
        if self.momentum_importance_sampling:
            ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
            ys_in = ys[:2]
            log_prob_in = torch.stack([self.particle.get_log_prob(x, y) for y in ys_in], dim=-1)
            integrand_sampling = integrand_naive.detach() * log_prob_in.sum(dim=-1)
        else:
            integrand_sampling = 0

        integrand = integrand_naive + integrand_sampling
        return integrand, integrand_naive

    def _sample_phase_space(self, x):
        # generate initial state (in the lab frame)
        if self.momentum_importance_sampling:
            y1, prob_y1 = self.particle.sample_momentum(x, nsamples=self.nsamples)
            y2, prob_y2 = self.particle.sample_momentum(x, nsamples=self.nsamples)
        else:
            y1 = self.momentum_generator.sample((x.shape[0], self.nsamples)).to(x.device)
            y2 = self.momentum_generator.sample((x.shape[0], self.nsamples)).to(x.device)
            prob_y1 = self.momentum_generator.log_prob(y1).exp()
            prob_y2 = self.momentum_generator.log_prob(y2).exp()
            y1, y2 = y1.squeeze(-1), y2.squeeze(-1)
            prob_y1, prob_y2 = prob_y1.squeeze(-1), prob_y2.squeeze(-1)
        prob_ys = prob_y1 * prob_y2
        phi1 = torch.rand_like(y1) * 2 * torch.pi
        phi2 = torch.rand_like(y2) * 2 * torch.pi
        theta1 = torch.arccos(2 * torch.rand_like(y1) - 1)
        theta2 = torch.arccos(2 * torch.rand_like(y2) - 1)
        inv_prob_angles = (2 * torch.pi) ** 2 * torch.pi**2 * theta1.sin() * theta2.sin()
        prob_angles = 1 / inv_prob_angles
        E1 = self.particle.get_energy(x, y1)
        E2 = self.particle.get_energy(x, y2)
        p1 = torch.stack(
            [E1, y1 * theta1.sin() * phi1.cos(), y1 * theta1.sin() * phi1.sin(), y1 * theta1.cos()],
            dim=-1,
        )
        p2 = torch.stack(
            [E2, y2 * theta2.sin() * phi2.cos(), y2 * theta2.sin() * phi2.sin(), y2 * theta2.cos()],
            dim=-1,
        )

        # generate final state (in madevent7 frame)
        p_in = p1 + p2
        s = p_in[..., 0] ** 2 - p_in[..., 1:].square().sum(dim=-1)
        e_cm = s.sqrt()
        masses = [self.particle.get_mass(x).unsqueeze(-1).expand(*s.shape)] * 2
        r1, r2 = torch.rand((*s.shape, 2), device=x.device).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1) for x in inputs]
        p, jac_mapping = self.mapping.map_forward(inputs)
        p = torch.stack(p, dim=-2)
        p = p.view(x.shape[0], self.nsamples, 4, 4)
        jac_mapping = jac_mapping.view(x.shape[0], self.nsamples)

        # boost from madevent7 'z-aligned' frame back to lab frame
        _, trafo_inv = trafo_to_z_axis(p1, p2)
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        # overwrite initial states because madevent7 assumes them to be massless
        p_lab[..., 0, :] = p1
        p_lab[..., 1, :] = p2
        return p_lab, prob_ys, prob_angles, jac_mapping

    def _get_Lambda(self, x, p):
        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        fs = [self.particle.get_distribution_function(x, y) for y in ys]

        f1, f2, f3, f4 = fs
        y1, y2, y3, y4 = ys

        # statistics factors
        sign = 1 if self.particle.data.is_boson else -1
        fwd_statistics = (1 + sign * f3) * (1 + sign * f4)
        inv_statistics = (1 + sign * f1) * (1 + sign * f2)

        if self.momentum_importance_sampling:
            fwd_extra = 1
            inv_extra = (
                self.particle.get_probability_density(x, y3)
                * self.particle.get_probability_density(x, y4)
                / self.particle.get_probability_density(x, y1)
                / self.particle.get_probability_density(x, y2)
            )
        else:
            fwd_extra = f1 * f2
            inv_extra = f3 * f4

        # phase space factors
        fwd_phasespace = self.particle.get_phasespace_factor(
            x, y1
        ) * self.particle.get_phasespace_factor(x, y2)
        inv_phasespace = self.particle.get_phasespace_factor(
            x, y3
        ) * self.particle.get_phasespace_factor(x, y4)

        # evaluate f1*f2(1 +/- f3)(1 +/- f4) - f3*f4(1 +/- f1)(1 +/- f2)
        llambda = (
            fwd_phasespace * fwd_statistics * fwd_extra
            - inv_phasespace * inv_statistics * inv_extra
        )

        # note: all particles have equal alpha -> this is trivial
        alpha_factors = self.particle.get_alpha(x).unsqueeze(-1) ** 2
        llambda *= alpha_factors
        return llambda

    def _get_prefactor(self, x):
        # is this more complicated? dofs?
        return 1

    def _get_matrix_element(self, x, p):
        # simple for now
        return 1


class NaiveApproach(SingleParticleCollisionOperator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        assert not self.momentum_importance_sampling

    def get_collision_operator(self, x, *args, **kwargs):
        p, prob_ys, prob_angles, jac_mapping = self._sample_phase_space(x)

        ys = p[..., 1:].square().sum(dim=-1).sqrt().unbind(dim=-1)
        fs = [self.particle.get_distribution_function(x, y) for y in ys]

        f1, f2, f3, f4 = fs
        sign = 1 if self.particle.data.is_boson else -1
        fwd_statistics = f1 * f2 * (1 + sign * f3) * (1 + sign * f4)
        inv_statistics = f3 * f4 * (1 + sign * f1) * (1 + sign * f2)
        llambda = fwd_statistics - inv_statistics

        # play with ways to build the integrand
        integrand = llambda / prob_ys

        integral, std = monte_carlo_estimate(integrand)
        self.particle.reset_cache()
        return integral.detach(), std.detach(), integral, std
