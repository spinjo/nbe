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
from experiments.logger import LOGGER
from experiments.phi4.matrix_element import get_M2_NLO


class NParticles(Bath):
    def __init__(
        self,
        particles,
        coupling_mean,
        coupling_std_rel,
        coupling_seed,
        mP,
        mass0,
        include_NLO=False,
        gamma_scale=False,
        num_streams=10,
        num_threads=10,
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
                coupling = max(0, rng.gauss(coupling_mean, coupling_std_rel * coupling_mean))
                self.couplings[(i, j)] = coupling
                self.couplings[(j, i)] = coupling

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

        if self.include_NLO:
            for particle in self.particles:

                def thermal_mass(cache: str = "default", particle=particle):
                    return self.coupling * particle.get_eta_density(cache=cache).detach()

                particle.set_thermal_mass_func(thermal_mass)

        self.pool = (
            CUDAStreamPool(num_streams=num_streams)
            if torch.cuda.is_available()
            else CPUThreadPool(num_workers=num_threads)
        )
        LOGGER.info(f"Initialized {self.pool}")

        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        for i in range(len(self.particles)):
            for partner in range(len(self.particles)):
                proc = CollisionTerm(
                    i, partner, coupling=self.couplings[(i, partner)], nsamples=1024, bath=self
                )
                self.process_list.append(proc)
                self.process_list_by_particle[i].append(proc)
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")

        self.cache = {}

    def clear_cache(self, cache=None):
        self.cache = {}
        for particle in self.particles:
            particle.clear_cache(cache=cache)

    def fill_cache(self, x, cache="default"):
        self.cache[cache] = {"x": x}
        for particle in self.particles:
            particle.fill_cache(x, cache=cache)

    def get_boltzmann_violation(self, nsamples, cache="default", diagnostics=False):
        hubble_x = self.get_hubble_x(cache=cache).unsqueeze(-1)

        scores_outer, df_dxs, differentials = [], [], []
        for ip, particle in enumerate(self.particles):
            y1, _ = particle.sample(nsamples=1, cache=cache)
            score_outer = particle.get_log_prob(y1, cache=cache)
            df_dx = self.get_df_dx(particle, y1, cache=cache)
            differential = self._get_differential(particle, y1, cache=cache)
            scores_outer.append(score_outer)
            df_dxs.append(df_dx)
            differentials.append(differential)

            for proc in self.process_list:
                if proc.idx1 == ip:
                    proc.set_kwargs(y1=y1, nsamples=nsamples, cache=cache)
        scores_outer = torch.stack(scores_outer, dim=1)
        df_dxs = torch.stack(df_dxs, dim=1)
        differentials = torch.stack(differentials, dim=1)

        self.pool.execute(self.process_list)

        results = {}
        for key in self.process_list[0].results.keys():
            terms = [[] for _ in self.particles]
            for ip in range(len(self.particles)):
                for proc in self.process_list_by_particle[ip]:
                    terms[ip].append(proc.results[key])
            results[key] = torch.stack(
                [torch.cat(terms[ip], dim=1) for ip in range(len(self.particles))], dim=1
            )

        violation = df_dxs - results["integrand"] / hubble_x
        violation = violation * differentials

        Gamma_scale = torch.mean(differentials * results["integrand_sum"], dim=-1, keepdim=True)
        Gamma_scale = 1 / Gamma_scale.clamp(min=1e-10)
        if self.gamma_scale:
            violation = violation * Gamma_scale

        diagnostics_dict = {}
        if diagnostics:
            diagnostics_dict["df_dx"] = df_dxs
            diagnostics_dict["1/H_x"] = 1 / hubble_x
            diagnostics_dict["C"] = torch.mean(results["integrand"], dim=-1, keepdim=True)
            diagnostics_dict["Gamma_pls"] = torch.mean(
                results["integrand_pls"], dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_mns"] = torch.mean(
                results["integrand_mns"], dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_scale"] = Gamma_scale
            diagnostics_dict["Delta"] = torch.mean(violation, dim=-1, keepdim=True)

        return violation, results["score"], scores_outer, diagnostics_dict

    @torch.enable_grad()
    def get_df_dx(self, particle, y1, cache="default"):
        x = particle.cache[cache]["x"].clone()
        x.requires_grad_()
        particle.fill_cache(x, cache="df/dx")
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

    def get_collision_contribution(self, particle, y1, idxs, coupling, nsamples, cache="default"):
        p, det = self._sample_phase_space(y1, nsamples, idxs=idxs, cache=cache)
        Lambda, Lambda_pls, Lambda_mns = self._get_Lambda(p, idxs, cache=cache)
        matrix_element = coupling**2
        energy_factor = 1 / (2 * particle.get_energy(y1, cache=cache))
        integrand = matrix_element * Lambda * det * energy_factor
        integrand_pls = matrix_element * Lambda_pls * det * energy_factor
        integrand_mns = matrix_element * Lambda_mns * det * energy_factor

        # score function required for extra loss term that ensures correct gradients
        y2 = p[..., 1, 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        score_inner = self.particles[idxs[1]].get_log_prob(y2, cache=cache)
        return integrand, score_inner, integrand_pls, integrand_mns

    def _sample_phase_space(self, y1, nsamples, idxs, cache="default"):
        i1, i2, i3, i4 = idxs

        # generate initial state (in lab frame)
        y2, log_prob_y2 = self.particles[i2].sample(nsamples=nsamples, cache=cache)
        phi1, theta1, _ = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particles[i1].get_energy(y1, cache=cache)
        E2 = self.particles[i2].get_energy(y2, cache=cache)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # generate final state (in madspace 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [
            self.particles[i].get_mass(cache).unsqueeze(-1).expand(*e_cm.shape) for i in [i3, i4]
        ]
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

    def _get_Lambda(self, p, idxs, cache="default"):
        i1, i2, i3, i4 = idxs
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        ys = ys.clamp(min=self.particles[i1].generator.generator.eps).unbind(dim=-1)
        fs = [self.particles[idxs[i]].get_f(y, cache=cache) for i, y in enumerate(ys)]
        f1, f2, f3, f4 = fs

        Lambda_pls = (
            f1 * f2 * (1 + self.particles[i3].sign * f3) * (1 + self.particles[i4].sign * f4)
        )
        Lambda_mns = (
            f3 * f4 * (1 + self.particles[i1].sign * f1) * (1 + self.particles[i2].sign * f2)
        )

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

    def get_boundary_condition_naive(self, nsamples, cache="boundary"):
        penalties = 0.0
        for particle in self.particles:
            y, _ = particle.sample(nsamples=nsamples, cache=cache)
            Phi = particle.get_Phi(y, cache=cache)
            energy = particle.get_energy(y, cache=cache)
            Phi_expected = (energy - particle.chem_pot) / particle.temperature
            violation = Phi / Phi_expected - 1
            penalty = violation.mean(dim=-1)
            penalties += penalty
        return [penalties]

    def get_boundary_condition_minimal(self, cache="boundary"):
        eta_penalties, number_penalties = 0.0, 0.0
        for particle in self.particles:
            eta_ratio = particle.get_eta_density(cache=cache) / particle.eta_density_equi(
                cache=cache
            )
            number_ratio = particle.get_number_density(cache=cache) / particle.number_density_equi(
                cache=cache
            )
            eta_penalty = eta_ratio - 1
            number_penalty = number_ratio - 1
            eta_penalties += eta_penalty
            number_penalties += number_penalty
        return [eta_penalties, number_penalties]


class Task:
    def execute(self, stream: torch.cuda.Stream | None = None, **kwargs):
        if stream is not None:
            with torch.cuda.stream(stream):
                self._execute(**kwargs)
        else:
            self._execute(**kwargs)


class CollisionTerm(Task):
    def __init__(self, idx1, idx2, nsamples, coupling, bath):
        super().__init__()
        self.bath = bath
        self.coupling = coupling
        self.idx1 = idx1
        self.idx2 = idx2
        self.nsamples = nsamples if idx1 == idx2 else nsamples // 2
        if idx1 == idx2:
            self.idxs_list = [(idx1, idx1, idx1, idx1)]
            self.perm_list = [(0, 1, 2, 3)]
        else:
            self.idxs_list = [(idx1, idx1, idx2, idx2), (idx1, idx2, idx1, idx2)]
            self.perm_list = [(0, 1, 2, 3), (0, 2, 1, 3)]

        self.results = {}

    def __repr__(self):
        if self.idx1 == self.idx2:
            return f"Process({self.idx1}{self.idx1}<->{self.idx1}{self.idx1})"
        else:
            return f"Process({self.idx1}{self.idx1}<->{self.idx2}{self.idx2}/{self.idx1}{self.idx2}<->{self.idx1}{self.idx2})"

    def set_kwargs(self, **kwargs):
        self.kwargs = kwargs

    def _execute(self):
        y1 = self.kwargs["y1"]
        nsamples = self.kwargs.get("nsamples", self.nsamples)
        cache = self.kwargs.get("cache", "default")

        ps, dets, scores = [], [], []
        for idxs, perm in zip(self.idxs_list, self.perm_list, strict=True):
            p, det = self.bath._sample_phase_space(y1, nsamples, idxs=idxs, cache=cache)
            p = p[..., perm, :]
            y2 = p[..., 1, 1:].square().sum(dim=-1).clamp(min=0).sqrt()
            score = self.bath.particles[idxs[1]].get_log_prob(y2, cache=cache)
            ps.append(p)
            dets.append(det)
            scores.append(score)
        ps = torch.cat(ps, dim=1)
        dets = torch.cat(dets, dim=1)
        scores = torch.cat(scores, dim=1)

        integrand, integrand_pls, integrand_mns = 0.0, 0.0, 0.0
        for idxs, perm in zip(self.idxs_list, self.perm_list, strict=True):
            p = ps[..., perm, :]
            Lambda, Lambda_pls, Lambda_mns = self.bath._get_Lambda(p, idxs, cache=cache)
            matrix_element = self.coupling**2
            energy_factor = 1 / (2 * self.bath.particles[self.idx1].get_energy(y1, cache=cache))
            integrand += matrix_element * Lambda * dets * energy_factor
            integrand_pls += matrix_element * Lambda_pls * dets * energy_factor
            integrand_mns += matrix_element * Lambda_mns * dets * energy_factor

        self.results["integrand"] = integrand
        self.results["integrand_pls"] = integrand_pls
        self.results["integrand_mns"] = integrand_mns
        self.results["integrand_sum"] = integrand_pls + integrand_mns
        self.results["score"] = scores


class CPUThreadPool:
    def __init__(self, num_workers: int):
        from concurrent.futures import ThreadPoolExecutor

        self.executor = ThreadPoolExecutor(max_workers=num_workers)

    def __repr__(self):
        return f"CPUThreadPool(num_workers={self.executor._max_workers})"

    def execute(self, processes: list):
        futures = [self.executor.submit(proc.execute) for proc in processes]
        for f in futures:
            f.result()


class CUDAStreamPool:
    def __init__(self, num_streams: int, device: torch.device = None):
        self.device = device or torch.device("cuda")
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(num_streams)]

    def __repr__(self):
        return f"CUDAStreamPool(num_streams={len(self.streams)}, device={self.device})"

    def execute(self, processes: list):
        for i, proc in enumerate(processes):
            stream = self.streams[i % len(self.streams)]
            proc.execute(stream=stream)
        torch.cuda.synchronize(self.device)
