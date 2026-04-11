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
from experiments.phi4.amplitude import get_amp_NLO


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
        cfg_NLO=None,
        normalize=False,
        processes="all",
        num_streams=10,
        num_threads=10,
    ):
        super().__init__()
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.normalize = normalize
        assert processes in ["self", "elastic", "all"], f"processes={processes} not supported"

        self.couplings = {}
        rng = random.Random(coupling_seed)
        for i in range(len(self.particles)):
            for j in range(i, len(self.particles)):
                coupling = max(0, rng.gauss(coupling_mean, coupling_std_rel * coupling_mean))
                self.couplings[(i, j)] = coupling
                self.couplings[(j, i)] = coupling

        if include_NLO:
            for ip, particle in enumerate(self.particles):

                def thermal_mass(cache: str = "default", ip=ip):
                    contributions = []
                    for j in range(len(self.particles)):
                        coupling = self.couplings[(ip, j)]
                        eta = self.particles[j].get_eta_density(cache=cache).detach()
                        contributions.append(coupling * eta)
                    return sum(contributions)

                particle.set_thermal_mass_func(thermal_mass)

        self.pool = (
            CUDAStreamPool(num_streams=num_streams)
            if torch.cuda.is_available()
            else CPUThreadPool(num_workers=num_threads)
        )
        LOGGER.info(f"Initialized {self.pool}")

        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        kwargs = {
            "nsamples": 1024,
            "particles": self.particles,
            "couplings": self.couplings,
            "include_NLO": include_NLO,
            "cfg_NLO": cfg_NLO,
        }
        for i in range(len(self.particles)):
            for j in range(len(self.particles)):
                if processes == "self" and i != j:
                    continue
                idxs = (i, j, i, j)
                proc = CollisionTerm(idxs, **kwargs)
                self.process_list.append(proc)
                self.process_list_by_particle[i].append(proc)
                if processes == "all" and i != j:
                    idxs = (i, i, j, j)
                    proc = CollisionTerm(idxs, **kwargs)
                    self.process_list.append(proc)
                    self.process_list_by_particle[i].append(proc)
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")

    def clear_cache(self, cache=None):
        for particle in self.particles:
            particle.clear_cache(cache=cache)

    def fill_cache(self, x, cache="default"):
        for particle in self.particles:
            particle.fill_cache(x, cache=cache)

    def get_boltzmann_violation(self, nsamples, cache="default", diagnostics=False):
        hubble_x = self.get_hubble_x(cache=cache).unsqueeze(-1)

        logprobs_outer, df_dxs, importance_weights = [], [], []
        for ip, particle in enumerate(self.particles):
            y1, _ = particle.sample(nsamples=1, cache=cache)
            logprob_outer = particle.get_log_prob(y1, cache=cache)
            df_dx = self.get_df_dx(ip, y1, cache=cache)
            importance_weight = self._get_importance_weight(ip, y1, cache=cache)
            logprobs_outer.append(logprob_outer)
            df_dxs.append(df_dx)
            importance_weights.append(importance_weight)

            for proc in self.process_list:
                if proc.idxs[0] == ip:
                    proc.set_kwargs(y1=y1, nsamples=nsamples, cache=cache)
        logprobs_outer = torch.stack(logprobs_outer, dim=1)
        df_dxs = torch.stack(df_dxs, dim=1)
        importance_weights = torch.stack(importance_weights, dim=1)

        self.pool.execute(self.process_list)

        results = {}
        for key in self.process_list[0].results.keys():
            terms = [[] for _ in self.particles]
            for ip in range(len(self.particles)):
                for proc in self.process_list_by_particle[ip]:
                    terms[ip].append(proc.results[key])
            results[key] = torch.stack(
                [torch.stack(terms[ip], dim=-1).sum(dim=-1) for ip in range(len(self.particles))],
                dim=1,
            )

        violation = df_dxs - results["integrand"] / hubble_x
        violation = violation * importance_weights

        Gamma_mean = torch.mean(importance_weights * results["integrand_sum"], dim=-1, keepdim=True)
        eta_mean = torch.stack(
            [particle.get_eta_density(cache=cache).unsqueeze(-1) for particle in self.particles],
            dim=1,
        ).mean(dim=1, keepdim=True)
        normalization = eta_mean.sqrt() / Gamma_mean.clamp(min=self.particles[0].tiny)
        if self.normalize:
            violation = violation * normalization

        diagnostics_dict = {}
        if diagnostics:
            diagnostics_dict["df_dx"] = torch.mean(
                importance_weights * df_dxs, dim=-1, keepdim=True
            )
            diagnostics_dict["1/H_x"] = torch.mean(
                importance_weights / hubble_x, dim=-1, keepdim=True
            )
            diagnostics_dict["C"] = torch.mean(
                importance_weights * results["integrand"], dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_pls"] = torch.mean(
                importance_weights * results["integrand_pls"], dim=-1, keepdim=True
            )
            diagnostics_dict["Gamma_mns"] = torch.mean(
                importance_weights * results["integrand_mns"], dim=-1, keepdim=True
            )
            diagnostics_dict["normalization"] = normalization
            diagnostics_dict["Delta"] = torch.mean(violation, dim=-1, keepdim=True)

        return violation, results["logprob"], logprobs_outer, diagnostics_dict

    @torch.enable_grad()
    def get_df_dx(self, ip, y1, cache="default"):
        particle = self.particles[ip]
        x = particle.cache[cache]["x"].clone()
        x.requires_grad_()
        self.fill_cache(x, cache=f"df/dx_{ip}")
        f = particle.get_f(y1, cache=f"df/dx_{ip}")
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
        rho_total = 0.0
        for particle in self.particles:
            rho_total += particle.get_energy_density(cache).unsqueeze(-1)
        hubble = (8 * math.pi / 3 * grav * rho_total) ** 0.5
        return hubble

    def _get_importance_weight(self, ip, y1, cache="default"):
        # d3y1 differential
        diff_y1 = y1**2 / (2 * math.pi**2)
        logprob_y1 = self.particles[ip].get_log_prob(y1, cache=cache)
        importance_weight = diff_y1 / logprob_y1.exp().clamp(min=self.particles[ip].tiny)
        return importance_weight

    def get_boundary_condition_naive(self, nsamples, cache="boundary"):
        penalties = []
        for particle in self.particles:
            y, _ = particle.sample(nsamples=nsamples, cache=cache)
            Phi = particle.get_Phi(y, cache=cache)
            energy = particle.get_energy(y, cache=cache)
            Phi_expected = (energy - particle.chem_pot) / particle.temperature
            violation = Phi / Phi_expected - 1
            penalty = violation.mean(dim=-1)
            penalties.append(penalty)
        return penalties

    def get_boundary_condition_minimal(self, cache="boundary"):
        eta_penalties, energy_penalties = [], []
        for particle in self.particles:
            eta_ratio = particle.get_eta_density(cache=cache) / particle.eta_density_equi(
                cache=cache
            )
            energy_ratio = particle.get_energy_density(cache=cache) / particle.energy_density_equi(
                cache=cache
            )
            eta_penalty = eta_ratio - 1
            energy_penalty = energy_ratio - 1
            eta_penalties.append(eta_penalty)
            energy_penalties.append(energy_penalty)
        return eta_penalties + energy_penalties


class Task:
    def execute(self, stream: torch.cuda.Stream | None = None, **kwargs):
        if stream is not None:
            with torch.cuda.stream(stream):
                self._execute(**kwargs)
        else:
            self._execute(**kwargs)


class CollisionTerm(Task):
    def __init__(self, idxs, nsamples, couplings, particles, include_NLO=False, cfg_NLO=None):
        super().__init__()
        self.particles = particles
        self.couplings = couplings
        self.nsamples = nsamples
        self.idxs = idxs
        self.include_NLO = include_NLO
        self.cfg_NLO = cfg_NLO

        idx1, idx2, idx3, idx4 = idxs
        if idx1 == idx2 == idx3 == idx4:
            self.amp_kwargs = {"process_type": "self", "idxa": idx1, "idxb": idx2}
        elif idx1 == idx2 and idx3 == idx4:
            self.amp_kwargs = {"process_type": "annihilation", "idxa": idx1, "idxb": idx3}
        elif idx1 == idx3 and idx2 == idx4 or idx1 == idx4 and idx2 == idx3:
            self.amp_kwargs = {"process_type": "scattering", "idxa": idx1, "idxb": idx2}
        else:
            raise ValueError(f"Invalid process with idxs={idxs}")

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

        self.results = {}

    def __repr__(self):
        idx1, idx2, idx3, idx4 = self.idxs
        return f"{idx1}{idx2}<->{idx3}{idx4}"

    def set_kwargs(self, **kwargs):
        self.kwargs = kwargs

    def _execute(self):
        y1 = self.kwargs["y1"]
        nsamples = self.kwargs.get("nsamples", self.nsamples)
        cache = self.kwargs.get("cache", "default")
        return self.collision_contribution(y1, nsamples, cache=cache)

    def collision_contribution(self, y1, nsamples, cache: str = "default"):
        p, det = self.sample_phase_space(y1, nsamples, cache=cache)
        y2 = p[..., 1, 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        logprob = self.particles[self.idxs[1]].get_log_prob(y2, cache=cache)

        Lambda, Lambda_pls, Lambda_mns = self.get_Lambda(p, cache=cache)
        amplitude = self.get_amplitude(p, cache=cache)
        energy_factor = 1 / (2 * self.particles[self.idxs[0]].get_energy(y1, cache=cache))
        integrand = amplitude * Lambda * det * energy_factor
        integrand_pls = amplitude * Lambda_pls * det * energy_factor
        integrand_mns = amplitude * Lambda_mns * det * energy_factor

        self.results["integrand"] = integrand
        self.results["integrand_pls"] = integrand_pls
        self.results["integrand_mns"] = integrand_mns
        self.results["integrand_sum"] = integrand_pls + integrand_mns
        self.results["logprob"] = logprob

    def sample_phase_space(self, y1, nsamples, cache="default"):
        i1, i2, i3, i4 = self.idxs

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
        mask = (det_out < self.particles[i2].tiny).unsqueeze(-1).unsqueeze(-1).expand_as(p)
        p_lab = torch.einsum("...ij,...kj->...ki", trafo_inv, p)
        p_lab[..., 0, :] = p1  # overwrite initial states because madspace assumes mass=0
        p_lab[..., 1, :] = p2
        p_lab[mask] = 0.0

        # collect determinant
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in2 = log_prob_y2.exp() * prob_angles2
        det = det_out * diff_in2 / prob_in2.clamp(min=self.particles[i2].tiny)
        return p_lab, det

    def get_Lambda(self, p, cache="default"):
        i1, i2, i3, i4 = self.idxs
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=0).sqrt()
        ys = ys.clamp(min=self.particles[i1].generator.generator.eps).unbind(dim=-1)
        fs = [self.particles[self.idxs[i]].get_f(y, cache=cache) for i, y in enumerate(ys)]
        f1, f2, f3, f4 = fs

        Lambda_pls = (
            f1 * f2 * (1 + self.particles[i3].sign * f3) * (1 + self.particles[i4].sign * f4)
        )
        Lambda_mns = (
            f3 * f4 * (1 + self.particles[i1].sign * f1) * (1 + self.particles[i2].sign * f2)
        )

        Lambda = Lambda_pls - Lambda_mns
        return Lambda, Lambda_pls, Lambda_mns

    def get_amplitude(self, p, cache="default"):
        idx1, idx2, idx3, idx4 = self.idxs
        idxa, idxb = self.amp_kwargs["idxa"], self.amp_kwargs["idxb"]
        process_type = self.amp_kwargs["process_type"]
        symmetry_factor = 2 if idx3 == idx4 else 1

        coupling = self.couplings[(idxa, idxb)]
        amp_LO = coupling**2 / symmetry_factor
        if self.include_NLO:
            mu2 = self.particles[idx1].temperature ** 2
            amp_NLO = get_amp_NLO(
                p,
                process_type,
                self.couplings,
                self.particles,
                idxa,
                idxb,
                mu2,
                cache,
                cfg_NLO=self.cfg_NLO,
            )
        else:
            amp_NLO = 0.0
        return amp_LO + amp_NLO

    def _madspace_map(self, inputs, device):
        on_cuda = device.type == "cuda"

        if on_cuda:
            current = torch.cuda.current_stream(device)
            current.synchronize()
        p_list, det = self.mapping.map_forward(inputs)
        if on_cuda:
            current.synchronize()

        p = torch.stack(p_list, dim=-2)
        det = det.clone()

        # e_cm<1e-80 and e_cm>1e39 yield nonzero values, but don't contribute physically, so set them to zero
        det = torch.where(torch.isfinite(det), det, torch.zeros_like(det))

        if on_cuda:
            current.synchronize()
        return p, det


class CPUThreadPool:
    def __init__(self, num_workers: int):
        from concurrent.futures import ThreadPoolExecutor

        self.num_workers = num_workers
        self.threads_per_worker = max(1, torch.get_num_threads() // num_workers)
        self.executor = ThreadPoolExecutor(max_workers=num_workers, initializer=self._init_worker)

    def _init_worker(self):
        torch.set_num_threads(self.threads_per_worker)

    def __repr__(self):
        return f"CPUThreadPool(num_workers={self.executor._max_workers}, threads_per_worker={self.threads_per_worker})"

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
