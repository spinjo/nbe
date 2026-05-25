"""Abstract base class for thermal bath."""

import math
from concurrent.futures import ThreadPoolExecutor

import torch
from madspace import TPropagatorMapping

from beans.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from experiments.logger import LOGGER


class Bath:
    def __init__(
        self,
        particles,
        mP,
        mass0,
        normalize=True,
        reinforce_outer=True,
        use_gpu=True,
        num_streams=1,
        recompute_all_df_dlogx=False,
    ):
        """
        TODO in derived classes:
        - set self.process_list and self.process_list_by_particle, including CollisionTerm instances
        - call set_thermal_mass_func for each particle
        """
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.normalize = normalize
        self.reinforce_outer = reinforce_outer
        self.recompute_all_df_dlogx = recompute_all_df_dlogx

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

        self.pool = (
            CPUThreadPool(num_streams)
            if not use_gpu or not torch.cuda.is_available()
            else CUDAStreamThreadPool(num_streams)
            if num_streams > 1
            else CUDAStreamPool(num_streams)
        )
        LOGGER.info(f"Initialized {self.pool}")

        self.results = {}

    def get_collision_operator(self, x, *args, **kwargs):
        raise NotImplementedError

    def clear_cache(self, cache=None):
        for particle in self.particles:
            particle.clear_cache(cache=cache)
        self.clear_results(cache=cache)

    def clear_results(self, cache=None):
        for proc in self.process_list:
            proc.clear_results(cache=cache)

        if cache is None:
            self.results = {}
        else:
            self.results[cache] = {}

    def fill_cache(self, x, cache="default"):
        for particle in self.particles:
            particle.fill_cache(x, cache=cache)

            # force populate to avoid races
            particle.get_number_density(cache=cache)
            particle.get_energy_density(cache=cache)
            particle.get_Fdeg(cache=cache)

    def get_violation(self, *args, mode="boltzmann", **kwargs):
        if mode == "boltzmann":
            # Boltzmann equation
            return self.get_boltzmann_violation(*args, **kwargs)
        elif mode == "detbal":
            # Detailed balance, sampling y1 jointly with the other momenta
            nsamples_y1 = kwargs.pop("nsamples_y1", 1)
            assert nsamples_y1 == 1, "mode='detbal' does not support nsamples_y1 > 1"
            return self.get_detailed_balance_violation(*args, **kwargs)
        elif mode == "detbal2":
            # Detailed balance, fixing y1 like for the Boltzmann equation
            return self.get_boltzmann_violation(*args, df_dlogx_zero=True, **kwargs)
        else:
            raise ValueError(f"Unknown violation kind: {mode}")

    def get_boltzmann_violation(
        self,
        nsamples,
        cache="default",
        df_dlogx_zero=False,
        nsamples_y1=1,
        idxs=None,
    ):
        if self.results.get(cache):
            # return cached results if available
            return (
                self.results[cache]["violation"],
                self.results[cache]["logprob_inner"],
                self.results[cache]["logprob_outer"],
                self.results[cache]["diagnostics"],
                self.results[cache]["diffs"],
            )

        idxs = list(range(len(self.particles))) if idxs is None else idxs
        hubble, x = self.get_hubble_x(cache=cache)
        ns = [p.get_number_density(cache=cache) for p in self.particles]
        norm_LHS = hubble * torch.stack(ns, dim=1).unsqueeze(-1).unsqueeze(-1)

        logprobs_outer, df_dlogxs, fs, importance_weights, energies = [], [], [], [], []
        for ip, particle in enumerate(self.particles):
            if ip not in idxs:
                zeros = torch.zeros(x.shape[0], nsamples_y1, device=x.device, dtype=x.dtype)
                ones = torch.ones_like(zeros)
                logprobs_outer.append(zeros)
                df_dlogxs.append(zeros)
                fs.append(ones)
                importance_weights.append(ones)
                energies.append(zeros)
                continue

            y1, _ = particle.sample(nsamples=nsamples_y1, cache=cache)
            energy = particle.get_energy(y1, cache=cache)
            logprob_outer = particle.get_log_prob(y1, cache=cache)
            df_dlogx = self.get_df_dlogx(ip, y1, cache=cache)
            f = particle.get_f(y1, cache=cache)
            importance_weight = self.get_importance_weight(ip, y1, cache=cache)
            logprobs_outer.append(logprob_outer)
            df_dlogxs.append(df_dlogx)
            fs.append(f)
            importance_weights.append(importance_weight)
            energies.append(energy)

            for proc in self.process_list_by_particle[ip]:
                proc.set_kwargs(y1=y1, nsamples=nsamples, cache=cache)
        logprobs_outer = torch.stack(logprobs_outer, dim=1).unsqueeze(-1)
        df_dlogxs = torch.stack(df_dlogxs, dim=1).unsqueeze(-1)
        fs = torch.stack(fs, dim=1).unsqueeze(-1)
        importance_weights = torch.stack(importance_weights, dim=1).unsqueeze(-1)
        energies = torch.stack(energies, dim=1).unsqueeze(-1)
        if not self.reinforce_outer:
            logprobs_outer = None

        if df_dlogx_zero:
            df_dlogxs = torch.zeros_like(df_dlogxs)

        self.pool.execute(self.process_list)

        results = {}
        for key in self.process_list[0].results[cache].keys():
            if key == "normalization":
                per_particle = []
                for ip in range(len(self.particles)):
                    inv_sum = 0.0
                    for proc in self.process_list_by_particle[ip]:
                        norm_per_proc = proc.results[cache][key]
                        inv_sum += 1 / norm_per_proc.clamp(min=self.eps)
                    per_particle.append(1 / inv_sum)
                norm_RHS = torch.stack(per_particle, dim=1).unsqueeze(-1).unsqueeze(-1)
            else:
                terms = [[] for _ in self.particles]
                for ip in range(len(self.particles)):
                    for proc in self.process_list_by_particle[ip]:
                        terms[ip].append(proc.results[cache][key])
                    terms[ip] = torch.stack(terms[ip], dim=-1)
                results[key] = torch.stack(
                    [terms[ip].sum(dim=-1) for ip in range(len(self.particles))], dim=1
                )

        violation = hubble * df_dlogxs - results["integrand"] / (2 * energies)
        violation = violation * importance_weights
        normalization = norm_LHS * norm_RHS / (norm_LHS + norm_RHS).clamp(min=self.eps)
        if self.normalize:
            # control eta scaling
            violation = violation / normalization

        diagnostics_dict = {}
        number_densities = torch.stack(
            [p.get_number_density(cache=cache) / p.dofs for p in self.particles], dim=1
        )
        number_densities = number_densities.unsqueeze(-1).unsqueeze(-1).clamp(min=self.eps)
        diagnostics_dict["df_dlogx"] = (
            torch.mean(importance_weights * fs * df_dlogxs, dim=-1, keepdim=True) / number_densities
        )
        diagnostics_dict["H"] = hubble
        diagnostics_dict["C"] = (
            torch.mean(
                importance_weights * results["integrand"] / (2 * energies), dim=-1, keepdim=True
            )
            / number_densities
        )
        diagnostics_dict["Gamma_pls"] = (
            torch.mean(
                importance_weights * results["integrand_pls"] / (2 * energies), dim=-1, keepdim=True
            )
            / number_densities
        )
        diagnostics_dict["Gamma_mns"] = (
            torch.mean(
                importance_weights * results["integrand_mns"] / (2 * energies), dim=-1, keepdim=True
            )
            / number_densities
        )
        diagnostics_dict["normalization"] = normalization
        diagnostics_dict["Delta"] = torch.mean(violation, dim=-1, keepdim=True)
        # average over y1: diagnostics are scalar expectation values per (x, particle)
        diagnostics_dict = {k: v.mean(dim=-2) for k, v in diagnostics_dict.items()}

        diff_dict = {}
        diff_dict["hubble"] = hubble
        diff_dict["x"] = x
        diff_dict["importance_weights"] = importance_weights
        diff_dict["energies"] = energies
        diff_dict["integrand"] = results["integrand"]

        self.results[cache] = {
            "violation": violation,
            "logprob_inner": results["logprob"],
            "logprob_outer": logprobs_outer,
            "diagnostics": diagnostics_dict,
            "diffs": diff_dict,
        }
        return violation, results["logprob"], logprobs_outer, diagnostics_dict, diff_dict

    def get_detailed_balance_violation(self, nsamples, cache="default", idxs=None):
        # effectively hard-code df/dx=0

        if self.results.get(cache):
            # return cached results if available
            return (
                self.results[cache]["violation"],
                self.results[cache]["logprob_inner"],
                self.results[cache]["logprob_outer"],
                self.results[cache]["diagnostics"],
                self.results[cache]["diffs"],
            )

        idxs = list(range(len(self.particles))) if idxs is None else idxs
        hubble, x = self.get_hubble_x(cache=cache)

        for ip, _ in enumerate(self.particles):
            if ip not in idxs:
                continue
            for proc in self.process_list_by_particle[ip]:
                proc.set_kwargs(nsamples=nsamples, cache=cache)

        self.pool.execute(self.process_list)

        results = {}
        for key in self.process_list[0].results[cache].keys():
            if key == "normalization":
                per_particle = []
                for ip in range(len(self.particles)):
                    inv_sum = 0.0
                    for proc in self.process_list_by_particle[ip]:
                        norm_per_proc = proc.results[cache][key]
                        inv_sum += 1 / norm_per_proc.clamp(min=self.eps)
                    per_particle.append(1 / inv_sum)
                normalization = torch.stack(per_particle, dim=1).unsqueeze(-1).unsqueeze(-1)
            else:
                terms = [[] for _ in self.particles]
                for ip in range(len(self.particles)):
                    for proc in self.process_list_by_particle[ip]:
                        terms[ip].append(proc.results[cache][key])
                    terms[ip] = torch.stack(terms[ip], dim=-1)
                results[key] = torch.stack(
                    [terms[ip].sum(dim=-1) for ip in range(len(self.particles))], dim=1
                ).unsqueeze(-2)

        violation = -results["integrand"]
        if self.normalize:
            violation = violation / normalization

        logprob_outer = torch.zeros_like(normalization)

        diagnostics_dict = {}
        number_densities = torch.stack(
            [p.get_number_density(cache=cache) / p.dofs for p in self.particles], dim=1
        )
        number_densities = number_densities.unsqueeze(-1).unsqueeze(-1).clamp(min=self.eps)
        diagnostics_dict["df_dlogx"] = torch.zeros_like(normalization)
        diagnostics_dict["H"] = hubble
        diagnostics_dict["C"] = (
            torch.mean(results["integrand"], dim=-1, keepdim=True) / number_densities
        )
        diagnostics_dict["Gamma_pls"] = (
            torch.mean(results["integrand_pls"], dim=-1, keepdim=True) / number_densities
        )
        diagnostics_dict["Gamma_mns"] = (
            torch.mean(results["integrand_mns"], dim=-1, keepdim=True) / number_densities
        )
        diagnostics_dict["normalization"] = normalization
        diagnostics_dict["Delta"] = torch.mean(violation, dim=-1, keepdim=True)
        # average over y1: diagnostics are scalar expectation values per (x, particle)
        diagnostics_dict = {k: v.mean(dim=-2) for k, v in diagnostics_dict.items()}

        diff_dict = {}

        self.results[cache] = {
            "violation": violation,
            "logprob_inner": results["logprob"],
            "logprob_outer": logprob_outer,
            "diagnostics": diagnostics_dict,
            "diffs": diff_dict,
        }
        return violation, results["logprob"], logprob_outer, diagnostics_dict, diff_dict

    def get_fluid_violation(self, nsamples, cache="default", mode="boltzmann", idxs=None):
        idxs = list(range(len(self.particles))) if idxs is None else idxs

        # LHS: standard 'fluid' equation (moments of distribution function
        LHS_terms = []
        for ip, particle in enumerate(self.particles):
            if ip not in idxs:
                continue

            drho_dlogx = self.get_drho_dlogx(ip, cache=cache)
            rho = particle.get_energy_density(cache=cache)
            pressure = particle.get_pressure_density(cache=cache)
            LHS_term = drho_dlogx - (rho - 3 * pressure)
            LHS_terms.append(LHS_term)
        LHS_terms = torch.stack(LHS_terms, dim=1)
        LHS_violation = LHS_terms.sum(dim=1)

        # RHS: energy density transfer
        if mode == "boltzmann":
            _, _, _, _, ddict = self.get_boltzmann_violation(nsamples, cache=cache)
        elif mode in ["detbal", "detbal2"]:
            if mode == "detbal":
                self.clear_results(cache=cache)  # avoid caching conflict
            _, _, _, _, ddict = self.get_boltzmann_violation(
                nsamples, cache=cache, df_dlogx_zero=True
            )
        energy_transfer = ddict["importance_weights"] * ddict["integrand"] / ddict["hubble"] / 2
        RHS_violation = energy_transfer.sum(dim=1)
        RHS_violation = RHS_violation.mean(dim=(-2, -1))  # MC estimate over y1 and N
        return LHS_violation, RHS_violation

    def get_importance_weight(self, ip, y1, cache="default"):
        # d3y1 differential
        diff_y1 = y1**2 / (2 * math.pi**2)
        logprob_y1 = self.particles[ip].get_log_prob(y1, cache=cache)
        importance_weight = diff_y1 / logprob_y1.exp().clamp(min=self.tiny)
        return importance_weight

    def get_df_dlogx(self, ip, y1, cache="default"):
        particle = self.particles[ip]
        perturb_cache = f"df/dlogx_{ip}"
        logx0 = particle.cache[cache]["x"].log().detach()

        def fwd(logx):
            if self.recompute_all_df_dlogx:
                # careful approach: recompute all particles (eg for thermal mass feedback)
                self.fill_cache(logx.exp(), cache=perturb_cache)
            else:
                # fast track: only one particle
                particle.fill_cache(logx.exp(), cache=perturb_cache)
            return particle.get_f(y1, cache=perturb_cache)

        _, df_dlogx = torch.func.jvp(fwd, (logx0,), (torch.ones_like(logx0),))
        if self.recompute_all_df_dlogx:
            self.clear_cache(cache=perturb_cache)
        else:
            particle.clear_cache(cache=perturb_cache)
        return df_dlogx

    def get_drho_dlogx(self, ip, cache="default"):
        particle = self.particles[ip]
        perturb_cache = f"drho/dlogx_{ip}"
        logx0 = particle.cache[cache]["x"].log().detach()

        def fwd(logx):
            self.fill_cache(logx.exp(), cache=perturb_cache)
            return particle.get_energy_density(cache=perturb_cache).squeeze(dim=-1)

        _, drho_dlogx = torch.func.jvp(fwd, (logx0,), (torch.ones_like(logx0),))
        self.clear_cache(cache=perturb_cache)
        return drho_dlogx

    def get_hubble_x(self, cache="default"):
        # Note: mP is non-comoving and we compute the comoving hubble constant, so the factors of x are correct
        x = self.particles[0].cache[cache]["x"].view(-1, 1, 1, 1)
        mP = (self.mP * x / self.mass0).clamp(min=self.tiny)
        grav = 1 / mP**2
        rho_total = 0.0
        for particle in self.particles:
            rho_total += particle.get_energy_density(cache).view(-1, 1, 1, 1)
        hubble = (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()
        return hubble, x

    def get_boundary_condition_naive(self, nsamples, cache="boundary"):
        penalties = []
        for particle in self.particles:
            y, _ = particle.sample(nsamples=nsamples, cache=cache)
            Phi = particle.get_Phi(y, cache=cache)
            energy = particle.get_energy(y, cache=cache)
            temperature = particle.get_temperature(cache=cache)
            chem_pot = particle.get_chemical_potential(cache=cache)
            Phi_expected = (energy - chem_pot) / temperature
            violation = Phi / Phi_expected - 1
            penalty = violation.mean(dim=-1)
            penalties.append(penalty)
        return penalties

    def get_boundary_condition_minimal(self, cache="boundary"):
        eta_penalties, number_penalties, pressure_penalties = [], [], []
        for particle in self.particles:
            eta_ratio = particle.get_eta_density(cache=cache) / particle.eta_density_boundary(
                cache=cache
            )
            number_ratio = particle.get_number_density(
                cache=cache
            ) / particle.number_density_boundary(cache=cache)
            pressure_ratio = particle.get_pressure_density(
                cache=cache
            ) / particle.pressure_density_boundary(cache=cache)
            eta_penalty = eta_ratio - 1
            number_penalty = number_ratio - 1
            pressure_penalty = pressure_ratio - 1
            eta_penalties.append(eta_penalty)
            number_penalties.append(number_penalty)
            pressure_penalties.append(pressure_penalty)
        return eta_penalties + number_penalties + pressure_penalties


class Task:
    def execute(self, stream: torch.cuda.Stream | None = None, **kwargs):
        if stream is None:
            return self._execute(**kwargs)
        else:
            with torch.cuda.stream(stream):
                self._execute(**kwargs)


class CollisionTerm(Task):
    def __init__(self, idxs_in, idxs_out, particles):
        super().__init__()
        self.particles = particles

        assert len(idxs_in) == 2 and len(idxs_out) == 2
        self.idxs_in = idxs_in
        self.idxs_out = idxs_out

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

        self.results = {}

    def clear_results(self, cache: str = "default"):
        if cache is None:
            self.results = {}
        else:
            self.results[cache] = {}

    def __repr__(self):
        string_in = "".join([str(idx) for idx in self.idxs_in])
        string_out = "".join([str(idx) for idx in self.idxs_out])
        return f"{string_in}<->{string_out}"

    def set_kwargs(self, **kwargs):
        self.kwargs = kwargs

    def _execute(self):
        y1 = self.kwargs.get("y1", None)
        nsamples = self.kwargs["nsamples"]
        cache = self.kwargs.get("cache", "default")
        return self.collision_contribution(nsamples, y1=y1, cache=cache)

    def collision_contribution(self, nsamples, y1=None, cache: str = "default"):
        p, det = self.sample_phase_space(nsamples, y1=y1, cache=cache)
        y2 = p[..., 1, 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        logprob_ys = self.particles[self.idxs_in[1]].get_log_prob(y2, cache=cache)
        if y1 is None:
            y1 = p[..., 0, 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
            logprob_ys += self.particles[self.idxs_in[0]].get_log_prob(y1, cache=cache)

        Lambda, Lambda_pls, Lambda_mns = self.get_Lambda(p, cache=cache)
        amplitude, logprob_amp = self.get_amplitude(p, cache=cache)
        integrand = amplitude * Lambda * det
        integrand_pls = amplitude * Lambda_pls * det
        integrand_mns = amplitude * Lambda_mns * det

        pt1, pt2, pt3, pt4 = [self.particles[i] for i in self.idxs_in + self.idxs_out]
        norm_pls = (
            pt1.get_number_density(cache)
            * pt2.get_number_density(cache)
            * pt3.get_Fdeg(cache)
            * pt4.get_Fdeg(cache)
        )
        norm_mns = (
            pt3.get_number_density(cache)
            * pt4.get_number_density(cache)
            * pt1.get_Fdeg(cache)
            * pt2.get_Fdeg(cache)
        )
        normalization = norm_pls * norm_mns / (norm_pls + norm_mns).clamp(min=self.eps)

        self.results[cache] = {}
        self.results[cache]["integrand"] = integrand
        self.results[cache]["integrand_pls"] = integrand_pls
        self.results[cache]["integrand_mns"] = integrand_mns
        self.results[cache]["normalization"] = normalization
        self.results[cache]["logprob"] = logprob_ys + logprob_amp

    def sample_phase_space(self, nsamples, y1=None, cache="default"):
        # y1 supplied: p_lab shape (B, n_y1, N, 4, 4); y1 sampled: p_lab shape (B, N, 4, 4)
        i1, i2 = self.idxs_in
        i3, i4 = self.idxs_out

        if y1 is None:
            y1, log_prob_y1 = self.particles[i1].sample(nsamples=nsamples, cache=cache)
            sampled_y1 = True
            n_y2 = nsamples
        else:
            sampled_y1 = False
            n_y2 = y1.shape[-1] * nsamples

        y2, log_prob_y2 = self.particles[i2].sample(nsamples=n_y2, cache=cache)
        if not sampled_y1:
            y2 = y2.view(*y1.shape, nsamples)
            log_prob_y2 = log_prob_y2.view(*y1.shape, nsamples)
            y1 = y1.unsqueeze(-1)  # broadcast across inner N

        # generate initial state (in lab frame)
        phi1, theta1, prob_angles1 = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particles[i1].get_energy(y1, cache=cache)
        E2 = self.particles[i2].get_energy(y2, cache=cache)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # generate final state (in madspace 'z-aligned' frame)
        e_cm = get_mass(p1 + p2)
        masses = [
            self.particles[i].get_mass(cache).view(-1, *([1] * (e_cm.ndim - 1))).expand(*e_cm.shape)
            for i in [i3, i4]
        ]
        r1, r2 = torch.rand((*e_cm.shape, 2), device=y1.device).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1).detach() for x in inputs]
        p, det_out = self._madspace_map(inputs, y1.device)
        p = p.view(*e_cm.shape, 4, 4)
        det_out = det_out.view(*e_cm.shape)
        det_out *= (2 * math.pi) ** -2  # madspace convention

        # boost from madspace 'z-aligned' frame back to lab frame
        p1_bcast = p1.expand_as(p2) if not sampled_y1 else p1
        _, trafo_inv = trafo_to_z_axis(p1_bcast, p2)
        p_final = p[..., 2:, :] @ trafo_inv.transpose(-1, -2)
        p_initial = torch.stack([p1_bcast, p2], dim=-2)
        p_lab = torch.cat([p_initial, p_final], dim=-2)
        valid = (det_out >= self.tiny).unsqueeze(-1).unsqueeze(-1)
        p_lab = torch.where(valid, p_lab, 0.0)

        # collect determinant
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in2 = log_prob_y2.exp() * prob_angles2
        factor_in2 = diff_in2 / prob_in2.clamp(min=self.tiny)
        if sampled_y1:
            diff_in1 = y1**2 / ((2 * math.pi) ** 3 * 2 * E1)
            prob_in1 = log_prob_y1.exp() * prob_angles1
            factor_in1 = diff_in1 / prob_in1.clamp(min=self.tiny)
            factor_in = factor_in1 * factor_in2
        else:
            factor_in = factor_in2
        det = det_out * factor_in
        return p_lab, det

    def get_Lambda(self, p, cache="default"):
        i1, i2 = self.idxs_in
        i3, i4 = self.idxs_out
        idxs = self.idxs_in + self.idxs_out

        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        ys = ys.clamp(min=self.eps).unbind(dim=-1)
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

    def get_amplitude(self, p, cache="default"):
        raise NotImplementedError

    def _madspace_map(self, inputs, device):
        on_cuda = device.type == "cuda"

        if on_cuda:
            current = torch.cuda.current_stream(device)
            current.synchronize()
        p_list, det_madspace = self.mapping.map_forward(inputs)

        p = torch.stack(p_list, dim=-2)
        det = det_madspace.clone()

        # e_cm<1e-80 and e_cm>1e39 yield nonzero values, but don't contribute physically, so set them to zero
        det = torch.where(torch.isfinite(det), det, torch.zeros_like(det))

        if on_cuda:
            current.synchronize()
        return p, det


class CPUThreadPool:
    # Breaks reproducibility for num_workers>1 because of deterministic thread launching
    def __init__(self, num_workers: int):
        self.num_workers = num_workers
        self.threads_per_worker = max(1, torch.get_num_threads() // num_workers)
        self.executor = ThreadPoolExecutor(max_workers=num_workers, initializer=self._init_worker)

    def __repr__(self):
        return f"CPUThreadPool(num_workers={self.executor._max_workers}, threads_per_worker={self.threads_per_worker})"

    def _init_worker(self):
        torch.set_num_threads(self.threads_per_worker)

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
        caller = torch.cuda.current_stream(self.device)
        used = []
        for i, proc in enumerate(processes):
            stream = self.streams[i % len(self.streams)]
            if stream not in used:
                stream.wait_stream(caller)
                used.append(stream)
            proc.execute(stream=stream)
        for stream in used:
            caller.wait_stream(stream)


class CUDAStreamThreadPool:
    # Breaks reproducibility for num_workers>1 because of deterministic thread launching
    def __init__(self, num_workers: int, device: torch.device = None):
        self.device = device or torch.device("cuda")
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(num_workers)]
        self.executor = ThreadPoolExecutor(max_workers=num_workers)

    def __repr__(self):
        return f"CUDAStreamThreadPool(num_streams={len(self.streams)}, device={self.device})"

    def execute(self, processes: list):
        caller = torch.cuda.current_stream(self.device)
        for stream in self.streams:
            stream.wait_stream(caller)
        futures = [
            self.executor.submit(proc.execute, stream=self.streams[i % len(self.streams)])
            for i, proc in enumerate(processes)
        ]
        for f in futures:
            f.result()
        for stream in self.streams:
            caller.wait_stream(stream)
