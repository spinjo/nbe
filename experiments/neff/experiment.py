"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math
import os
import time

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.natgrad import NaturalGradientOptimizer
from beans.ode import ParameterTrajectory
from beans.particle import EquilibriumParticle
from beans.pretrain import equilibrium_pretrain_closure, validation_grid
from beans.telemetry import Telemetry
from experiments.base_experiment import BaseExperiment
from experiments.distributed import broadcast_
from experiments.eval_utils import (
    collision_breakdown_features,
    record_feature,
    setpoint_logxs,
    setpoint_vals,
    xdependence_point,
)
from experiments.logger import LOGGER
from experiments.neff import mixing as mx
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_temperature_entropy,
    make_electron,
    neff_from_densities,
)
from experiments.neff.export import march_npz_arrays, write_march_npz
from experiments.neff.plots import PROC_LABELS_BY_CLASS, plotter
from experiments.utils import (
    build_stepper,
    committed_clock,
    enforce_pretrain_gate,
    git_sha,
    log_step,
    make_controller,
    make_scheme,
    run_march,
)


class NeffNoMixingExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)
    SPECIES_LABELS = ("nu_e", "nu_x")  # self.particles order; names the paper npz's rho_nu columns

    def init_physics_pre(self):
        m = self.cfg.model
        # FD cross-check mode (neutrino_fd): retarget the module template to a trainable (T,mu)
        # EquilibriumParticle before init_particles instantiates it, dropping LearnedParticle-only keys.
        fd = bool(m.get("neutrino_fd", False))
        # two trained neutrino species: nu_e (module 0, dofs=2, CC+NC) and nu_x (module 1, dofs=4, NC)
        for mod, spec in (
            (self.cfg.particles.modules[0], m.neutrino),
            (self.cfg.particles.modules[1], m.neutrino_x),
        ):
            mod.is_boson = spec.is_boson
            mod.mass = spec.mass
            mod.mass0 = spec.mass0
            mod.dofs = spec.dofs
            mod.temperature = spec.temperature
            if fd:
                gk = mod.generator_kwargs
                with open_dict(mod):
                    mod._target_ = "beans.particle.EquilibriumParticle"
                    mod.learn_temperature = True
                    mod.learn_chemical_potential = True
                    mod.num_rho = 0
                    mod.n_dist = gk.n_dist
                    mod.num_quad = gk.num_quad
                    for k in ("force_mlp", "generator_kwargs"):
                        mod.pop(k, None)

        e = self.cfg.electron_particle
        e.is_boson = m.electron.is_boson
        e.mass = m.electron.mass
        e.mass0 = m.electron.mass0
        e.dofs = m.electron.dofs
        e.temperature = m.electron.temperature
        # EM sector: EMParticle's fit quantity is rho_EM = rho_e + rho_gamma; learn_temperature gives
        # it the single log(T_EM/T0) param, driven by the standard natgrad march -- no bespoke solver.
        with open_dict(e):
            e._target_ = "experiments.neff.particle.EMParticle"
            e.learn_temperature = True
            e.photon_dofs = m.photon.dofs
            e.qed_order = m.background.qed_order
            e.qed_num_quad_2d = m.background.qed_num_quad_2d

    def init_physics_post(self):
        nu_e = self.particles[
            0
        ]  # the first marched neutrino sets rho0's width and the y-grid scale
        m = self.cfg.model
        self.em_only = bool(m.background.em_only)
        # EM sector: a learnable-T electron + a massless photon sharing the SAME temperature DOF
        # (the photon's net IS the electron's _DirectParams). Both are bath partners (photon Hubble +
        # e-nu collision) but NOT self.particles; the shared T_EM is driven by the standard natgrad march.
        self.electron = instantiate(self.cfg.electron_particle).to(self.device, dtype=self.dtype)
        ph = m.photon
        self.photon = EquilibriumParticle(
            mass=ph.mass,
            is_boson=ph.is_boson,
            temperature=ph.temperature,
            dofs=ph.dofs,
            mass0=ph.mass0,
            learn_temperature=True,
            net=self.electron.net,  # share the electron's log(T_EM/T0) parameter
            n_dist=self.cfg.electron_particle.n_dist,
            num_quad=self.cfg.electron_particle.num_quad,
        ).to(self.device, dtype=self.dtype)

        # SECTOR species: marched alongside self.particles but carrying no energy of their own (the
        # signed flavour off-diagonals under mixing). Empty here; NeffMixingExperiment fills them.
        self.sector_particles, self.sector_ips = [], []
        # bath layout: photon LAST so the collision indices (electron=0, neutrinos 1..) stay valid.
        if self.em_only:
            bath_particles = torch.nn.ModuleList([self.electron, self.photon])
            self.neutrino_ips = []
        else:
            middle = self.init_sector(list(self.particles))
            bath_particles = torch.nn.ModuleList([self.electron, *middle, self.photon])
            self.neutrino_ips = [1 + i for i in range(len(self.particles))]
        self.bath = instantiate(
            self.cfg.bath,
            particles=bath_particles,
            use_gpu=self.cfg.gpus != 0,
            madnis=self.cfg.collision.madnis,
        )
        self.bath.em_marched = True  # get_collision_step_term(ip=_em_ip) returns the EM source
        self.rho0 = torch.zeros(1, nu_e.num_rho, device=self.device)

        # trajectory snapshots [nu_e, nu_x, (sector...), electron] (photon shares the electron's T_EM
        # Parameter), so retry rollback / eval restore carry T_EM too. self.optimizer is built in _march().
        marched_modules = [*self.particles, *self.sector_particles, self.electron]
        self.trajectory = ParameterTrajectory(
            torch.nn.ModuleList(marched_modules),
            particles=[*marched_modules, self.photon],
        )
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        T = nu_e.temperature
        self.val_grid = validation_grid(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.eval_x, self.xdependence = [], {}
        self.eval_T_ref_ratio = []  # entropy-reference T_EM/T0 on the eval walk (Runs A/B only)
        self.n_start = None  # boundary abundance n(x0) for the conservation test
        self.e_start = None  # boundary energy density e(x0) for the e/e0 conservation test
        self.e_start_species = None  # per-species e(x0): the exact anchor for the heating curves
        self.telemetry = None  # Telemetry collector, built once _march() runs
        # T_EM march vs the exact entropy reference (Fig. 2 reproduction); march_neff = N_eff(x)
        self.em_logx, self.march_T_EM, self.march_T_EM_ratio, self.march_T_ref = [], [], [], []
        self.march_neff = []
        self.march_e_species = []  # per-step [e_nu_e, e_nu_x] energy densities (flavour-split heating)
        # closure telemetry (debug, off by default -- read-only diagnostics, not the physics path):
        # W = int(rho_e-3P_e)dlogx, Q = int(flux_E*rho_nu)dlogx, Q_fitted = delta rho_nu (trained);
        # em_closure = rho_EM_trained - (rho_EM,0 + W - Q); q_leak = Q_fitted - Q; q_picard = Q_raw - Q
        # (energy the live-iterate flux would have moved but the scheme never committed).
        self._em_closure_on = bool(self.cfg.em_closure.enabled)
        self.march_W, self.march_Q, self.march_Qfit = [], [], []
        self.em_closure, self.q_leak, self.q_picard = [], [], []
        self.em_closure_logx = []  # x-axis for the closure series (committed steps only)
        self._ref_electron = make_electron(
            m.me,
            m.electron.mass0,
            m.electron.dofs,
            n_dist=self.cfg.electron_particle.n_dist,
            num_quad=self.cfg.electron_particle.num_quad,
            quadrature=self.cfg.electron_particle.quadrature,
        )
        # keep the entropy reference on the same EoS as the march; None when QED is off, so the
        # bisection stays a pure ideal-gas root-find
        self._ref_qed = self.electron.qed_eos_reference()

    def init_sector(self, nu_particles):
        """Hook: return the neutrino block of the bath particle list, having built and registered any
        extra coupled-sector species (self.sector_particles / self.sector_ips). Default: unchanged."""
        return nu_particles

    def post_pretrain(self):
        """Hook: runs after the pretrain gate and before the first trajectory snapshot / the march.
        Default: nothing."""

    def record_step_telemetry(self):
        """Hook: extra per-committed-step curves, recorded into the open telemetry slot. Default:
        nothing."""

    def make_closure(self):
        return equilibrium_pretrain_closure(self.particles, self.rho0, self.cfg.training.batchsize)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.rho0)
        y = self.val_grid
        # g_measure units (g_weight == y^2 at p=1) to match the g-weighted equilibrium_g target.
        pred = particle.g_weight(y) * particle.get_f(y.unsqueeze(0)).squeeze(0)
        return self._record_validation(
            step, *self._residual_metrics(pred - particle.equilibrium_g(y))
        )

    def train(self):
        if self.em_only:  # Run A: no neutrino / pretrain / natgrad -- just march the EM temperature
            # empty training-metric lists (plot() and _attach_pretrain_curves read them; there is no
            # pretrain here) -- the same set BaseExperiment.train would have created
            self.train_lr, self.train_loss, self.val_loss = [], [], []
            self.val_mae, self.train_time, self.train_loss_grad = [], [], []
            self.grad_norm_train = []
            self.train_metrics, self.val_metrics = self._init_metrics(), self._init_metrics()
            self._march_em_only()
            return
        for nu in (*self.particles, *self.sector_particles):
            nu.set_logx(self.logx0)
        self.electron.set_logx(self.logx0)
        super().train()  # equilibrium fit at x0 (the boundary condition) -- fits both species
        self._check_pretrain_gate()
        self.post_pretrain()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        self._march()

    def _record_em_step(self, logx, T_EM, record_ref=True):
        T0 = self.electron.temperature
        self.em_logx.append(logx)
        self.march_T_EM.append(T_EM)
        self.march_T_EM_ratio.append(T_EM / T0)
        if record_ref:  # entropy reference only valid with the nu-coupling OFF (Runs A/B)
            m = self.cfg.model
            self.march_T_ref.append(
                em_temperature_entropy(
                    logx,
                    logx0=self.logx0,
                    me=m.me,
                    mass0=m.electron.mass0,
                    dofs_e=m.electron.dofs,
                    n_dist=self.cfg.electron_particle.n_dist,
                    num_quad=self.cfg.electron_particle.num_quad,
                    electron=self._ref_electron,
                    qed=self._ref_qed,
                )
            )

    def _march_moments(self, logx):
        """Evolution curve at one march slot: re-prepare every particle at B=1 (run_step left B=Ns) and
        read the moments off the trained states. Runs on held slots too -- the telemetry logs those."""
        for nu in (*self.particles, *self.sector_particles):
            nu.set_logx(logx)
            nu.prepare(self.rho0)
        for p in (self.electron, self.photon):
            p.set_logx(logx)
            p.prepare(self.rho0)
        # total neutrino n / e = sum over the two species (each get_*_density includes its dofs)
        e_species = [nu.get_energy_density().mean().item() for nu in self.particles]
        e = sum(e_species)
        # N_eff off the trained states: rho_nu = e (both species), rho_gamma from the photon.
        T_EM = float(self.electron.get_temperature().reshape(-1)[0])
        rho_gamma = float(self.photon.get_energy_density().mean())
        return dict(
            n=sum(nu.get_number_density().mean().item() for nu in self.particles),
            n_eq=sum(
                nu.equilibrium_partner.get_number_density().mean().item() for nu in self.particles
            ),
            e=e,
            e_species=e_species,
            T_EM=T_EM,
            rho_gamma=rho_gamma,
            n_eff=neff_from_densities(e, T_EM, rho_gamma=rho_gamma),
        )

    def _append_march_curves(self, logx, state):
        """T_EM / N_eff / march_logx record COMMITTED steps only: a held slot restored the old state but
        carries the attempted logx, so recording it would draw a flat-T sawtooth at a spurious x."""
        self.march_logx.append(logx)
        self._record_em_step(logx, state["T_EM"], record_ref=not self.bath.em_coupling)
        self.march_neff.append(state["n_eff"])
        self.march_e_species.append(state["e_species"])

    def _march_em_only(self):
        # Run A: march T_EM alone (electron+photon, no neutrino coupling) through the same stepper,
        # validated against the exact entropy reference.
        t_march = time.time()
        LOGGER.info(
            f"EM-only march logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx})"
        )
        marched = [self.electron]
        opt = NaturalGradientOptimizer(
            marched,
            solver=self.optimizer.solver,
            lr=self.optimizer.param_groups[0]["lr"],
            chunk_size=self.optimizer.chunk_size,
            max_backtracks=self.optimizer.max_backtracks,
            step_control=self.optimizer.step_control,
            norm_constraint_C=self.optimizer.norm_constraint_C,
        )
        trajectory = ParameterTrajectory(
            torch.nn.ModuleList([self.electron]), particles=[self.electron, self.photon]
        )
        # Run A has no stepping plots (plot_training reads self.telemetry, left None here); the
        # collector exists because the stepper always records into one.
        stepper = build_stepper(
            self.cfg,
            marched,
            self.bath,
            opt,
            self.scheme,
            rho0=self.rho0,
            telemetry=Telemetry(len(marched), clock_label="x", log_clock=True),
            ip=[self.bath._em_ip],
        )
        self.electron.set_logx(self.logx0)
        self.electron.prepare(self.rho0)
        self.photon.set_logx(self.logx0)
        self.photon.prepare(self.rho0)
        self._record_em_step(self.logx0, float(self.electron.get_temperature().reshape(-1)[0]))
        march = run_march(
            stepper,
            self.controller,
            trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            rho0=self.rho0,
        )
        for logx_new, _dlogx, last, _retries, _events in march:
            self.electron.set_logx(logx_new)
            self.electron.prepare(self.rho0)
            self.photon.set_logx(logx_new)
            self.photon.prepare(self.rho0)
            if not last.get("rolled_back"):
                self._record_em_step(
                    logx_new, float(self.electron.get_temperature().reshape(-1)[0])
                )
        dev = [abs(t - r) for t, r in zip(self.march_T_EM, self.march_T_ref, strict=True)]
        # asymptote dN_eff: N_eff ~ 1/T_EM^4 so dN_eff/N ~ -4 dT/T; at N=3 -> dN_eff ~ -12 (ratio - 1.40102)/1.40102.
        # ratio-vs-ASYMPTOTE mixes B1 (finite-x0 IC) with any residual finite-logx_max electron tail; ratio-vs-
        # T_ref[-1] (exact entropy bisection, same IC) isolates the integrator/solver (B2).
        r_asym = self.march_T_EM_ratio[-1]
        dneff_asym = -12.0 * (r_asym - T_EM_ASYMPTOTE) / T_EM_ASYMPTOTE
        dT_fin = self.march_T_EM[-1] - self.march_T_ref[-1]
        dneff_solver = -12.0 * dT_fin / self.march_T_ref[-1]
        LOGGER.info(
            f"EM-only march done ({len(self.em_logx)} steps): "
            f"T_EM/T0={r_asym:.8f} (expected {T_EM_ASYMPTOTE:.8f}) -> dN_eff_asym={dneff_asym:+.2e}; "
            f"final(T_EM-T_ref)={dT_fin:+.2e} -> dN_eff_solver={dneff_solver:+.2e}; "
            f"max|T_EM - T_ref|={max(dev):.3e} (entropy-reference / EoS-consistency floor)"
        )
        self._save_march_npz(time.time() - t_march)

    def _check_pretrain_gate(self):
        # gate on |n/n_eq - 1| at x0 for BOTH species (worst sets the verdict); n_start/e_start are
        # the summed conserved references for the march's n(x)/n(x0) and N_eff tests.
        def evaluate():
            n_tot = 0.0
            rels, e_species = [], []
            for particle in self.particles:
                particle.set_logx(self.logx0)
                particle.prepare(self.rho0)
                n = particle.get_number_density().mean().item()
                n_eq = particle.equilibrium_partner.get_number_density().mean().item()
                n_tot += n
                e_species.append(particle.get_energy_density().mean().item())
                rels.append(abs(n / n_eq - 1.0))
            self.n_start = n_tot  # conserved reference for the march's total-n(x)/n(x0) test
            self.e_start = sum(e_species)
            self.e_start_species = e_species
            desc = (
                f"Pretrain gate at x0: max|n/n_eq-1|={max(rels):.2%} over "
                f"{len(rels)} species (tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return max(rels), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            fail_hint="boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

    def _march(self):
        # stepper marches both neutrino species (bath ips 1,2) plus the EM sector (EMParticle, bath ip 0).
        t_march = time.time()
        marched = [*self.particles, *self.sector_particles, self.electron]
        ips = [*self.neutrino_ips, *self.sector_ips, self.bath._em_ip]
        # the EM sink reads every neutrino's committed flux of the CURRENT Picard iterate, so it must
        # be the last species the stepper assembles (see NeffNoMixing._em_step_term)
        assert ips[-1] == self.bath._em_ip, "EM species must be marched last"
        # optimizer was built over neutrinos only at setup; rebuild over marched so EM temperature steps too.
        old = self.optimizer
        self.optimizer = NaturalGradientOptimizer(
            marched,
            solver=old.solver,
            lr=old.param_groups[0]["lr"],
            chunk_size=old.chunk_size,
            max_backtracks=old.max_backtracks,
            step_control=old.step_control,
            norm_constraint_C=old.norm_constraint_C,
        )
        self.telemetry = Telemetry(
            len(marched),
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
            batchsize=self.cfg.training.batchsize,
        )
        self.stepper = build_stepper(
            self.cfg,
            marched,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            telemetry=self.telemetry,
            ip=ips,
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control})"
        )
        tol = float(self.cfg.evolution.pi.tol) if self.cfg.evolution.step_control == "pi" else None
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            rho0=self.rho0,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        logx_new = n_ratio = e_ratio = None
        if self._em_closure_on:  # x0 baselines for the trapezoid closure integrals (Sec. 3.2)
            m0 = math.exp(self.logx0) * self.bath.me / self.bath.mass0
            rho_e0, P_e0, rho_g0 = self.bath._em_moments(float(self.electron.temperature), m0)
            rho_EM0 = rho_e0 + rho_g0
            W = Q = Q_raw = Qfit = 0.0
            prev_src, prev_qsrc, prev_qsrc_raw, prev_rho_nu = (
                rho_e0 - 3 * P_e0,
                0.0,
                0.0,
                self.e_start,
            )
            # per-species closure: which species' books leak (Qfit_i - Q_i), and when (curves)
            nu_ips = list(self.bath._flux_keys)
            q_i = {ip: 0.0 for ip in nu_ips}
            qfit_i = {ip: 0.0 for ip in nu_ips}
            prev_q_i = {ip: 0.0 for ip in nu_ips}
            prev_e_i = {
                ip: float(self.bath.particles[ip].get_energy_density().mean()) for ip in nu_ips
            }
            self.q_leak_by_ip = {ip: [] for ip in nu_ips}
        # the x0 boundary point, so the curves start at the initial condition (T_EM/T0 = 1, rho/rho0 = 1)
        # rather than one step into the march: the paper figure's normalization is then a recorded state
        # and not an assumed one. _march_em_only records its x0 point the same way.
        self._append_march_curves(self.logx0, self._march_moments(self.logx0))
        for logx_new, dlogx, last, _retries, events in march:
            held_slot = bool(last.get("rolled_back"))
            state = self._march_moments(logx_new)
            n, n_eq, e = state["n"], state["n_eq"], state["e"]
            T_EM, rho_gamma, n_eff = state["T_EM"], state["rho_gamma"], state["n_eff"]
            n_ratio, e_ratio = n / self.n_start, e / self.e_start
            if not held_slot:
                self._append_march_curves(logx_new, state)
            # closure accumulation runs ONLY on committed steps: a held slot didn't advance logx and
            # its _em_last is the rejected attempt's stale state, so including it would double-count W/Q.
            if self._em_closure_on and not held_slot:
                em = self.bath._em_last
                src_new = em["src_new"]
                qsrc, qsrc_raw = em["coupling_source"], em["coupling_source_raw"]
                rho_EM_tr = float(self.electron.get_energy_density().mean()) + rho_gamma
                W += 0.5 * (prev_src + src_new) * dlogx
                Q += 0.5 * (prev_qsrc + qsrc) * dlogx
                Q_raw += 0.5 * (prev_qsrc_raw + qsrc_raw) * dlogx
                Qfit += e - prev_rho_nu
                self.em_closure_logx.append(logx_new)
                self.march_W.append(W)
                self.march_Q.append(Q)
                self.march_Qfit.append(Qfit)
                self.em_closure.append(rho_EM_tr - (rho_EM0 + W - Q))
                self.q_leak.append(Qfit - Q)
                self.q_picard.append(Q_raw - Q)
                q_by_ip = em.get("coupling_source_by_ip", {})
                for ip in q_by_ip:
                    e_ip = float(self.bath.particles[ip].get_energy_density().mean())
                    q_i[ip] += 0.5 * (prev_q_i[ip] + q_by_ip[ip]) * dlogx
                    qfit_i[ip] += e_ip - prev_e_i[ip]
                    self.q_leak_by_ip[ip].append(qfit_i[ip] - q_i[ip])
                    prev_q_i[ip], prev_e_i[ip] = q_by_ip[ip], e_ip
                prev_src, prev_qsrc, prev_qsrc_raw, prev_rho_nu = src_new, qsrc, qsrc_raw, e
            # n/e sum over self.particles, which under mixing is exactly the DIAGONAL block: the
            # sector-summed Tr meters of §6.9 (flavour conversion is not a leak, so a per-species
            # meter would read it as one). Per-species drift stays in the stepper's own curves.
            self.telemetry.rec("n_over_n0", n_ratio)
            self.telemetry.rec("e_over_e0", e_ratio)
            self.telemetry.rec("dt", dlogx)
            self.record_step_telemetry()
            extra = (
                f"n/n_eq={n / n_eq:.3f} T_EM/T0={T_EM / self.electron.temperature:.4f} "
                f"N_eff={n_eff:.4f}"
            )
            log_step(LOGGER, self.telemetry, f"logx={logx_new:.3f}", last, extra=extra, tol=tol)
            self.telemetry.end_step(math.exp(committed_clock(logx_new, dlogx, held_slot)))
            if held_slot:
                held += 1
            else:
                committed += 1
                floor_commits += events.floor
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        if committed and floor_commits / committed > 0.5:
            LOGGER.warning(
                f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs "
                "(accepted despite err>tol): the march completed by tolerance relaxation, not "
                "convergence -- treat per-species accuracy with care."
            )
        if self.march_neff:
            # collision-only (no-QED/no-mixing) target is 3.0349, not the QED-inclusive 3.0434.
            expected = "~3.035" if self.bath.em_coupling else "3.0 exactly"
            # exact coupling-off T_EM(logx) reference deviation (integrator error, target <1e-5);
            # only recorded when coupling is off (Runs A/B).
            ref_dev = ""
            if self.march_T_ref:
                dev = max(
                    abs(t - r) for t, r in zip(self.march_T_EM, self.march_T_ref, strict=True)
                )
                # B2 (solver/GN-inversion): the FINAL T_EM vs the exact entropy-bisection reference at
                # the same logx (same finite-x0 IC, so this isolates the integrator, not B1). dN_eff map:
                # ~ -12*(dT/T). The march-max ref_dev is the worst transient; the final one feeds N_eff.
                final_ref = self.march_T_ref[-1]
                dT_fin = self.march_T_EM[-1] - final_ref
                dneff_B2 = -12.0 * dT_fin / final_ref
                ref_dev = (
                    f"; max|T_EM-T_ref|={dev:.2e}; final(T_EM-T_ref)={dT_fin:+.2e}"
                    f" -> dN_eff_B2={dneff_B2:+.2e}"
                )
            LOGGER.info(
                f"Final: N_eff={self.march_neff[-1]:.6f} (expected {expected}); "
                f"T_EM/T0={self.march_T_EM_ratio[-1]:.7f} (expected {T_EM_ASYMPTOTE:.7f}){ref_dev}"
            )
        if self.march_e_species and self.e_start_species:
            # per-species heating: e/e0 against each species' own x0 density, so nu_e (dofs=2) and
            # nu_x (dofs=4) are comparable
            dofs = [float(nu.dofs) for nu in self.particles]
            e_end = self.march_e_species[-1]
            ratios = [e_end[i] / self.e_start_species[i] for i in range(len(e_end))]
            LOGGER.info(
                "Per-species heating e/e0: "
                + ", ".join(
                    f"nu[{i}](dofs={int(dofs[i])})={ratios[i]:.5f}" for i in range(len(ratios))
                )
                + "  (nu_e should exceed nu_x)"
            )
        if self._em_closure_on and self.em_closure:
            per_sp = ", ".join(
                f"ip{ip}={v[-1]:+.3e}" for ip, v in getattr(self, "q_leak_by_ip", {}).items() if v
            )
            LOGGER.info(
                f"Closure telemetry: |EM-solve drift|_max={max(abs(c) for c in self.em_closure):.3e}; "
                f"Q_fitted-Q (final)={self.q_leak[-1]:.3e} (neutrino energy leak; ~0 in Run B); "
                f"Q_raw-Q (final)={self.q_picard[-1]:.3e} (Picard non-convergence energy); "
                f"per-species leak: {per_sp}; "
                # em_closure(final) ~ -q_leak => the nu and EM STATES are mutually consistent and
                # the "leak" is the Q flux-integral meter overcounting (phantom flux on exit/hold
                # slots); em_closure ~ 0 with q_leak < 0 => genuine energy destruction between states
                f"EM-solve drift (final, signed)={self.em_closure[-1]:+.3e}; "
                f"state-books residual (q_leak+drift)={self.q_leak[-1] + self.em_closure[-1]:+.3e}"
            )
        self._save_march_npz(time.time() - t_march)

    def _save_march_npz(self, wall_s):
        """Paper artefact: the march curves as one npz in evaluation.march_npz_dir (relative to
        base_dir), in experiments/best/export.py's format. No-op when the key is null."""
        if not self.cfg.save or not self.is_master:
            return
        npz_dir = self.cfg.evaluation.march_npz_dir
        if not npz_dir or not self.em_logx:
            return
        m, ev = self.cfg.model, self.cfg.evolution
        T0 = self.electron.temperature
        meta = dict(
            source=f"beans experiments/neff, config {self.cfg.exp_name}",
            beans_git_sha=git_sha(),
            exp_type=str(self.cfg.exp_type),
            exp_name=self.cfg.exp_name,
            run_name=os.path.basename(self.cfg.run_dir),
            run_idx=self.cfg.run_idx,
            seed=self.cfg.seed,
            species=list(self.SPECIES_LABELS[: len(self.march_e_species[0])])
            if self.march_e_species
            else [],
            coupling=bool(self.bath.em_coupling),
            em_only=bool(self.em_only),
            qed_order=int(m.background.qed_order),
            processes=str(m.processes),
            sin2w=float(m.sin2w),
            me=float(m.me),
            mass0=float(m.electron.mass0),
            dofs_e=int(m.electron.dofs),
            T0=float(T0),
            logx_min=float(ev.logx_min),
            logx_max=float(ev.logx_max),
            integrator=str(ev.integrator),
            step_control=str(ev.step_control),
            rtol=float(ev.error_norm.rtol),
            dlogx=float(ev.dlogx),
            dlogx_max=float(ev.dlogx_max),
            nsamples=int(self.cfg.collision.nsamples),
            batchsize=int(self.cfg.training.batchsize),
            neff_final=self.march_neff[-1] if self.march_neff else None,
            T_EM_ratio_final=self.march_T_EM_ratio[-1],
            dtype=str(torch.get_default_dtype()).removeprefix("torch."),
            device=str(self.device),
            wall_s=round(wall_s, 1),
        )
        arrays = march_npz_arrays(
            [math.exp(lx) for lx in self.em_logx],
            self.march_T_EM_ratio,
            meta,
            T_ref_over_T0=[t / T0 for t in self.march_T_ref] or None,
            neff=self.march_neff or None,
            rho_nu=self.march_e_species or None,
            rho_nu0=self.e_start_species,
            dofs=[float(nu.dofs) for nu in self.particles],
        )
        path = write_march_npz(
            os.path.join(self.cfg.base_dir, npz_dir), self.cfg.evaluation.march_npz_name, arrays
        )
        LOGGER.info(f"Wrote march npz {path}")

    def _init_metrics(self):
        from beans.natgrad import NaturalGradientOptimizer

        if self.cfg.training.mode == "natgrad":
            available = {"step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS}
            # pretraining.pdf page order: descent health, step length, solver conditioning, niche last
            order = [
                "step_scale",
                "metric_norm_sq",
                "sigma_max",
                "sigma_min",
                "rank",
                "n_truncated",
                "scale",
                "cap_active",
            ]
            train_keys = [k for k in order if k in available]
            train_keys += [k for k in available if k not in order]  # any new key falls through last
        else:
            train_keys = []
        return {k: [] for k in train_keys}

    @torch.no_grad()
    def evaluate(self):
        # walk x: xdependence feature curves (neutrino moments + (T,mu) fit), EM/N_eff observables off
        # the restored trajectory state, and the MC collision breakdown (total + per-process).
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        neutrino = self.particles[0]  # nu_e: drives the detailed xdependence/distribution curves
        nu_ip = self.neutrino_ips[0]  # nu_e's bath index for the collision breakdown
        m = self.cfg.model
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        proc_labels = {
            repr(p): PROC_LABELS_BY_CLASS.get(type(p).__name__, repr(p))
            for p in self.bath.process_list_by_particle[nu_ip]
        }

        self.eval_x, feats = [], {}
        self.eval_T_ref_ratio = []
        LOGGER.info("Evaluation walk (x, n/n_eq, T_EM/T0, N_eff, |C/H|):")
        for logx in logxs:
            self.trajectory.restore_nearest(logx, self.rho0)
            x = math.exp(logx)
            self.electron.set_logx(logx)
            self.electron.prepare(self.rho0)
            self.photon.set_logx(logx)
            self.photon.prepare(self.rho0)
            point = xdependence_point(
                neutrino, self.val_grid, n_start=self.n_start, e_start=self.e_start
            )
            point.pop("m_over_T")  # massless neutrino: identically 0, drop the page
            T_EM = float(self.electron.get_temperature().reshape(-1)[0])
            rho_gamma = float(self.photon.get_energy_density().mean())
            # N_eff uses total neutrino energy (both species, summed after prepare at B=1)
            e_tot = 0.0
            for nu in (*self.particles, *self.sector_particles):
                nu.set_logx(logx)
                nu.prepare(self.rho0)
                if nu.in_energy_budget:  # under mixing rho_nu is the TRACE: diagonals only
                    e_tot += nu.get_energy_density().mean().item()
            n_eff = neff_from_densities(e_tot, T_EM, rho_gamma=rho_gamma)
            point.update(
                {
                    "n_eff": n_eff,
                    "T_EM_ratio": T_EM / self.electron.temperature,
                    "T_EM": T_EM,  # absolute; overlays the fitted T_nu page (decoupling picture)
                    "rho_gamma": rho_gamma,
                }
            )
            if not self.bath.em_coupling:  # entropy reference only valid with the coupling OFF
                self.eval_T_ref_ratio.append(
                    em_temperature_entropy(
                        logx,
                        logx0=self.logx0,
                        me=m.me,
                        mass0=m.electron.mass0,
                        dofs_e=m.electron.dofs,
                        n_dist=self.cfg.electron_particle.n_dist,
                        num_quad=self.cfg.electron_particle.num_quad,
                        electron=self._ref_electron,
                        qed=self._ref_qed,
                    )
                    / self.electron.temperature
                )
            # re-prepare at B=Ns: all neutrino species (cross-flavour samples the partner as a free leg).
            for nu in (*self.particles, *self.sector_particles):
                nu.prepare(self.rho0.expand(Ns, -1))
            self.electron.prepare(self.rho0.expand(Ns, -1))
            y_full, logp = neutrino.sample(1)
            y_s = broadcast_(y_full.reshape(-1).detach())  # shared across ranks
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            # the gain/loss split is per-PROCESS-per-species machinery; a coupled sector evaluates
            # every member from one matrix draw and declares no per-species process list, so the
            # breakdown page is simply absent there (NEFF_MIXING_PLAN.md §0.2 F10)
            c_over_h = None
            if self.bath.process_list_by_particle[nu_ip]:
                q_s = logp.reshape(-1).exp().detach()
                bd, per = self.bath.get_collision_breakdown(
                    y_s, nsamples, ip=nu_ip, by_process=True
                )
                collision_breakdown_features(
                    feats, bd, per_process=per if len(per) > 1 else None, labels=proc_labels
                )
                self._log_crossflavour_transfer(logx, y_s, q_s, per, nsamples)
                c_over_h = f"{bd.net.abs().mean().item():.2e} +/- {bd.net_std.mean().item():.2e}"
            else:  # coupled sector: one matrix draw serves every member (see above)
                live = self.bath.get_collision_step_term(y_s, nsamples, ip=nu_ip)
                c_over_h = f"{live.c_over_h.abs().mean().item():.2e}"
            LOGGER.info(
                f"  x={x:.3e}  n/n_eq={point['n_over_n_eq']:6.3f}  "
                f"T_EM/T0={point['T_EM_ratio']:.4f}  N_eff={n_eff:.4f}  |C/H|={c_over_h}"
            )
        self.xdependence = feats

    @torch.no_grad()
    def _log_crossflavour_transfer(self, logx, y_s, q_s, per_e, nsamples):
        # Emergent-conservation meter: energy moved by the cross-flavour nu_e<->nu_x channels
        # (elastic cross-scattering + fc-annihilation, marched independently per species) should sum
        # to ~0. transfer_i = dofs_i * <y^2 E net_i>/(2 pi^2) on the shared outer momenta y_s (drawn
        # from nu_e, IS weight 1/q_s). Channels selected by leg species: any process touching the
        # OTHER nu species moves energy across the split.
        if len(self.neutrino_ips) < 2:
            return

        def transfer_keys(ip, other):
            procs = self.bath.process_list_by_particle[ip]
            return [repr(p) for p in procs if other in (*p.idxs_in, *p.idxs_out)]

        keys_e = transfer_keys(self.neutrino_ips[0], self.neutrino_ips[1])
        keys_x = transfer_keys(self.neutrino_ips[1], self.neutrino_ips[0])
        if not keys_e or not keys_x:
            return
        w = y_s**2 * y_s / (2.0 * math.pi**2) / q_s.clamp(min=self.bath.tiny)  # measure * E * 1/q
        try:  # diagnostic only: never let the extra breakdown OOM-crash the eval walk
            _, per_x = self.bath.get_collision_breakdown(
                y_s, min(nsamples, 500), ip=self.neutrino_ips[1], by_process=True
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            LOGGER.info("  cross-flavour transfer: skipped (OOM on the partner-species breakdown)")
            return
        tr = {}
        for ip, per, keys in (
            (self.neutrino_ips[0], per_e, keys_e),
            (self.neutrino_ips[1], per_x, keys_x),
        ):
            net = sum(per[key].net for key in keys)
            tr[ip] = self.bath.particles[ip].dofs * float((w * net).mean())
        te, tx = tr[self.neutrino_ips[0]], tr[self.neutrino_ips[1]]
        scale = abs(te) + abs(tx)
        rel = (te + tx) / scale if scale > 0 else 0.0
        LOGGER.info(
            f"  cross-flavour transfer x={math.exp(logx):.3e}: nu_e={te:+.3e} nu_x={tx:+.3e} "
            f"sum={te + tx:+.3e} (rel={rel:+.1%}; ~0 = energy conserved between species)"
        )

    @torch.no_grad()
    def _eval_setpoints(self):
        # learned-vs-equilibrium neutrino distribution (+ Phi fits) at each x setpoint, keyed by x
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        neutrino = self.particles[0]
        out = {}
        for logx in setpoint_logxs(self.cfg, self.trajectory):
            self.trajectory.restore_nearest(logx, self.rho0)
            out[math.exp(logx)] = setpoint_vals(neutrino, z)
        self.trajectory.restore_nearest(self.logx0, self.rho0)  # leave it at the boundary
        return out

    @torch.no_grad()
    def _y2f_snapshots(self, n_snap=5):
        # learned y^2*f at a few x spanning the trajectory, plus the x0 equilibrium target
        logxs = self.trajectory.logxs
        if not logxs:
            return {}
        sel_idx = torch.linspace(0, len(logxs) - 1, min(n_snap, len(logxs))).round().long().tolist()
        sel = [logxs[i] for i in dict.fromkeys(sel_idx)]  # dedupe, preserve order
        particle, y = self.particles[0], self.val_grid
        snaps = {}
        for logx in sel:
            self.trajectory.restore_nearest(logx, self.rho0)
            snaps[math.exp(logx)] = (
                # g_measure units (g_weight == y^2 at p=1) so the snapshots share the
                # equilibrium_g overlay's units under eta/energy.
                (particle.g_weight(y) * particle.get_f(y.unsqueeze(0)).squeeze(0)).detach().cpu()
            )
        self.trajectory.restore_nearest(self.logx0, self.rho0)
        eq = particle.equilibrium_g(y).detach().cpu()
        return {"y": y.detach().cpu(), "snaps": snaps, "equilibrium": eq}

    @torch.no_grad()
    def _endpoint_spectra(self):
        # frozen endpoint spectra per species: f_learned vs the (T0, mu) boundary equilibrium at
        # logx_max, plus the e/e0 and n/n0 heating meters vs the equilibrium partner (npz-ready;
        # the offline twin is scratchpad_runs/endpoint_distortion.py)
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        self.trajectory.restore_nearest(self.logx_max, self.rho0)
        out = {"z": z.detach().cpu().numpy()}
        for i, nu in enumerate(self.particles):
            vals = setpoint_vals(nu, z)
            out[f"f_learned_{i}"] = vals["f_learned"].numpy()
            out[f"f_true_{i}"] = vals["f_true"].numpy()
            eq = nu.equilibrium_partner
            out[f"e_over_e0_{i}"] = (
                nu.get_energy_density().mean().item() / eq.get_energy_density().mean().item()
            )
            out[f"n_over_n0_{i}"] = (
                nu.get_number_density().mean().item() / eq.get_number_density().mean().item()
            )
        # window-time shape: same spectra at snapshots through the transfer window, so the
        # mid-march distortion amplitude is recoverable offline (endpoint-only npz cannot
        # separate a shape lag during the window from a late loss)
        # closure curves: WHEN the books leak (q_leak accrual vs logx), total + per species
        if getattr(self, "em_closure_logx", None):
            out["closure_logx"] = np.array(self.em_closure_logx)
            out["q_leak_curve"] = np.array(self.q_leak)
            out["q_picard_curve"] = np.array(self.q_picard)
            out["em_closure_curve"] = np.array(self.em_closure)
            for ip, v in getattr(self, "q_leak_by_ip", {}).items():
                out[f"q_leak_ip{ip}"] = np.array(v)
        win = [lx for lx in np.linspace(-3.0, self.logx_max, 13)]
        out["window_logxs"] = np.array(win)
        for j, lx in enumerate(win):
            self.trajectory.restore_nearest(lx, self.rho0)
            for i, nu in enumerate(self.particles):
                vals = setpoint_vals(nu, z)
                out[f"win{j}_f_learned_{i}"] = vals["f_learned"].numpy()
                eq = nu.equilibrium_partner
                out[f"win{j}_e_over_e0_{i}"] = (
                    nu.get_energy_density().mean().item() / eq.get_energy_density().mean().item()
                )
        self.trajectory.restore_nearest(self.logx0, self.rho0)
        return out

    def plot_training(self):
        self._render_plots(
            dict(
                train_loss=self.train_loss,
                val_loss=self.val_loss,
                train_lr=self.train_lr,
                train_metrics=self.train_metrics,
                march_logx=self.march_logx,
                telemetry=self.telemetry,
                setpoints=self._eval_setpoints(),
                y2f_snapshots=self._y2f_snapshots(),
                endpoint_spectra=self._endpoint_spectra(),
                em_logx=self.em_logx,
                march_T_EM_ratio=self.march_T_EM_ratio,
                march_T_ref=self.march_T_ref,
                march_neff=self.march_neff,
                em_coupling=self.bath.em_coupling,
                em_closure=self.em_closure,
                em_closure_logx=self.em_closure_logx,
                q_leak=self.q_leak,
                q_picard=self.q_picard,
                T0=self.electron.temperature,
            ),
            "Creating training plots",
        )

    def plot(self):
        self._render_plots(
            dict(
                eval_x=self.eval_x,
                xdependence=self.xdependence,
                eval_T_ref_ratio=self.eval_T_ref_ratio,
            )
        )


class NeffMixingExperiment(NeffNoMixingExperiment):
    """`model.mixing=true`: the QKEs of Sec. 5.1 with the V6 adiabatic closure and the V8 two-state
    reduction.

    ``self.particles`` are the flavour DIAGONALS and nothing else -- ordinary marched species on the
    standard path (own draw, own scalar Patankar rate, standard pretrain/pins/telemetry). The six
    off-diagonals are never marched: they are derived from the quasi-static attractor inside the
    bath, so this class only checks the species spec and adds the closure's meters.

    The layout is the parent's own (nu_e dofs=2, nu_x dofs=4), where nu_x carries the mu and tau
    flavour slots at f_mu = f_tau (V8 (B)). `NeffMixing` reads its slot map off the dofs and also
    supports three separate diagonals at dofs 2/2/2, which the unit tests exercise directly; that
    layout is not offered through the config, because it reinstates the energy leak V8 removes.
    """

    def init_physics_pre(self):
        m = self.cfg.model
        assert not m.get("neutrino_fd", False), "mixing has no Fermi-Dirac cross-check mode"
        assert not m.background.em_only, "mixing needs the neutrino sector"
        specs = (m.neutrino, m.neutrino_x)
        mods = self.cfg.particles.modules
        assert len(mods) == len(specs), (
            f"the two-state mixing march wants {len(specs)} particle modules (nu_e, nu_x); "
            f"got {len(mods)}"
        )
        n_slots = sum(int(s.dofs) // 2 for s in specs)
        assert n_slots == len(mx.DIAG_COMPONENTS), (
            f"nu_e/nu_x dofs {[int(s.dofs) for s in specs]} carry {n_slots} flavour slots, not the "
            f"{len(mx.DIAG_COMPONENTS)} the QKEs have (2 dofs per flavour)"
        )
        super().init_physics_pre()

    def record_step_telemetry(self):
        y = self.val_grid.reshape(-1)
        for key, val in self.bath.mixing_diagnostics(y).items():
            self.telemetry.rec(key, val)
