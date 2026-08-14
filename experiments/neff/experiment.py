"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math
import os
import time

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.conditioning import LogUniformRho, ProductRho, UniformRho
from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.natgrad import NaturalGradientOptimizer
from beans.ode import ParameterTrajectory
from beans.particle import EquilibriumParticle
from beans.pretrain import equilibrium_pretrain_closure, validation_grid
from beans.telemetry import Telemetry
from experiments.base_experiment import BaseExperiment
from experiments.eval_utils import (
    collision_breakdown_features,
    process_labels,
    record_feature,
    setpoint_logxs,
    setpoint_vals,
    xdependence_point,
)
from experiments.neff import mixing as mx
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_asymptote,
    em_temperature_entropy,
    make_electron,
    neff_from_densities,
    neff_from_heating,
)
from experiments.neff.export import march_npz_arrays, write_march_npz
from experiments.neff.plots import PROC_LABELS_BY_CLASS, plotter
from experiments.utils import (
    build_stepper,
    committed_clock,
    enforce_pretrain_gate,
    git_sha,
    log_step,
    madnis_pretrain,
    make_controller,
    make_scheme,
    report_floor_commits,
    run_march,
)


class NeffNoMixingExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)
    _MARCH_REF_ATTRS = ("n_start", "e_start", "e_start_species", "n_start_species")
    SPECIES_LABELS = ("nu_e", "nu_x")  # self.particles order; names the paper npz's rho_nu columns

    def init_physics_pre(self):
        m = self.cfg.model
        # unconditional by default: one control point, no RNG draw, rho0 of width 0. NeffIIAExperiment
        # widens it into the log-uniform m_phi prior of the amortized march.
        self.rho_prior = LogUniformRho(0.0)
        # FD cross-check mode (neutrino_fd): retarget the module template to a trainable (T,mu)
        # EquilibriumParticle before init_particles instantiates it, dropping LearnedParticle-only keys.
        fd = bool(m.neutrino_fd)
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
                    mod.learn_chemical_potential = bool(m.neutrino_fd_mu)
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
            # a conditional head gives every control point its own T_EM, so the photon must declare
            # the rho channel too (num_rho==0 collapses its per-row laws onto row 0)
            num_rho=self.electron.num_rho,
            n_dist=self.cfg.electron_particle.n_dist,
            num_quad=self.cfg.electron_particle.num_quad,
        ).to(self.device, dtype=self.dtype)

        # SECTOR species: marched alongside self.particles but carrying no energy of their own (the
        # signed flavour off-diagonals under mixing). Empty on every live path -- the shipped V8
        # mixing derives the off-diagonals in the bath -- but init_sector is the documented hook.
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
            madnis=self.cfg.collision.madnis,
            em_marched=True,  # get_collision_step_term(ip=em_ip) returns the EM source
        )
        self.rho0 = torch.zeros(1, nu_e.num_rho, device=self.device, dtype=self.dtype)
        # Control-point grids for a conditional march (disabled prior -> both collapse to rho0, so
        # every unconditional path keeps its single-point behaviour). eval_rho is INTERIOR: the
        # prior's edges are its least-supported points, so a curve reported there measures the edge.
        # gate_rho spans the full prior, because the pretrain gate rejects on the worst point.
        n_pts = int(self.cfg.evaluation.num_masses)
        assert not self.rho_prior.enabled or n_pts % 2 == 1, (
            f"evaluation.num_masses must be odd so the grids contain the reference mass, got {n_pts}"
        )
        # evaluation.gate_points decouples the two: the eval grid is a scan the money plot reads at
        # whatever resolution it wants, while the gate walks its points in a PYTHON loop and has to
        # stay small. null keeps them the same grid (every campaign before the 2-D scan).
        g_pts = self.cfg.evaluation.gate_points
        g_pts = None if g_pts is None else int(g_pts)
        if isinstance(self.rho_prior, ProductRho):
            # mass axis interior as below; the r axis INCLUDES its bounds -- the fixed-r anchor
            # arms sit at them, and its continuous draw still trains the nets there
            counts = [n_pts, int(self.cfg.evaluation.num_r)]
            self.eval_rho = self.rho_prior.grid(
                counts, interior=[True, False], device=self.device
            ).to(self.dtype)
            self.gate_rho = (
                self.eval_rho
                if g_pts is None
                else self.rho_prior.grid(
                    [g_pts, g_pts], interior=[True, False], device=self.device
                ).to(self.dtype)
            )
        else:
            self.eval_rho = self.rho_prior.grid(n_pts, interior=True, device=self.device).to(
                self.dtype
            )
            # a discrete prior samples only the eval grid, so gating outside it would test the nu
            # nets where they never train
            self.gate_rho = (
                self.eval_rho
                if self.rho_prior.support and g_pts is None
                else self.rho_prior.grid(g_pts or n_pts, device=self.device).to(self.dtype)
            )

        # the EM sector and any coupled-sector species march too, so they need the run's fit metric
        # (init_particles only reaches self.particles)
        self.stamp_g_measure([self.electron, self.photon, *self.sector_particles])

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
        self.val_grid = (
            validation_grid(self.cfg.evaluation.grid_size).to(self.device, dtype=self.dtype) * T
        )
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.eval_x, self.xdependence = [], {}
        self.eval_T_ref_ratio = []  # entropy-reference T_EM/T0 on the eval walk (Runs A/B only)
        self.n_start = None  # boundary abundance n(x0) for the conservation test
        self.e_start = None  # boundary energy density e(x0) for the e/e0 conservation test
        self.e_start_species = None  # per-species e(x0): the exact anchor for the heating curves
        self.n_start_species = None  # per-species n(x0), for the SINGLE-species xdependence meter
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
        self.q_leak_by_ip = {}  # per-neutrino q_leak accrual; filled by _march when the closure is on
        self._ref_electron = make_electron(
            m.me,
            m.electron.mass0,
            m.electron.dofs,
            num_quad=self.cfg.electron_particle.num_quad,
            quadrature=self.cfg.electron_particle.quadrature,
        )
        # keep the entropy reference on the same EoS as the march; None when QED is off, so the
        # bisection stays a pure ideal-gas root-find
        self._ref_qed = self.electron.qed_eos_reference()
        # extra equilibrium species in the EM bath (NeffIIAExperiment sets it); None keeps the
        # reference and the (11/4)^(1/3) asymptote exactly as they were
        self._ref_bsm = None
        self.T_EM_asymptote = T_EM_ASYMPTOTE

    def neff_expected(self):
        """(value, label) of the closed-form N_eff this run should reach, for the log line and the
        results page's reference line. Coupling off -> 3 by construction; on -> the SM collision-only
        value, which the QED EoS shifts. A BSM EM sector has none (NeffIIAExperiment overrides)."""
        if not self.bath.em_coupling:
            return 3.0, "3 (instant decoupling)"
        if self.cfg.model.background.qed_order:
            return 3.0434, "3.0434 (SM, QED on)"
        return 3.0341, "3.0341(2) (SM, no QED)"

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

    def _npz_meta_extra(self):
        """Hook: extra provenance keys merged into the march npz meta. Default: none."""
        return {}

    def _npz_arrays_extra(self):
        """Hook: extra npz arrays that are NOT per-committed-step. Default: none."""
        return {}

    def make_closure(self):
        return equilibrium_pretrain_closure(
            self.particles, self.rho0, self.cfg.training.batchsize, self.rho_prior
        )

    @torch.no_grad()
    def validate(self, step):
        # WORST control point, not the mean: the x0 boundary condition (T_nu = T_EM) is the same at
        # every mass, so a conditional head has to reproduce it across the whole prior, and
        # gate_val_tol applies the same reduction. Identical to the single-point path when disabled.
        self.particles.eval()
        y = self.val_grid
        for particle in self.particles:
            particle.set_logx(self.logx0)
        worst = None
        for i in range(self.gate_rho.shape[0]):
            # every marched species, not just nu_e: make_closure fits them all, so early stopping and
            # the scheduler must see them all
            residuals = []
            for particle in self.particles:
                particle.prepare(self.gate_rho[i : i + 1])
                # g_measure units (g_weight == y^2 at p=1) to match the g-weighted equilibrium_g target.
                pred = particle.g_weight(y) * particle.get_f(y.unsqueeze(0)).squeeze(0)
                residuals.append(pred - particle.equilibrium_g(y))
            metrics = self._residual_metrics(*residuals)
            if worst is None or metrics[0] > worst[0]:
                worst = metrics
        for particle in self.particles:
            particle.prepare(self.rho0)
        return self._record_validation(step, *worst)

    def train(self):
        if self.em_only:  # Run A: no neutrino / pretrain / natgrad -- just march the EM temperature
            # empty training-metric lists (plot() and _attach_pretrain_curves read them; there is no
            # pretrain here) -- the same set BaseExperiment.train would have created
            self.train_lr, self.train_loss, self.val_loss = [], [], []
            self.val_mae, self.train_time = [], []
            self.grad_norm_train = []
            self.train_metrics, self.val_metrics = self._init_metrics(), self._init_metrics()
            self.val_metrics[
                "step"
            ] = []  # as BaseExperiment.train does; _attach_pretrain_curves reads it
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
            self.march_T_ref.append(self._T_ref(logx))

    def _T_ref(self, logx):
        """The exact entropy-reference T_EM at logx. One call site for both the march curve and the
        eval walk: they used to differ by a missing bsm=, which on a BSM run made the two "exact
        references" differ by the whole BSM signal."""
        m = self.cfg.model
        return em_temperature_entropy(
            logx,
            logx0=self.logx0,
            me=m.me,
            mass0=m.electron.mass0,
            dofs_e=m.electron.dofs,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            electron=self._ref_electron,  # carries its own quadrature (see make_electron)
            qed=self._ref_qed,
            bsm=self._ref_bsm,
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
        # total neutrino n / e over the SAME set the diagnostic reductions use (evaluate() and
        # _endpoint_by_mass): sector species included, off-diagonals excluded via in_energy_budget.
        # e_species stays per-marched-species, since the heating curves are keyed to self.particles.
        e_species = [nu.get_energy_density().mean().item() for nu in self.particles]
        e = sum(
            nu.get_energy_density().mean().item()
            for nu in (*self.particles, *self.sector_particles)
            if nu.in_energy_budget
        )
        # N_eff off the trained states: rho_nu = e (both species), rho_gamma from the photon.
        T_EM = float(self.electron.get_temperature().reshape(-1)[0])
        rho_gamma = float(self.photon.get_energy_density().mean())
        return dict(
            n=sum(
                nu.get_number_density().mean().item()
                for nu in (*self.particles, *self.sector_particles)
                if nu.in_energy_budget
            ),
            n_eq=sum(
                nu.equilibrium_partner.get_number_density().mean().item()
                for nu in (*self.particles, *self.sector_particles)
                if nu.in_energy_budget
            ),
            e=e,
            e_species=e_species,
            T_EM=T_EM,
            rho_gamma=rho_gamma,
            n_eff=neff_from_densities(e, rho_gamma),
        )

    def _append_march_curves(self, logx, state):
        """T_EM / N_eff / em_logx record COMMITTED steps only: a held slot restored the old state but
        carries the attempted logx, so recording it would draw a flat-T sawtooth at a spurious x."""
        self._record_em_step(logx, state["T_EM"], record_ref=not self.bath.em_coupling)
        self.march_neff.append(state["n_eff"])
        self.march_e_species.append(state["e_species"])

    def _make_telemetry(self, n_species):
        # one Telemetry construction for both marches, so they share clock_label and batchsize
        return Telemetry(
            n_species,
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
            batchsize=self.cfg.training.batchsize,
        )

    def _march_em_only(self):
        # Run A: march T_EM alone (electron+photon, no neutrino coupling) through the same stepper,
        # validated against the exact entropy reference.
        t_march = time.time()
        LOGGER.info(
            f"EM-only march logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx})"
        )
        # Run A marches the EM sector through the SAME self.trajectory / self.optimizer /
        # self.telemetry as run B/C. Local objects here would mean: no x0 snapshot (so the first
        # rejected step hits restore_nearest on an empty trajectory), an unsaveable T_EM (it lives on
        # electron.net, which no other saved container holds), and a telemetry collector that is
        # never end_step()ed, hence no telemetry.npz and no stepping pages.
        marched = [self.electron]
        self.optimizer = self._rebuild_optimizer(self.optimizer, marched)
        self.telemetry = self._make_telemetry(len(marched))
        self.stepper = build_stepper(
            self.cfg,
            marched,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            telemetry=self.telemetry,
            ip=[self.bath.em_ip],
            rho_sampler=self.rho_prior,
        )
        self.electron.set_logx(self.logx0)
        self.electron.prepare(self.rho0)
        self.photon.set_logx(self.logx0)
        self.photon.prepare(self.rho0)
        self.trajectory.snapshot(self.logx0)  # the rollback target for the first rejected step
        self._record_em_step(self.logx0, float(self.electron.get_temperature().reshape(-1)[0]))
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
        for logx_new, dlogx, _last, slot in march:
            self.electron.set_logx(logx_new)
            self.electron.prepare(self.rho0)
            self.photon.set_logx(logx_new)
            self.photon.prepare(self.rho0)
            if not slot.held:
                self._record_em_step(
                    logx_new, float(self.electron.get_temperature().reshape(-1)[0])
                )
            self.telemetry.rec("dt", dlogx)  # the step-size page, as _march
            self.telemetry.end_step(math.exp(committed_clock(logx_new, dlogx, slot.held)))
        dev = [abs(t - r) for t, r in zip(self.march_T_EM, self.march_T_ref, strict=True)]
        # N_eff ~ 1/T_EM^4, so dN_eff = -4*N_eff*dT/T. Taken at the run's OWN N_eff, which Run A gets
        # from its heating ratio (it carries no neutrino): the BSM runs this diagnostic also serves
        # target N_eff ~ 1.5, where a hardcoded 3 is off by a factor 2.
        # ratio-vs-ASYMPTOTE mixes the finite-x0 IC with any residual finite-logx_max electron tail;
        # ratio-vs-T_ref[-1] (exact entropy bisection, same IC) isolates the integrator/solver.
        r_asym = self.march_T_EM_ratio[-1]
        asym = self.T_EM_asymptote
        dneff_per_rel = -4.0 * neff_from_heating(r_asym)
        dneff_asym = dneff_per_rel * (r_asym - asym) / asym
        dT_fin = self.march_T_EM[-1] - self.march_T_ref[-1]
        dneff_solver = dneff_per_rel * dT_fin / self.march_T_ref[-1]
        LOGGER.info(
            f"EM-only march done ({len(self.em_logx)} steps): "
            f"T_EM/T0={r_asym:.8f} (expected {asym:.8f}) -> dN_eff_asym={dneff_asym:+.2e}; "
            f"final(T_EM-T_ref)={dT_fin:+.2e} -> dN_eff_solver={dneff_solver:+.2e}; "
            f"max|T_EM - T_ref|={max(dev):.3e} (entropy-reference / EoS-consistency floor)"
        )
        self._save_march_npz(time.time() - t_march)

    def _check_pretrain_gate(self):
        # gate on |n/n_eq - 1| at x0 for BOTH species (worst sets the verdict); n_start/e_start are
        # the summed conserved references for the march's n(x)/n(x0) and N_eff tests.
        def evaluate():
            n_tot = 0.0
            rels, e_species, n_species = [], [], []
            for particle in self.particles:
                particle.set_logx(self.logx0)
                particle.prepare(self.rho0)
                n = particle.get_number_density().mean().item()
                n_eq = particle.equilibrium_partner.get_number_density().mean().item()
                n_tot += n
                n_species.append(n)
                e_species.append(particle.get_energy_density().mean().item())
                rels.append(abs(n / n_eq - 1.0))
            # the march reduces n/e over particles + sector_particles, so the x0 anchors must too;
            # the per-species anchors stay on self.particles, which is what their consumers index
            n_sector = e_sector = 0.0
            for extra in self.sector_particles:
                if extra.in_energy_budget:
                    extra.set_logx(self.logx0)
                    extra.prepare(self.rho0)
                    n_sector += extra.get_number_density().mean().item()
                    e_sector += extra.get_energy_density().mean().item()
            self.n_start = n_tot + n_sector  # reference for the march's total-n(x)/n(x0) test
            self.e_start = sum(e_species) + e_sector
            self.e_start_species = e_species
            self.n_start_species = n_species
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
        ips = [*self.neutrino_ips, *self.sector_ips, self.bath.em_ip]
        # the EM sink reads every neutrino's committed flux of the CURRENT Picard iterate, so it must
        # be the last species the stepper assembles (see NeffNoMixing._em_step_term)
        # optimizer was built over neutrinos only at setup; rebuild over marched so EM temperature steps too.
        self.optimizer = self._rebuild_optimizer(self.optimizer, marched)
        self.telemetry = self._make_telemetry(len(marched))
        self.stepper = build_stepper(
            self.cfg,
            marched,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            telemetry=self.telemetry,
            ip=ips,
            rho_sampler=self.rho_prior,
        )
        madnis_pretrain(self.stepper, self.bath, self.cfg, logx0=self.logx0, rho0=self.rho0)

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
        if self._em_closure_on:  # x0 baselines for the trapezoid closure integrals (Sec. 3.2)
            m0 = math.exp(self.logx0) * self.bath.me / self.bath.mass0
            rho_e0, P_e0, rho_g0 = self.bath.em_moments(float(self.electron.temperature), m0)
            rho_EM0 = rho_e0 + rho_g0
            W = Q = Q_raw = Qfit = 0.0
            prev_src, prev_qsrc, prev_qsrc_raw, prev_rho_nu = (
                rho_e0 - 3 * P_e0,
                0.0,
                0.0,
                self.e_start,
            )
            # per-species closure: which species' books leak (Qfit_i - Q_i), and when (curves)
            nu_ips = list(self.bath.flux_keys)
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
        for logx_new, dlogx, last, slot in march:
            held_slot = slot.held
            state = self._march_moments(logx_new)
            n, n_eq, e = state["n"], state["n_eq"], state["e"]
            T_EM, rho_gamma, n_eff = state["T_EM"], state["rho_gamma"], state["n_eff"]
            n_ratio, e_ratio = n / self.n_start, e / self.e_start
            if not held_slot:
                self._append_march_curves(logx_new, state)
            # closure accumulation runs ONLY on committed steps: a held slot didn't advance logx and
            # its em_last is the rejected attempt's stale state, so including it would double-count W/Q.
            if self._em_closure_on and not held_slot:
                em = self.bath.em_source_channels()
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
            # sector-summed trace meters (flavour conversion is not a leak, so a per-species
            # meter would read it as one). Per-species drift stays in the stepper's own curves.
            self.telemetry.rec("n_over_n0", n_ratio)
            self.telemetry.rec("e_over_e0", e_ratio)
            self.telemetry.rec("dt", dlogx)
            self.record_step_telemetry()
            # T_EM / N_eff are evaluated at logx_new; on a held slot that x was never reached, so
            # report only the logx-independent ratio there
            extra = f"n/n_eq={n / n_eq:.3f}"
            if not held_slot:
                extra += f" T_EM/T0={T_EM / self.electron.temperature:.4f} N_eff={n_eff:.4f}"
            log_step(LOGGER, self.telemetry, f"logx={logx_new:.3f}", last, extra=extra, tol=tol)
            self.telemetry.end_step(math.exp(committed_clock(logx_new, dlogx, held_slot)))
            if held_slot:
                held += 1
            else:
                committed += 1
                floor_commits += slot.floor
        self._report_march(committed, held, floor_commits)
        self._save_march_npz(time.time() - t_march)

    def _report_march(self, committed, held, floor_commits):
        """Log the march's closing summary: step counts, the N_eff / T_EM endpoint against its
        reference, per-species heating, and the EM-closure books."""
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        report_floor_commits(self.cfg, committed, floor_commits)
        if self.march_neff:
            value, label = self.neff_expected()
            expected = "3.0 exactly" if value == 3.0 else (label or "no closed-form target")
            # exact coupling-off T_EM(logx) reference deviation (integrator error, target <1e-5);
            # only recorded when coupling is off (Runs A/B).
            ref_dev = ""
            if self.march_T_ref:
                dev = max(
                    abs(t - r) for t, r in zip(self.march_T_EM, self.march_T_ref, strict=True)
                )
                # the FINAL T_EM vs the exact entropy-bisection reference at the same logx (same
                # finite-x0 IC), which isolates the integrator. dN_eff = -4*N_eff*dT/T at the run's own
                # N_eff. The march-max ref_dev is the worst transient; the final one feeds N_eff.
                final_ref = self.march_T_ref[-1]
                dT_fin = self.march_T_EM[-1] - final_ref
                dneff_B2 = -4.0 * self.march_neff[-1] * dT_fin / final_ref
                ref_dev = (
                    f"; max|T_EM-T_ref|={dev:.2e}; final(T_EM-T_ref)={dT_fin:+.2e}"
                    f" -> dN_eff_B2={dneff_B2:+.2e}"
                )
            LOGGER.info(
                f"Final: N_eff={self.march_neff[-1]:.6f} (expected {expected}); "
                f"T_EM/T0={self.march_T_EM_ratio[-1]:.7f} "
                f"(expected {self.T_EM_asymptote:.7f}){ref_dev}"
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
            per_sp = ", ".join(f"ip{ip}={v[-1]:+.3e}" for ip, v in self.q_leak_by_ip.items() if v)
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
            # a stuck or degenerate march still writes the trajectory it committed; say so in the
            # record, so a consumer need not infer it from the endpoint (paper/neff_iia_mass.py)
            march_incomplete=bool(self.em_logx[-1] < float(ev.logx_max) - 1e-9),
            dtype=str(torch.get_default_dtype()).removeprefix("torch."),
            device=str(self.device),
            wall_s=round(wall_s, 1),
        )
        meta.update(self._npz_meta_extra())
        arrays = march_npz_arrays(
            [math.exp(lx) for lx in self.em_logx],
            self.march_T_EM_ratio,
            meta,
            T_ref_over_T0=[t / T0 for t in self.march_T_ref] or None,
            neff=self.march_neff or None,
            rho_nu=self.march_e_species or None,
            rho_nu0=self.e_start_species,
            dofs=[float(nu.dofs) for nu in self.particles],
            extra=self._npz_arrays_extra(),
        )
        path = write_march_npz(
            os.path.join(self.cfg.base_dir, npz_dir), self.cfg.evaluation.march_npz_name, arrays
        )
        LOGGER.info(f"Wrote march npz {path}")

    def _state_modules(self):
        # the marched set, not just the configured neutrinos: the electron carries log(T_EM/T0) as a
        # Parameter and the sector species are marched too, so a checkpoint built from self.particles
        # alone cannot restore either (Run A's whole result IS the electron's parameter).
        return torch.nn.ModuleList([*self.particles, *self.sector_particles, self.electron])

    @staticmethod
    def _rebuild_optimizer(old, particles):
        """A fresh NaturalGradientOptimizer over `particles`, carrying every knob off `old`. The
        optimizer captures its parameter list at construction, so a march over a different species
        set needs a rebuild rather than a mutation."""
        return NaturalGradientOptimizer(
            particles,
            solver=old.solver,
            lr=old.param_groups[0]["lr"],
            chunk_size=old.chunk_size,
            max_backtracks=old.max_backtracks,
            step_control=old.step_control,
            norm_constraint_C=old.norm_constraint_C,
        )

    @torch.no_grad()
    def evaluate(self):
        # walk x: xdependence feature curves (neutrino moments + (T,mu) fit), EM/N_eff observables off
        # the restored trajectory state, and the MC collision breakdown (total + per-process).
        if self.trajectory is None or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        if self.em_only:
            # Run A marches the EM sector alone; self.particles holds untrained neutrinos (and
            # neutrino_ips is empty), so every neutrino-keyed observable below is meaningless.
            LOGGER.info("em_only run: skipping the neutrino evaluation walk")
            return
        neutrino = self.particles[0]  # nu_e: drives the detailed xdependence/distribution curves
        nu_ip = self.neutrino_ips[0]  # nu_e's bath index for the collision breakdown
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        proc_labels = process_labels(self.bath, by_class=PROC_LABELS_BY_CLASS)

        self.eval_x, feats = [], {}
        self.eval_T_ref_ratio = []
        LOGGER.info("Evaluation walk (x, n/n_eq, T_EM/T0, N_eff, |C/H|):")
        for logx in logxs:
            self.trajectory.restore_nearest(
                logx, self.rho0
            )  # set_logx + prepare for every particle
            x = math.exp(logx)
            point = xdependence_point(
                # per-species, not the summed reference: the numerator here is particles[0] alone,
                # so the summed one would put the "conservation" ratio at 1/n_species by construction
                neutrino,
                self.val_grid,
                n_start=(self.n_start_species or [None])[0],
                e_start=(self.e_start_species or [None])[0],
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
            n_eff = neff_from_densities(e_tot, rho_gamma)
            point.update(
                {
                    "n_eff": n_eff,
                    "T_EM_ratio": T_EM / self.electron.temperature,
                    "T_EM": T_EM,  # absolute; overlays the fitted T_nu page (decoupling picture)
                    "rho_gamma": rho_gamma,
                }
            )
            if not self.bath.em_coupling:  # entropy reference only valid with the coupling OFF
                self.eval_T_ref_ratio.append(self._T_ref(logx) / self.electron.temperature)
            # re-prepare at B=Ns: all neutrino species (cross-flavour samples the partner as a free leg).
            for nu in (*self.particles, *self.sector_particles):
                nu.prepare(self.rho0.expand(Ns, -1))
            self.electron.prepare(self.rho0.expand(Ns, -1))
            y_full, _logp = neutrino.sample(1)
            y_s = broadcast_(y_full.reshape(-1).detach())  # shared across ranks
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            # the gain/loss split is per-PROCESS-per-species machinery; a coupled sector evaluates
            # every member from one matrix draw and declares no per-species process list, so the
            # breakdown page is simply absent there
            c_over_h = None
            if self.bath.process_list_by_particle[nu_ip]:
                # recomputed AFTER the broadcast: the draw's own logp is the density of the
                # pre-broadcast local sample, which every non-master rank has just discarded
                q_s = neutrino.get_log_prob(y_s).reshape(-1).exp().detach()
                bd, per = self.bath.get_collision_breakdown(
                    y_s, nsamples, ip=nu_ip, by_process=True
                )
                collision_breakdown_features(
                    feats, bd, per_process=per if len(per) > 1 else None, labels=proc_labels
                )
                self._log_crossflavour_transfer(logx, y_s, q_s, per, nsamples)
                c_over_h = f"{bd.net.abs().mean().item():.2e} +/- {bd.net_std.mean().item():.2e}"
            else:  # coupled sector: one matrix draw serves every member (see above)
                # telemetry-only, so the per-iterate state NeffMixing caches here must not survive
                with self.bath.diagnostic_eval():
                    live = self.bath.get_collision_step_term(
                        y_s, nsamples, ip=nu_ip, for_training=False
                    )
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
            # the breakdown dict is keyed by process_keys() (class-qualified), not bare repr
            keys = dict(zip(self.bath.process_list, self.bath.process_keys(), strict=True))
            procs = self.bath.process_list_by_particle[ip]
            return [keys[p] for p in procs if other in (*p.idxs_in, *p.idxs_out)]

        keys_e = transfer_keys(self.neutrino_ips[0], self.neutrino_ips[1])
        keys_x = transfer_keys(self.neutrino_ips[1], self.neutrino_ips[0])
        if not keys_e or not keys_x:
            return
        w = y_s**2 * y_s / (2.0 * math.pi**2) / q_s.clamp(min=self.bath.tiny)  # measure * E * 1/q
        # SAME budget as the nu_e leg above: the two are differenced, so a cheaper partner draw would
        # let the noisier leg dominate the reported ratio
        try:  # diagnostic only: never let the extra breakdown OOM-crash the eval walk
            _, per_x = self.bath.get_collision_breakdown(
                y_s, nsamples, ip=self.neutrino_ips[1], by_process=True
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
        if self.trajectory is None or not self.trajectory.logxs or self.em_only:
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
        if not logxs or self.em_only:  # em_only marches no neutrino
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
        # g_power picks the axis label: g_weight is y^2/E, y^2 or y^2*E under eta/number/energy
        return {
            "y": y.detach().cpu(),
            "snaps": snaps,
            "equilibrium": eq,
            "g_power": particle.g_power,
        }

    @torch.no_grad()
    def _endpoint_spectra(self):
        # frozen endpoint spectra per species: f_learned vs the (T0, mu) boundary equilibrium at
        # logx_max, plus the e/e0 and n/n0 heating meters vs the equilibrium partner (npz-ready;
        # the offline twin is scratchpad_runs/endpoint_distortion.py)
        if self.trajectory is None or not self.trajectory.logxs or self.em_only:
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
        # closure curves: WHEN the books leak (q_leak accrual vs logx), total + per species
        if self.em_closure_logx:
            out["closure_logx"] = np.array(self.em_closure_logx)
            out["q_leak_curve"] = np.array(self.q_leak)
            out["q_picard_curve"] = np.array(self.q_picard)
            out["em_closure_curve"] = np.array(self.em_closure)
            for ip, v in self.q_leak_by_ip.items():
                out[f"q_leak_ip{ip}"] = np.array(v)
        # window-time shape: the same spectra at snapshots through the transfer window, so the
        # mid-march distortion amplitude is recoverable offline (an endpoint-only npz cannot
        # separate a shape lag during the window from a late loss)
        win = list(np.linspace(-3.0, self.logx_max, 13))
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
                telemetry=self.telemetry,
                setpoints=self._eval_setpoints(),
                y2f_snapshots=self._y2f_snapshots(),
                endpoint_spectra=self._endpoint_spectra(),
                em_logx=self.em_logx,
                march_T_EM_ratio=self.march_T_EM_ratio,
                march_T_ref=self.march_T_ref,
                march_neff=self.march_neff,
                em_coupling=self.bath.em_coupling,
                neff_expected=self.neff_expected(),
                em_closure=self.em_closure,
                em_closure_logx=self.em_closure_logx,
                q_leak=self.q_leak,
                q_picard=self.q_picard,
                T0=self.electron.temperature,
                T_EM_asymptote=self.T_EM_asymptote,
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
        assert not m.neutrino_fd, "mixing has no Fermi-Dirac cross-check mode"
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


class NeffIIAExperiment(NeffNoMixingExperiment):
    """Scenario iia of arXiv:2603.22391 (Escudero-Ovchynnikov-Weiner, "What does it take to have
    N_eff < 3 at CMB times?"): a thermal electrophilic relic -- a complex scalar phi (dofs=2, mass
    m_phi) plus a kinetically mixed dark photon A' (dofs=3, mass r*m_phi) -- as extra EQUILIBRIUM
    degrees of freedom of the EM bath. Annihilating after neutrino decoupling, they heat the photons
    and push N_eff below 3 (their Fig. 2).

    Everything else is Run C: the same spectral neutrinos on the same weak processes, the same
    stepper. The BSM sector carries NO collision terms (equilibrium is exact at Gamma_A'/H ~ 1e10
    (eps/1e-5)^2) and does not couple to neutrinos (Table I: A' couples to J_em and to phi only), so
    the entire numerical change is the EM equation of state, which enters through BSMEMParticle's two
    touch points. Neutrinos feel it only through T_EM and the Hubble rate."""

    def neff_expected(self):
        # the BSM EM sector's extra dofs set the target (~1.5-3.03 across the mass scan); there is no
        # closed form, so the results page gets no reference line rather than an SM one
        return (None, None) if self.cfg.model.bsm.enabled else super().neff_expected()

    def init_physics_pre(self):
        super().init_physics_pre()
        assert str(self.cfg.bath._target_).endswith("NeffNoMixing"), (
            "BSM + mixing is not supported: the mixing matter potential reads the electron's rho+P, "
            "which the extra equilibrium species contaminate"
        )
        b = self.cfg.model.bsm
        r_bounds = None if b.r_bounds is None else tuple(float(v) for v in b.r_bounds)
        # the species specs bake the CENTRE r; with the r axis on, the A' additionally carries the
        # per-row factor r(rho)/r_mid (BSMEMParticle.bsm_r_factor), so rho=0 is the baked mass
        r_c = 0.5 * (r_bounds[0] + r_bounds[1]) if r_bounds is not None else float(b.r)
        species = []
        if bool(b.enabled):
            m_phi = float(b.m_phi)
            assert m_phi > 0.0 and r_c > 0.0, "model.bsm.m_phi and model.bsm.r must be positive"
            species = [
                # complex scalar phi / dark photon A'
                {"dofs": int(b.phi_dofs), "mass": m_phi, "is_boson": True, "r_scaled": False},
                {"dofs": int(b.ap_dofs), "mass": r_c * m_phi, "is_boson": True, "r_scaled": True},
            ]
        # The mass prior is log-uniform (LogUniformRho's factor 10**(width*rho) is a generic
        # multiplicative one), so m_phi(rho) = m_phi * 10**(width*rho) spans [m_phi/10^w,
        # m_phi*10^w]; width=0 -> the unconditional per-point march. It is DISCRETE on the eval
        # grid: each control point is a stratum, so the nu->EM flux is an unbiased per-point ratio
        # and every per-point meter reads at a sampled point. r_bounds adds the CONTINUOUS r axis
        # (rho column 1, uniform on [lo, hi]) -- the flux keeps its mass strata and averages over r
        # within each (see bath._flux_groups).
        support = b.mass_support
        mass_prior = LogUniformRho(
            float(b.log_mass_width), support=0 if support is None else int(support)
        )
        if r_bounds is not None:
            assert mass_prior.enabled, (
                "model.bsm.r_bounds conditions on r, which rides on the mass-conditional machinery: "
                "set model.bsm.log_mass_width > 0 too (fixed-mass r scans are one arm per mass)"
            )
            r_sup = b.r_support
            self.rho_prior = ProductRho(
                [mass_prior, UniformRho(*r_bounds, support=0 if r_sup is None else int(r_sup))]
            )
        else:
            self.rho_prior = mass_prior
        mro = self.cfg.training.moment_rho_order
        orders = [int(mro)] if isinstance(mro, int) else [int(k) for k in mro]
        if self.rho_prior.enabled:
            assert bool(b.enabled), "conditioning on m_phi needs model.bsm.enabled"
            assert not bool(self.cfg.model.neutrino_fd), (
                "model.neutrino_fd + m_phi conditioning is untested: the FD arm's (T, mu) head has "
                "no rho channel, so it would silently pick up the config's MLP factory"
            )
            for mod in (self.cfg.particles.modules[0], self.cfg.particles.modules[1]):
                mod.num_rho = self.rho_prior.num_rho
            # a rho-resolved knob left at 1 does NOT fail, it silently pins every control point
            # with the prior AVERAGE, and the error is quadratic in the prior width, so a
            # narrow-prior smoke test will not show it either
            if len(orders) != self.rho_prior.num_rho or orders[0] <= 1:
                raise ValueError(
                    f"training.moment_rho_order={mro} does not match the {self.rho_prior.num_rho} "
                    "rho channel(s): pass one Legendre order per channel with the mass order > 1 "
                    "(the shipped values are 4, and [4, 2] with the r axis -- see "
                    "config/neff_iia_rho.yaml), or set log_mass_width=0"
                )
        elif math.prod(orders) > 1:
            # the rho-resolved knob of the conditional config has no channel to resolve over, and
            # would otherwise fail deep inside the stepper's moment batch
            raise ValueError(
                "model.bsm.log_mass_width=0 (no rho channel) but training.moment_rho_order="
                f"{mro}: set it to 1, or widen the prior"
            )
        # retarget the EM node the same way the parent retargets it to EMParticle
        e = self.cfg.electron_particle
        with open_dict(e):
            e._target_ = "experiments.neff.particle.BSMEMParticle"
            e.bsm_species = species
            e.bsm_n_dist = int(b.n_dist)
            e.bsm_mass_width = float(b.log_mass_width)
            e.bsm_r_bounds = None if r_bounds is None else list(r_bounds)
            e.num_rho = self.rho_prior.num_rho
        if species and self.cfg.em_closure.enabled:
            LOGGER.warning(
                "em_closure's rho_EM0 baseline (bath.em_moments) is ideal e+-/photon only, so it "
                "misses the BSM species: read the closure curves as offset, not as an energy leak"
            )

    def init_physics_post(self):
        super().init_physics_post()
        m = self.cfg.model
        # the reference must share the march's EoS *and* its k-truncation (see em_temperature_entropy)
        self._ref_bsm = self.electron.bsm_reference()
        self.T_EM_asymptote = em_asymptote(
            self._ref_electron,
            logx0=self.logx0,
            me=m.me,
            mass0=m.electron.mass0,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            qed=self._ref_qed,
            bsm=self._ref_bsm,
        )
        # conditional run: m_phi (and r) and hence the entropy asymptote are per control point. The
        # scalar attribute stays the reference point (rho=0), which is what the rho0 curves report.
        self.eval_masses = self._masses(self.eval_rho)
        self.eval_r = self._r_values(self.eval_rho)
        self.eval_asymptote = [
            em_asymptote(
                self._ref_electron,
                logx0=self.logx0,
                me=m.me,
                mass0=m.electron.mass0,
                dofs_g=m.photon.dofs,
                T0=float(self.electron.temperature),
                qed=self._ref_qed,
                bsm=self.electron.bsm_reference(
                    scale=s, r=None if self.eval_r is None else self.eval_r[i]
                ),
            )
            for i, s in enumerate(self._mass_scales(self.eval_rho))
        ]
        b = m.bsm
        T0 = float(self.electron.temperature)
        mass0 = float(m.electron.mass0)
        T_start = T0 * mass0 / math.exp(self.logx0)  # physical temperature at x0, in m_e's units
        r_label = (
            f"r={float(b.r):.4g}"
            if b.r_bounds is None
            else f"r in [{float(b.r_bounds[0]):.4g}, {float(b.r_bounds[1]):.4g}]"
        )
        r_hi = float(b.r) if b.r_bounds is None else float(b.r_bounds[1])
        LOGGER.info(
            f"BSM iia: enabled={bool(b.enabled)} m_phi={float(b.m_phi):.4g} MeV "
            f"{r_label} (m_A' up to {r_hi * float(b.m_phi):.4g} MeV); "
            f"entropy asymptote T_EM/T0 -> {self.T_EM_asymptote:.7f} (SM {T_EM_ASYMPTOTE:.7f}); "
            f"T(x0) = {T_start:.3g} MeV, m_phi/T there = {float(b.m_phi) / T_start:.3g}"
        )
        # Window guards. The BSM species may annihilate anywhere in the window, so both ends matter in
        # a way they do not for the SM: entropy released while the neutrinos are still coupled is
        # shared and does NOT move N_eff, and entropy still unreleased at x_max is simply missing.
        if not self.em_only:  # em_only is also the vehicle for starting AT decoupling on purpose
            assert T_start > 10.0, (
                f"x0 sits at T = {T_start:.3g} MeV, too late for the T_nu = T_EM initial condition "
                "(weak freeze-out is ~2 MeV): lower evolution.logx_min"
            )
        if bool(b.enabled):
            # T_end = T0*mass0/exp(logx_max) * asymptote, mirroring T_start above (which
            # carries the same T0); without it the ratio is off by T0.
            mT_end = math.exp(self.logx_max) * float(b.m_phi) / (T0 * mass0 * self.T_EM_asymptote)
            if mT_end < 15.0:  # rho_phi/rho_gamma ~ 1e-5 at m/T = 15
                LOGGER.warning(
                    f"phi only reaches m/T = {mT_end:.3g} by x_max: its entropy dump is unfinished, "
                    "so N_eff is not asymptotic -- raise evolution.logx_max"
                )
        if self.rho_prior.enabled:
            # the heaviest mass sets the window guards, the lightest the tail (both checked above at
            # the reference mass only), so report the span the amortized march actually has to cover
            LOGGER.info(
                "BSM iia conditional: m_phi over "
                f"[{min(self.eval_masses):.4g}, {max(self.eval_masses):.4g}] MeV at "
                f"{len(self.eval_masses)} eval points; entropy asymptotes "
                f"[{min(self.eval_asymptote):.7f}, {max(self.eval_asymptote):.7f}]"
            )

    def _mass_scales(self, rho):
        """The mass factor 10**(width*rho) at each control-point row, as plain floats."""
        s = self.rho_prior.scale(rho)
        return [float(s)] * rho.shape[0] if not torch.is_tensor(s) else [float(v) for v in s]

    def _masses(self, rho):
        """m_phi [MeV] at each control-point row."""
        return [float(self.cfg.model.bsm.m_phi) * s for s in self._mass_scales(rho)]

    def _r_values(self, rho):
        """Physical r at each control-point row, or None when the r axis is off."""
        if not isinstance(self.rho_prior, ProductRho):
            return None
        return [float(v) for v in self.rho_prior.value(rho, 1)]

    @torch.no_grad()
    def _endpoint_by_mass(self):
        """Endpoint (T_EM/T0, N_eff) at every eval control point -- the amortized run's whole mass
        curve, off the live (end-of-march) state by exact quadrature. Leaves every particle prepared
        back at rho0. N_eff is None in em_only, where the neutrinos were never marched."""
        rho = self.eval_rho
        for p in (self.electron, self.photon):
            p.prepare(rho)
        T_ratio = (self.electron.get_temperature() / self.electron.temperature).tolist()
        neff = None
        if not self.em_only:
            rho_gamma = self.photon.get_energy_density()
            e_tot = torch.zeros_like(rho_gamma)
            for nu in (*self.particles, *self.sector_particles):
                nu.prepare(rho)
                if nu.in_energy_budget:  # under mixing rho_nu is the TRACE: diagonals only
                    e_tot = e_tot + nu.get_energy_density()
            neff = neff_from_densities(e_tot, rho_gamma)
            neff = neff.tolist()
        for p in (self.electron, self.photon, *self.particles, *self.sector_particles):
            p.prepare(self.rho0)
        return T_ratio, neff

    def _npz_arrays_extra(self):
        if not self.rho_prior.enabled:
            return {}
        T_ratio, neff = self._endpoint_by_mass()
        arrays = {"m_phi": self.eval_masses, "T_EM_ratio_by_mass": T_ratio}
        if neff is not None:
            arrays["neff_by_mass"] = neff
        arrays["T_EM_ratio_asymptote_by_mass"] = self.eval_asymptote
        if self.eval_r is not None:
            arrays["r_by_point"] = self.eval_r
        return arrays

    def _npz_meta_extra(self):
        b = self.cfg.model.bsm
        r_bounds = None if b.r_bounds is None else [float(v) for v in b.r_bounds]
        r_c = float(b.r) if r_bounds is None else 0.5 * (r_bounds[0] + r_bounds[1])
        return dict(
            bsm_scenario="iia",
            neutrino_fd=bool(self.cfg.model.neutrino_fd),
            neutrino_fd_mu=bool(self.cfg.model.neutrino_fd_mu),
            bsm_enabled=bool(b.enabled),
            bsm_m_phi=float(b.m_phi),
            bsm_r=r_c,  # the CENTRE r under r conditioning; per-point r is in r_by_point
            bsm_r_bounds=r_bounds,
            bsm_m_ap=r_c * float(b.m_phi),
            bsm_dofs=[int(b.phi_dofs), int(b.ap_dofs)],
            bsm_n_dist=int(b.n_dist),
            bsm_log_mass_width=float(b.log_mass_width),
            T_EM_asymptote=float(self.T_EM_asymptote),
        )
