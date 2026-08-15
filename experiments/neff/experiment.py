"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math
import os

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.conditioning import ConditionPrior, LinearAxis, LogAxis
from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.natgrad import NaturalGradientOptimizer
from beans.particle import EquilibriumParticle
from beans.pretrain import validation_grid
from experiments.eval_utils import (
    collision_breakdown_features,
    process_labels,
    record_feature,
    setpoint_vals,
    xdependence_point,
)
from experiments.march_experiment import MarchingExperiment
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
from experiments.utils import apply_species_spec, run_meta


class NeffNoMixingExperiment(MarchingExperiment):
    _plotter = staticmethod(plotter)
    SPECIES_LABELS = ("nu_e", "nu_x")  # self.particles order; names the paper npz's rho_nu columns

    def init_physics_pre(self):
        m = self.cfg.model
        # unconditional by default: one control point, no RNG draw, condition0 of width 0. NeffIIAExperiment
        # widens it into the log-uniform m_phi prior of the amortized march.
        self.condition_prior = ConditionPrior()
        # FD cross-check mode (neutrino_fd): retarget the module template to a trainable (T,mu)
        # EquilibriumParticle before init_particles instantiates it, dropping LearnedParticle-only keys.
        fd = bool(m.neutrino_fd)
        # two trained neutrino species: nu_e (module 0, dofs=2, CC+NC) and nu_x (module 1, dofs=4, NC)
        for mod, spec in (
            (self.cfg.particles.modules[0], m.neutrino),
            (self.cfg.particles.modules[1], m.neutrino_x),
        ):
            apply_species_spec(mod, spec)
            if fd:
                gk = mod.generator_kwargs
                with open_dict(mod):
                    mod._target_ = "beans.particle.EquilibriumParticle"
                    mod.learn_temperature = True
                    mod.learn_chemical_potential = bool(m.neutrino_fd_mu)
                    mod.condition_dim = 0
                    mod.n_dist = gk.n_dist
                    mod.num_quad = gk.num_quad
                    for k in ("force_mlp", "generator_kwargs"):
                        mod.pop(k, None)

        e = apply_species_spec(self.cfg.electron_particle, m.electron)
        # EM sector: EMParticle's fit quantity is rho_EM = rho_e + rho_gamma; learn_temperature gives
        # it the single log(T_EM/T0) param, driven by the standard natgrad march -- no bespoke solver.
        with open_dict(e):
            e._target_ = "experiments.neff.particle.EMParticle"
            e.learn_temperature = True
            e.photon_dofs = m.photon.dofs
            e.qed_order = m.background.qed_order
            e.qed_num_quad_2d = m.background.qed_num_quad_2d

    def init_physics_post(self):
        m = self.cfg.model
        self.em_only = bool(m.background.em_only)
        # EM sector: a learnable-T electron + a massless photon sharing the SAME temperature DOF
        # (the photon's net IS the electron's _DirectParams). Both are bath partners (photon Hubble +
        # e-nu collision) but NOT self.particles; the shared T_EM is driven by the standard natgrad march.
        self.electron = instantiate(
            self.cfg.electron_particle, condition_prior=self.condition_prior
        ).to(self.device, dtype=self.dtype)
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
            # the condition channel too (condition_dim==0 collapses its per-row laws onto row 0)
            condition_dim=self.electron.condition_dim,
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
        self.bath = self._make_bath(
            bath_particles,
            em_marched=True,  # get_collision_step_term(ip=em_ip) returns the EM source
        )
        # the EM sector and any coupled-sector species march too, so they need the run's fit metric
        # (init_particles only reaches self.particles)
        self.stamp_g_measure([self.electron, self.photon, *self.sector_particles])
        self._init_march()

        self.eval_T_ref_ratio = []  # entropy-reference T_EM/T0 on the eval walk (Runs A/B only)
        # T_EM march vs the exact entropy reference (Fig. 2 reproduction); march_neff = N_eff(x)
        self.march_T_EM, self.march_T_EM_ratio, self.march_T_ref = [], [], []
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

    def _condition_counts(self):
        # evaluation.gate_points decouples the two grids: the eval grid is a scan the money plot
        # reads at whatever resolution it wants, while the gate walks its points in a PYTHON loop
        # and has to stay small. null keeps them the same grid. It applies only to a CONTINUOUS
        # axis: a discrete one is gated on its support, the only values the march ever draws.
        ev = self.cfg.evaluation
        return {"mass": int(ev.num_masses), "r": int(ev.num_r)}, ev.gate_points

    def _marched(self):
        # the EM sector marches too (EMParticle carries log(T_EM/T0)); Run A marches it alone
        if self.em_only:
            return [self.electron]
        return [*self.particles, *self.sector_particles, self.electron]

    def _marched_ips(self):
        if self.em_only:
            return [self.bath.em_ip]
        # the EM sink reads every neutrino's committed flux of the CURRENT Picard iterate, so it
        # must be the last species the stepper assembles (see NeffNoMixing._em_step_term)
        return [*self.neutrino_ips, *self.sector_ips, self.bath.em_ip]

    def _trajectory_modules(self):
        # [nu_e, nu_x, (sector...), electron], Run A included: the electron carries log(T_EM/T0) as
        # a Parameter (the photon shares it), so rollback, eval restore and the checkpoint all need
        # it -- Run A's whole result IS that parameter.
        return [*self.particles, *self.sector_particles, self.electron]

    def _trajectory_particles(self):
        return [*self._trajectory_modules(), self.photon]

    def _measured_extra(self):
        # the coupled sector marches alongside the neutrinos; its off-diagonals carry no energy
        return [p for p in self.sector_particles if p.in_energy_budget]

    def _build_stepper(self):
        # the optimizer was built over the configured neutrinos at setup; rebuild it over the
        # marched set, whose parameters it captures at construction
        self.optimizer = self._rebuild_optimizer(self.optimizer, self._marched())
        super()._build_stepper()

    def init_sector(self, nu_particles):
        """Hook: return the neutrino block of the bath particle list, having built and registered any
        extra coupled-sector species (self.sector_particles / self.sector_ips). Default: unchanged."""
        return nu_particles

    def record_step_telemetry(self):
        """Hook: extra per-committed-step curves, recorded into the open telemetry slot. Default:
        nothing."""

    def _npz_meta_extra(self):
        """Hook: extra provenance keys merged into the march npz meta. Default: none."""
        return {}

    def _npz_arrays_extra(self):
        """Hook: extra npz arrays that are NOT per-committed-step. Default: none."""
        return {}

    def train(self):
        if not self.em_only:
            super().train()
            return
        # Run A: no neutrino / pretrain / natgrad -- just march the EM temperature, with the empty
        # training curves BaseExperiment.train would have created.
        self._init_train_curves()
        for p in (self.electron, self.photon):
            p.set_logx(self.logx0)
            p.prepare(self.condition0)
        self.trajectory.snapshot(self.logx0)  # the rollback target for the first rejected step
        self._march()

    def _record_em_step(self, logx, T_EM, record_ref=True):
        T0 = self.electron.temperature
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
        """The parent's summed neutrino moments (sector species included via _measured_extra, whose
        off-diagonals carry no energy) plus the EM sector's, off the trained states."""
        state = super()._march_moments(logx)
        state["T_EM"] = float(self.electron.get_temperature().reshape(-1)[0])
        state["rho_gamma"] = float(self.photon.get_energy_density().mean())
        state["n_eff"] = neff_from_densities(state["e"], state["rho_gamma"])
        return state

    def _append_march_curves(self, logx, dlogx, state):
        self._record_em_step(logx, state["T_EM"], record_ref=not self.bath.em_coupling)
        self.march_neff.append(state["n_eff"])
        self.march_e_species.append(state["e_species"])
        # committed steps only (dlogx is None at the x0 point): a held slot did not advance logx and
        # its em_last is the rejected attempt's stale state, so including it would double-count W/Q
        if self._em_closure_on and dlogx is not None:
            self._accumulate_closure(logx, dlogx, state["e"], state["rho_gamma"])

    def _record_start(self):
        if self.em_only:
            self.march_logx.append(self.logx0)
            self._record_em_step(self.logx0, float(self.electron.get_temperature().reshape(-1)[0]))
            return
        if self._em_closure_on:
            self._init_closure()
        # the x0 boundary point, so the curves start at the initial condition (T_EM/T0 = 1,
        # rho/rho0 = 1) rather than one step into the march: the paper figure's normalization is
        # then a recorded state and not an assumed one
        self.march_logx.append(self.logx0)
        self._append_march_curves(self.logx0, None, self._march_moments(self.logx0))

    def _record_step(self, logx, dlogx, held):
        if self.em_only:  # Run A: no neutrino to read, and no n/e anchors to divide by
            for p in (self.electron, self.photon):
                p.set_logx(logx)
                p.prepare(self.condition0)
            if not held:
                self.march_logx.append(logx)
                self._record_em_step(logx, float(self.electron.get_temperature().reshape(-1)[0]))
            return None
        # the parent's n/e sum over self.particles, which under mixing is exactly the DIAGONAL
        # block: the sector-summed trace meters (flavour conversion is not a leak, so a per-species
        # meter would read it as one). Per-species drift stays in the stepper's own curves.
        extra = super()._record_step(logx, dlogx, held)
        self.record_step_telemetry()
        return extra

    def _step_line_extra(self, state, held):
        # T_EM / N_eff are evaluated at logx; on a held slot that x was never reached, so report
        # only the logx-independent ratio there
        if held:
            return []
        return [
            f"T_EM/T0={state['T_EM'] / self.electron.temperature:.4f}",
            f"N_eff={state['n_eff']:.4f}",
        ]

    def _init_closure(self):
        """x0 baselines for the trapezoid closure integrals (Sec. 3.2), plus the per-species books:
        which species' books leak (Qfit_i - Q_i), and when."""
        m0 = math.exp(self.logx0) * self.bath.me / self.bath.mass0
        rho_e0, P_e0, rho_g0 = self.bath.em_moments(float(self.electron.temperature), m0)
        nu_ips = list(self.bath.flux_keys)
        self.q_leak_by_ip = {ip: [] for ip in nu_ips}
        self._closure = dict(
            rho_EM0=rho_e0 + rho_g0,
            W=0.0,
            Q=0.0,
            Q_raw=0.0,
            Qfit=0.0,
            prev_src=rho_e0 - 3 * P_e0,
            prev_qsrc=0.0,
            prev_qsrc_raw=0.0,
            prev_rho_nu=self.e_start,
            q_i={ip: 0.0 for ip in nu_ips},
            qfit_i={ip: 0.0 for ip in nu_ips},
            prev_q_i={ip: 0.0 for ip in nu_ips},
            prev_e_i={
                ip: float(self.bath.particles[ip].get_energy_density().mean()) for ip in nu_ips
            },
        )

    def _accumulate_closure(self, logx, dlogx, e, rho_gamma):
        c = self._closure
        em = self.bath.em_source_channels()
        src_new = em["src_new"]
        qsrc, qsrc_raw = em["coupling_source"], em["coupling_source_raw"]
        rho_EM_tr = float(self.electron.get_energy_density().mean()) + rho_gamma
        c["W"] += 0.5 * (c["prev_src"] + src_new) * dlogx
        c["Q"] += 0.5 * (c["prev_qsrc"] + qsrc) * dlogx
        c["Q_raw"] += 0.5 * (c["prev_qsrc_raw"] + qsrc_raw) * dlogx
        c["Qfit"] += e - c["prev_rho_nu"]
        self.em_closure_logx.append(logx)
        self.march_W.append(c["W"])
        self.march_Q.append(c["Q"])
        self.march_Qfit.append(c["Qfit"])
        self.em_closure.append(rho_EM_tr - (c["rho_EM0"] + c["W"] - c["Q"]))
        self.q_leak.append(c["Qfit"] - c["Q"])
        self.q_picard.append(c["Q_raw"] - c["Q"])
        for ip, q in em.get("coupling_source_by_ip", {}).items():
            e_ip = float(self.bath.particles[ip].get_energy_density().mean())
            c["q_i"][ip] += 0.5 * (c["prev_q_i"][ip] + q) * dlogx
            c["qfit_i"][ip] += e_ip - c["prev_e_i"][ip]
            self.q_leak_by_ip[ip].append(c["qfit_i"][ip] - c["q_i"][ip])
            c["prev_q_i"][ip], c["prev_e_i"][ip] = q, e_ip
        c["prev_src"], c["prev_qsrc"], c["prev_qsrc_raw"], c["prev_rho_nu"] = (
            src_new,
            qsrc,
            qsrc_raw,
            e,
        )

    def _report_march(self, committed, held, floor_commits):
        """The march's closing summary: step counts, then the N_eff / T_EM endpoint against its
        reference, per-species heating and the EM-closure books; finally the paper npz."""
        super()._report_march(committed, held, floor_commits)
        if self.em_only:
            self._report_em_only()
        else:
            self._report_endpoint()
        self._save_march_npz(self.march_wall_s)

    def _report_em_only(self):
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
            f"EM-only march done ({len(self.march_logx)} steps): "
            f"T_EM/T0={r_asym:.8f} (expected {asym:.8f}) -> dN_eff_asym={dneff_asym:+.2e}; "
            f"final(T_EM-T_ref)={dT_fin:+.2e} -> dN_eff_solver={dneff_solver:+.2e}; "
            f"max|T_EM - T_ref|={max(dev):.3e} (entropy-reference / EoS-consistency floor)"
        )

    def _report_endpoint(self):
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
        if not npz_dir or not self.march_logx:
            return
        m, ev = self.cfg.model, self.cfg.evolution
        T0 = self.electron.temperature
        meta = dict(
            run_meta(
                self.cfg,
                f"beans experiments/neff, config {self.cfg.exp_name}",
                device=self.device,
                wall_s=wall_s,
            ),
            exp_type=str(self.cfg.exp_type),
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
            march_incomplete=bool(self.march_logx[-1] < float(ev.logx_max) - 1e-9),
        )
        meta.update(self._npz_meta_extra())
        arrays = march_npz_arrays(
            [math.exp(lx) for lx in self.march_logx],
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

    def _evaluate(self):
        # walk x: xdependence feature curves (neutrino moments + (T,mu) fit), EM/N_eff observables off
        # the restored trajectory state, and the MC collision breakdown (total + per-process).
        if self.em_only:
            # Run A marches the EM sector alone; self.particles holds untrained neutrinos (and
            # neutrino_ips is empty), so every neutrino-keyed observable below is meaningless.
            LOGGER.info("em_only run: skipping the neutrino evaluation walk")
            return
        neutrino = self.particles[0]  # nu_e: drives the detailed xdependence/distribution curves
        nu_ip = self.neutrino_ips[0]  # nu_e's bath index for the collision breakdown
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        proc_labels = process_labels(self.bath, by_class=PROC_LABELS_BY_CLASS)

        self.eval_x, feats = [], {}
        self.eval_T_ref_ratio = []
        LOGGER.info("Evaluation walk (x, n/n_eq, T_EM/T0, N_eff, |C/H|):")
        for logx in self._eval_logxs():
            self.trajectory.restore_nearest(
                logx, self.condition0
            )  # set_logx + prepare for every particle
            x = math.exp(logx)
            point = xdependence_point(
                # per-species, not the summed reference: the numerator here is particles[0] alone,
                # so the summed one would put the "conservation" ratio at 1/n_species by construction
                neutrino,
                self.val_grids[0],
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
                nu.prepare(self.condition0)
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
                nu.prepare(self.condition0.expand(Ns, -1))
            self.electron.prepare(self.condition0.expand(Ns, -1))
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
        self.xdependence = [feats]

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
        return {} if self.em_only else super()._eval_setpoints()  # em_only marches no neutrino

    @torch.no_grad()
    def _y2f_snapshots(self, n_snap=5):
        # learned y^2*f at a few x spanning the trajectory, plus the x0 equilibrium target
        logxs = self.trajectory.logxs
        if not logxs or self.em_only:  # em_only marches no neutrino
            return {}
        sel_idx = torch.linspace(0, len(logxs) - 1, min(n_snap, len(logxs))).round().long().tolist()
        sel = [logxs[i] for i in dict.fromkeys(sel_idx)]  # dedupe, preserve order
        particle, y = self.particles[0], self.val_grids[0]
        snaps = {}
        for logx in sel:
            self.trajectory.restore_nearest(logx, self.condition0)
            snaps[math.exp(logx)] = particle.live_g(y).detach().cpu()
        self.trajectory.restore_nearest(self.logx0, self.condition0)
        eq = particle.equilibrium_g(y).detach().cpu()
        # g_power picks the axis label: the tilt weight is y^2/E, y^2 or y^2*E under eta/number/energy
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
        self.trajectory.restore_nearest(self.logx_max, self.condition0)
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
            self.trajectory.restore_nearest(lx, self.condition0)
            for i, nu in enumerate(self.particles):
                vals = setpoint_vals(nu, z)
                out[f"win{j}_f_learned_{i}"] = vals["f_learned"].numpy()
                eq = nu.equilibrium_partner
                out[f"win{j}_e_over_e0_{i}"] = (
                    nu.get_energy_density().mean().item() / eq.get_energy_density().mean().item()
                )
        self.trajectory.restore_nearest(self.logx0, self.condition0)
        return out

    def _training_plot_extra(self):
        return dict(
            y2f_snapshots=self._y2f_snapshots(),
            endpoint_spectra=self._endpoint_spectra(),
            march_logx=self.march_logx,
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
        )

    def _plot_extra(self):
        return dict(eval_T_ref_ratio=self.eval_T_ref_ratio)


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
        y = self.val_grids[0].reshape(-1)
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
        # per-row factor r(condition)/r_mid (BSMEMParticle.bsm_r_factor), so condition=0 is the baked mass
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
        # The mass axis is log-uniform (its factor 10**(width*c) is a generic multiplicative one),
        # so m_phi(c) = m_phi * 10**(width*c) spans [m_phi/10^w, m_phi*10^w]; width=0 drops the axis
        # and gives the unconditional per-point march. It is DISCRETE on the eval grid: each control
        # point is a stratum, so the nu->EM flux is an unbiased per-point ratio and every per-point
        # meter reads at a sampled point. r_bounds adds the CONTINUOUS r axis -- the flux keeps its
        # mass strata and averages over r within each (see bath._flux_groups).
        mass_width = float(b.log_mass_width)
        mass = LogAxis(mass_width, support=int(b.mass_support or 0)) if mass_width > 0.0 else None
        r = None if r_bounds is None else LinearAxis(*r_bounds, support=int(b.r_support or 0))
        if r is not None:
            assert mass is not None, (
                "model.bsm.r_bounds conditions on r, which rides on the mass-conditional machinery: "
                "set model.bsm.log_mass_width > 0 too (fixed-mass r scans are one arm per mass)"
            )
        self.condition_prior = ConditionPrior(mass=mass, r=r)
        if self.condition_prior.dim:
            assert bool(b.enabled), "conditioning on m_phi needs model.bsm.enabled"
            assert not bool(self.cfg.model.neutrino_fd), (
                "model.neutrino_fd + m_phi conditioning is untested: the FD arm's (T, mu) head has "
                "no condition channel, so it would silently pick up the config's MLP factory"
            )
            for mod in (self.cfg.particles.modules[0], self.cfg.particles.modules[1]):
                mod.condition_dim = self.condition_prior.dim
            # A CONTINUOUS prior pins every control point with the prior AVERAGE (the pin rows have
            # no strata to split over) and the error is quadratic in the prior width, so a
            # narrow-prior smoke test will not show it either. The flux has the same requirement for
            # a stronger reason (it is a ratio of y-integrals at fixed condition), so this is one warning
            # for both -- but only a warning: an unstratified conditional arm is a legitimate probe.
            if not self.condition_prior.stratified:
                LOGGER.warning(
                    "conditional march on a CONTINUOUS condition prior: the pin rows and the nu->EM flux "
                    "both collapse to the prior average. Set model.bsm.mass_support (and r_support "
                    "under the 2-D config) to put the rows on control points."
                )
        # retarget the EM node the same way the parent retargets it to EMParticle
        e = self.cfg.electron_particle
        with open_dict(e):
            e._target_ = "experiments.neff.particle.BSMEMParticle"
            e.bsm_species = species
            e.bsm_n_dist = int(b.n_dist)
            e.condition_dim = self.condition_prior.dim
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
        # scalar attribute stays the reference point (condition=0), which is what the condition0 curves report.
        self.eval_masses = self._masses(self.eval_conditions)
        self.eval_r = self._r_values(self.eval_conditions)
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
            for i, s in enumerate(self._mass_scales(self.eval_conditions))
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
        if self.condition_prior.dim:
            # the heaviest mass sets the window guards, the lightest the tail (both checked above at
            # the reference mass only), so report the span the amortized march actually has to cover
            LOGGER.info(
                "BSM iia conditional: m_phi over "
                f"[{min(self.eval_masses):.4g}, {max(self.eval_masses):.4g}] MeV at "
                f"{len(self.eval_masses)} eval points; entropy asymptotes "
                f"[{min(self.eval_asymptote):.7f}, {max(self.eval_asymptote):.7f}]"
            )

    def _mass_scales(self, condition):
        """The mass axis's factor 10**(width*c) at each control-point row, as plain floats."""
        if "mass" not in self.condition_prior:
            return [1.0] * condition.shape[0]
        return [float(s) for s in self.condition_prior.value("mass", condition)]

    def _masses(self, condition):
        """m_phi [MeV] at each control-point row."""
        return [float(self.cfg.model.bsm.m_phi) * s for s in self._mass_scales(condition)]

    def _r_values(self, condition):
        """Physical r at each control-point row, or None when the r axis is off."""
        if "r" not in self.condition_prior:
            return None
        return [float(v) for v in self.condition_prior.value("r", condition)]

    @torch.no_grad()
    def _endpoint_by_mass(self):
        """Endpoint (T_EM/T0, N_eff) at every eval control point -- the amortized run's whole mass
        curve, off the live (end-of-march) state by exact quadrature. Leaves every particle prepared
        back at condition0. N_eff is None in em_only, where the neutrinos were never marched."""
        condition = self.eval_conditions
        for p in (self.electron, self.photon):
            p.prepare(condition)
        T_ratio = (self.electron.get_temperature() / self.electron.temperature).tolist()
        neff = None
        if not self.em_only:
            rho_gamma = self.photon.get_energy_density()
            e_tot = torch.zeros_like(rho_gamma)
            for nu in (*self.particles, *self.sector_particles):
                nu.prepare(condition)
                if nu.in_energy_budget:  # under mixing rho_nu is the TRACE: diagonals only
                    e_tot = e_tot + nu.get_energy_density()
            neff = neff_from_densities(e_tot, rho_gamma)
            neff = neff.tolist()
        for p in (self.electron, self.photon, *self.particles, *self.sector_particles):
            p.prepare(self.condition0)
        return T_ratio, neff

    def _npz_arrays_extra(self):
        if not self.condition_prior.dim:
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
            # the condition PRIOR, not the eval grid: two marches can report the same (m_phi, r)
            # points off different priors, and averaging those together is averaging two estimators
            bsm_mass_support=int(b.mass_support or 0),
            bsm_r_support=int(b.r_support or 0),
            T_EM_asymptote=float(self.T_EM_asymptote),
        )
