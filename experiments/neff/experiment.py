"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math

import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.conditioning import ConditionPrior, LinearAxis, LogAxis
from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.natgrad import NaturalGradientOptimizer
from beans.particle import EquilibriumParticle
from beans.pretrain import validation_grid
from experiments.base_experiment import apply_species_spec
from experiments.eval_utils import (
    collision_breakdown_features,
    learned_vals,
    process_labels,
    record_feature,
    xdependence_point,
)
from experiments.march_experiment import MarchingExperiment
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_asymptote,
    em_temperature_entropy,
    make_electron,
    neff_from_densities,
    neff_from_heating,
)
from experiments.neff.export import save_march_npz
from experiments.neff.plots import PROC_LABELS_BY_CLASS, eval_plotter, train_plotter


class NeffNoMixingExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    SPECIES_LABELS = ("nu_e", "nu_x")  # self.particles order; names the paper npz's rho_nu columns
    SPECIES_SPECS = ("neutrino", "neutrino_x")  # model.<name> spec per particle module

    def init_physics_pre(self):
        m = self.cfg.model
        self.condition_prior = ConditionPrior()
        fd = bool(m.neutrino_fd)
        mods = self.cfg.particles.modules
        assert len(mods) == len(self.SPECIES_SPECS), f"one module per spec {self.SPECIES_SPECS}"
        for mod, name in zip(mods, self.SPECIES_SPECS, strict=True):
            apply_species_spec(mod, getattr(m, name))
            if fd:
                # cross-check arm: a trainable (T, mu) Fermi-Dirac in place of a learned spectrum,
                # retargeted before init_particles instantiates the module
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
        # learn_temperature gives the EM node the single log(T_EM/T0) param, driven by the standard
        # natgrad march
        with open_dict(e):
            e._target_ = "experiments.neff.particle.EMParticle"
            e.learn_temperature = True
            e.photon_dofs = m.photon.dofs
            e.qed_order = m.background.qed_order
            e.qed_num_quad_2d = m.background.qed_num_quad_2d
            e.qed_profile_power = m.background.qed_profile_power

    def init_physics_post(self):
        m = self.cfg.model
        self.em_only = bool(m.background.em_only)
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
            condition_dim=self.electron.condition_dim,
            n_dist=self.cfg.electron_particle.n_dist,
            num_quad=self.cfg.electron_particle.num_quad,
        ).to(self.device, dtype=self.dtype)

        # photon last, so the collision indices (electron=0, neutrinos 1..) stay valid
        nu = [] if self.em_only else list(self.particles)
        self.neutrino_ips = [1 + i for i in range(len(nu))]
        self.bath = self._make_bath(
            torch.nn.ModuleList([self.electron, *nu, self.photon]),
            em_marched=True,  # get_collision_step_term(ip=em_ip) returns the EM source
        )
        # the EM sector marches too, and init_particles only reaches self.particles
        self.stamp_g_measure([self.electron, self.photon])
        self._init_march()

        self.eval_T_ref_ratio = []  # entropy-reference T_EM/T0 on the eval walk (Runs A/B only)
        self.march_T_EM_ratio, self.march_T_ref = [], []
        self.march_neff = []
        self.march_e_species = []  # per-step per-species energy densities (flavour-split heating)
        # closure telemetry, read-only: with W = int(rho_e - 3P_e)dlogx, Q = int(coupling_src)dlogx
        # and Q_fitted = delta rho_nu (trained), em_closure = rho_EM_trained - (rho_EM,0 + W - Q)
        # and q_leak = Q_fitted - Q. Both are prior averages over a condition batch redrawn every
        # step, so no per-row book exists; the stepper's drift_E_spread carries the row structure.
        self._em_closure_on = bool(self.cfg.em_closure.enabled)
        self.em_closure, self.q_leak = [], []
        self.em_closure_logx = []  # committed steps only
        self._ref_electron = make_electron(
            m.me,
            m.electron.mass0,
            m.electron.dofs,
            num_quad=self.cfg.electron_particle.num_quad,
            quadrature=self.cfg.electron_particle.quadrature,
        )
        # the entropy reference stays on the march's EoS; None when QED is off, so the reference
        # is a pure ideal-gas root-find
        self._ref_qed = self.electron.qed_eos_reference()
        self._ref_bsm = None  # extra equilibrium EM species (NeffIIAExperiment sets it)
        self.T_EM_asymptote = T_EM_ASYMPTOTE

    def neff_expected(self):
        """(value, label) of the closed-form N_eff this run should reach, for the log line and the
        results page's reference line. A BSM EM sector has none."""
        if not self.bath.em_coupling:
            return 3.0, "3 (instant decoupling)"
        if self.cfg.model.background.qed_order:
            return 3.0434, "3.0434 (SM, QED on)"
        return 3.0341, "3.0341(2) (SM, no QED)"

    def _marched(self):
        if self.em_only:
            return [self.electron]
        return [*self.particles, self.electron]

    def _marched_ips(self):
        if self.em_only:
            return [self.bath.em_ip]
        return [*self.neutrino_ips, self.bath.em_ip]

    def _trajectory_modules(self):
        # the electron carries log(T_EM/T0) as a Parameter (the photon shares it), so rollback, eval
        # restore and the checkpoint all need it -- Run A's whole result is that param
        return [*self.particles, self.electron]

    def _trajectory_particles(self):
        return [*self._trajectory_modules(), self.photon]

    def _build_stepper(self):
        # the optimizer captures its parameter list at construction, so the marched set needs a
        # rebuild rather than a mutation, carrying every knob off the old one
        old = self.optimizer
        self.optimizer = NaturalGradientOptimizer(
            self._marched(), solver=old.solver, lr=old.lr, chunk_size=old.chunk_size
        )
        super()._build_stepper()

    def npz_meta_extra(self):
        """Hook: extra provenance keys merged into the march npz meta."""
        return {}

    def npz_arrays_extra(self):
        """Hook: extra npz arrays that are not per-committed-step."""
        return {}

    def train(self):
        if not self.em_only:
            super().train()
            return
        # Run A: no neutrino, pretrain or natgrad -- just march the EM temperature, with the empty
        # training curves BaseExperiment.train would have created
        self._init_train_curves()
        for p in (self.electron, self.photon):
            p.set_logx(self.logx0)
            p.prepare(self.condition0)
        self.trajectory.snapshot(self.logx0)  # the rollback target for the first rejected step
        self._march()

    def _T_EM(self):
        return float(self.electron.get_temperature().reshape(-1)[0])

    def _record_em_step(self, logx, T_EM):
        self.march_T_EM_ratio.append(T_EM / self.electron.temperature)
        if self.em_only or not self.bath.em_coupling:  # the reference needs the coupling off
            self.march_T_ref.append(self._T_ref(logx))

    def _T_ref(self, logx):
        """The exact entropy-reference T_EM at logx. One call site for both the march curve and the
        eval walk, so the two references cannot drift apart in their arguments."""
        m = self.cfg.model
        return em_temperature_entropy(
            logx,
            logx0=self.logx0,
            me=m.me,
            mass0=m.electron.mass0,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            electron=self._ref_electron,  # carries its own quadrature (see make_electron)
            qed=self._ref_qed,
            bsm=self._ref_bsm,
        )

    def _march_moments(self, logx):
        """The parent's summed neutrino moments plus the EM sector's, off the trained states."""
        state = super()._march_moments(logx)
        state["T_EM"] = self._T_EM()
        state["rho_gamma"] = float(self.photon.get_energy_density().mean())
        state["n_eff"] = neff_from_densities(state["e"], state["rho_gamma"])
        return state

    def _append_march_curves(self, logx, dlogx, state):
        self._record_em_step(logx, state["T_EM"])
        self.march_neff.append(state["n_eff"])
        self.march_e_species.append(state["e_species"])
        # committed steps only (dlogx is None at x0): a held slot did not advance logx and its
        # em_last is the rejected attempt's stale state, which would double-count W/Q
        if self._em_closure_on and dlogx is not None:
            self._accumulate_closure(logx, dlogx, state["e"], state["rho_gamma"])

    def _record_start(self):
        if self.em_only:
            self.march_logx.append(self.logx0)
            self._record_em_step(self.logx0, self._T_EM())
            return
        if self._em_closure_on:
            self._init_closure()
        # the x0 boundary point, so the paper figure's normalization is a recorded state rather than
        # an assumed one
        self.march_logx.append(self.logx0)
        self._append_march_curves(self.logx0, None, self._march_moments(self.logx0))

    def _record_step(self, logx, dlogx, held):
        if self.em_only:  # no neutrino to read, and no n/e anchors to divide by
            for p in (self.electron, self.photon):
                p.set_logx(logx)
                p.prepare(self.condition0)
            if not held:
                self.march_logx.append(logx)
                self._record_em_step(logx, self._T_EM())
            return None
        # the parent sums n/e over self.particles, which under mixing is the diagonal block, so
        # these are trace meters: flavour conversion is not a leak and a per-species meter would
        # read it as one. Per-species drift stays in the stepper's own curves.
        return super()._record_step(logx, dlogx, held)

    def _step_line_extra(self, state, held):
        # T_EM / N_eff are evaluated at logx, and a held slot never reached that x
        if held:
            return []
        return [
            f"T_EM/T0={state['T_EM'] / self.electron.temperature:.4f}",
            f"N_eff={state['n_eff']:.4f}",
        ]

    def _init_closure(self):
        """x0 baselines for the trapezoid closure integrals."""
        m0 = math.exp(self.logx0) * self.bath.me / self.bath.mass0
        rho_e0, P_e0, rho_g0 = self.bath.em_moments(float(self.electron.temperature), m0)
        self._closure = dict(
            rho_EM0=rho_e0 + rho_g0,
            W=0.0,
            Q=0.0,
            Qfit=0.0,
            prev_src=rho_e0 - 3 * P_e0,
            prev_qsrc=0.0,
            prev_rho_nu=self.e_start,
        )

    def _accumulate_closure(self, logx, dlogx, e, rho_gamma):
        c = self._closure
        em = self.bath.em_source_channels()
        src_new = em["src_new"]
        qsrc = em["coupling_source"]
        rho_EM_tr = float(self.electron.get_energy_density().mean()) + rho_gamma
        c["W"] += 0.5 * (c["prev_src"] + src_new) * dlogx
        c["Q"] += 0.5 * (c["prev_qsrc"] + qsrc) * dlogx
        c["Qfit"] += e - c["prev_rho_nu"]
        self.em_closure_logx.append(logx)
        self.em_closure.append(rho_EM_tr - (c["rho_EM0"] + c["W"] - c["Q"]))
        self.q_leak.append(c["Qfit"] - c["Q"])
        c["prev_src"], c["prev_qsrc"], c["prev_rho_nu"] = src_new, qsrc, e

    def _report_march(self, committed, held, floor_commits):
        super()._report_march(committed, held, floor_commits)
        if self.em_only:
            self._report_em_only()
        else:
            self._report_endpoint()
        save_march_npz(self, self.march_wall_s)

    def _ref_deviation(self, neff):
        """The march-max and final T_EM deviation from the exact entropy reference, as a log-line
        suffix. The final one isolates the integrator and converts at the run's own N_eff, since a
        hardcoded 3 is off by 2x on a BSM run."""
        if not self.march_T_ref:
            return ""
        T0 = self.electron.temperature
        T_EM = [r * T0 for r in self.march_T_EM_ratio]
        dev = max(abs(t - r) for t, r in zip(T_EM, self.march_T_ref, strict=True))
        final_ref = self.march_T_ref[-1]
        dT_fin = T_EM[-1] - final_ref
        return (
            f"; max|T_EM-T_ref|={dev:.2e}; final(T_EM-T_ref)={dT_fin:+.2e}"
            f" -> dN_eff={-4.0 * neff * dT_fin / final_ref:+.2e}"
        )

    def _report_em_only(self):
        # the ratio against the asymptote mixes the finite-x0 IC with any residual electron tail at
        # logx_max; the reference deviation isolates the integrator and solver
        r_asym = self.march_T_EM_ratio[-1]
        asym = self.T_EM_asymptote
        neff = neff_from_heating(r_asym)
        LOGGER.info(
            f"EM-only march done ({len(self.march_logx)} steps): "
            f"T_EM/T0={r_asym:.8f} (expected {asym:.8f}) -> "
            f"dN_eff_asym={-4.0 * neff * (r_asym - asym) / asym:+.2e}" + self._ref_deviation(neff)
        )

    def _report_endpoint(self):
        if self.march_neff:
            _, label = self.neff_expected()
            LOGGER.info(
                f"Final: N_eff={self.march_neff[-1]:.9f} "
                f"(expected {label or 'no closed-form target'}); "
                f"T_EM/T0={self.march_T_EM_ratio[-1]:.9f} "
                f"(expected {self.T_EM_asymptote:.7f})" + self._ref_deviation(self.march_neff[-1])
            )
        if self.march_e_species and self.e_start_species:
            # each species against its own x0 density, so nu_e (dofs=2) and nu_x (dofs=4) compare
            dofs = [float(nu.dofs) for nu in self.particles]
            e_end = self.march_e_species[-1]
            ratios = [e_end[i] / self.e_start_species[i] for i in range(len(e_end))]
            LOGGER.info(
                "Per-species heating e/e0: "
                + ", ".join(
                    f"{self.SPECIES_LABELS[i]}(dofs={int(dofs[i])})={ratios[i]:.5f}"
                    for i in range(len(ratios))
                )
            )
        if self._em_closure_on and self.em_closure:
            LOGGER.info(
                f"Closure telemetry: |EM-solve drift|_max={max(abs(c) for c in self.em_closure):.3e}; "
                f"Q_fitted-Q (final)={self.q_leak[-1]:.3e} (trapezoid-vs-scheme discretization "
                f"of the same transfer, so O(h^2); ~0 in Run B); "
                # drift ~ -q_leak means the nu and EM states agree and the Q flux integral
                # overcounts; drift ~ 0 with q_leak < 0 means energy destroyed between the states
                f"EM-solve drift (final, signed)={self.em_closure[-1]:+.3e}; "
                f"state-books residual (q_leak+drift)={self.q_leak[-1] + self.em_closure[-1]:+.3e}"
            )

    def _evaluate(self):
        # walk x: xdependence feature curves (neutrino moments + (T, mu) fit), EM/N_eff observables
        # off the restored trajectory state, and the MC collision breakdown (total + per-process)
        if self.em_only:  # self.particles holds untrained neutrinos; every observable below is void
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
                # per-species, not the summed reference: the numerator is particles[0] alone, so a
                # summed one would put the conservation ratio at 1/n_species by construction
                neutrino,
                self.val_grids[0],
                n_start=(self.n_start_species or [None])[0],
                e_start=(self.e_start_species or [None])[0],
            )
            point.pop("m_over_T")  # massless neutrino: identically 0
            T_EM = self._T_EM()
            rho_gamma = float(self.photon.get_energy_density().mean())
            # N_eff uses total neutrino energy: every species, as restore_nearest left them at B=1
            e_tot = sum(nu.get_energy_density().mean().item() for nu in self.particles)
            n_eff = neff_from_densities(e_tot, rho_gamma)
            point.update(
                {
                    "n_eff": n_eff,
                    "T_EM_ratio": T_EM / self.electron.temperature,
                    "T_EM": T_EM,  # absolute; overlays the fitted T_nu page (decoupling picture)
                    "rho_gamma": rho_gamma,
                }
            )
            if not self.bath.em_coupling:  # the entropy reference needs the coupling off
                self.eval_T_ref_ratio.append(self._T_ref(logx) / self.electron.temperature)
            # re-prepare at B=Ns: all species, since cross-flavour samples the partner as a free leg
            for nu in self.particles:
                nu.prepare(self.condition0.expand(Ns, -1))
            self.electron.prepare(self.condition0.expand(Ns, -1))
            y_full, _logp = neutrino.sample(1)
            y_s = broadcast_(y_full.reshape(-1).detach())  # shared across ranks
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            # the gain/loss split is per-process machinery, so a species declaring no process list
            # gets the net rate alone and no breakdown page
            if self.bath.process_list_by_particle[nu_ip]:
                bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=nu_ip)
                collision_breakdown_features(
                    feats,
                    bd,
                    self.bath.get_hubble().mean().item(),
                    per_process=per if len(per) > 1 else None,
                    labels=proc_labels,
                )
                c_over_h = f"{bd.net.abs().mean().item():.2e} +/- {bd.net_std.mean().item():.2e}"
            else:
                # telemetry-only, so any per-iterate state the bath caches here must not survive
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
    def _eval_setpoints(self):
        return {} if self.em_only else super()._eval_setpoints()  # em_only marches no neutrino

    @torch.no_grad()
    def _y2f_snapshots(self):
        # learned y^2*f at a few x spanning the trajectory, plus the x0 equilibrium target
        logxs = self.trajectory.logxs
        if not logxs or self.em_only:
            return {}
        sel_idx = torch.linspace(0, len(logxs) - 1, min(5, len(logxs))).round().long().tolist()
        sel = [logxs[i] for i in dict.fromkeys(sel_idx)]  # dedupe, preserve order
        particle, y = self.particles[0], self.val_grids[0]
        snaps = {}
        for logx in sel:
            self.trajectory.restore_nearest(logx, self.condition0)
            snaps[math.exp(logx)] = particle.live_g(y).detach().cpu()
        self.trajectory.restore_nearest(self.logx0, self.condition0)
        eq = particle.equilibrium_g(y).detach().cpu()
        # g_power picks the axis label: the tilt weight is y^2/E, y^2 or y^2*E under
        # eta/number/energy
        return {
            "y": y.detach().cpu(),
            "snaps": snaps,
            "equilibrium": eq,
            "g_power": particle.g_power,
        }

    @torch.no_grad()
    def _endpoint_spectra(self):
        # frozen endpoint spectra per species at logx_max, plus the e/e0 and n/n0 heating meters
        # against the equilibrium partner
        if not self.trajectory.logxs or self.em_only:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        self.trajectory.restore_nearest(self.logx_max, self.condition0)
        out = {"z": z.detach().cpu().numpy()}
        for i, nu in enumerate(self.particles):
            _, vals = learned_vals(nu, z * nu.temperature)
            out[f"f_learned_{i}"] = vals["f_learned"].numpy()
            eq = nu.equilibrium_partner
            out[f"e_over_e0_{i}"] = (
                nu.get_energy_density().mean().item() / eq.get_energy_density().mean().item()
            )
            out[f"n_over_n0_{i}"] = (
                nu.get_number_density().mean().item() / eq.get_number_density().mean().item()
            )
        self.trajectory.restore_nearest(self.logx0, self.condition0)
        return out

    def _training_plot_extra(self):
        return dict(
            y2f_snapshots=self._y2f_snapshots(),
            endpoint_spectra=self._endpoint_spectra(),
            march_T_EM_ratio=self.march_T_EM_ratio,
            march_T_ref=self.march_T_ref,
            march_neff=self.march_neff,
            neff_expected=self.neff_expected(),
            em_closure=self.em_closure,
            em_closure_logx=self.em_closure_logx,
            q_leak=self.q_leak,
            T0=self.electron.temperature,
            T_EM_asymptote=self.T_EM_asymptote,
        )

    def _plot_extra(self):
        return dict(eval_T_ref_ratio=self.eval_T_ref_ratio)


class NeffATAOExperiment(NeffNoMixingExperiment):
    """`neff_atao`: the QKEs of Sec. 5.1 in the ATAO-(V,0) scheme.

    self.particles are the three eigenstates of H_eff, ordinary marched species on the standard
    path. Oscillations and matter effects live entirely in the frame V(x, y) that the bath rebuilds
    from the live state, so this class only fixes the species spec and adds the frame's meters.

    Labels are eigenstate indices, not flavours: species 0 is the lowest eigenvalue, which is the
    e-like state while the matter potential dominates and nu_1 once the frame reaches vacuum.
    """

    SPECIES_LABELS = ("nu_1", "nu_2", "nu_3")
    SPECIES_SPECS = ("neutrino",) * 3  # one spec (dofs=2), three modules

    def init_physics_pre(self):
        assert not self.cfg.model.background.em_only, "ATAO needs the neutrino sector"
        # neutrino_fd collapses each eigenstate to a trainable (T, mu) Fermi-Dirac; ATAOState reads
        # the species through get_f alone, so the frame keeps mixing the collapsed spectra
        super().init_physics_pre()

    def _record_step(self, logx, dlogx, held):
        extra = super()._record_step(logx, dlogx, held)
        y = self.val_grids[0].reshape(-1)
        for key, val in self.bath.atao_diagnostics(y).items():
            self.telemetry.rec(key, val)
        return extra

    def npz_meta_extra(self):
        # the physics inputs an arm is scanned over, without which two arms of one config match
        mix = self.cfg.model.mixing
        return dict(
            sin2_th12=float(mix.sin2_th12),
            sin2_th13=float(mix.sin2_th13),
            sin2_th23=float(mix.sin2_th23),
            inverted_ordering=bool(mix.inverted_ordering),
            dm2_21=float(mix.dm2_21),
            dm2_31=float(self.bath.osc.dm2_31),
            coupling_scheme=str(mix.coupling_scheme),
            sin2w_shift=float(mix.sin2w_shift),
            self_potential=bool(mix.self_potential),
            g_l=list(self.bath.weak.g_l),
            g_r=list(self.bath.weak.g_r),
            neutrino_fd=bool(self.cfg.model.neutrino_fd),
        )


class NeffIIAExperiment(NeffNoMixingExperiment):
    """Scenario iia of arXiv:2603.22391: a thermal electrophilic relic -- a complex scalar phi
    plus a kinetically mixed dark photon A' of mass r*m_phi -- as extra equilibrium degrees of
    freedom of the EM bath, annihilating after neutrino decoupling and pushing N_eff below 3.

    The relic carries no collision terms and does not couple to neutrinos, so the entire numerical
    change is the EM equation of state, which enters through BSMEMParticle. Neutrinos feel it only
    through T_EM and the Hubble rate.
    """

    def neff_expected(self):
        # the BSM dofs set the target and there is no closed form, so the results page gets no
        # reference line rather than an SM one
        return (None, None) if self.cfg.model.bsm.enabled else super().neff_expected()

    def _condition_counts(self):
        # evaluation.gate_points decouples the two grids: the money plot reads the eval grid at any
        # resolution, while the gate walks its points in a Python loop and must stay small
        ev = self.cfg.evaluation
        return {"mass": int(ev.num_masses), "r": int(ev.num_r)}, ev.gate_points

    def _bsm_r_centre(self):
        """(r at the centre of the conditional span, the r bounds or None). Under r conditioning the
        species specs bake the centre and BSMEMParticle carries the per-row r(c)/r_mid factor."""
        b = self.cfg.model.bsm
        if b.r_bounds is None:
            return float(b.r), None
        bounds = [float(v) for v in b.r_bounds]
        return 0.5 * (bounds[0] + bounds[1]), bounds

    def init_physics_pre(self):
        super().init_physics_pre()
        assert str(self.cfg.bath._target_).endswith("NeffNoMixing"), (
            "BSM + mixing is untested: no config composes the two"
        )
        b = self.cfg.model.bsm
        r_c, r_bounds = self._bsm_r_centre()
        species = []
        if bool(b.enabled):
            m_phi = float(b.m_phi)
            assert m_phi > 0.0 and r_c > 0.0, "model.bsm.m_phi and model.bsm.r must be positive"
            species = [
                {"dofs": int(b.phi_dofs), "mass": m_phi, "is_boson": True, "r_scaled": False},
                {"dofs": int(b.ap_dofs), "mass": r_c * m_phi, "is_boson": True, "r_scaled": True},
            ]
        # m_phi(c) = m_phi * 10**(width*c); width=0 drops the axis and gives the unconditional
        # per-point march. Both axes are continuous -- every batch row its own (m_phi, r) -- which
        # the nu->EM flux resolves exactly, being a quadrature of the committed fit change rather
        # than an MC ratio at a repeated control point.
        mass_width = float(b.log_mass_width)
        mass = LogAxis(mass_width) if mass_width > 0.0 else None
        r = None if r_bounds is None else LinearAxis(*r_bounds)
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

        def asymptote(bsm):
            return em_asymptote(
                self._ref_electron,
                logx0=self.logx0,
                me=m.me,
                mass0=m.electron.mass0,
                dofs_g=m.photon.dofs,
                T0=float(self.electron.temperature),
                qed=self._ref_qed,
                bsm=bsm,
            )

        # the reference must share the march's EoS and its k-truncation
        self._ref_bsm = self.electron.bsm_reference()
        self.T_EM_asymptote = asymptote(self._ref_bsm)
        # on a conditional run the asymptote is per control point; the scalar attribute stays the
        # reference point c=0, which is what the condition0 curves report
        scales = self._mass_scales(self.eval_conditions)
        self.eval_masses = [float(m.bsm.m_phi) * s for s in scales]
        self.eval_r = (
            [float(v) for v in self.condition_prior.value("r", self.eval_conditions)]
            if "r" in self.condition_prior
            else None
        )
        self.eval_asymptote = [
            asymptote(
                self.electron.bsm_reference(
                    scale=s, r=None if self.eval_r is None else self.eval_r[i]
                )
            )
            for i, s in enumerate(scales)
        ]
        # Window guards, both at the reference mass. The BSM species may annihilate anywhere in the
        # window: entropy released while the neutrinos are still coupled is shared and does not move
        # N_eff, and entropy still unreleased at x_max is simply missing.
        b = m.bsm
        T0 = float(self.electron.temperature)
        mass0 = float(m.electron.mass0)
        T_start = T0 * mass0 / math.exp(self.logx0)  # physical temperature at x0, in m_e's units
        if not self.em_only:  # em_only is also the vehicle for starting at decoupling on purpose
            assert T_start > 10.0, (
                f"x0 sits at T = {T_start:.3g} MeV, too late for the T_nu = T_EM initial condition "
                "(weak freeze-out is ~2 MeV): lower evolution.logx_min"
            )
        if bool(b.enabled):
            mT_end = math.exp(self.logx_max) * float(b.m_phi) / (T0 * mass0 * self.T_EM_asymptote)
            if mT_end < 15.0:  # rho_phi/rho_gamma ~ 1e-5 at m/T = 15
                LOGGER.warning(
                    f"phi only reaches m/T = {mT_end:.3g} by x_max: its entropy dump is unfinished, "
                    "so N_eff is not asymptotic -- raise evolution.logx_max"
                )

    def _mass_scales(self, condition):
        """The mass axis's factor 10**(width*c) at each control-point row, as plain floats."""
        if "mass" not in self.condition_prior:
            return [1.0] * condition.shape[0]
        return [float(s) for s in self.condition_prior.value("mass", condition)]

    @torch.no_grad()
    def _endpoint_by_mass(self):
        """Endpoint (T_EM/T0, N_eff) at every eval control point -- the amortized run's whole mass
        curve, off the end-of-march state by exact quadrature. Leaves every particle prepared back
        at condition0. N_eff is None in em_only, where the neutrinos were never marched."""
        condition = self.eval_conditions
        for p in (self.electron, self.photon):
            p.prepare(condition)
        T_ratio = (self.electron.get_temperature() / self.electron.temperature).tolist()
        neff = None
        if not self.em_only:
            rho_gamma = self.photon.get_energy_density()
            e_tot = torch.zeros_like(rho_gamma)
            for nu in self.particles:
                nu.prepare(condition)
                e_tot = e_tot + nu.get_energy_density()
            neff = neff_from_densities(e_tot, rho_gamma).tolist()
        for p in (self.electron, self.photon, *self.particles):
            p.prepare(self.condition0)
        return T_ratio, neff

    def npz_arrays_extra(self):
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

    def npz_meta_extra(self):
        b = self.cfg.model.bsm
        r_c, r_bounds = self._bsm_r_centre()
        return dict(
            bsm_scenario="iia",
            neutrino_fd=bool(self.cfg.model.neutrino_fd),
            neutrino_fd_mu=bool(self.cfg.model.neutrino_fd_mu),
            bsm_enabled=bool(b.enabled),
            bsm_m_phi=float(b.m_phi),
            bsm_r=r_c,  # the centre r under r conditioning; per-point r is in r_by_point
            bsm_r_bounds=r_bounds,
            bsm_m_ap=r_c * float(b.m_phi),
            bsm_dofs=[int(b.phi_dofs), int(b.ap_dofs)],
            bsm_n_dist=int(b.n_dist),
            bsm_log_mass_width=float(b.log_mass_width),
            T_EM_asymptote=float(self.T_EM_asymptote),
        )
