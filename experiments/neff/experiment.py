"""N_eff freeze-out: learned neutrinos marched in logx, coupled to the marched EM temperature."""

import math
import time

import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.condition import ConditionPrior
from experiments.base_experiment import apply_species_spec
from experiments.eval_utils import (
    collision_breakdown_features,
    learned_vals,
    process_labels,
    record_feature,
    validation_grid,
    xdependence_point,
)
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment, log_walk
from experiments.neff.analytic import (
    em_asymptote,
    em_temperature_entropy,
    make_electron,
    neff_from_densities,
    neff_from_heating,
)
from experiments.neff.export import save_march_npz
from experiments.neff.particle import PhotonParticle
from experiments.neff.plots import PROC_LABELS, eval_plotter, train_plotter


def _fd_modules(cfg):
    return [m._target_ == "beans.particle.EquilibriumParticle" for m in cfg.particles.modules]


def neutrino_fd(cfg):
    """The fd tier: the neutrinos are equilibrium_fd's trainable (T, mu) Fermi-Dirac."""
    return all(_fd_modules(cfg))


class NeffNoMixingExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    SPECIES_LABELS = ("nu_e", "nu_x")  # self.particles order; names the paper npz's rho_nu columns
    SPECIES_SPECS = ("neutrino", "neutrino_x")  # model.<name> spec per particle module
    RELIC_METER = False  # the neutrino number is no freeze-out relic

    def init_physics_pre(self):
        m = self.cfg.model
        self.condition_prior = ConditionPrior()
        mods = self.cfg.particles.modules
        assert len(mods) == len(self.SPECIES_SPECS), f"one module per spec {self.SPECIES_SPECS}"
        assert len(set(_fd_modules(self.cfg))) == 1, "equilibrium_fd on every neutrino or none"
        for mod, name in zip(mods, self.SPECIES_SPECS, strict=True):
            apply_species_spec(mod, getattr(m, name))

        e = apply_species_spec(self.cfg.electron_particle, m.electron)
        with open_dict(e):
            # EMParticle's own: the e+- pair (Fermi, 4 dofs) at a learned T_EM
            for key in ("statistics", "dofs", "learn_temperature"):
                # pop, not `in`: `in` is False on a ??? value; a re-read config.yaml lacks them
                e.pop(key, None)
            e._target_ = "experiments.neff.particle.EMParticle"
            e.photon_dofs = m.photon.dofs
            e.qed_order = m.background.qed_order
            e.qed_num_quad_2d = m.background.qed_num_quad_2d
            e.thermal_mass = m.background.thermal_mass

    def init_physics_post(self):
        m = self.cfg.model
        self.em_only = bool(m.background.em_only)
        self.electron = instantiate(
            self.cfg.electron_particle, condition_prior=self.condition_prior
        ).to(self.device, dtype=self.dtype)
        ph = m.photon
        self.photon = PhotonParticle(
            self.electron,
            mass=ph.mass,
            temperature=ph.temperature,
            dofs=ph.dofs,
            mass0=ph.mass0,
            n_dist=self.cfg.electron_particle.n_dist,
            num_quad=self.cfg.electron_particle.num_quad,
        ).to(self.device, dtype=self.dtype)

        # photon last keeps the collision indices electron=0, neutrinos 1..
        nu = [] if self.em_only else list(self.particles)
        self.neutrino_ips = [1 + i for i in range(len(nu))]
        self.bath = self._make_bath(torch.nn.ModuleList([self.electron, *nu, self.photon]))
        # the EM sector marches too, and init_particles only reaches self.particles
        self.stamp_g_measure([self.electron, self.photon])
        self._init_march()
        bg, on = m.background, {True: "on", False: "off"}
        LOGGER.info(
            f"neff: {'EM sector only' if self.em_only else f'processes {m.processes}'}, "
            f"nu-EM energy coupling {on[bool(bg.coupling)]}, QED order {bg.qed_order}, "
            f"thermal mass {on[bool(bg.thermal_mass)]}, photon dofs {m.photon.dofs}"
        )

        self.eval_T_ref_ratio = []  # entropy-reference T_EM/T0 on the eval walk (Runs A/B only)
        self.march_T_EM_ratio, self.march_T_ref = [], []
        self.march_neff = []
        self.march_e_species = []  # per-step per-species energy densities (flavour-split heating)
        # closure telemetry: em_closure = rho_EM_tr - (rho_EM0 + W - Q), q_leak = Q_fitted - Q
        self._em_closure_on = bool(self.cfg.em_closure.enabled)
        self.em_closure, self.q_leak = [], []
        self.em_closure_logx = []  # committed steps only
        self.em_closure_rows = []  # per committed step, the drift on every closure row
        self._ref_electron = make_electron(
            m.me,
            m.electron.mass0,
            num_quad=self.cfg.electron_particle.num_quad,
            quadrature=self.electron.quadrature,
        )
        # the entropy reference stays on the march's EoS; None when QED is off
        self._ref_qed = self.electron.qed_eos_reference()
        self._ref_extra = None  # extra equilibrium EM species (NeffThermalScalarExperiment sets it)
        self.T_EM_asymptote = self._asymptote()

    def _asymptote(self):
        """T_EM/T0 at x -> infinity on the run's own x0 and EoS, finite-x0 offset included."""
        m = self.cfg.model
        return em_asymptote(
            self._ref_electron,
            logx0=self.logx0,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            qed=self._ref_qed,
            extra=self._ref_extra,
        )

    def neff_expected(self):
        """(value, label) of the closed-form N_eff this run should reach."""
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
        # the electron carries log(T_EM/T0), which rollback, eval restore and the checkpoint need
        return [*self.particles, self.electron]

    def _trajectory_particles(self):
        return [*self._trajectory_modules(), self.photon]

    def _step_meters(self):
        return (self.bath.attempt_stats,)

    def npz_meta_extra(self):
        """Provenance every neff arm carries; subclasses add their own leg's inputs on top."""
        return dict(neutrino_fd=neutrino_fd(self.cfg))

    def npz_arrays_extra(self):
        """Hook: extra npz arrays that are not per-committed-step."""
        return {}

    def train(self):
        if not self.em_only:
            super().train()
            return
        # Run A: no neutrino, pretrain or natgrad -- just march the EM temperature
        self._init_train_curves()
        for p in (self.electron, self.photon):
            p.set_logx(self.logx0)
            p.prepare(self.condition0)
        self.trajectory.snapshot(self.logx0)  # the rollback target for the first rejected step
        self._march()

    def _T_EM(self):
        return float(self.electron.get_temperature().reshape(-1)[0])

    def _rho_em_readout(self, rho_gamma):
        """Photons plus rho_QED, the N_eff denominator of EJLS eq. 5.2."""
        return rho_gamma + float(self.electron.qed_energy_density.mean())

    def _record_em_step(self, logx, T_EM):
        self.march_T_EM_ratio.append(T_EM / self.electron.temperature)
        if self.em_only or not self.bath.em_coupling:  # the reference needs the coupling off
            self.march_T_ref.append(self._T_ref(logx))

    def _T_ref(self, logx):
        """The exact entropy-reference T_EM at logx, shared by the march curve and the eval walk."""
        m = self.cfg.model
        return em_temperature_entropy(
            self._ref_electron,
            logx,
            logx0=self.logx0,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            qed=self._ref_qed,
            extra=self._ref_extra,
        )

    def _march_moments(self, logx):
        """The parent's summed neutrino moments plus the EM sector's, off the trained states."""
        state = super()._march_moments(logx)
        state["T_EM"] = self._T_EM()
        state["rho_gamma"] = float(self.photon.get_energy_density().mean())
        state["n_eff"] = neff_from_densities(state["e"], self._rho_em_readout(state["rho_gamma"]))
        return state

    def _append_march_curves(self, logx, dlogx, state):
        self._record_em_step(logx, state["T_EM"])
        self.march_neff.append(state["n_eff"])
        self.march_e_species.append(state["e_species"])
        # dlogx is None at the x0 boundary point, where there is no interval to integrate
        if self._em_closure_on and dlogx is not None:
            self._accumulate_closure(logx, dlogx)

    def _record_start(self):
        # the x0 boundary point, so the paper figure's normalization is a recorded state
        self.march_logx.append(self.logx0)
        if self.em_only:
            self._record_em_step(self.logx0, self._T_EM())
            return
        if self._em_closure_on:
            self._init_closure()
        self._append_march_curves(self.logx0, None, self._march_moments(self.logx0))

    def _record_step(self, logx, dlogx, held):
        if self.em_only:  # no neutrino to read, and no n/e anchors to divide by
            for p in (self.electron, self.photon):
                p.set_logx(logx)
                p.prepare(self.condition0)
            if not held:
                self.march_logx.append(logx)
                self._record_em_step(logx, self._T_EM())
            return
        # trace meters: the parent sums over self.particles, so flavour conversion is not a leak
        super()._record_step(logx, dlogx, held)

    def _init_closure(self):
        """x0 baselines of the trapezoid closure integrals on the ideal e+-/photon EoS, per eval row
        of a conditional march (condition0 alone otherwise); em_closure is condition0's row."""
        self._closure_rows, self._closure_i0 = self.condition0, 0
        if self.condition0.shape[-1]:
            match = torch.isclose(self.eval_conditions, self.condition0, rtol=0.0, atol=1e-12)
            i0 = match.all(-1).nonzero()
            assert len(i0) == 1, "the eval grid must hold condition0 once"
            self._closure_rows, self._closure_i0 = self.eval_conditions, int(i0[0])
        T = float(self.electron.temperature)
        Tt = torch.tensor([[T]], device=self.device, dtype=self.dtype)
        mass = math.exp(self.logx0) * self.cfg.model.me / self.bath.mass0
        _, _, rho_e, P_e = self.electron._get_equi_moments(
            temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=torch.full_like(Tt, mass)
        )
        rho_e0, P_e0 = float(rho_e), float(P_e)
        # read off the photon so a non-standard photon_dofs (extra massless dofs) carries through
        rho_g0 = float(self.photon.dofs) * math.pi**2 / 30 * T**4
        self._closure = dict(rho_EM0=rho_e0 + rho_g0, W=0.0, Q=0.0, Qfit=0.0)
        self._closure.update(
            prev_src=rho_e0 - 3 * P_e0,
            prev_qsrc=0.0,
            prev_rho_fit=self._closure_rows_state(self.logx0, None)["rho_fit"],
        )

    def _closure_rows_state(self, logx, dlogx):
        """Per closure row rho_e, P_e, rho_gamma, the coupled species' fitted energy and Q after x0;
        the trajectory is left prepared at condition0 in the caller's grad mode."""
        rows = self._closure_rows
        for p in self._trajectory_particles():
            p.set_logx(logx)
            p.prepare(rows)
        with torch.no_grad():
            e = self.electron
            coupled = self.bath.coupling_source_ips()
            rho_fit = sum(
                (self.bath.particles[ip].get_energy_density().reshape(-1) for ip in coupled), 0.0
            )
            st = dict(
                rho_e=e.get_energy_density().reshape(-1),
                P_e=e.get_pressure_density().reshape(-1),
                rho_gamma=self.photon.get_energy_density().reshape(-1),
                rho_fit=rho_fit + self._closure_fit_extra(dlogx),
            )
            if dlogx is not None:
                st["qsrc"] = self.bath.closure_source(rows)
        for p in self._trajectory_particles():
            p.prepare(self.condition0)
        return st

    def _closure_fit_extra(self, dlogx):
        """Hook: per-row energy added to the coupled species' fitted energy (dlogx None at x0), with
        the trajectory prepared at the closure rows and logx, as for bath.closure_source."""
        return 0.0

    def _accumulate_closure(self, logx, dlogx):
        # per closure row; em_closure / q_leak are condition0's row, the row the curves read
        c = self._closure
        st = self._closure_rows_state(logx, dlogx)
        src_new = st["rho_e"] - 3.0 * st["P_e"]
        rho_EM_tr = st["rho_e"] + st["rho_gamma"]
        c["W"] = c["W"] + 0.5 * (c["prev_src"] + src_new) * dlogx
        c["Q"] = c["Q"] + 0.5 * (c["prev_qsrc"] + st["qsrc"]) * dlogx
        c["Qfit"] = c["Qfit"] + (st["rho_fit"] - c["prev_rho_fit"])
        drift = rho_EM_tr - (c["rho_EM0"] + c["W"] - c["Q"])
        leak = c["Qfit"] - c["Q"]
        i0 = self._closure_i0
        self.em_closure_logx.append(logx)
        self.em_closure.append(float(drift[i0]))
        self.q_leak.append(float(leak[i0]))
        self.em_closure_rows.append(drift.tolist())
        c["prev_src"], c["prev_qsrc"], c["prev_rho_fit"] = src_new, st["qsrc"], st["rho_fit"]

    def _report_march(self, committed, held, floor_commits):
        super()._report_march(committed, held, floor_commits)
        if self.em_only:
            self._report_em_only()
        else:
            self._report_endpoint()
        save_march_npz(self)

    def _ref_deviation(self, neff):
        """Log suffix: T_EM deviation from the entropy reference, dN_eff at the run's own N_eff."""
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
        # the asymptote ratio mixes the finite-x0 IC with any residual electron tail at logx_max
        r_asym = self.march_T_EM_ratio[-1]
        asym = self.T_EM_asymptote
        neff = neff_from_heating(r_asym)
        LOGGER.info(
            f"EM-only march done ({len(self.march_logx)} steps): "
            f"T_EM/T0={r_asym:.8f} (expected {asym:.8f}) -> "
            f"dN_eff_asym={-4.0 * neff * (r_asym - asym) / asym:+.2e}" + self._ref_deviation(neff)
        )

    def _report_endpoint(self):
        _, label = self.neff_expected()
        LOGGER.info(
            f"Final: N_eff={self.march_neff[-1]:.9f} "
            f"(expected {label or 'no closed-form target'}); "
            f"T_EM/T0={self.march_T_EM_ratio[-1]:.9f} "
            f"(expected {self.T_EM_asymptote:.7f})" + self._ref_deviation(self.march_neff[-1])
        )
        # each species against its own x0 density, so nu_e (dofs=2) and nu_x (dofs=4) compare
        species = zip(
            self.SPECIES_LABELS,
            self.particles,
            self.march_e_species[-1],
            self.e_start_species,
            strict=True,
        )
        LOGGER.info(
            "Per-species heating e/e0: "
            + ", ".join(f"{name}(dofs={int(nu.dofs)})={e / e0:.5f}" for name, nu, e, e0 in species)
        )
        if self.em_closure:
            # drift ~ -q_leak: the Q integral overcounts; drift ~ 0: energy is lost
            LOGGER.info(
                "Closure telemetry: "
                f"|EM-solve drift|_max={max(abs(c) for c in self.em_closure):.3e}; "
                f"Q_fitted-Q (final)={self.q_leak[-1]:.3e}; "
                f"EM-solve drift (final, signed)={self.em_closure[-1]:+.3e}"
            )
            if len(self.em_closure_rows[-1]) > 1:
                rows = [max(abs(d) for d in col) for col in zip(*self.em_closure_rows, strict=True)]
                LOGGER.info(
                    f"Closure telemetry over {len(rows)} eval rows: |EM-solve drift|_max per row "
                    + " ".join(f"{d:.2e}" for d in rows)
                )

    def _evaluate(self):
        # walk x: xdependence curves, EM/N_eff observables, and the MC collision breakdown
        if self.em_only:  # self.particles holds untrained neutrinos; every observable below is void
            LOGGER.info("em_only run: skipping the neutrino evaluation walk")
            return
        neutrino = self.particles[0]  # nu_e: drives the detailed xdependence/distribution curves
        nu_ip = self.neutrino_ips[0]  # nu_e's bath index for the collision breakdown
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        proc_labels = process_labels(self.bath, PROC_LABELS)

        self.eval_x, feats = [], {}
        t0 = time.time()
        logxs = self._eval_logxs()
        for logx in logxs:
            self.trajectory.restore_nearest(logx)  # set_logx + prepare for every particle
            x = math.exp(logx)
            point = xdependence_point(
                # particles[0]'s own anchors: a summed one would fix the ratio at 1/n_species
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
            n_eff = neff_from_densities(e_tot, self._rho_em_readout(rho_gamma))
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
            y_s = neutrino.sample(1)[0].reshape(-1)
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=nu_ip)
            collision_breakdown_features(
                feats,
                bd,
                self.bath.get_hubble().mean().item(),
                per,
                labels=proc_labels,
            )
        self.xdependence = [feats]
        log_walk(len(logxs), time.time() - t0)

    @torch.no_grad()
    def _eval_setpoints(self):
        return {} if self.em_only else super()._eval_setpoints()  # em_only marches no neutrino

    @torch.no_grad()
    def _y2f_snapshots(self):
        if not self.trajectory.logxs or self.em_only:
            return {}
        particle, y = self.particles[0], self.val_grids[0]
        snaps = {}
        for logx in self._setpoint_logxs():
            self.trajectory.restore_nearest(logx)
            snaps[math.exp(logx)] = particle.live_g(y).cpu()
        self.trajectory.restore_nearest(self.logx0)
        eq = particle.equilibrium_g(y).cpu()
        return {
            "y": y.cpu(),
            "snaps": snaps,
            "equilibrium": eq,
            "g_power": particle.g_power,
        }

    @torch.no_grad()
    def _endpoint_spectra(self):
        if not self.trajectory.logxs or self.em_only:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        self.trajectory.restore_nearest(self.logx_max)
        out = {"z": z.cpu().numpy()}
        for i, nu in enumerate(self.particles):
            vals = learned_vals(nu, z * nu.temperature)
            out[f"f_learned_{i}"] = vals["f_learned"].numpy()
            eq = nu.equilibrium_partner
            out[f"e_over_e0_{i}"] = (
                nu.get_energy_density().mean().item() / eq.get_energy_density().mean().item()
            )
            out[f"n_over_n0_{i}"] = (
                nu.get_number_density().mean().item() / eq.get_number_density().mean().item()
            )
        self.trajectory.restore_nearest(self.logx0)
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
    """Three-flavour QKEs in the ATAO-(V,0) scheme; the bath rebuilds the frame from the live state.

    Species are H_eff eigenstates indexed by eigenvalue (0 = lowest), not flavours.
    """

    SPECIES_LABELS = ("nu_1", "nu_2", "nu_3")
    SPECIES_SPECS = ("neutrino",) * 3  # one spec (dofs=2), three modules

    def init_physics_pre(self):
        assert not self.cfg.model.background.em_only, "ATAO needs the neutrino sector"
        super().init_physics_pre()

    def _record_step(self, logx, dlogx, held):
        super()._record_step(logx, dlogx, held)
        y = self.val_grids[0].reshape(-1)
        for key, val in self.bath.atao_diagnostics(y).items():
            self.telemetry.rec(key, val)

    def npz_meta_extra(self):
        # the physics inputs an arm is scanned over, without which two arms of one config match
        mix = self.cfg.model.mixing
        return dict(
            **super().npz_meta_extra(),
            sin2_th12=float(mix.sin2_th12),
            sin2_th13=float(mix.sin2_th13),
            sin2_th23=float(mix.sin2_th23),
            inverted_ordering=bool(mix.inverted_ordering),
            dm2_21=float(mix.dm2_21),
            dm2_31=float(self.bath.osc.dm2_31),
            self_potential=bool(mix.self_potential),
        )
