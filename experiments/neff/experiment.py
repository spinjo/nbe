"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math
import os

import torch
from hydra.utils import instantiate

from beans.ode import ParameterTrajectory
from beans.ode.monitor import ConservationMonitor
from beans.particle import EquilibriumParticle
from beans.pretrain import equilibrium_pretrain_closure
from experiments.base_experiment import BaseExperiment
from experiments.detbal.plots import get_z_test
from experiments.distributed import broadcast_
from experiments.eval_utils import (
    collision_breakdown_features,
    record_feature,
    setpoint_logxs,
    setpoint_vals,
    xdependence_point,
)
from experiments.logger import LOGGER
from experiments.neff.analytic import (
    T_EM_ASYMPTOTE,
    em_temperature_entropy,
    make_electron,
    neff_from_densities,
)
from experiments.neff.plots import PROC_LABELS_BY_CLASS, plotter
from experiments.utils import (
    StepEvents,
    bath_number_changing,
    build_stepper,
    enforce_pretrain_gate,
    format_step_line,
    log_step_events,
    make_controller,
    make_scheme,
    run_march,
)


def _eta_scalar(eta, key):
    """Species-0 scalar from eta_diag's per-species gn_n/gn_E/pin_n/pin_E lists."""
    if eta is None:
        return None
    v = eta.get(key)
    return v[0] if v is not None else None


def _log_debug_step(logger, last):
    """DEBUG companion line: drift_z, pin_n/E, pin_frac, gn_n/E (species-0), plus a madnis flow-
    trainer fragment (last Picard iteration's fold) when training is on. Skipped entirely when both
    eta_diag and madnis diagnostics are absent."""
    eta = last.get("eta_diag")
    m = (last.get("history") or [{}])[-1]
    madnis_loss_pre = m.get("madnis_loss_pre")
    # don't skip the line just because ess is the only thing to report
    if eta is None and madnis_loss_pre is None and not last.get("ess"):
        return
    dz = last.get("drift_z")

    def fmt(v):
        return f"{v:+.2e}" if v is not None else "n/a"

    parts = []
    if eta is not None:
        parts.append(
            f"drift_z={f'{dz:.2f}' if dz is not None else 'n/a'} "
            f"pin_n={fmt(_eta_scalar(eta, 'pin_n'))} pin_E={fmt(_eta_scalar(eta, 'pin_E'))} "
            f"pin_frac={eta['pin_frac']:+.2f} gn_n={fmt(_eta_scalar(eta, 'gn_n'))} "
            f"gn_E={fmt(_eta_scalar(eta, 'gn_E'))}"
        )
    ess = last.get("ess")
    if ess:  # smallest per-species effective sample size the solve saw
        parts.append(f"ess={min(ess):.0f}")
    if madnis_loss_pre is not None:
        parts.append(
            f"madnis_loss={madnis_loss_pre:.3e}->{fmt(m.get('madnis_loss_post'))} "
            f"scale={fmt(m.get('madnis_step_scale'))} rank={m.get('madnis_rank')}"
        )
    logger.debug("    " + " ".join(parts))


class NeffNoMixingExperiment(BaseExperiment):
    def init_physics_pre(self):
        m = self.cfg.model
        nu = self.cfg.particles.modules[0]
        nu.is_boson = m.neutrino.is_boson
        nu.mass = m.neutrino.mass
        nu.mass0 = m.neutrino.mass0
        nu.dofs = m.neutrino.dofs
        nu.temperature = m.neutrino.temperature

        e = self.cfg.electron_particle
        e.is_boson = m.electron.is_boson
        e.mass = m.electron.mass
        e.mass0 = m.electron.mass0
        e.dofs = m.electron.dofs
        e.temperature = m.electron.temperature
        # EM sector: the electron's temperature is a solved DOF (the shared T_EM). learn_temperature
        # gives it a single log(T/T0) param; it is frozen (requires_grad off) in init_physics_post --
        # solved exactly by the energy-balance march, never gradient-fit.
        e.learn_temperature = True

    def init_physics_post(self):
        neutrino = self.particles[0]
        m = self.cfg.model
        self.em_only = bool(m.background.em_only)
        # EM sector: a learnable-T electron + a massless photon sharing the SAME temperature DOF
        # (the photon's net IS the electron's _DirectParams). Both are bath partners (photon Hubble +
        # e-nu collision) but NOT self.particles; the shared T_EM is solved by the energy-balance march.
        self.electron = instantiate(self.cfg.electron_particle).to(self.device, dtype=self.dtype)
        self.electron.net.generator_params.requires_grad_(False)  # solved exactly, not gradient-fit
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
            num_laggauss=self.cfg.electron_particle.num_laggauss,
        ).to(self.device, dtype=self.dtype)

        # bath layout: photon LAST so the collision indices (electron=0, neutrino=1) stay valid.
        if self.em_only:
            bath_particles = torch.nn.ModuleList([self.electron, self.photon])
        else:
            bath_particles = torch.nn.ModuleList([self.electron, neutrino, self.photon])
        self.neutrino_ip = 1  # neutrino's index in the bath list
        self.bath = instantiate(
            self.cfg.bath,
            particles=bath_particles,
            use_gpu=self.cfg.gpus != 0,
            madnis=self.cfg.collision.get("madnis", None),
        )
        self.rho0 = torch.zeros(1, neutrino.num_rho, device=self.device)

        # ODEStepper needs self.optimizer -> built in _march(). The shared T_EM param lives on the
        # electron's net, so the trajectory snapshots [neutrino, electron] and re-prepares all three
        # (photon shares the same Parameter) -- retry rollback / eval restore then carry T_EM too.
        self.trajectory = ParameterTrajectory(
            torch.nn.ModuleList([neutrino, self.electron]),
            particles=[neutrino, self.electron, self.photon],
        )
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        T = neutrino.temperature
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.march_history = []  # per-Picard-iteration records (iteration-wise stepping plots)
        self.march_steps = []  # phi4-shaped flat list (single species; see plots() derivation)
        self.eval_x, self.xdependence = [], {}
        self.eval_T_ref_ratio = []  # entropy-reference T_EM/T0 on the eval walk (Runs A/B only)
        self.n_start = None  # boundary abundance n(x0) for the conservation test
        self.e_start = None  # boundary energy density e(x0) for the e/e0 conservation test
        self.monitor = None  # ConservationMonitor once _march() runs, when telemetry.enabled
        # T_EM march vs the exact entropy reference (Fig. 2 reproduction); march_neff = N_eff(x)
        self.em_logx, self.march_T_EM, self.march_T_EM_ratio, self.march_T_ref = [], [], [], []
        self.march_neff = []
        # closure telemetry (debug, off by default -- read-only diagnostics, not the physics path):
        # W = int(rho_e-3P_e)dlogx, Q = int(flux_E*rho_nu)dlogx, Q_fitted = delta rho_nu (trained);
        # em_closure = rho_EM_trained - (rho_EM,0 + W - Q); q_leak = Q_fitted - Q.
        self._em_closure_on = bool(self.cfg.get("telemetry", {}).get("em_closure", False))
        self.march_W, self.march_Q, self.march_Qfit = [], [], []
        self.em_closure, self.q_leak = [], []
        self.em_closure_logx = []  # x-axis for the closure series (committed steps only)
        self._ref_electron = make_electron(
            m.me,
            m.electron.mass0,
            m.electron.dofs,
            n_dist=self.cfg.electron_particle.n_dist,
            num_laggauss=self.cfg.electron_particle.num_laggauss,
        )

    def make_closure(self):
        return equilibrium_pretrain_closure(self.particles, self.rho0, self.cfg.training.batchsize)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.rho0)
        y = self.val_grid
        pred = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
        val_loss = 0.5 * ((pred - particle.equilibrium_y2f(y)) ** 2).sum().item()
        self.val_loss.append(val_loss)
        self.val_metrics["step"].append(step)
        return val_loss

    def train(self):
        if self.em_only:  # Run A: no neutrino / pretrain / natgrad -- just march the EM temperature
            # empty training-metric lists (plot() reads them; there is no pretrain here)
            self.train_lr, self.train_loss, self.val_loss = [], [], []
            self.train_metrics, self.val_metrics = self._init_metrics(), self._init_metrics()
            self._march_em_only()
            return
        neutrino = self.particles[0]
        neutrino.set_logx(self.logx0)
        self.electron.set_logx(self.logx0)
        super().train()  # equilibrium fit at x0 (the boundary condition)
        self._check_pretrain_gate()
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
                    num_laggauss=self.cfg.electron_particle.num_laggauss,
                    electron=self._ref_electron,
                )
            )

    def _march_em_only(self):
        # slim fixed-grid march of the shared T_EM by the exact 1-D energy-balance solve (coupling=0),
        # validated in isolation against the entropy reference; no stepper/trajectory needed here.
        bg = self.cfg.model.background
        integrator = self.cfg.evolution.integrator
        dlogx = float(self.cfg.evolution.dlogx)
        tol = float(bg.solve_tol)
        LOGGER.info(
            f"EM-only march logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={integrator}, dlogx={dlogx})"
        )
        lx = self.logx0
        self.electron.set_logx(lx)
        self.electron.prepare(self.rho0)
        self.photon.set_logx(lx)
        self.photon.prepare(self.rho0)
        self._record_em_step(lx, float(self.electron.get_temperature().reshape(-1)[0]))
        dlogx_prev = None  # scheme self-start until a step commits (bdf2/CN carry a history)
        while lx < self.logx_max - 1e-12:
            lxn = min(lx + dlogx, self.logx_max)
            self.electron.set_logx(lx)
            self.electron.prepare(self.rho0)
            self.photon.set_logx(lx)
            self.photon.prepare(self.rho0)
            self.bath.em_freeze(lx, lxn)
            self.electron.set_logx(lxn)
            self.photon.set_logx(lxn)
            # scheme-consistent balance coefficients (bdf2 / crank_nicolson / implicit_euler); the
            # self-start (no committed history yet) falls back to implicit Euler inside em_balance.
            has_prev = dlogx_prev is not None
            coeffs = self.scheme.em_balance(
                has_old=has_prev, has_prev=has_prev, dlogx=lxn - lx, dlogx_prev=dlogx_prev
            )
            T_new = self.bath.em_step_update(lx, lxn, coeffs, 0.0, tol=tol)
            self._record_em_step(lxn, T_new)
            self.bath.em_commit()  # advance the rho_EM history (this is an accepted step)
            dlogx_prev = lxn - lx
            lx = lxn
        dev = [abs(t - r) for t, r in zip(self.march_T_EM, self.march_T_ref, strict=True)]
        LOGGER.info(
            f"EM-only march done ({len(self.em_logx)} steps): "
            f"T_EM/T0={self.march_T_EM_ratio[-1]:.6f} (expected {T_EM_ASYMPTOTE:.5f}); "
            f"max|T_EM - T_ref|={max(dev):.3e} (entropy-reference / EoS-consistency floor)"
        )

    def _check_pretrain_gate(self):
        # the march preserves the x0 boundary condition; gate on |n/n_eq - 1| at x0
        def evaluate():
            particle = self.particles[0]
            particle.set_logx(self.logx0)
            particle.prepare(self.rho0)
            n = particle.get_number_density().mean().item()
            n_eq = particle.equilibrium_partner.get_number_density().mean().item()
            self.n_start = n  # the conserved reference for the march's n(x)/n(x0) test
            self.e_start = particle.get_energy_density().mean().item()
            desc = (
                f"Pretrain gate at x0: n/n_eq={n / n_eq:.4f} (|rel|={abs(n / n_eq - 1.0):.2%}, "
                f"tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return abs(n / n_eq - 1.0), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            lambda: BaseExperiment.train(self),
            fail_hint="boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

    def _march(self):
        neutrino = self.particles[0]
        # stepper marches the neutrino (ip=1) and prepares the electron alongside it each step
        self.stepper = build_stepper(
            self.cfg,
            neutrino,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            ip=self.neutrino_ip,
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control})"
        )
        tel = self.cfg.get("telemetry", {})
        monitor = (
            ConservationMonitor(
                LOGGER,
                log_stride=tel.get("log_stride", 0),
                number_changing=bath_number_changing(self.bath),
            )
            if tel.get("enabled", False)
            else None
        )
        self.monitor = monitor
        tol = float(self.cfg.evolution.pi.tol) if self.cfg.evolution.step_control == "pi" else None
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            rho0=self.rho0,
            monitor=monitor,
        )
        audit_since = StepEvents(0, 0, 0, 0, 0, 0)
        audited_step = -1
        counts = dict(
            healthy=0, noop=0, stall_held=0, resamples=0, jumps=0, pin_skips=0, floor_commits=0
        )
        logx_new = n_ratio = e_ratio = None
        if self._em_closure_on:  # x0 baselines for the trapezoid closure integrals (Sec. 3.2)
            m0 = math.exp(self.logx0) * self.bath.me / self.bath.mass0
            rho_e0, P_e0, rho_g0 = self.bath._em_moments(float(self.electron.temperature), m0)
            rho_EM0 = rho_e0 + rho_g0
            W = Q = Qfit = 0.0
            prev_src, prev_qsrc, prev_rho_nu = rho_e0 - 3 * P_e0, 0.0, self.e_start
        for logx_new, dlogx, last, retries, events in march:
            # evolution curve at the committed step (re-prepare at B=1; run_step left B=Ns)
            neutrino.set_logx(logx_new)
            neutrino.prepare(self.rho0)
            self.electron.set_logx(logx_new)
            self.electron.prepare(self.rho0)
            self.photon.set_logx(logx_new)
            self.photon.prepare(self.rho0)
            n = neutrino.get_number_density().mean().item()
            n_eq = neutrino.equilibrium_partner.get_number_density().mean().item()
            e = neutrino.get_energy_density().mean().item()
            n_ratio, e_ratio = n / self.n_start, e / self.e_start
            # N_eff off the trained states: rho_nu = e, rho_gamma from the photon particle.
            T_EM = float(self.electron.get_temperature().reshape(-1)[0])
            rho_gamma = float(self.photon.get_energy_density().mean())
            n_eff = neff_from_densities(e, T_EM, rho_gamma=rho_gamma)
            # T_EM / N_eff curves record COMMITTED steps only: a held slot (rolled_back) restored the old
            # state but carries the attempted (advanced) logx_new, so recording it would draw a flat-T
            # sawtooth at spurious x. march_steps below still logs the held attempt (stepping.pdf
            # plots held/rejected steps too).
            if not last.get("rolled_back"):
                self._record_em_step(logx_new, T_EM, record_ref=not self.bath.em_coupling)
                self.march_neff.append(n_eff)
            # closure accumulation runs ONLY on committed steps: a held slot didn't advance logx and
            # its _em_last is the rejected attempt's stale state, so including it would double-count
            # W/Q. Its own logx list keeps the closure series aligned (march_logx still keeps held
            # entries).
            if self._em_closure_on and not last.get("rolled_back"):
                em = self.bath._em_last
                src_new, qsrc = em["src_new"], em["coupling_source"]
                rho_EM_tr = float(self.electron.get_energy_density().mean()) + rho_gamma
                W += 0.5 * (prev_src + src_new) * dlogx
                Q += 0.5 * (prev_qsrc + qsrc) * dlogx
                Qfit += e - prev_rho_nu
                self.em_closure_logx.append(logx_new)
                self.march_W.append(W)
                self.march_Q.append(Q)
                self.march_Qfit.append(Qfit)
                self.em_closure.append(rho_EM_tr - (rho_EM0 + W - Q))
                self.q_leak.append(Qfit - Q)
                prev_src, prev_qsrc, prev_rho_nu = src_new, qsrc, e
            self.march_logx.append(logx_new)
            self.march_history.append(last.get("history", []))
            eta = last.get("eta_diag")
            self.march_steps.append(
                {
                    "x": math.exp(logx_new),
                    "iters": last["iters"],
                    "retries_shrink": retries.shrink,
                    "retries_resample": retries.resample,
                    "dlogx": dlogx,
                    "fres": last["fres"],
                    "err": last.get("err"),
                    "cfl": last.get("cfl"),
                    "drift_z": last.get("drift_z"),
                    "flag": last["flag"],
                    "reason": last.get("reason"),
                    "converged": last["converged"],
                    "rolled_back": last.get("rolled_back", False),
                    "dn": last.get("dn"),
                    "dE": last.get("dE"),
                    "gn_n": _eta_scalar(eta, "gn_n"),
                    "gn_E": _eta_scalar(eta, "gn_E"),
                    "pin_n": _eta_scalar(eta, "pin_n"),
                    "pin_E": _eta_scalar(eta, "pin_E"),
                    "pin_frac": eta.get("pin_frac") if eta is not None else None,
                    "n": n,
                    "n_eq": n_eq,
                    "n_over_n0": n_ratio,
                    "n_over_neq": n / n_eq,
                    "e_over_e0": e_ratio,
                    "T_EM_ratio": T_EM / self.electron.temperature,
                    "n_eff": n_eff,
                }
            )
            line = format_step_line(
                f"logx={logx_new:.3f}",
                dt=dlogx,
                iters=last["iters"],
                flag=last["flag"],
                reason=last.get("reason"),
                n_ratio=n_ratio,
                e_ratio=e_ratio,
                fres=last["fres"],
                dn=(last["dn"][0] if last.get("dn") is not None else None),
                dE=(last["dE"][0] if last.get("dE") is not None else None),
                cfl=last.get("cfl"),
                err=last.get("err"),
                extra=f"n/n_eq={n / n_eq:.3f} T_EM/T0={T_EM / self.electron.temperature:.4f} "
                f"N_eff={n_eff:.4f}",
            )
            log_step_events(LOGGER, line, last, tol=tol)
            _log_debug_step(LOGGER, last)
            if (
                monitor is not None
            ):  # update() itself skips held/rolled-back steps (rec["rolled_back"])
                monitor.update(last, t=logx_new)
            if last.get("rolled_back"):
                counts["stall_held"] += 1
            elif last["flag"] == "healthy":
                counts["healthy"] += 1
            elif last["flag"] == "noop":
                counts["noop"] += 1
            counts["resamples"] += retries.resample
            counts["jumps"] += events.jump
            counts["pin_skips"] += events.pin_skip
            counts["floor_commits"] += events.floor
            audit_since = StepEvents(*(a + b for a, b in zip(audit_since, events, strict=True)))
            if monitor is not None and monitor.log_stride > 0 and monitor.step > 0:
                if monitor.step % monitor.log_stride == 0 and monitor.step != audited_step:
                    LOGGER.info(
                        monitor.audit_line(logx_new, n_ratio, e_ratio, dict(audit_since._asdict()))
                    )
                    audited_step = monitor.step
                    audit_since = StepEvents(0, 0, 0, 0, 0, 0)
        if monitor is not None and monitor.step > 0 and monitor.step != audited_step:
            LOGGER.info(monitor.audit_line(logx_new, n_ratio, e_ratio, dict(audit_since._asdict())))
        if monitor is not None:
            try:  # a telemetry printer must never destroy run output (state save runs after this)
                monitor.summary()
            except Exception:
                LOGGER.exception("conservation telemetry summary failed; continuing to save/plots")
        LOGGER.info(
            f"Finished marching {len(self.march_logx)} steps "
            f"(healthy={counts['healthy']} noop={counts['noop']} stall-held={counts['stall_held']} "
            f"resamples={counts['resamples']} jumps={counts['jumps']} pin-skips={counts['pin_skips']} "
            f"floor-commits={counts['floor_commits']})"
        )
        _committed = counts["healthy"] + counts["noop"]
        if _committed and counts["floor_commits"] / _committed > 0.5:
            LOGGER.warning(
                f"{counts['floor_commits']}/{_committed} committed steps were FLOOR-COMMITs "
                "(accepted despite err>tol): the march completed by tolerance relaxation, not "
                "convergence -- treat per-species accuracy with care."
            )
        if self.march_neff:
            expected = "~3.044" if self.bath.em_coupling else "3.0 exactly"
            LOGGER.info(
                f"Final: N_eff={self.march_neff[-1]:.4f} (expected {expected}); "
                f"T_EM/T0={self.march_T_EM_ratio[-1]:.5f} (expected {T_EM_ASYMPTOTE:.5f})"
            )
        if self._em_closure_on and self.em_closure:
            LOGGER.info(
                f"Closure telemetry: |EM-solve drift|_max={max(abs(c) for c in self.em_closure):.3e}; "
                f"Q_fitted-Q (final)={self.q_leak[-1]:.3e} (neutrino energy leak; ~0 in Run B)"
            )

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
        # walk x and build the xdependence feature curves: neutrino moments + (T,mu) fit (phi4's
        # xdependence_point), the EM/N_eff observables recomputed off the restored states (the
        # trajectory snapshots [neutrino, electron] and the photon shares the electron's T
        # parameter, so restore_nearest restores T_EM too), and the MC collision breakdown
        # (total + per-process).
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        neutrino = self.particles[0]
        m = self.cfg.model
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        proc_labels = {
            repr(p): PROC_LABELS_BY_CLASS.get(type(p).__name__, repr(p))
            for p in self.bath.process_list_by_particle[self.neutrino_ip]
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
            n_eff = neff_from_densities(point["energy_density"], T_EM, rho_gamma=rho_gamma)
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
                        num_laggauss=self.cfg.electron_particle.num_laggauss,
                        electron=self._ref_electron,
                    )
                    / self.electron.temperature
                )
            # re-prepare both at B=Ns for the collision
            neutrino.prepare(self.rho0.expand(Ns, -1))
            self.electron.prepare(self.rho0.expand(Ns, -1))
            y_s = broadcast_(neutrino.sample(1)[0].reshape(-1).detach())  # shared across ranks
            bd, per = self.bath.get_collision_breakdown(
                y_s, nsamples, ip=self.neutrino_ip, by_process=True
            )
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            collision_breakdown_features(
                feats, bd, per_process=per if len(per) > 1 else None, labels=proc_labels
            )
            LOGGER.info(
                f"  x={x:.3e}  n/n_eq={point['n_over_n_eq']:6.3f}  "
                f"T_EM/T0={point['T_EM_ratio']:.4f}  N_eff={n_eff:.4f}  "
                f"|C/H|={bd.net.abs().mean().item():.2e} +/- {bd.net_std.mean().item():.2e}"
            )
        self.xdependence = feats

    @torch.no_grad()
    def _eval_setpoints(self):
        # learned-vs-equilibrium neutrino distribution (+ Phi fits) at each x setpoint, keyed by x
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return {}
        z = get_z_test(self.cfg.evaluation.grid_size).to(self.device)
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
                (y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)).detach().cpu()
            )
        self.trajectory.restore_nearest(self.logx0, self.rho0)
        eq = particle.equilibrium_y2f(y).detach().cpu()
        return {"y": y.detach().cpu(), "snaps": snaps, "equilibrium": eq}

    def plot(self):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Creating plots in {plot_path}")
        plot_dict = dict(
            train_loss=self.train_loss,
            val_loss=self.val_loss,
            train_lr=self.train_lr,
            train_metrics=self.train_metrics,
            march_logx=self.march_logx,
            march_history=self.march_history,
            monitor_history=self.monitor.history() if self.monitor else None,
            march_steps=self.march_steps,
            setpoints=self._eval_setpoints(),
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            eval_T_ref_ratio=self.eval_T_ref_ratio,
            y2f_snapshots=self._y2f_snapshots(),
            em_logx=self.em_logx,
            march_T_EM_ratio=self.march_T_EM_ratio,
            march_T_ref=self.march_T_ref,
            march_neff=self.march_neff,
            em_coupling=self.bath.em_coupling,
            em_closure=self.em_closure,
            em_closure_logx=self.em_closure_logx,
            q_leak=self.q_leak,
            T0=self.electron.temperature,
        )
        plotter(self.cfg, plot_path, plot_dict)
