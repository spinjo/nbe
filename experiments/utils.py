import collections
import math

import torch

from beans.ode import (
    BDF2,
    AdamsBashforth2,
    CrankNicolson,
    ExplicitEuler,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    PIController,
)
from beans.particle import DegenerateProposalError
from experiments.logger import LOGGER

# Yielded per committed/held march slot. StepEvents fields are per-slot, not cumulative --
# accumulating and resetting is the caller's job.
RetryCounts = collections.namedtuple("RetryCounts", ["shrink", "resample"])
StepEvents = collections.namedtuple("StepEvents", ["stall", "cap", "resample", "pin_skip", "floor"])


def bath_number_changing(bath):
    """True if any marched collision changes total particle number (|idxs_in| != |idxs_out|, e.g.
    2->3). Such a process has a NONZERO true number flux, so ConservationMonitor exempts
    flux_n/inj_n/shadow_n from the one-sidedness alarm. Detected from the process list, not
    per-experiment config."""
    procs = getattr(bath, "process_list", None) or []
    return any(len(getattr(p, "idxs_in", ())) != len(getattr(p, "idxs_out", ())) for p in procs)


def make_scheme(cfg):
    """Integrator scheme from cfg.evolution.integrator (shared by the marching experiments).

    Implicit (Picard fixed point per step): implicit_euler | crank_nicolson | bdf2.
    Explicit (1 collision + 1 GN step per x-step): explicit_euler | ab2."""
    integrator = cfg.evolution.integrator
    if integrator == "implicit_euler":
        return ImplicitEuler()
    if integrator == "crank_nicolson":
        return CrankNicolson()
    if integrator == "bdf2":
        return BDF2()
    if integrator == "explicit_euler":
        return ExplicitEuler()
    if integrator == "ab2":
        return AdamsBashforth2()
    raise NotImplementedError(f"integrator {integrator!r} not implemented")


def make_controller(cfg, scheme):
    """Step-size controller from cfg.evolution.step_control (fixed | pi). pi needs an embedded error
    estimate (scheme.has_embedded_error) and controls on the scheme's order p."""
    ev = cfg.evolution
    if ev.step_control == "fixed":
        return FixedStep(ev.dlogx)
    if ev.step_control == "pi":
        if not scheme.has_embedded_error:
            raise ValueError(
                "step_control='pi' needs an embedded error estimate "
                "(integrator=crank_nicolson, bdf2 or ab2)"
            )
        pi = ev.pi
        if scheme.needs_prev_solution:  # variable-step BDF2 is zero-stable only for w < 1+sqrt(2)
            assert pi.rho_grow < 1.0 + math.sqrt(2.0), (
                f"bdf2+pi needs rho_grow < 1+sqrt(2) ~ 2.414 for zero-stability (got {pi.rho_grow})"
            )
        return PIController(
            ev.dlogx,
            tol=pi.tol,
            dlogx_min=ev.dlogx_min,
            dlogx_max=ev.dlogx_max,
            dlogx_floor=pi.dlogx_floor,
            err_floor=pi.err_floor,
            p=scheme.order,
            beta=pi.beta,
            kI=pi.kI,
            kP=pi.kP,
            rho_min=pi.rho_min,
            rho_grow=pi.rho_grow,
            logger=LOGGER,
        )
    raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")


def build_stepper(cfg, particles, bath, optimizer, scheme, *, rho0, ip=None):
    """ODEStepper wired from cfg (shared by phi4 / phi4_n / neff). The embedded-error acceptance gate
    (err, the blow-up + accuracy guard) needs the CN local-error estimate, so tol is passed only when
    step_control=pi; other modes accept on the exit flag alone (no embedded estimate available). The
    error-norm scale (atol/rtol/c_mc) also drives the reported fres metric, so it is read for all modes."""
    c = cfg.collision
    ev = cfg.evolution
    en = ev.error_norm
    tel = cfg.telemetry
    gated = ev.step_control == "pi"
    tol = ev.pi.tol if gated else None
    # Picard damping was removed; fail loudly on stale config keys.
    removed = {
        "damping",
        "damping_min",
        "align_thresh",
        "recover_iters",
        "damping_iter_factor",
        "warm_start_alpha",
    } & set(cfg.picard.keys())
    if removed:
        raise ValueError(
            f"picard damping was removed; drop these keys from the config: {sorted(removed)}"
        )
    # the noop_reltol (net/gross) + noop_rtol (magnitude-floor) stiffness gates were removed: the
    # deep-coupling regime they crutched is now handled by the semi-implicit Patankar solve +
    # hk_freeze. Fail loudly on stale keys (the gates no longer exist).
    stale_noop = {"noop_reltol", "noop_rtol"} & set(cfg.picard.keys())
    if stale_noop:
        raise ValueError(
            f"picard {sorted(stale_noop)} gate(s) removed (Patankar + hk_freeze replace "
            "them); drop from the config"
        )
    # shape_freeze_hkappa was renamed hk_freeze (shorter, same semantics).
    if "shape_freeze_hkappa" in cfg.picard:
        raise ValueError(
            "picard.shape_freeze_hkappa was renamed picard.hk_freeze; update the config"
        )
    # pure_commit was removed: an extra pure-weight step past the accept gate that destabilizes
    # p41 and doesn't recover 2->3 accuracy.
    if "pure_commit" in c:
        raise ValueError("collision.pure_commit was removed; drop it from the config")
    # Robust share-cap removed: it biases the low-q number flux LOW (fatal on 2->3, exactly
    # unbiased only on conserved moments). GN weights are pure Fisher 1/(q*g); ESS is a
    # diagnostic only.
    for k in ("c_share", "cap_mode"):
        if k in c:
            raise ValueError(
                f"collision.{k} was removed (share-cap deleted); drop it from the config"
            )
    return ODEStepper(
        particles,
        bath,
        optimizer,
        scheme,
        rho0=rho0,
        batchsize=cfg.training.batchsize,
        accumulate_batchsize=cfg.training.accumulate_batchsize,
        nsamples=c.nsamples,
        accumulate_nsamples=c.accumulate_nsamples,
        n_tol=cfg.picard.n_tol,
        max_iters=cfg.picard.max_iters,
        chi2_acc=cfg.picard.chi2_acc,
        eta_plateau=cfg.picard.eta_plateau,
        patience=cfg.picard.patience,
        div_factor=cfg.picard.div_factor,
        div_fres=cfg.picard.div_fres,
        snr_min=cfg.picard.snr_min,
        use_patankar=cfg.picard.use_patankar,
        hk_freeze=cfg.picard.hk_freeze,
        weight_rel_floor=c.weight_rel_floor,
        pin_number=cfg.training.pin_number,
        pin_energy=cfg.training.pin_energy,
        stratified=cfg.training.stratified,
        tol=tol,
        atol=en.atol,
        rtol=en.rtol,
        c_mc=en.c_mc,
        cfl_guard=ev.cfl_guard,
        telemetry=tel.enabled,
        telemetry_stride=tel.stride,
        ip=ip,
    )


def enforce_pretrain_gate(exp, evaluate, retrain, *, fail_hint):
    """Shared pretrain-gate verdict with retry (phi4 / phi4_n / best / neff). `evaluate` recomputes
    the gate residual and returns (rel, desc); on FAIL, `retrain` re-enters the equilibrium fit (same
    params/optimizer, fresh early-stopping window) up to pretrain.gate_retries times. `evaluate` must
    be deterministic across ranks (same retry count) in distributed mode."""
    pre = exp.cfg.pretrain
    tol = float(pre.gate_tol)
    retries = int(pre.gate_retries)
    for attempt in range(retries + 1):
        rel, desc = evaluate()
        passed = rel < tol
        exp.pretrain_gate_rel = rel
        exp.pretrain_gate_passed = passed
        msg = f"{desc} -> {'PASS' if passed else 'FAIL'}"
        if passed:
            LOGGER.info(msg)
            return
        if attempt < retries:
            LOGGER.warning(
                f"{msg} -- re-entering the equilibrium fit "
                f"(gate retry {attempt + 1}/{retries}, fresh early-stopping window)"
            )
            retrain()
        elif pre.gate_strict:
            raise RuntimeError(
                f"{msg} -- {fail_hint} (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(f"{msg} -- marching anyway (pretrain.gate_strict=false)")


def run_march(stepper, controller, trajectory, ev, *, logx0, logx_max, rho0, monitor=None):
    """Shared x-march loop (phi4 / phi4_n / neff). Owns the step loop, reject-and-retry (shrink
    and/or resample) with rollback, the FSAL/BDF2 history carries, and rejected-attempt selection-
    bias accounting. Yields (logx_new, dlogx, result, retries, events) per COMMITTED-OR-HELD step;
    the caller does its own bookkeeping/logging. Held steps don't advance logx: retried in place
    with a fresh draw, hard-failing after `max_holds` consecutive holds. Stall-flagged attempts get
    at most 1 resample.

    Two retry actions, never both for the same attempt: shrink (pi-only, mutates dlogx permanently
    via controller.on_reject) and resample (same dlogx, fresh draw, no on_reject call; used by fixed
    control or by pi at dlogx_floor). Both draw from the shared `max_retries` pool.
    """
    retry_pi = ev.step_control == "pi"
    max_retries = int(ev.max_retries)
    dlogx_min = float(ev.dlogx_min)
    max_holds = int(ev.max_holds)

    node = stepper.prime_node(logx0)  # FSAL old-node seed (None unless the scheme needs it)
    old_solution, dlogx_prev = None, None  # BDF2 g_{n-1} carry (None -> self-start Euler)
    logx, last = logx0, None
    holds = 0  # consecutive held slots at the same logx
    while logx < logx_max - 1e-12:
        dlogx = controller.next_dlogx(last)
        shrink_used = resample_used = 0
        rejected_tel = []  # (inj_n, inj_n_se, inj_E, inj_E_se) of every discarded attempt this slot
        while True:
            logx_new = min(logx + dlogx, logx_max)
            try:
                last = stepper.run_step(
                    logx, logx_new, old_node=node, old_solution=old_solution, dlogx_prev=dlogx_prev
                )
            except DegenerateProposalError as e:
                # The proposal collapsed at this state -- resampling cannot recover it (the sampler
                # already exhausted its own rounds). Same contract as the stuck-march exit: stop
                # gracefully so the caller saves the partial trajectory committed up to logx.
                LOGGER.warning(
                    f"MARCH INCOMPLETE: degenerate proposal at logx={logx:.4f} ({e}); stopping and "
                    f"saving the partial trajectory."
                )
                LOGGER.info(
                    f"[event] march incomplete (degenerate proposal at logx={logx:.4f}) hit=1"
                )
                return
            if last["converged"]:
                break
            reason = last.get("reason")
            at_floor = retry_pi and dlogx <= (
                getattr(controller, "dlogx_floor", dlogx_min) * (1 + 1e-9)
            )
            action = "resample" if (not retry_pi or at_floor) else "shrink"
            used, budget = shrink_used + resample_used, max_retries
            if action == "resample" and last["flag"] == "stall":
                # a stall is Picard non-contraction, not a bad draw; resampling never rescues it
                budget = min(budget, 1)
            if used >= budget:
                break
            tel = last.get("telemetry")
            if tel is not None and tel.get("inj_n") is not None:
                rejected_tel.append(
                    (tel["inj_n"], tel.get("inj_n_se", 0.0), tel["inj_E"], tel.get("inj_E_se", 0.0))
                )
            trajectory.restore_nearest(logx, rho0)  # roll back to logx_minus, retry
            if action == "shrink":
                dlogx = controller.on_reject(shrink=float(ev.shrink), floor=dlogx_min)
                shrink_used += 1
                LOGGER.info(
                    f"  RETRY {shrink_used}/{max_retries} shrink [{last['flag']}/{reason}] "
                    f"dt->{dlogx:.3g}"
                )
            else:
                resample_used += 1
                LOGGER.info(
                    f"  RETRY {resample_used}/{max_retries} resample [{last['flag']}/{reason}]"
                )
        # A step with an exhausted retry budget still commits if the Picard iterate is usable (flag
        # healthy/noop, cfl within guard), even if it missed the err tol (floor-commit). It rolls back
        # and holds instead when the iterate is not usable (flag stall/cap, or cfl beyond guard). A
        # held slot doesn't advance time: it's yielded, then retried in place with a fresh draw, up to
        # max_holds times before hard-failing.
        cfl_guard = ev.cfl_guard
        cfl_runaway = (
            cfl_guard is not None and last.get("cfl") is not None and last["cfl"] > float(cfl_guard)
        )
        rolled_back = last["flag"] in ("stall", "cap") or cfl_runaway
        if rolled_back:
            # terminal attempt never got applied either -- one more rejected attempt, replacement =
            # null move.
            tel = last.get("telemetry")
            if tel is not None and tel.get("inj_n") is not None:
                rejected_tel.append(
                    (tel["inj_n"], tel.get("inj_n_se", 0.0), tel["inj_E"], tel.get("inj_E_se", 0.0))
                )
            trajectory.restore_nearest(logx, rho0)
        else:
            trajectory.snapshot(logx_new)
            # refresh the history carries only from a usable iterate
            if last.get("node") is not None:  # FSAL old node (CN / AB2)
                node = last["node"]
            if last.get("solution_carry") is not None:  # BDF2: g_n becomes next step's g_{n-1}
                old_solution = last["solution_carry"]
        last["rolled_back"] = rolled_back  # let the caller log commit-at-floor vs held distinctly

        if monitor is not None and rejected_tel:
            if rolled_back:  # replacement = null move (state never advanced this slot)
                for inj_n, inj_n_se, inj_E, inj_E_se in rejected_tel:
                    monitor.update_selection(inj_n, inj_n_se, inj_E, inj_E_se, t=logx_new)
            else:  # replacement = the eventual committed attempt's own applied increment
                final_tel = last.get("telemetry") or {}
                final_n, final_n_se = final_tel.get("inj_n"), final_tel.get("inj_n_se", 0.0)
                final_E, final_E_se = final_tel.get("inj_E"), final_tel.get("inj_E_se", 0.0)
                if final_n is not None:
                    for inj_n, inj_n_se, inj_E, inj_E_se in rejected_tel:
                        monitor.update_selection(
                            inj_n - final_n,
                            math.sqrt(inj_n_se**2 + final_n_se**2),
                            inj_E - final_E,
                            math.sqrt(inj_E_se**2 + final_E_se**2),
                            t=logx_new,
                        )

        retries = RetryCounts(shrink=shrink_used, resample=resample_used)
        events = StepEvents(
            stall=int(last["flag"] == "stall"),
            cap=int(last["flag"] == "cap"),
            resample=retries.resample,
            pin_skip=int(bool((last.get("eta_diag") or {}).get("skipped"))),
            floor=int((not last["converged"]) and (not rolled_back)),
        )
        yield logx_new, logx_new - logx, last, retries, events
        if rolled_back:
            holds += 1
            if holds > max_holds:
                # Graceful stop: return so the caller saves/plots the partial trajectory; WARNING +
                # [event] mark it INCOMPLETE.
                LOGGER.warning(
                    f"MARCH INCOMPLETE: stuck at logx={logx:.4f} ({holds} consecutive held slots, "
                    f"last flag={last['flag']}/{last.get('reason')}, dlogx={logx_new - logx:.3g}); "
                    f"stopping and saving the partial trajectory. Raise evolution.max_holds to keep "
                    f"retrying in place."
                )
                LOGGER.info(f"[event] march incomplete (stuck at logx={logx:.4f}) hit=1")
                return
        else:
            holds = 0
            dlogx_prev = logx_new - logx  # BDF2 carry: must pair with the committed old_solution
            logx = logx_new


def format_step_line(
    clock_str,
    *,
    dt,
    iters,
    flag,
    reason,
    n_ratio,
    e_ratio,
    fres,
    dn=None,
    dE=None,
    cfl=None,
    err=None,
    extra="",
):
    """Canonical per-step INFO line. `clock_str` is pre-formatted by the caller (best/neff use
    f"t={t:.3e}", phi4/phi4_n use f"logx={x:.3f}"). `extra` is a pre-formatted, caller-built suffix
    (phi4's n/n_eq, phi4_n's per-species brackets), inserted right after e/e0. dn/dE/cfl/err are
    omitted when None -- pre-telemetry runs or configs with no cfl_guard/pi control."""
    parts = [
        clock_str,
        f"dt={dt:.3g}",
        f"it={iters}",
        f"[{flag}/{reason}]",
        f"n/n0={n_ratio:.5f}",
        f"e/e0={e_ratio:.5f}",
    ]
    if extra:
        parts.append(extra)
    if dn is not None:
        parts.append(f"dn={dn:+.1e}")
    if dE is not None:
        parts.append(f"dE={dE:+.1e}")
    if cfl is not None:
        parts.append(f"cfl={cfl:.1e}")
    parts.append(f"fres={fres:.3g}")
    if err is not None:
        parts.append(f"err={err:.2g}")
    return " ".join(parts)


def log_step_events(logger, line, last, *, tol=None):
    """ACTION suffix + level for one committed/held step's already-built line: a clean commit logs
    the plain line at INFO; a held step (last["rolled_back"]) logs `-- HELD [flag/reason]` at
    WARNING; a floor-commit (accepted despite missing the pi err tol) logs `-- FLOOR-COMMIT
    [flag/reason]` at INFO. Also emits the species-0 pin-skip WARNING when eta_diag['skipped'] is
    truthy -- species-0-only, since eta_diag carries no per-species breakdown."""
    flag, reason = last.get("flag"), last.get("reason")
    if last["converged"]:
        logger.info(line)
    elif last.get("rolled_back"):
        logger.warning(f"{line} -- HELD [{flag}/{reason}]")
    else:
        err = last.get("err")
        suffix = f" err={err:.2g}>tol={tol:.2g}" if (err is not None and tol is not None) else ""
        logger.info(f"{line} -- FLOOR-COMMIT [{flag}/{reason}]{suffix}")
    eta = last.get("eta_diag")
    if eta and eta.get("skipped"):
        logger.warning("[event] pin-skip species=0 (no leverage)")


def _eta_scalar(eta, key):
    """Species-0 scalar from eta_diag's per-species gn_n/gn_E/pin_n/pin_E lists (None when the pin
    solve is off)."""
    if eta is None:
        return None
    v = eta.get(key)
    return v[0] if v is not None else None


def _log_debug_step(logger, last):
    """DEBUG companion line: drift_z, pin_n/E, pin_frac, gn_n/E (species-0), per-species ess + SNR
    (with a `*` freeze flag), plus a madnis flow-trainer fragment (last Picard iteration's fold) when
    training is on. Skipped entirely when eta_diag, ess, and madnis diagnostics are all absent (an
    all-n/a line is noise)."""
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
            f"pin_frac={eta['pin_frac']:+.2f} pin_frac_E={eta['pin_frac_E']:+.2f} "
            f"res_n={eta['res_n']:+.2e} res_E={eta['res_E']:+.2e} "
            f"gn_n={fmt(_eta_scalar(eta, 'gn_n'))} gn_E={fmt(_eta_scalar(eta, 'gn_E'))}"
        )
    ess = last.get("ess")
    if ess:  # per-species effective sample size of the fit weights (outer batch)
        parts.append("ess=[" + " ".join(f"{e:.0f}" for e in ess) + "]")
    # per-species SNR + freeze flag (pooled drift_z on the INFO line hides sub-resolution species)
    frozen, snr_by = last.get("frozen"), last.get("snr_by")
    if snr_by:
        held = frozen or [False] * len(snr_by)
        tag = [
            "*" if held[j] else "" for j in range(len(snr_by))
        ]  # * = frozen (held below resolution)
        parts.append("snr=[" + " ".join(f"{s:.1f}{tag[j]}" for j, s in enumerate(snr_by)) + "]")
    if madnis_loss_pre is not None:
        parts.append(
            f"madnis_loss={madnis_loss_pre:.3e}->{fmt(m.get('madnis_loss_post'))} "
            f"scale={fmt(m.get('madnis_step_scale'))} rank={m.get('madnis_rank')}"
        )
    logger.debug("    " + " ".join(parts))


def trapezoidal_weights(x):
    dx = torch.zeros_like(x)
    dx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / 2
    dx[..., 0] = (x[..., 1] - x[..., 0]) / 2
    dx[..., -1] = (x[..., -1] - x[..., -2]) / 2
    return dx


def least_squares_linear_fit(x, y, w):
    W = w.sum(dim=-1)
    Sx = (w * x).sum(dim=-1)
    Sy = (w * y).sum(dim=-1)
    Sxx = (w * x**2).sum(dim=-1)
    Sxy = (w * x * y).sum(dim=-1)
    slope = (W * Sxy - Sx * Sy) / (W * Sxx - Sx**2)
    intercept = (Sy - slope * Sx) / W

    yhat = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
    wrmse = torch.sqrt(torch.sum(w * (y - yhat) ** 2, dim=-1) / W)
    return slope, intercept, wrmse
