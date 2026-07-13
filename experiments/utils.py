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

# Yielded per committed/held march slot. RetryCounts.resample includes jump-caused resamples
# (see StepEvents.jump for that count alone). StepEvents fields are per-slot, not cumulative --
# accumulating and resetting is the caller's job.
RetryCounts = collections.namedtuple("RetryCounts", ["shrink", "resample"])
StepEvents = collections.namedtuple(
    "StepEvents", ["stall", "cap", "jump", "resample", "pin_skip", "floor"]
)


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
        rho_grow = pi.get("rho_grow", 1.5)
        if scheme.needs_prev_solution:  # variable-step BDF2 is zero-stable only for w < 1+sqrt(2)
            assert rho_grow < 1.0 + math.sqrt(2.0), (
                f"bdf2+pi needs rho_grow < 1+sqrt(2) ~ 2.414 for zero-stability (got {rho_grow})"
            )
        return PIController(
            ev.dlogx,
            tol=pi.tol,
            dlogx_min=ev.dlogx_min,
            dlogx_max=ev.dlogx_max,
            dlogx_floor=pi.get("dlogx_floor", None),
            err_floor=pi.get("err_floor", 0.0),
            p=scheme.order,
            beta=pi.get("beta", 0.9),
            kI=pi.get("kI", 0.7),
            kP=pi.get("kP", 0.4),
            rho_min=pi.get("rho_min", 0.5),
            rho_grow=rho_grow,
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
    en = ev.get("error_norm", {})
    tel = cfg.get("telemetry", {})
    gated = ev.step_control == "pi"
    tol = ev.pi.tol if gated else None
    # Picard damping was removed (scan2: net-negative everywhere); fail loudly on stale config keys.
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
        nsamples=c.nsamples,
        accumulate=c.get("accumulate", 1),
        n_tol=cfg.picard.get("n_tol", None),
        max_iters=cfg.picard.max_iters,
        chi2_acc=cfg.picard.chi2_acc,
        eta_plateau=cfg.picard.get("eta_plateau", 0.05),
        patience=cfg.picard.get("patience", 3),
        div_factor=cfg.picard.get("div_factor", 5.0),
        div_fres=cfg.picard.get("div_fres", 1.0),
        snr_min=cfg.picard.snr_min,
        weight_rel_floor=c.weight_rel_floor,
        factor_number=cfg.training.get("factor_number", True),
        factor_temperature=cfg.training.get("factor_temperature", True),
        tol=tol,
        atol=en.get("atol", 1e-6),
        rtol=en.get("rtol", 1e-3),
        c_mc=en.get("c_mc", 1.0),
        cfl_guard=ev.get("cfl_guard", None),
        jump_guard=ev.get("jump_guard", None),
        telemetry=tel.get("enabled", False),
        telemetry_stride=tel.get("stride", 0),
        ip=ip,
    )


def enforce_pretrain_gate(exp, evaluate, retrain, *, fail_hint):
    """Shared pretrain-gate verdict with retry (phi4 / phi4_n / best / neff). `evaluate` recomputes
    the gate residual (refreshing the experiment's n_start/e_start bookkeeping) and returns
    (rel, desc); a FAIL re-enters the equilibrium fit via `retrain` (same params/optimizer, fresh
    early-stopping window) up to pretrain.gate_retries times before the strict verdict. `evaluate`
    must be deterministic: in distributed mode every rank runs this loop and must take the same
    number of retrain (broadcast) rounds."""
    pre = exp.cfg.pretrain
    tol = float(pre.gate_tol)
    retries = int(pre.get("gate_retries", 2))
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
    and/or resample) with rollback, both history carries -- the FSAL old-node (CN) and the
    previous-solution carry (BDF2, g_{n-1} + previous step size) -- and rejected-attempt selection-
    bias accounting. Yields (logx_new, dlogx, result, retries, events) per COMMITTED-OR-HELD step;
    the caller does its own per-step bookkeeping and logging. Held steps do not advance logx: the
    slot is retried in place with a fresh draw, and after `max_holds` consecutive holds the march
    hard-fails. Stall-flagged attempts get at most 1 resample from the generic pool (non-contraction
    is not a bad-draw problem).

    Two retry actions, never both for the same attempt:
    - shrink: pi-only, away from dlogx_floor. Goes through controller.on_reject, the only action
      that mutates dlogx permanently.
    - resample: same dlogx, fresh MC draw, no call to on_reject. Used by fixed control (no shrink
      concept), by pi once at dlogx_floor, and always for reason=="jump" (a bad-draw problem, not
      a step-size one). Jump resamples draw from their own `jump_guard.max_resamples` budget,
      separate from the generic shrink/resample pool (`max_retries`) used by stall/cap/diverged/cfl.
    """
    retry_pi = ev.step_control == "pi"
    max_retries = int(ev.max_retries)
    dlogx_min = float(ev.dlogx_min)
    max_resamples = int(ev.get("jump_guard", {}).get("max_resamples", 2))
    max_holds = int(ev.get("max_holds", 5))

    node = stepper.prime_node(logx0)  # FSAL old-node seed (None unless the scheme needs it)
    old_solution, dlogx_prev = None, None  # BDF2 g_{n-1} carry (None -> self-start Euler)
    logx, last = logx0, None
    holds = 0  # consecutive held slots at the same logx
    while logx < logx_max - 1e-12:
        dlogx = controller.next_dlogx(last)
        shrink_used = resample_used = jump_resamples_used = 0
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
            if reason == "jump":
                # own budget; never falls through to the generic pool once exhausted.
                action, used, budget = "resample", jump_resamples_used, max_resamples
            else:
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
            elif reason == "jump":
                jump_resamples_used += 1
                LOGGER.info(
                    f"  RETRY {jump_resamples_used}/{max_resamples} resample "
                    f"[{last['flag']}/{reason}]"
                )
            else:
                resample_used += 1
                LOGGER.info(
                    f"  RETRY {resample_used}/{max_retries} resample [{last['flag']}/{reason}]"
                )
        # A step whose retry budget / step floor is exhausted still commits (t advances) -- but only if
        # the Picard solve produced a USABLE iterate. flag in {healthy, noop} with cfl within the guard
        # left theta at a converged fit that merely missed the err accuracy tol (commit, coarser than
        # desired -- the common floor-bound case). We roll back and hold the last good state instead when
        # the terminal iterate is NOT usable: flag in {stall, cap} is a non-contractive Picard iterate
        # that can be an O(1e6) invariant blow-up, a cfl beyond the guard is a runaway jump, and
        # reason=="jump" is the moment-jump gate firing -- all three are the same jumps the
        # guard rejects mid-retry, here about to be force-committed at the floor and collapse a
        # conserved moment. A held slot does not advance time: it is yielded (so the caller logs it)
        # and retried in place with a fresh draw, up to max_holds consecutive times before hard-failing.
        cfl_guard = ev.get("cfl_guard", None)
        cfl_runaway = (
            cfl_guard is not None and last.get("cfl") is not None and last["cfl"] > float(cfl_guard)
        )
        rolled_back = (
            last["flag"] in ("stall", "cap") or cfl_runaway or last.get("reason") == "jump"
        )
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
            em_commit = getattr(getattr(stepper, "bath", None), "em_commit", None)
            if (
                em_commit is not None
            ):  # neff: advance the EM rho_EM history in lockstep (BDF2 balance)
                em_commit()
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

        retries = RetryCounts(shrink=shrink_used, resample=resample_used + jump_resamples_used)
        events = StepEvents(
            stall=int(last["flag"] == "stall"),
            cap=int(last["flag"] == "cap"),
            jump=jump_resamples_used,
            resample=retries.resample,
            pin_skip=int(bool((last.get("eta_diag") or {}).get("skipped"))),
            floor=int((not last["converged"]) and (not rolled_back)),
        )
        yield logx_new, logx_new - logx, last, retries, events
        if rolled_back:
            holds += 1
            if holds > max_holds:
                # Graceful stop, not a hard crash: the march has committed everything up to here, so
                # return (ending the generator) and let the caller run its normal end-of-march summary
                # + state save + plots on the partial trajectory. The loud WARNING (and the [event])
                # mark it INCOMPLETE so a truncated run is never mistaken for a finished one.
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


def _jump_gate_summary(last):
    """Terse rendering of the moment-jump gate's decision for a HELD-on-jump line: the culprit
    channel and its scale (MAD-outlier vs history) + share (single-draw dominance). Empty string
    when no jump_diag or no culprit. Lets a freeze-out livelock be diagnosed from the log (is the
    gate firing on `scale` or the `share` branch?) without an extra probe run."""
    diag = last.get("jump_diag")
    culprit = diag.get("culprit") if diag else None
    if not culprit:
        return ""
    moment, _, who = culprit.partition("_")  # "n"/"E" and "0".."joint"
    if who == "joint":
        sc, sh = diag.get(f"scale_{moment}_joint"), diag.get(f"share_{moment}_joint")
    else:
        sc_l, sh_l = diag.get(f"scale_{moment}"), diag.get(f"share_{moment}")
        idx = int(who)
        sc = sc_l[idx] if sc_l and idx < len(sc_l) else None
        sh = sh_l[idx] if sh_l and idx < len(sh_l) else None
    sc_s = f"{sc:.1f}" if sc is not None else "n/a"
    sh_s = f"{sh:.2f}" if sh is not None else "n/a"
    return f" jump={culprit} sc={sc_s} sh={sh_s}"


def log_step_events(logger, line, last, *, tol=None):
    """ACTION suffix + level for one committed/held step's already-built line: a clean commit logs
    the plain line at INFO; a held step (last["rolled_back"]) logs `-- HELD [flag/reason]` at
    WARNING; a floor-commit (accepted despite missing the pi err tol) logs `-- FLOOR-COMMIT
    [flag/reason]` at INFO. A jump-caused hold also appends the gate's culprit + scale/share (see
    _jump_gate_summary). Also emits the species-0 pin-skip WARNING when eta_diag['skipped'] is
    truthy -- species-0-only, since eta_diag carries no per-species breakdown."""
    flag, reason = last.get("flag"), last.get("reason")
    if last["converged"]:
        logger.info(line)
    elif last.get("rolled_back"):
        jump = _jump_gate_summary(last) if reason == "jump" else ""
        logger.warning(f"{line} -- HELD [{flag}/{reason}]{jump}")
    else:
        err = last.get("err")
        suffix = f" err={err:.2g}>tol={tol:.2g}" if (err is not None and tol is not None) else ""
        logger.info(f"{line} -- FLOOR-COMMIT [{flag}/{reason}]{suffix}")
    eta = last.get("eta_diag")
    if eta and eta.get("skipped"):
        logger.warning("[event] pin-skip species=0 (no leverage)")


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
