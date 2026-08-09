import collections
import math
import subprocess
import time

import torch

from beans.ode import (
    BDF2,
    CrankNicolson,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    PIController,
)
from beans.particle import DegenerateProposalError
from experiments.base_experiment import BaseExperiment
from experiments.logger import LOGGER

# Yielded per committed/held march slot. StepEvents fields are per-slot, not cumulative --
# accumulating and resetting is the caller's job.
RetryCounts = collections.namedtuple("RetryCounts", ["shrink", "resample"])
StepEvents = collections.namedtuple("StepEvents", ["stall", "cap", "resample", "pin_skip", "floor"])

# Winsorize a per-attempt selection-bias moment delta before summing (a diverged rejected Picard
# iterate can be O(1e80)); matches the telemetry sanity bound.
_SEL_CLIP = 1e3


def git_sha():
    """Short beans commit, "unknown" outside a git tree. Goes into every paper npz's meta: a figure is
    only reproducible from the tree that produced its data."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()[:7]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def make_scheme(cfg):
    """Integrator scheme from cfg.evolution.integrator (shared by the marching experiments).

    Implicit (Picard fixed point per step): implicit_euler | crank_nicolson | bdf2 -- pins require
    one of these. crank_nicolson is the solution-history variant: differences the last 2-3
    committed snapshots, no old-time collision evaluation or interpolation."""
    integrator = cfg.evolution.integrator
    if integrator in ("explicit_euler", "ab2"):
        raise ValueError(
            f"integrator {integrator!r} was removed (explicit schemes spike/leak number under pins); "
            "use implicit_euler, crank_nicolson or bdf2"
        )
    if integrator == "implicit_euler":
        return ImplicitEuler()
    if integrator == "crank_nicolson":
        return CrankNicolson()
    if integrator == "bdf2":
        return BDF2()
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
                "(integrator=crank_nicolson or bdf2)"
            )
        pi = ev.pi
        if scheme.needs_prev_solution:
            # variable-step zero-stability bound: BDF2 (1 history snapshot) needs w < 1+sqrt(2);
            # the solution-history CrankNicolson (2 snapshots) is tighter, exactly bounded at 1.5.
            bound = 1.5 if scheme.n_prev_solutions >= 2 else 1.0 + math.sqrt(2.0)
            assert pi.rho_grow <= bound, (
                f"{type(scheme).__name__}+pi needs rho_grow <= {bound:.4g} for zero-stability "
                f"(got {pi.rho_grow})"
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


def build_stepper(
    cfg, particles, bath, optimizer, scheme, *, rho0, telemetry, ip=None, rho_sampler=None
):
    """ODEStepper wired from cfg (shared by phi4 / phi4_n / neff). The embedded-error acceptance gate
    (err, the blow-up + accuracy guard) needs the CN local-error estimate, so tol is passed only when
    step_control=pi; other modes accept on the exit flag alone (no embedded estimate available). The
    error-norm scale (atol/rtol/c_mc) also drives the reported fres metric, so it is read for all modes.
    `telemetry` is the experiment's per-march Telemetry collector (always on). `rho_sampler` gives
    each outer sample its own control point; None -> the single-control-point march at rho0."""
    c = cfg.collision
    ev = cfg.evolution
    en = ev.error_norm
    # telemetry is always on; a top-level `telemetry:` block in cfg is stale config (neff's
    # em_closure lives in its own top-level em_closure: group).
    if "telemetry" in cfg:
        raise ValueError(
            "the telemetry: config block was removed (telemetry is always on); drop it. "
            "neff's em_closure moved to a top-level em_closure: group."
        )
    gated = ev.step_control == "pi"
    tol = ev.pi.tol if gated else None
    # the flow trainer narrows the i_rest particles to a single rho row (bath.narrowed_i_rest_particles)
    if rho_sampler is not None and rho_sampler.enabled and c.madnis.enabled:
        raise ValueError(
            "collision.madnis.enabled does not compose with a rho-conditional march "
            "(the flow trainer requires one control point per batch); set one of them off"
        )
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
    # noop_reltol/noop_rtol are not valid picard keys; fail loudly on stale config.
    stale_noop = {"noop_reltol", "noop_rtol"} & set(cfg.picard.keys())
    if stale_noop:
        raise ValueError(
            f"picard {sorted(stale_noop)} gate(s) removed (the Patankar solve replaces them); "
            "drop from the config"
        )
    # not a valid picard key: |C/H|/std stays as a reported diagnostic only.
    if "snr_min" in cfg.picard:
        raise ValueError(
            "picard.snr_min was removed (the snr/noop freeze is retired); drop it from the config"
        )
    # the hkappa-gated shape freeze is retired (scan13: inert once the sink integrates s_eff).
    stale_hk = {"shape_freeze_hk", "shape_freeze_hkappa", "hk_freeze"} & set(cfg.picard.keys())
    if stale_hk:
        raise ValueError(
            f"picard {sorted(stale_hk)} was removed (the Patankar damping 1/(1+c*h*kappa) is "
            "continuous and needs no threshold); drop from the config"
        )
    # accumulate_batchsize (outer batches concatenated per GN step) is redundant with batchsize;
    # not a valid training key -- raise training.batchsize directly instead.
    if "accumulate_batchsize" in cfg.training:
        raise ValueError(
            "training.accumulate_batchsize was removed (redundant with batchsize); "
            "raise training.batchsize instead and drop this key"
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
        accumulate_nsamples=c.accumulate_nsamples,
        n_tol=cfg.picard.n_tol,
        state_tol=cfg.picard.state_tol,
        fixed_iters=cfg.picard.fixed_iters,
        min_iters=cfg.picard.min_iters,
        max_iters=cfg.picard.max_iters,
        chi2_acc=cfg.picard.chi2_acc,
        eta_plateau=cfg.picard.eta_plateau,
        patience=cfg.picard.patience,
        div_factor=cfg.picard.div_factor,
        div_fres=cfg.picard.div_fres,
        use_patankar=cfg.picard.use_patankar,
        weight_rel_floor=c.weight_rel_floor,
        pin_number=cfg.training.pin_number,
        pin_energy=cfg.training.pin_energy,
        debias_pin=cfg.training.debias_pin,
        moment_iters=cfg.training.moment_iters,
        moment_tol=cfg.training.moment_tol,
        moment_cfl=cfg.training.moment_cfl,
        moment_rcond=cfg.training.moment_rcond,
        moment_on_noop=cfg.training.moment_on_noop,
        moment_on_exit=cfg.training.moment_on_exit,
        moment_rho_order=cfg.training.moment_rho_order,
        rho_sampler=rho_sampler,
        stratified=cfg.training.stratified,
        tol=tol,
        atol=en.atol,
        rtol=en.rtol,
        noisefree_atol=en.noisefree_atol,
        noisefree_rtol=en.noisefree_rtol,
        c_mc=en.c_mc,
        cfl_guard=ev.cfl_guard,
        telemetry=telemetry,
        ip=ip,
    )


def reinit_pretrain_particles(exp, attempt):
    """Redraw exp.particles' generator_params for pretrain-gate retry `attempt` (>=1), the bad-seed
    rescue behind pretrain.reinit_on_retry. Deterministic sub-seed per (rank, attempt, particle
    index); in-place, so the natgrad optimizer's captured Parameter identity survives. Particles
    without a reinit-able generator (MLP heads, EquilibriumParticle/EMParticle) are skipped."""
    base_seed = exp.cfg.seed if exp.cfg.seed is not None else 0
    for ip, particle in enumerate(exp.particles):
        reinit = getattr(particle, "reinit_generator_params", None)
        if reinit is None:
            continue
        sub_seed = int(base_seed) + exp.rank + 10_000 * attempt + 97 * ip
        try:
            reinit(sub_seed)
        except NotImplementedError:
            continue
        LOGGER.info(
            f"  reinit particle[{ip}] weights (sub_seed={sub_seed}) before gate retry {attempt}"
        )


def enforce_pretrain_gate(exp, evaluate, retrain=None, *, fail_hint):
    """Shared pretrain-gate verdict with retry (phi4 / phi4_n / best / neff). `evaluate` recomputes
    the gate residual and returns (rel, desc); on FAIL, re-enters the equilibrium fit (same
    params/optimizer, fresh early-stopping window) up to pretrain.gate_retries times.

    `retrain` defaults to None: re-run BaseExperiment.train(exp), first reinitializing the particles
    (reinit_pretrain_particles) when pretrain.reinit_on_retry is set. Pass an explicit closure only
    for extra pre-retrain setup (best's sigmoid warm_start_eta rescale). `evaluate` must be
    deterministic across ranks (same retry count) in distributed mode."""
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
            if retrain is not None:
                retrain()
            else:
                if pre.reinit_on_retry:
                    reinit_pretrain_particles(exp, attempt + 1)
                BaseExperiment.train(exp)
        elif pre.gate_strict:
            raise RuntimeError(
                f"{msg} -- {fail_hint} (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(f"{msg} -- marching anyway (pretrain.gate_strict=false)")


def run_march(stepper, controller, trajectory, ev, *, logx0, logx_max, rho0, telemetry=None):
    """Shared x-march loop (phi4 / phi4_n / neff). Owns the step loop, reject-and-retry (shrink
    and/or resample) with rollback, the multistep solution-history carries (BDF2, CrankNicolson),
    and rejected-attempt selection-bias accounting. Yields (logx_new, dlogx, result, retries,
    events) per COMMITTED-OR-HELD step;
    the caller does its own bookkeeping/logging. Held steps don't advance logx: retried in place
    with a fresh draw, hard-failing after `max_holds` consecutive holds. Stall-flagged attempts get
    at most 1 resample.

    Two retry actions, never both for the same attempt: shrink (pi-only, mutates dlogx permanently
    via controller.on_reject) and resample (same dlogx, fresh draw, no on_reject call; used by fixed
    control or by pi at dlogx_floor). Both draw from the shared `max_retries` pool.

    Records this slot's F/E-axis telemetry into `telemetry` (the open slot the stepper began): retry
    counts, held flag, wall-clock, and the selection-bias moment shift (summed over rejected
    attempts). The A/C outcome + end_step are the caller's job.
    """
    retry_pi = ev.step_control == "pi"
    max_retries = int(ev.max_retries)
    dlogx_min = float(ev.dlogx_min)
    max_holds = int(ev.max_holds)

    # 2-deep solution-history carry (g_{n-1}, g_{n-2}) + matching step sizes; None entries mean the
    # scheme self-starts one rung lower (implicit Euler -> BDF2 -> CrankNicolson).
    old_solution, old_solution2 = None, None
    dlogx_prev, dlogx_prev2 = None, None
    logx, last = logx0, None
    holds = 0  # consecutive held slots at the same logx
    while logx < logx_max - 1e-12:
        slot_t0 = time.monotonic()
        dlogx = controller.next_dlogx(last)
        shrink_used = resample_used = 0
        rejected_tel = []  # telemetry_inj (inj_n, inj_n_se, inj_E, inj_E_se) of every discarded attempt
        while True:
            logx_new = min(logx + dlogx, logx_max)
            try:
                last = stepper.run_step(
                    logx,
                    logx_new,
                    old_solutions=[old_solution, old_solution2],
                    dlogx_prevs=[dlogx_prev, dlogx_prev2],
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
            inj = last.get("telemetry_inj")
            if inj is not None:
                rejected_tel.append(inj)  # (inj_n, inj_n_se, inj_E, inj_E_se)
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
            inj = last.get("telemetry_inj")
            if inj is not None:
                rejected_tel.append(inj)
            trajectory.restore_nearest(logx, rho0)
        else:
            trajectory.snapshot(logx_new)
            # refresh the history carry only from a usable iterate: this step's g_n becomes the
            # next step's g_{n-1}, and the previous g_{n-1} shifts down to g_{n-2}.
            if last.get("solution_carry") is not None:
                old_solution2 = old_solution
                old_solution = last["solution_carry"]
        last["rolled_back"] = rolled_back  # let the caller log commit-at-floor vs held distinctly

        # Selection-bias (axis E): the per-step signed moment shift injected by reject-and-resample,
        # summed over the slot's rejected attempts. Replacement = the committed attempt's own applied
        # increment (commit case) or a null move (held case). Nonzero only on resampled slots.
        sel_n = sel_E = 0.0
        if rejected_tel:
            if rolled_back:
                repl_n = repl_E = 0.0
            else:
                final = last.get("telemetry_inj")
                repl_n, repl_E = (final[0], final[2]) if final is not None else (0.0, 0.0)
            for inj_n, _inj_n_se, inj_E, _inj_E_se in rejected_tel:
                sel_n += max(-_SEL_CLIP, min(_SEL_CLIP, inj_n - repl_n))
                sel_E += max(-_SEL_CLIP, min(_SEL_CLIP, inj_E - repl_E))

        retries = RetryCounts(shrink=shrink_used, resample=resample_used)
        events = StepEvents(
            stall=int(last["flag"] == "stall"),
            cap=int(last["flag"] == "cap"),
            resample=retries.resample,
            pin_skip=int(bool(last.get("pin_skipped"))),
            floor=int((not last["converged"]) and (not rolled_back)),
        )
        if telemetry is not None:  # record the slot's F/E-axis telemetry into the open slot
            telemetry.rec("n_retry_shrink", shrink_used)
            telemetry.rec("n_retry_resample", resample_used)
            telemetry.rec("held", rolled_back)
            telemetry.rec("select_bias_n", sel_n)
            telemetry.rec("select_bias_E", sel_E)
            telemetry.rec("wall_dt", time.monotonic() - slot_t0)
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
            # must pair with the old_solution/old_solution2 shift above (both fire exactly once per
            # committed slot)
            dlogx_prev2 = dlogx_prev
            dlogx_prev = logx_new - logx
            logx = logx_new


def stepping_refs(cfg):
    """Guide-line reference values for Telemetry.plot (dt floor/ceiling, pi tol, cfl guard) pulled
    from cfg -- telemetry itself never reads cfg."""
    ev = cfg.evolution
    return {
        "dlogx_min": ev.dlogx_min,
        "dlogx_max": ev.dlogx_max,
        "pi_tol": float(ev.pi.tol) if ev.step_control == "pi" else None,
        "cfl_guard": ev.cfl_guard,
    }


def committed_clock(x_new, dx, held_slot):
    """The true (not attempted) position of a slot yielded by run_march: a held slot didn't advance,
    so its attempted endpoint x_new is spurious both as a telemetry.end_step clock and for any
    physics value computed there -- callers keep held slots out of their own results curves."""
    return x_new - dx if held_slot else x_new


def log_step(logger, telemetry, clock_str, last, *, extra="", tol=None):
    """Emit one committed/held step's log line from the telemetry slot (the open, not-yet-committed
    slot). `clock_str` is caller-formatted (best/neff use f"t={t:.3e}", phi4/phi4_n use
    f"logx={x:.3f}"); `extra` is a caller-built physics suffix inserted after e/e0 (phi4's n/n_eq,
    neff's N_eff, phi4_n's per-species brackets). A clean commit logs the step_line at INFO; a held
    step logs `-- HELD [flag/reason]` at WARNING; a floor-commit (accepted despite missing the pi err
    tol) logs `-- FLOOR-COMMIT [flag/reason]` at INFO. Also emits the species-0 pin-skip event."""
    line = telemetry.step_line(clock_str, extra=extra)
    flag, reason = last.get("flag"), last.get("reason")
    if last["converged"]:
        logger.info(line)
    elif last.get("rolled_back"):
        logger.warning(f"{line} -- HELD [{flag}/{reason}]")
    else:
        err = last.get("err")
        suffix = f" err={err:.2g}>tol={tol:.2g}" if (err is not None and tol is not None) else ""
        logger.info(f"{line} -- FLOOR-COMMIT [{flag}/{reason}]{suffix}")
    if last.get("pin_skipped"):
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
