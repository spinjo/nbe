"""The shared x-march loop and its per-slot logging, used by phi4 / phi4_n / best / neff."""

import time

from beans.logger import LOGGER
from beans.particle import DegenerateProposalError
from experiments.stepper_factory import pi_dlogx_floor

# Winsorizes a per-attempt moment delta: a diverged rejected iterate can be enormous, and
# saturating keeps it contributing +-this instead of discarding it.
_SEL_CLIP = 1e3


def _clip(value):
    return max(-_SEL_CLIP, min(_SEL_CLIP, value))


def _selection_bias(rejected_injections, replacement):
    """Signed (number, energy) moment shift injected by reject-and-resample: every discarded
    attempt against the one that replaced it, which on a held slot is a null move."""
    repl_n, repl_E = replacement if replacement is not None else (0.0, 0.0)
    return (
        sum((_clip(inj[0] - repl_n) for inj in rejected_injections), 0.0),
        sum((_clip(inj[1] - repl_E) for inj in rejected_injections), 0.0),
    )


def _retry_action(last, *, retry_pi, at_floor, shrink_used, resample_used, max_retries):
    """How to retry a failed attempt: "shrink" (pi only, mutating dlogx permanently) or "resample"
    (same dlogx, fresh draw), or None to stop and let the caller commit or hold this attempt. Both
    draw on the shared max_retries pool, except a stall, which gets at most one resample."""
    if last["converged"]:
        return None
    if last.get("reason") == "err" and at_floor:
        # curvature-dominated: shrinking is impossible and a resample only redraws MC noise
        return None
    action = "resample" if (not retry_pi or at_floor) else "shrink"
    if action == "resample" and last["flag"] == "stall":
        # non-contraction, not a bad draw: cap the resamples alone, so a slot that shrank gets one
        return "resample" if resample_used < 1 else None
    return action if shrink_used + resample_used < max_retries else None


def run_march(stepper, controller, trajectory, ev, *, logx0, logx_max, condition0, telemetry):
    """Shared x-march loop, yielding (logx_new, dlogx, result) per committed-or-held slot; the
    caller does its own bookkeeping and logging. A held slot does not advance logx -- it is retried
    in place, stopping gracefully after ev.max_holds consecutive holds.

    Records the slot's F/E-axis telemetry into the open slot the stepper began; the A/C outcome and
    end_step are the caller's job."""
    retry_pi = ev.step_control == "pi"
    max_retries = int(ev.max_retries)
    max_holds = int(ev.max_holds)
    shrink_factor = float(ev.shrink)

    # 2-deep solution history and its step sizes; a None entry self-starts the scheme one rung lower
    old_solution, old_solution2 = None, None
    dlogx_prev, dlogx_prev2 = None, None
    logx, last = logx0, None
    consecutive_holds = 0
    # relative: an absolute epsilon is below the float64 spacing at best's largest t_max
    end_eps = 1e-9 * max(abs(logx_max), abs(logx0), 1.0)
    while logx < logx_max - end_eps:
        slot_t0 = time.monotonic()
        # the largest step allowed from here, so a ceiling change stops the step, not gets crossed
        dlogx = min(
            controller.next_dlogx(last, logx), controller.step_ceiling(logx), logx_max - logx
        )
        shrink_used = resample_used = 0
        rejected_injections = []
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
                # run_step may have left its own slot unended, and committing that scratch would
                # put a spurious point on the clock axis -- open a replacement
                trajectory.restore_nearest(logx, condition0)
                telemetry.begin_step()
                LOGGER.warning(
                    f"MARCH INCOMPLETE: degenerate proposal at logx={logx:.4f} ({e}); stopping "
                    "and saving the partial trajectory."
                )
                LOGGER.info("[event] march incomplete (degenerate proposal) hit=1")
                return
            action = _retry_action(
                last,
                retry_pi=retry_pi,
                at_floor=retry_pi and dlogx <= controller.dlogx_floor * (1 + 1e-9),
                shrink_used=shrink_used,
                resample_used=resample_used,
                max_retries=max_retries,
            )
            if action is None:
                break
            # only a resample is a like-for-like draw contrast; folding a shrink in would price a
            # step-size change as selection bias
            inj = last.get("telemetry_inj")
            if inj is not None and action == "resample":
                rejected_injections.append(inj)
            trajectory.restore_nearest(logx, condition0)
            if action == "shrink":
                # on a final partial step the controller's dlogx already exceeds the remaining
                # interval, so shrink what is in use rather than what it returns
                dlogx = min(
                    controller.on_reject(shrink=shrink_factor, logx=logx),
                    dlogx * shrink_factor,
                    logx_max - logx,
                )
                shrink_used += 1
            else:
                resample_used += 1
            LOGGER.info(
                f"  RETRY {shrink_used + resample_used}/{max_retries} {action} "
                f"[{last['flag']}/{last.get('reason')}]"
                + (f" dt->{dlogx:.3g}" if action == "shrink" else "")
            )
        # an exhausted budget still commits a usable iterate even if it missed the err tol; an
        # unusable one rolls back and is retried in place
        rolled_back = not last["usable"] or last.get("reason") == "cfl"
        if rolled_back:
            # the terminal attempt never got applied either, but counts only where one resampled
            inj = last.get("telemetry_inj")
            if inj is not None and rejected_injections:
                rejected_injections.append(inj)
            trajectory.restore_nearest(logx, condition0)
        else:
            trajectory.snapshot(logx_new)
            # the inner-MC split follows the committed sigma: fold this step's per-process
            # variances in, and the next step's iterates all draw one frozen allocation
            stepper.bath.commit_allocation()
            if last.get("solution_carry") is not None:
                old_solution2 = old_solution
                old_solution = last["solution_carry"]
        last["rolled_back"] = rolled_back

        sel_n, sel_E = _selection_bias(
            rejected_injections, None if rolled_back else last.get("telemetry_inj")
        )
        telemetry.rec("n_retry_shrink", shrink_used)
        telemetry.rec("n_retry_resample", resample_used)
        telemetry.rec("held", rolled_back)
        telemetry.rec("select_bias_n", sel_n)
        telemetry.rec("select_bias_E", sel_E)
        telemetry.rec("wall_dt", time.monotonic() - slot_t0)
        yield logx_new, logx_new - logx, last
        if rolled_back:
            consecutive_holds += 1
            if consecutive_holds > max_holds:
                LOGGER.warning(
                    f"MARCH INCOMPLETE: stuck at logx={logx:.4f} ({consecutive_holds} consecutive "
                    f"held slots, last flag={last['flag']}/{last.get('reason')}, "
                    f"dlogx={logx_new - logx:.3g}); stopping and saving the partial trajectory. "
                    "Raise evolution.max_holds to keep retrying in place."
                )
                LOGGER.info("[event] march incomplete (stuck) hit=1")
                return
        else:
            consecutive_holds = 0
            # pairs with the solution-history shift above: both fire once per committed slot
            dlogx_prev2 = dlogx_prev
            dlogx_prev = logx_new - logx
            logx = logx_new


def stepping_refs(cfg):
    """Guide-line reference values for stepping.pdf (dt floor/ceiling, pi tol, cfl guard) pulled
    from cfg -- telemetry itself never reads cfg."""
    ev = cfg.evolution
    # "all" moves number between species, so a per-species unit line would assert a law it lacks
    procs = cfg.model.processes if "processes" in cfg.model else None
    return {
        "dlogx_min": ev.dlogx_min,
        "dlogx_max": ev.dlogx_max,
        "pi_tol": float(ev.pi.tol) if ev.step_control == "pi" else None,
        "cfl_guard": ev.cfl_guard,
        "n_species_unit": None if procs == "all" else 1.0,
    }


def log_step(logger, telemetry, clock_str, last, *, extra="", tol=None):
    """Emit one committed/held step's log line from the open telemetry slot, plus the pin-skip
    event. `clock_str` and `extra` (the physics suffix inserted after e/e0) are caller-formatted."""
    line = telemetry.step_line(clock_str, extra=extra)
    if last["converged"]:
        logger.info(line)
    elif last.get("rolled_back"):
        logger.warning(f"{line} -- HELD")
    else:
        err = last.get("err")
        suffix = f" err={err:.2g}>tol={tol:.2g}" if (err is not None and tol is not None) else ""
        logger.info(f"{line} -- FLOOR-COMMIT{suffix}")
    if last.get("pin_skipped"):
        logger.warning("[event] pin-skip (no leverage)")


def report_floor_commits(cfg, committed, floor_commits):
    """Closing verdict on the accuracy gate (shared by best / neff): a march made mostly of
    floor-commits finished by relaxing the tolerance rather than by converging -- except where the
    nominal dlogx already sits at the pi floor and the controller has no shrink room at all."""
    if not committed or floor_commits / committed <= 0.5:
        return
    ev = cfg.evolution
    floor = pi_dlogx_floor(ev) if ev.step_control == "pi" else None
    head = (
        f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs (accepted despite err>tol)"
    )
    if floor is not None and float(ev.dlogx) <= floor * (1 + 1e-9):
        LOGGER.info(f"{head}: dlogx starts at the {floor:g} step floor, so this is expected here.")
    else:
        LOGGER.warning(f"{head}: the march completed by tolerance relaxation, not convergence.")
