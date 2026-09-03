"""The shared x-march loop (run_march) and its per-slot logging/reporting, shared by
phi4 / phi4_n / best / neff."""

import collections
import time

from beans.logger import LOGGER
from beans.particle import DegenerateProposalError
from experiments.stepper_factory import pi_dlogx_floor

# Yielded per committed/held march slot. held: rolled back, logx did not advance.
# floor: committed despite missing the accuracy tolerance.
StepSlot = collections.namedtuple("StepSlot", ["held", "floor"])

# Winsorizes a per-attempt selection-bias moment delta: a diverged rejected Picard iterate can be
# O(1e80). It SATURATES rather than discards, so one such attempt still contributes +-this.
_SEL_CLIP = 1e3


def _selection_bias(rejected, replacement):
    """Signed (number, energy) moment shift injected by reject-and-resample: every discarded
    attempt's telemetry_inj against the one that replaced it. `replacement` is None on a held slot,
    whose replacement is a null move."""
    repl_n, repl_E = replacement if replacement is not None else (0.0, 0.0)
    clip = lambda v: max(-_SEL_CLIP, min(_SEL_CLIP, v))  # noqa: E731
    return (
        sum((clip(inj[0] - repl_n) for inj in rejected), 0.0),
        sum((clip(inj[1] - repl_E) for inj in rejected), 0.0),
    )


def _stop_incomplete(what, *, detail="", hint=""):
    """Mark a march that ended early; the caller returns so the partial trajectory is saved."""
    LOGGER.warning(
        f"MARCH INCOMPLETE: {what}{detail}; stopping and saving the partial trajectory.{hint}"
    )
    LOGGER.info(f"[event] march incomplete ({what}) hit=1")


def run_march(stepper, controller, trajectory, ev, *, logx0, logx_max, condition0, telemetry):
    """Shared x-march loop (phi4 / phi4_n / best / neff), yielding (logx_new, dlogx, result,
    StepSlot) per committed-or-held slot; the caller does its own bookkeeping and logging. A held
    slot does not advance logx -- it is retried in place, stopping gracefully after `max_holds`
    consecutive holds.

    Two retry actions, never both for the same attempt: shrink (pi only, mutates dlogx permanently
    via controller.on_reject) and resample (same dlogx, fresh draw; used by fixed control or by pi
    at dlogx_floor). Both draw from the shared `max_retries` pool, except a stall-flagged attempt,
    which gets at most 1 resample.

    Records the slot's F/E-axis telemetry into the open slot the stepper began; the A/C outcome and
    end_step are the caller's job.
    """
    retry_pi = ev.step_control == "pi"
    max_retries = int(ev.max_retries)
    max_holds = int(ev.max_holds)
    shrink_factor = float(ev.shrink)

    # 2-deep solution-history carry (g_{n-1}, g_{n-2}) + matching step sizes; None entries mean the
    # scheme self-starts one rung lower (implicit Euler -> BDF2 -> CrankNicolson).
    old_solution, old_solution2 = None, None
    dlogx_prev, dlogx_prev2 = None, None
    logx, last = logx0, None
    holds = 0  # consecutive held slots at the same logx
    # relative epsilon: an absolute one is below the float64 spacing at best's t_max ~ 2e4
    end_eps = 1e-9 * max(abs(logx_max), abs(logx0), 1.0)
    while logx < logx_max - end_eps:
        slot_t0 = time.monotonic()
        # clip to the largest step allowed FROM here (which stops at a ceiling change rather than
        # crossing it uncapped) and to the remaining interval
        dlogx = min(
            controller.next_dlogx(last, logx), controller.step_ceiling(logx), logx_max - logx
        )
        shrink_used = resample_used = 0
        rejected = []  # telemetry_inj of every discarded attempt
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
                # Resampling cannot recover a collapsed proposal. Roll back and open a replacement
                # telemetry slot: run_step may already have written theta and left its own slot
                # unended, and end_step's clock is the CALLER's exp(logx), so committing that
                # scratch would put a spurious point on a log clock axis.
                trajectory.restore_nearest(logx, condition0)
                telemetry.begin_step()
                _stop_incomplete(f"degenerate proposal at logx={logx:.4f}", detail=f" ({e})")
                return
            if last["converged"]:
                break
            reason = last.get("reason")
            at_floor = retry_pi and dlogx <= controller.dlogx_floor * (1 + 1e-9)
            action = "resample" if (not retry_pi or at_floor) else "shrink"
            if reason == "err" and at_floor:
                # a floor-locked err is curvature-dominated: shrinking is impossible and a resample
                # only redraws MC noise, so floor-commit rather than pay for the Picard solves again
                break
            used, budget = shrink_used + resample_used, max_retries
            if action == "resample" and last["flag"] == "stall":
                # a stall is Picard non-contraction, not a bad draw; cap the RESAMPLES rather than
                # the shared retry count, so a slot that already shrank once still gets one
                used, budget = resample_used, 1
            if used >= budget:
                break
            # only a RESAMPLE is a like-for-like draw contrast: a shrink re-runs at a different
            # dlogx, so folding it in would price a step-size change as selection bias
            inj = last.get("telemetry_inj")
            if inj is not None and action == "resample":
                rejected.append(inj)
            trajectory.restore_nearest(logx, condition0)  # roll back to logx_minus, retry
            if action == "shrink":
                # shrink what is IN USE, not just the controller's own dlogx: on the final partial
                # step the latter is already larger than the remaining interval, so clipping its
                # return alone would re-run the identical step and burn a retry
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
                f"[{last['flag']}/{reason}]" + (f" dt->{dlogx:.3g}" if action == "shrink" else "")
            )
        # An exhausted retry budget still commits a usable Picard iterate (healthy/noop within the
        # cfl guard) even if it missed the err tol (floor-commit); an unusable one rolls back and
        # holds, to be retried in place. The stepper owns the cfl policy and stamps reason="cfl".
        rolled_back = not last["usable"] or last.get("reason") == "cfl"
        if rolled_back:
            # the terminal attempt never got applied either -- one more rejected attempt, counted
            # only when the slot actually resampled (see above)
            inj = last.get("telemetry_inj")
            if inj is not None and rejected:
                rejected.append(inj)
            trajectory.restore_nearest(logx, condition0)
        else:
            trajectory.snapshot(logx_new)
            # the inner-MC budget split follows the COMMITTED sigma: fold this step's per-process
            # variances in here, so every iterate and every retry of the NEXT step draws one frozen
            # allocation (Bath._allocation_counts). A rolled-back attempt is simply overwritten.
            stepper.bath.commit_allocation()
            # refresh the history carry only from a usable iterate: this step's g_n becomes the
            # next step's g_{n-1}, and the previous g_{n-1} shifts down to g_{n-2}.
            if last.get("solution_carry") is not None:
                old_solution2 = old_solution
                old_solution = last["solution_carry"]
        last["rolled_back"] = rolled_back  # let the caller log commit-at-floor vs held distinctly

        sel_n, sel_E = _selection_bias(rejected, None if rolled_back else last.get("telemetry_inj"))
        slot = StepSlot(held=rolled_back, floor=int(not last["converged"] and not rolled_back))
        telemetry.rec("n_retry_shrink", shrink_used)
        telemetry.rec("n_retry_resample", resample_used)
        telemetry.rec("held", rolled_back)
        telemetry.rec("select_bias_n", sel_n)
        telemetry.rec("select_bias_E", sel_E)
        telemetry.rec("wall_dt", time.monotonic() - slot_t0)
        yield logx_new, logx_new - logx, last, slot
        if rolled_back:
            holds += 1
            if holds > max_holds:
                _stop_incomplete(
                    f"stuck at logx={logx:.4f}",
                    detail=(
                        f" ({holds} consecutive held slots, last flag={last['flag']}/"
                        f"{last.get('reason')}, dlogx={logx_new - logx:.3g})"
                    ),
                    hint=" Raise evolution.max_holds to keep retrying in place.",
                )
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
    # per-species number survives only without a species-changing channel: "all" moves it between
    # species by (i,i)<->(j,j), so the unit guide line would assert a conservation law the run lacks
    procs = cfg.model.processes if "processes" in cfg.model else None
    return {
        "dlogx_min": ev.dlogx_min,
        "dlogx_max": ev.dlogx_max,
        "pi_tol": float(ev.pi.tol) if ev.step_control == "pi" else None,
        "cfl_guard": ev.cfl_guard,
        "n_species_unit": None if procs == "all" else 1.0,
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
    step logs `-- HELD` at WARNING; a floor-commit (accepted despite missing the pi err tol) logs
    `-- FLOOR-COMMIT` at INFO. The [flag/reason] bracket comes from step_line, on every line. Also
    emits the species-0 pin-skip event."""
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
        logger.warning("[event] pin-skip species=0 (no leverage)")


def report_floor_commits(cfg, committed, floor_commits):
    """Closing verdict on the accuracy gate (shared by best / neff). A march made mostly of
    floor-commits finished by relaxing the tolerance rather than by converging -- EXCEPT when the
    nominal dlogx already sits at the pi floor. There the controller has no shrink room at all, so
    run_march's futility break is the designed steady state and the rate carries no accuracy
    information; neff_iia is that case, and its step size is converged against a halved one
    independently of err/tol."""
    if not committed or floor_commits / committed <= 0.5:
        return
    ev = cfg.evolution
    at_floor = False
    if ev.step_control == "pi":
        floor = pi_dlogx_floor(ev)
        at_floor = float(ev.dlogx) <= floor * (1 + 1e-9)
    head = (
        f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs (accepted despite err>tol)"
    )
    if at_floor:
        LOGGER.info(
            f"{head}: dlogx starts at the {floor:g} step floor, so the controller has no "
            "shrink room -- expected for this config, not a tolerance relaxation."
        )
    else:
        LOGGER.warning(
            f"{head}: the march completed by tolerance relaxation, not convergence -- treat "
            "per-species accuracy with care."
        )
