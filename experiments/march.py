"""The shared x-march loop, used by phi4 / phi4_n / best / neff."""

import time

from beans.ode.schemes import MAX_PREV_SOLUTIONS
from beans.particle import DegenerateProposalError
from experiments.logger import LOGGER


def _retry_action(last, *, can_shrink, shrink_used, resample_used, max_retries):
    """How to retry a failed attempt: "shrink" (pi above the floor), "resample" (same dlogx, fresh
    draw), or None to stop. Both draw on max_retries, but a stall gets at most one resample."""
    if last["converged"]:
        return None
    if last["reason"] == "err" and not can_shrink:
        # curvature-dominated: shrinking is impossible and a resample only redraws MC noise
        return None
    action = "shrink" if can_shrink else "resample"
    if action == "resample" and last["flag"] == "stall":
        return "resample" if resample_used < 1 else None
    return action if shrink_used + resample_used < max_retries else None


def run_march(
    stepper,
    controller,
    trajectory,
    ev,
    *,
    logx0,
    logx_max,
    telemetry,
    restart=False,
):
    """Yield (logx_new, dlogx, result) per committed or held slot; a held slot is retried in place,
    up to ev.max_holds in a row. restart: logx0 carries no scheme history, so the first step
    self-starts at controller.restart()."""
    retry_pi = ev.step_control == "pi"
    old_solutions, dlogx_prevs = [None] * MAX_PREV_SOLUTIONS, [None] * MAX_PREV_SOLUTIONS
    logx, last = logx0, None
    dlogx_restart = controller.restart() if restart else None
    consecutive_holds = 0
    # relative: an absolute epsilon is below the float64 spacing at best's largest t_max
    end_eps = 1e-9 * max(abs(logx_max), abs(logx0), 1.0)
    while logx < logx_max - end_eps:
        slot_t0 = time.monotonic()
        dlogx = min(
            controller.next_dlogx(last) if dlogx_restart is None else dlogx_restart,
            logx_max - logx,
        )
        dlogx_restart = None
        shrink_used = resample_used = 0
        rejected = []  # the reasons of this slot's rejected attempts
        while True:
            logx_new = min(logx + dlogx, logx_max)
            try:
                last = stepper.run_step(
                    logx,
                    logx_new,
                    old_solutions=old_solutions,
                    dlogx_prevs=dlogx_prevs,
                )
            except DegenerateProposalError as e:
                # run_step may have left its slot open; reopen it so no spurious clock point commits
                trajectory.restore_nearest(logx)
                telemetry.begin_step()
                LOGGER.warning(f"MARCH INCOMPLETE: degenerate proposal at logx={logx:.4f} ({e})")
                return
            action = _retry_action(
                last,
                can_shrink=retry_pi and dlogx > controller.dlogx_floor * (1 + 1e-9),
                shrink_used=shrink_used,
                resample_used=resample_used,
                max_retries=ev.max_retries,
            )
            if action is None:
                break
            trajectory.restore_nearest(logx)
            if action == "shrink":
                # on a final partial step the dlogx in use is below the controller's
                dlogx = min(controller.on_reject(shrink=ev.shrink), dlogx * ev.shrink)
                shrink_used += 1
            else:
                resample_used += 1
            rejected.append(last["reason"])
        dt = logx_new - logx
        # a usable iterate commits even when it missed the err tol
        held = not last["usable"] or last["reason"] == "cfl"
        last["held"] = held
        if held:
            trajectory.restore_nearest(logx)
            consecutive_holds += 1
        else:
            trajectory.snapshot(logx_new)
            # the next step's inner-MC split follows this committed sigma
            stepper.bath.commit_allocation()
            old_solutions = [last["solution_carry"], *old_solutions[:-1]]
            dlogx_prevs = [dt, *dlogx_prevs[:-1]]
            logx = logx_new
            consecutive_holds = 0

        telemetry.rec("dt", dt)
        telemetry.rec("n_retry_shrink", shrink_used)
        telemetry.rec("n_retry_resample", resample_used)
        telemetry.rec("rejected", ",".join(rejected) or None)
        telemetry.rec("held", held)
        telemetry.rec("wall_dt", time.monotonic() - slot_t0)
        yield logx_new, dt, last
        if consecutive_holds > ev.max_holds:
            LOGGER.warning(
                f"MARCH INCOMPLETE: {consecutive_holds} consecutive holds at logx={logx:.4f} "
                f"({last['flag']}/{last['reason']}, dlogx={dt:.3g}); raise evolution.max_holds"
            )
            return
