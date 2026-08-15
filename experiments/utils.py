import collections
import math
import subprocess
import time
from pathlib import Path

import torch

from beans.logger import LOGGER
from beans.natgrad import NaturalGradientOptimizer
from beans.ode import (
    BDF2,
    CrankNicolson,
    ErrorNorm,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    PicardConfig,
    PIController,
)
from beans.particle import DegenerateProposalError
from experiments.base_experiment import BaseExperiment

# Yielded per committed/held march slot. held: rolled back, logx did not advance.
# floor: committed despite missing the accuracy tolerance.
StepSlot = collections.namedtuple("StepSlot", ["held", "floor"])

_TINY = torch.finfo(torch.float64).tiny  # denominator floor for the module's scalar ratios

# Winsorize a per-attempt selection-bias moment delta before summing: a diverged rejected Picard
# iterate can be O(1e80). NOTE it SATURATES rather than discards, so one such attempt still
# contributes +-_SEL_CLIP to the meter.
_SEL_CLIP = 1e3


def git_sha():
    """Short beans commit with a "-dirty" suffix when the tree has uncommitted changes, "unknown"
    outside a git tree. Provenance for the paper npz meta; source.zip is the authoritative record."""
    repo = Path(__file__).resolve().parent.parent  # this repo, not the launcher's cwd
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=repo, stderr=subprocess.DEVNULL
        ).strip()[:7]
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=repo, stderr=subprocess.DEVNULL
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


SPECIES_KEYS = ("is_boson", "mass", "mass0", "dofs", "temperature")


def apply_species_spec(module_cfg, spec, **overrides):
    """Copy the physical species keys a model spec declares onto a particle module node, before
    init_particles instantiates it. `overrides` replace individual entries (phi4_n draws its own
    per-species temperature)."""
    values = {key: spec[key] for key in SPECIES_KEYS if key in spec}
    values.update(overrides)
    for key, value in values.items():
        module_cfg[key] = value
    return module_cfg


def run_meta(cfg, source, *, device, wall_s):
    """Provenance every beans-produced npz carries: which tree, which run, which arithmetic (see
    paper/README.md). The physics keys are the caller's."""
    return dict(
        source=source,
        beans_git_sha=git_sha(),
        exp_name=cfg.exp_name,
        run_name=Path(cfg.run_dir).name,
        run_idx=cfg.run_idx,
        seed=cfg.seed,
        dtype=str(torch.get_default_dtype()).removeprefix("torch."),
        device=str(device),
        wall_s=round(wall_s, 1),
    )


def make_scheme(cfg):
    """Integrator scheme from cfg.evolution.integrator (shared by the marching experiments).

    implicit_euler | crank_nicolson | bdf2, each a Picard fixed point per step. crank_nicolson is
    the solution-history variant: differences the last 2-3 committed snapshots, no old-time collision
    evaluation or interpolation."""
    integrator = cfg.evolution.integrator
    if integrator == "implicit_euler":
        return ImplicitEuler()
    if integrator == "crank_nicolson":
        return CrankNicolson()
    if integrator == "bdf2":
        return BDF2()
    raise NotImplementedError(f"integrator {integrator!r} not implemented")


def pi_dlogx_floor(ev):
    """The resolved pi step floor: evolution.pi.dlogx_floor, defaulting to evolution.dlogx_min."""
    return float(ev.dlogx_min if ev.pi.dlogx_floor is None else ev.pi.dlogx_floor)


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
        if scheme.n_prev_solutions:
            # variable-step zero-stability bound: BDF2 (1 history snapshot) needs w < 1+sqrt(2);
            # the solution-history CrankNicolson (2 snapshots) is tighter, exactly bounded at 1.5.
            bound = 1.5 if scheme.n_prev_solutions >= 2 else 1.0 + math.sqrt(2.0)
            if pi.rho_grow > bound:
                raise ValueError(
                    f"{type(scheme).__name__}+pi needs evolution.pi.rho_grow <= {bound:.4g} for "
                    f"zero-stability (got {pi.rho_grow})"
                )
        return PIController(
            ev.dlogx,
            tol=pi.tol,
            dlogx_floor=pi_dlogx_floor(ev),
            dlogx_max=ev.dlogx_max,
            err_floor=pi.err_floor,
            p=scheme.error_order,
            beta=pi.beta,
            kI=pi.kI,
            kP=pi.kP,
            rho_min=pi.rho_min,
            rho_grow=pi.rho_grow,
        )
    raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")


def build_stepper(
    cfg, particles, bath, optimizer, scheme, *, condition0, telemetry, ip=None, condition_prior=None
):
    """ODEStepper wired from cfg (shared by phi4 / phi4_n / best / neff). The embedded-error acceptance gate
    (err, the blow-up + accuracy guard) needs the CN local-error estimate, so tol is passed only when
    step_control=pi; other modes accept on the exit flag alone (no embedded estimate available). The
    error-norm scale (atol/rtol/c_mc) also drives the reported fres metric, so it is read for all modes.
    `telemetry` is the experiment's per-march Telemetry collector (always on). `condition_prior`
    gives each outer sample its own control point; None -> a single-control-point march at
    condition0."""
    if not isinstance(optimizer, NaturalGradientOptimizer):
        raise ValueError(
            f"the march needs training.mode=natgrad: ODEStepper drives the optimizer through "
            f"step_batch(apply=...)/relinearize/snapshot/restore, which "
            f"{type(optimizer).__name__} does not have. training.mode=gd is pretrain/detbal-only."
        )
    c = cfg.collision
    ev = cfg.evolution
    en = ev.error_norm
    if c.madnis.enabled and not cfg.use_float64:
        # madspace allocates the flow's global_params in float64 whatever the torch default dtype,
        # so a float32 v raises inside the mirror/flow on the first draw
        raise ValueError(
            "collision.madnis.enabled=true needs use_float64=true (madspace keeps the flow "
            "parameters in float64 regardless of the torch default dtype)"
        )
    gated = ev.step_control == "pi"
    tol = ev.pi.tol if gated else None
    return ODEStepper(
        particles,
        bath,
        optimizer,
        scheme,
        condition0=condition0,
        batchsize=cfg.training.batchsize,
        nsamples=c.nsamples,
        accumulate_nsamples=c.accumulate_nsamples,
        picard=PicardConfig(
            max_iters=cfg.picard.max_iters,
            min_iters=cfg.picard.min_iters,
            fixed_iters=cfg.picard.fixed_iters,
            chi2_acc=cfg.picard.chi2_acc,
            eta_plateau=cfg.picard.eta_plateau,
            plateau_patience=cfg.picard.plateau_patience,
            inner_tol=cfg.picard.inner_tol,
            res_acc=cfg.picard.res_acc,
            conv_patience=cfg.picard.conv_patience,
            div_factor=cfg.picard.div_factor,
            div_fres=cfg.picard.div_fres,
            use_patankar=cfg.picard.use_patankar,
        ),
        error_norm=ErrorNorm(
            atol=en.atol,
            rtol=en.rtol,
            c_mc=en.c_mc,
            noisefree_atol=en.noisefree_atol,
            noisefree_rtol=en.noisefree_rtol,
        ),
        weight_rel_floor=c.weight_rel_floor,
        pins=dict(  # beans.natgrad.pins.Pins' keyword-only knobs
            number=cfg.training.pin_number,
            energy=cfg.training.pin_energy,
            iters=cfg.training.pin_iters,
            tol=cfg.training.pin_tol,
            cfl=cfg.training.pin_cfl,
            rcond=cfg.training.pin_rcond,
            on_exit=cfg.picard.pin_on_exit,
        ),
        condition_prior=condition_prior,
        stratified=cfg.training.stratified,
        tol=tol,
        cfl_guard=ev.cfl_guard,
        telemetry=telemetry,
        ip=ip,
    )


def _plateaued(history, patience, tol, window=25):
    """Moving-average plateau test on a noisy per-iteration curve: True once the `window`-wide mean
    has improved by less than `tol` (relative) over the last `patience` iterations."""
    if len(history) < patience + window:
        return False
    mean = lambda h: sum(h) / len(h)  # noqa: E731
    now, before = mean(history[-window:]), mean(history[-patience - window : -patience])
    return abs(before - now) <= tol * max(abs(before), _TINY)


@torch.no_grad()
def _madnis_collision_std(bath, stepper, ys, nsamples):
    """Mean per-outer-point MC std of the collision term at fixed y1 -- the flow's variance meter.
    get_collision_breakdown keeps this diagnostic draw out of the trainer's stash itself."""
    out = []
    for j, y in enumerate(ys):
        if not bath.process_list_by_particle.get(stepper.ips[j]):
            # no own-leg collision processes (e.g. neff's EM species): nothing to meter
            out.append(float("nan"))
            continue
        bd = bath.get_collision_breakdown(y, nsamples, ip=stepper.ips[j])
        out.append(float(bd.net_std.mean()))
    return out


def madnis_pretrain(stepper, bath, cfg, *, logx0, condition0):
    """Train the MadNIS flow against the collision integrand at the march's START state, before the
    first step. No-op unless collision.madnis.pretrain.enabled.

    Each iteration reproduces one Picard iterate's sampling exactly (ODEStepper.run_step): prepare
    every particle at the pretrain batch, draw one outer y per species, evaluate the collision (which
    arms the per-process training stashes), then take one trainer step per process. Leaves the
    particles' parameters untouched -- only the flow moves -- and run_step re-prepares everything, so
    nothing about the march setup depends on the state this leaves behind."""
    mad = cfg.collision.madnis
    if not (mad.enabled and mad.pretrain.enabled):
        return None
    pre = mad.pretrain
    device = condition0.device
    particles = [*stepper.particles, *stepper._extra_particles]
    batchsize = int(pre.batchsize)
    condition_ref = condition0.expand(
        batchsize, -1
    )  # fixed reference batch: the std meters must be comparable

    def prepare(condition):
        for p in particles:
            p.set_logx(logx0)
            p.prepare(condition)

    # prepare BEFORE the first flow touch: the flow's condition width is read off the particles'
    # control points at build time (beans/madnis.py)
    prepare(condition_ref)
    trainers = bath.madnis.trainers(device)
    if not trainers:
        raise ValueError(
            "collision.madnis.pretrain.enabled=true needs a flow trainer: set "
            "collision.madnis.training.enabled=true, and check the bath actually builds collision "
            "processes"
        )
    saved_fractions = [t.train_fraction for t in trainers]
    if pre.train_fraction is not None:
        for t in trainers:
            t.train_fraction = pre.train_fraction

    ys_fixed = [stepper._draw_outer(p, 1).reshape(-1).detach() for p in stepper.particles]
    std_before = _madnis_collision_std(bath, stepper, ys_fixed, int(pre.nsamples))

    curves = collections.defaultdict(list)  # metric -> per-iteration mean over terms
    # the variance loss reports loss_pre == 1 identically (the c-resampled minibatch is a
    # zero-variance estimator of its own loss), so the plateau must watch the pool concentration
    plateau_key = "ess" if trainers[0].loss_name == "variance" else "loss_pre"
    history = collections.defaultdict(list)  # process -> plateau_key trajectory (plateau rule)
    t0 = time.time()
    used = 0
    try:
        for used in range(1, int(pre.iterations) + 1):
            # this iteration's control points: condition0 without a prior, a fresh draw with one
            # (the march resamples per step too, and the flow is conditioned on condition)
            prepare(stepper._condition(batchsize))
            for j, p in enumerate(stepper.particles):
                y = stepper._draw_outer(p, 1).reshape(-1).detach()
                bath.get_collision_step_term(y, int(pre.nsamples), ip=stepper.ips[j])
            diags = bath.madnis.training_step()
            live = [d for d in diags.values() if d is not None]
            if not live:
                continue
            for key in ("loss_pre", "ess"):
                vals = [d[key] for d in live if d.get(key) is not None]
                curves[key].append(sum(vals) / len(vals) if vals else float("nan"))
            for name, d in diags.items():
                if d is not None:
                    history[name].append(d[plateau_key])
            if used % 25 == 0:
                LOGGER.info(
                    f"  madnis pretrain it {used}/{pre.iterations}: "
                    f"loss_pre={curves['loss_pre'][-1]:.4g} ess={curves['ess'][-1]:.3f} "
                    f"({time.time() - t0:.0f}s)"
                )
            if history and all(
                _plateaued(h, int(pre.plateau_patience), float(pre.plateau_tol))
                for h in history.values()
            ):
                LOGGER.info(f"  madnis pretrain plateaued after {used} iterations")
                break
    finally:
        for t, f in zip(trainers, saved_fractions, strict=True):
            t.train_fraction = f

    prepare(condition_ref)
    std_after = _madnis_collision_std(bath, stepper, ys_fixed, int(pre.nsamples))
    ratios = [a / b if b > 0 else float("nan") for a, b in zip(std_after, std_before, strict=True)]
    # a noise-free species (std at the eps floor) reads nan; it carries no variance to gate on
    finite = [r for r in ratios if math.isfinite(r)]
    worst = max(finite) if finite else 0.0
    for name, h in history.items():
        LOGGER.info(f"  madnis pretrain {name}: {plateau_key} {h[0]:.4g} -> {h[-1]:.4g}")
    LOGGER.info(
        f"MadNIS pretrain: {used} iterations, std_ratio={[f'{r:.3f}' for r in ratios]}, "
        f"{time.time() - t0:.0f}s"
    )
    if not (worst <= float(pre.warn_ratio)):
        # "pre-pretrain", not "identity": on a warm start std_before uses the LOADED flow
        LOGGER.warning(
            f"MadNIS pretrain left the collision std at {worst:.3f}x its pre-pretrain value "
            f"(warn_ratio={pre.warn_ratio}) -- the flow is not paying for itself here"
        )
    for key, vals in curves.items():  # own-axis curves -> aux/ in the run's telemetry.npz
        stepper.tel.set_aux(f"madnis_pretrain_{key}", vals)
    stepper.tel.set_aux("madnis_pretrain_std_ratio", ratios)
    stepper.tel.set_aux("madnis_pretrain_wall", [time.time() - t0])  # cost meter, scriptable
    return dict(iterations=used, std_ratio=ratios, curves=dict(curves))


def reinit_pretrain_particles(exp, attempt):
    """Redraw exp.particles' generator_params for pretrain-gate retry `attempt` (>=1), the bad-seed
    rescue behind pretrain.reinit_on_retry. Deterministic sub-seed per (rank, attempt, particle
    index); in-place, so the natgrad optimizer's captured Parameter identity survives. Particles
    without a reinit-able generator (MLP heads, EquilibriumParticle/EMParticle) are skipped.

    Rank-independent by design: train() broadcasts the master's parameters to every worker, so a
    per-rank sub-seed would be redrawn and thrown away."""
    base_seed = exp.cfg.seed if exp.cfg.seed is not None else 0
    for ip, particle in enumerate(exp.particles):
        sub_seed = int(base_seed) + 10_000 * attempt + 97 * ip
        try:
            particle.reinit_generator_params(sub_seed)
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
    for extra pre-retrain setup. `evaluate` must be deterministic across ranks (same retry count) in
    distributed mode."""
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
                f"(gate retry {attempt + 1}/{retries}, fresh early-stopping window and lr schedule)"
            )
            # fresh lr schedule too: the first attempt has already annealed it to its floor
            exp._init_scheduler(reset=True)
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


def run_march(stepper, controller, trajectory, ev, *, logx0, logx_max, condition0, telemetry=None):
    """Shared x-march loop (phi4 / phi4_n / best / neff): the step loop, reject-and-retry with
    rollback, the multistep solution-history carries (BDF2, CrankNicolson), and rejected-attempt
    selection-bias accounting. Yields (logx_new, dlogx, result, StepSlot) per COMMITTED-OR-HELD step;
    the caller does its own bookkeeping/logging. A held step does not advance logx -- it is retried
    in place with a fresh draw, stopping gracefully after `max_holds` consecutive holds, and a
    stall-flagged attempt gets at most 1 resample.

    Two retry actions, never both for the same attempt: shrink (pi-only, mutates dlogx permanently
    via controller.on_reject) and resample (same dlogx, fresh draw, no on_reject call; used by fixed
    control or by pi at dlogx_floor). Both draw from the shared `max_retries` pool.

    Records this slot's F/E-axis telemetry into the open slot the stepper began: retry counts, held
    flag, wall-clock, and the selection-bias moment shift summed over RESAMPLED attempts. The A/C
    outcome + end_step are the caller's job.
    """
    retry_pi = ev.step_control == "pi"
    max_retries = int(ev.max_retries)
    max_holds = int(ev.max_holds)

    # 2-deep solution-history carry (g_{n-1}, g_{n-2}) + matching step sizes; None entries mean the
    # scheme self-starts one rung lower (implicit Euler -> BDF2 -> CrankNicolson).
    old_solution, old_solution2 = None, None
    dlogx_prev, dlogx_prev2 = None, None
    logx, last = logx0, None
    holds = 0  # consecutive held slots at the same logx
    no_err_logged = False  # one-shot: the self-start rungs return err=None
    # relative epsilon: an absolute one is below the float64 spacing at best's t_max ~ 2e4
    end_eps = 1e-9 * max(abs(logx_max), abs(logx0), 1.0)
    while logx < logx_max - end_eps:
        slot_t0 = time.monotonic()
        dlogx = min(controller.next_dlogx(last), logx_max - logx)  # clip to the remaining interval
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
                # Roll back first: run_step may already have written theta, and it opened a
                # telemetry slot that no one will end. Discard that scratch rather than commit it --
                # end_step's clock is the CALLER's (every stepping caller passes exp(logx)), so
                # committing a raw logx here would put a negative point on a log clock axis.
                trajectory.restore_nearest(logx, condition0)
                if telemetry is not None:
                    telemetry.begin_step()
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
            at_floor = retry_pi and dlogx <= controller.dlogx_floor * (1 + 1e-9)
            action = "resample" if (not retry_pi or at_floor) else "shrink"
            if reason == "err" and at_floor:
                # the accuracy gate rejected at the step floor: shrinking is impossible and the only
                # other action, a resample, redraws MC noise -- while a floor-locked err is
                # curvature-dominated and does not move with the draw. The slot floor-commits
                # either way, so retrying only pays for the Picard solves again.
                break
            used, budget = shrink_used + resample_used, max_retries
            if action == "resample" and last["flag"] == "stall":
                # a stall is Picard non-contraction, not a bad draw; resampling never rescues it, so
                # cap the RESAMPLES (not the shared retry count -- a slot that already shrank once
                # would otherwise get none at all)
                used, budget = resample_used, 1
            if used >= budget:
                break
            # only a RESAMPLE is a like-for-like draw contrast: a shrink re-runs at a different
            # dlogx, so folding it in would price a step-size change as selection bias
            inj = last.get("telemetry_inj")
            if inj is not None and action == "resample":
                rejected_tel.append(inj)  # (inj_n, inj_n_se, inj_E, inj_E_se)
            trajectory.restore_nearest(logx, condition0)  # roll back to logx_minus, retry
            if action == "shrink":
                # shrink what is IN USE, not just the controller's own dlogx: on the final partial
                # step the latter is already larger than the remaining interval, so clipping its
                # return alone would re-run the identical step and burn a retry
                shrink = float(ev.shrink)
                dlogx = min(controller.on_reject(shrink=shrink), dlogx * shrink, logx_max - logx)
                shrink_used += 1
                LOGGER.info(
                    f"  RETRY {shrink_used + resample_used}/{max_retries} shrink "
                    f"[{last['flag']}/{reason}] "
                    f"dt->{dlogx:.3g}"
                )
            else:
                resample_used += 1
                LOGGER.info(
                    f"  RETRY {shrink_used + resample_used}/{max_retries} resample "
                    f"[{last['flag']}/{reason}]"
                )
        # An exhausted retry budget still commits a usable Picard iterate (healthy/noop within the cfl
        # guard), even if it missed the err tol (floor-commit); an unusable one (stall/cap, or cfl
        # beyond guard) rolls back and holds, to be retried in place up to max_holds times.
        # The stepper owns the cfl policy and stamps reason="cfl", so read that rather than
        # re-thresholding ev.cfl_guard here.
        rolled_back = last["flag"] in ("stall", "cap") or last.get("reason") == "cfl"
        if rolled_back:
            # terminal attempt never got applied either -- one more rejected attempt, replacement =
            # null move. Only counted when the slot actually resampled (see above).
            inj = last.get("telemetry_inj")
            if inj is not None and rejected_tel:
                rejected_tel.append(inj)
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

        # Selection-bias (axis E): the per-step signed moment shift injected by reject-and-resample,
        # summed over the slot's resampled attempts. Replacement = the committed attempt's own
        # applied increment (commit case) or a null move (held case).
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

        # held: the slot rolled back and did not advance. floor: committed despite missing the
        # accuracy tolerance.
        slot = StepSlot(
            held=rolled_back,
            floor=int((not last["converged"]) and (not rolled_back)),
        )
        if retry_pi and not rolled_back and last.get("err") is None and not no_err_logged:
            no_err_logged = True
            LOGGER.info(
                "[event] committed with no embedded error estimate (multistep self-start rung); "
                "the accuracy gate is inactive until the solution history fills"
            )
        if telemetry is not None:  # record the slot's F/E-axis telemetry into the open slot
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
