"""The stepper's pin channel: moment targets, refusals, conditioning, and which exits run it."""

import pytest
import torch

from beans.condition import ConditionPrior, LinearAxis
from beans.mlp import MLP
from beans.natgrad import GramEighSolver, NaiveEighSolver

from ...conftest import direct_particle, mlp_particle
from .conftest import (
    PIN_KNOBS,
    BathDouble,
    ConstBath,
    ConstParticle,
    LinearBath,
    Step,
    iterate,
    make_stepper,
)

NS = 64
Y = torch.linspace(0.05, 6.0, NS)


def eta_particle(Ns=NS, is_boson=True):
    """A prepared massive direct-head particle with the eta channel live and pins supported."""
    torch.manual_seed(0)
    p = direct_particle(mass=2.0, is_boson=is_boson, n_dist=5)
    condition_s = torch.zeros(Ns, 0)
    p.prepare(condition_s)
    return p, condition_s


def run_pin_solve(s, condition_s, y, target):
    """The production sequence minus the shape step: build the batch, bind it, run the pin solve."""
    p = s.particles[0]
    w, g, q, *_ = s._gn_inputs(p, condition_s, y, target)
    itr = iterate(ys=[y], g_targets=[target], weights=[w], qs=[q], gs=[g.reshape(-1)])
    s.optimizer.step_batch(s._pin_batch(condition_s, itr), apply=False)
    s.pins.solve(condition_s, [y], [q])


def moments(p, condition_s, q, E):
    """The importance-sampled number and mean energy at the particle's current theta."""
    g = p.fit_quantity(condition_s, Y).reshape(-1).detach()
    n = float((g / q).sum())
    return n, float((E * g / q).sum()) / n


@pytest.mark.parametrize("is_boson", [True, False])
def test_pin_number_and_energy_each_pin_their_moment(is_boson):
    """A single active row pins exactly its own moment and leaves the other free."""
    p0, condition_s = eta_particle(is_boson=is_boson)
    E = p0.get_energy(Y).reshape(-1).detach()
    q = p0.outer_log_prob(Y).reshape(-1).exp().detach()
    target = p0.fit_quantity(condition_s, Y).reshape(-1).detach()
    target = target * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape: moments differ
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t

    def solve(number, energy):
        p, rs = eta_particle(is_boson=is_boson)
        s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=number, energy=energy))
        run_pin_solve(s, rs, Y, target)
        return moments(p, rs, q, E)

    n_num, ebar_num = solve(number=True, energy=False)
    n_tmp, ebar_tmp = solve(number=False, energy=True)
    assert n_num == pytest.approx(n_t, rel=PIN_KNOBS["tol"])
    assert ebar_tmp == pytest.approx(ebar_t, rel=PIN_KNOBS["tol"])
    assert abs(ebar_num / ebar_t - 1) > 1e-3
    assert abs(n_tmp / n_t - 1) > 1e-3


@pytest.mark.parametrize(
    ("scale", "rcond", "refusal"),
    [
        (None, 1e-6, "iterations"),  # f_target = 1.5 above the Pauli ceiling: never reached
        (1.3, 1e100, "rank"),  # rcond past the Gram's spectrum: no leverage
    ],
)
def test_unmet_pin_reports_its_refusal_and_residual(scale, rcond, refusal):
    """An unmet pin reports its refusal and where it stalled; with no leverage theta is
    bit-identical, else the last good iterate is nearer the target than the start."""
    p, rs = eta_particle(is_boson=False)
    theta0 = p.net.generator_params.detach().clone()
    g0 = p.fit_quantity(rs, Y).reshape(-1).detach()
    target = 1.5 * Y**2 if scale is None else scale * g0
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False, rcond=rcond))
    run_pin_solve(s, rs, Y, target)
    total = s.pins.total[0]
    assert total.refusal == refusal
    assert total.res > s.pins.tol
    if refusal == "rank":
        torch.testing.assert_close(p.net.generator_params.detach(), theta0, rtol=0, atol=0)
    else:
        g = p.fit_quantity(rs, Y).reshape(-1).detach()
        assert (target - g).abs().sum() < (target - g0).abs().sum()


@pytest.mark.parametrize("cfl", [0.3, 0.03])
def test_a_cfl_capped_pin_move_reaches_its_target(cfl):
    """Moves capped below half a Newton step cut the residual by less than half, yet converge."""
    p, rs = eta_particle(is_boson=False)
    q = p.outer_log_prob(Y).reshape(-1).exp().detach()
    E = p.get_energy(Y).reshape(-1).detach()
    target = 2.0 * p.fit_quantity(rs, Y).reshape(-1).detach()
    pins = dict(number=True, energy=False, cfl=cfl, iters=40)
    s = make_stepper(p, ConstBath(const=0.0), pins=pins)
    run_pin_solve(s, rs, Y, target)
    assert s.pins.total[0].refusal is None
    assert moments(p, rs, q, E)[0] == pytest.approx(float((target / q).sum()), rel=1e-8)


def test_pin_channel_works_with_mlp_head():
    """The rank-k pin solve reaches both moments for an MLP-predicted mixture."""
    torch.manual_seed(0)

    def net(in_channels, out_channels):
        return MLP(in_channels, out_channels, hidden_channels=16, hidden_layers=2)

    p = mlp_particle(mass=2.0, n_dist=5, net=net)
    rs = torch.zeros(NS, 1)
    p.prepare(rs)
    q = p.outer_log_prob(Y).reshape(-1).exp().detach()
    E = p.get_energy(Y).reshape(-1).detach()
    g0 = p.fit_quantity(rs, Y).reshape(-1).detach()
    target = g0 * (1.02 + 0.01 * torch.tanh(E - E.mean()))
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t

    s = make_stepper(
        p,
        ConstBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),  # Np >> Ns: the MLP-head regime
        condition0=torch.zeros(1, 1),
    )
    run_pin_solve(s, rs, Y, target)
    n, ebar = moments(p, rs, q, E)
    assert n == pytest.approx(n_t, rel=1e-8)
    assert ebar == pytest.approx(ebar_t, rel=1e-8)
    assert s.pins.total[0].refusal is None


def test_solve_motion_recorded_when_pin_off():
    """With both pins off, solve_mot still carries the unconstrained solve's moment motion."""
    torch.manual_seed(0)
    p, rs = eta_particle()
    # small std keeps the residual above the MC floor, so the step really iterates
    s = make_stepper(
        p, ConstBath(const=0.3, std=1e-2), batchsize=NS, pins=dict(number=False, energy=False)
    )
    p.set_logx(0.0)
    p.prepare(rs)
    s.run_step(0.0, 0.05)
    stats = s.pins.stats()
    assert stats["pin_n"] == [0.0] and stats["pin_E"] == [0.0]
    assert abs(stats["solve_mot_n"][0]) > 1e-6 and abs(stats["solve_mot_E"][0]) > 1e-6
    assert s.pins.total[0].refusal is None


def test_noop_exit_runs_the_pin_channel():
    """A noop exit takes no shape step but still solves the moments and transports the drift."""
    p, rs = eta_particle(Ns=8)
    s = make_stepper(p, ConstBath(const=0.02, std=50.0))
    p.set_logx(0.0)
    p.prepare(rs)
    n_old = float(p.get_number_density().mean())
    res = s.run_step(0.0, 0.05)
    assert res["flag"] == "noop" and res["converged"] and res["iters"] == 1
    assert abs(float(p.get_number_density().mean()) / n_old - 1.0) > 1e-6
    assert abs(s.pins.total[0].pin_n) > 1e-6 and s.pins.total[0].refusal is None


def test_rejected_exit_does_not_run_the_pin_channel():
    """The stalled exit iterate neither steps nor pins, and a species without pins stays at zero."""
    toy = ConstParticle(0.7)
    eta_p, _ = eta_particle(Ns=8)
    particles = [toy, eta_p]  # species 1 is pin-capable; the stall comes from 0
    s = make_stepper(particles, LinearBath([toy, toy], lam=40), picard=dict(max_iters=10))
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))
    solves = []
    solve = s.pins.solve
    s.pins.solve = lambda *args: (solves.append(1), solve(*args))

    res = s.run_step(0.0, 0.1)
    assert res["flag"] == "stall" and not res["converged"]
    assert len(solves) == res["iters"] - 1
    assert s.pins.total[0].solve_mot_n == 0.0 and s.pins.total[0].pin_n == 0.0


def test_a_loose_pin_tol_leaves_the_moments_off_target_at_that_tol():
    """A loose pin tol exits at its own residual, decades short of a converged pin."""
    p, rs = eta_particle(is_boson=False)
    q = p.outer_log_prob(Y).reshape(-1).exp().detach()
    target = 1.3 * p.fit_quantity(rs, Y).reshape(-1).detach()
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False, tol=1e-3))
    run_pin_solve(s, rs, Y, target)
    g = p.fit_quantity(rs, Y).reshape(-1).detach()
    off = abs(float((g / q).sum()) / float((target / q).sum()) - 1.0)
    assert 1e-9 < off <= 1e-3


@pytest.mark.parametrize(
    ("solver_cls", "diag_shift"),
    [(NaiveEighSolver, 1e-8), (GramEighSolver, 1e-8), (GramEighSolver, 1e-2)],
)
def test_pinned_moments_land_on_target_at_any_conditioning(solver_cls, diag_shift):
    """The shape step plus the pin solve reach a reachable target at any solver conditioning."""
    p0, rs = eta_particle(is_boson=False)
    q = p0.outer_log_prob(Y).reshape(-1).exp().detach()
    E = p0.get_energy(Y).reshape(-1).detach()

    p_ref, _ = eta_particle(is_boson=False)  # same seed, same start
    mixture = p_ref.generator.mixture
    with torch.no_grad():  # a reachable distortion: sharper rates, shifted norm
        gp = p_ref.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], mixture.n_dist, mixture.CHANNELS).clone()
        raw[..., 1] += 0.3
        gp.copy_(mixture.shift_log_norm(raw.reshape(gp.shape), 0.2))
    p_ref.prepare(rs)
    t = p_ref.fit_quantity(rs, Y).reshape(-1).detach()
    n_t = float((t / q).sum())
    ebar_t = float((E * t / q).sum()) / n_t

    p, _ = eta_particle(is_boson=False)
    s = make_stepper(p, ConstBath(const=0.0), solver=solver_cls(rcond=1e-12, diag_shift=diag_shift))
    run_pin_solve(s, rs, Y, t)
    n, ebar = moments(p, rs, q, E)
    assert s.pins.total[0].refusal is None
    # the loop stops at max|r| <= pin_tol, so the achieved moments track that knob
    assert n == pytest.approx(n_t, rel=s.pins.tol)
    assert ebar == pytest.approx(ebar_t, rel=s.pins.tol)
    assert abs(s.pins.total[0].pin_n) > 1e-6 and abs(s.pins.total[0].pin_E) > 1e-6


class TiltBath(BathDouble):
    """A y-tilted decay, so number and mean energy both move."""

    def __init__(self, particle):
        self.particle = particle

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        g = self.particle.fit_quantity(self.particle.condition, y).detach()
        return Step(step_term=-g * (3.0 + torch.tanh(y - 2.0)) / 6.0, std=1e-2 * g)


def test_a_pinned_conditional_step_is_invariant_under_the_row_masses():
    """Rows 8 decades apart in mass step to the same theta as equal rows."""

    def step(decades):
        torch.manual_seed(0)
        p = mlp_particle(mass=1.0, n_dist=6)
        forward = p.forward  # the row masses sit outside theta
        p.forward = lambda c, y, *consts: forward(c, y, *consts) * 10.0 ** (decades * c[0])
        stepper = make_stepper(
            p,
            TiltBath(p),
            condition0=torch.zeros(1, 1),
            condition_prior=ConditionPrior(a=LinearAxis(-1.0, 1.0)),
            batchsize=NS,
            picard={"fixed_iters": 2},
        )
        p.set_logx(0.0)
        p.prepare(torch.zeros(NS, 1))
        assert stepper.run_step(0.0, 0.1)["usable"] and stepper.pins.total[0].iters > 0
        return torch.cat([t.detach().reshape(-1) for t in p.parameters()])

    torch.testing.assert_close(step(4.0), step(0.0), rtol=0, atol=1e-5)
