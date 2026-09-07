"""The stepper's pin channel end to end: reachable and unreachable moment targets, single vs
both rows, the MLP head, and which Picard exits run the solve."""

import pytest
import torch

from beans.mlp import MLP
from beans.natgrad import GramEighSolver
from beans.telemetry import Telemetry

from ...conftest import direct_particle
from .conftest import (
    ConstBath,
    ConstParticle,
    LinearBath,
    eta_particle,
    iterate,
    make_stepper,
    moments,
    run_pin_solve,
    sharpen_rate,
)


def test_fermion_number_pin_matches_is_number_moment():
    """The fermion number pin zeroes the IS number residual exactly, from autodiff moment gradients
    alone -- there is no analytic fugacity."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)

    def run(factor):
        p, rs = eta_particle(Ns=Ns, is_boson=False)
        q = p.outer_log_prob(y).reshape(-1).exp().detach()
        target = factor * p.fit_quantity(rs, y).reshape(-1).detach()
        s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False))
        run_pin_solve(s, rs, [y], [target])
        g = p.fit_quantity(rs, y).reshape(-1).detach()
        return float((g / q).sum()), float((target / q).sum())

    n, n_t = run(1.3)
    assert n == pytest.approx(n_t, rel=1e-9)
    n2, n_t2 = run(1.2)  # near saturation, f ~ 1
    assert n2 == pytest.approx(n_t2, rel=1e-9)


def test_fermion_energy_pin_recovers_reachable_target():
    """Both pins on a fermion reach the state (the moments) of a known reweight+fugacity, though not
    necessarily along the analytic coordinates -- the two are coupled through Pauli blocking."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rs = eta_particle(Ns=Ns, is_boson=False)
    q = p0.outer_log_prob(y).reshape(-1).exp().detach()
    E = p0.get_energy(y).reshape(-1).detach()

    p_ref, _ = eta_particle(Ns=Ns, is_boson=False)  # same seed -> same start
    sharpen_rate(p_ref, 0.3)  # a reachable distortion of the mixture
    gp = p_ref.net.generator_params
    gp.data.copy_(p_ref.generator.mixture.shift_log_norm(gp.data, 0.2))
    p_ref.prepare(rs)
    t = p_ref.fit_quantity(rs, y).reshape(-1).detach()
    n_t = float((t / q).sum())
    ebar_t = float((E * t / q).sum()) / n_t

    p, _ = eta_particle(Ns=Ns, is_boson=False)
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=True))
    run_pin_solve(s, rs, [y], [t])
    n, ebar, _ = moments(p, rs, y, q, E)
    # the loop stops at max|r| <= pin_tol, so the achieved moments track that knob
    assert n == pytest.approx(n_t, rel=s.pins.tol)
    assert ebar == pytest.approx(ebar_t, rel=s.pins.tol)
    assert abs(s.pins.diag[0].pin_n) > 1e-6 and abs(s.pins.diag[0].pin_E) > 1e-6  # both moved
    assert s.pins.diag[0].skipped == 0.0


def test_pin_rows_fermion_two_rows():
    """Both pins on yields a (Ns, 2) row block: the number row and the <E>-centered energy row."""
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = eta_particle(Ns=Ns, is_boson=False)
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=True))
    w, _, q = s._gn_inputs(p, rs, y)
    t = p.fit_quantity(rs, y).reshape(-1).detach() * 1.1
    rows = s.pins.rows(p, y, q, w, s.pins.targets(p, y, q, t))
    assert rows.shape == (Ns, 2)


def test_unreachable_target_refuses_and_flags():
    """A target above the Pauli ceiling is refused whole -- theta restored exactly and the skip
    flagged -- rather than half-applied into f->1 where J goes dead."""
    Ns = 48
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = eta_particle(Ns=Ns, is_boson=False)
    theta0 = p.net.generator_params.detach().clone()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach().clone()
    target = 1.5 * y**2  # f_target = 1.5 > 1 everywhere
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False))
    run_pin_solve(s, rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert s.pins.diag[0].skipped == 1.0  # flagged, not silent
    torch.testing.assert_close(p.net.generator_params.detach(), theta0, rtol=0, atol=0)
    torch.testing.assert_close(g, g0, rtol=0, atol=0)
    assert (g <= y**2 + 1e-9).all()  # never pushed past the Pauli ceiling


def test_pin_number_and_energy_each_pin_their_moment():
    """A single active row pins exactly its own moment and leaves the other free."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, condition_s = eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(condition_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = (
        p0.outer_log_prob(y).reshape(-1).exp().detach()
    )  # scale/reweight leave the draw density fixed
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> the moments differ
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t

    def solve(pin_number, pin_energy):
        p, rs = eta_particle(Ns=Ns)
        s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=pin_number, energy=pin_energy))
        run_pin_solve(s, rs, [y], [target])
        return moments(p, rs, y, q, E)[:2]

    n_num, ebar_num = solve(pin_number=True, pin_energy=False)
    n_tmp, ebar_tmp = solve(pin_number=False, pin_energy=True)
    assert n_num == pytest.approx(n_t, rel=1e-9)
    assert ebar_tmp == pytest.approx(ebar_t, rel=1e-9)
    assert abs(ebar_num / ebar_t - 1) > 1e-3
    assert abs(n_tmp / n_t - 1) > 1e-3


def test_pin_both_pins_number_and_energy():
    """Both rows land on two plain IS sums, n = sum(t/q) and e = sum(E t/q), each unbiased: the
    intensive <E> is a basis label, so no self-normalized ratio enters."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, condition_s = eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(condition_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = p0.outer_log_prob(y).reshape(-1).exp().detach()  # the density at draw time (pre-solve)
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))
    n_t = float((target / q).sum())
    e_t = float((E * target / q).sum())

    p, rs = eta_particle(Ns=Ns)
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=True))
    run_pin_solve(s, rs, [y], [target])
    n, ebar, _ = moments(p, rs, y, q, E)
    assert n == pytest.approx(n_t, rel=1e-9)
    assert n * ebar == pytest.approx(e_t, rel=1e-9)
    assert abs(s.pins.diag[0].pin_E) > 1e-6  # a non-trivial energy correction was applied


def test_pin_both_degenerate_falls_back_to_number():
    """A row with no leverage (no energy spread) costs rank, never a blow-up: the Gram filter drops
    it and 'both' degrades to the pure number pin."""
    Ns = 48
    y = torch.linspace(0.01, 0.05, Ns)  # tiny momenta at mass=2 -> E ~ m, negligible spread
    p, rs = eta_particle(Ns=Ns)
    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach()
    target = 1.4 * g0  # pure scale mismatch
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=True))
    run_pin_solve(s, rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert float((g / q).sum()) == pytest.approx(float((target / q).sum()), rel=1e-7)
    assert float(p.net.generator_params.abs().max()) < 10.0


def test_batch_carries_the_pin_channel():
    """The GN batch's 5th element carries the PinChannel: k=1 for number only, k=2 for both, None
    when both bools are off."""
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition_s = eta_particle(Ns=Ns)
    g_t = p.fit_quantity(condition_s, y).reshape(-1).detach() * 1.1
    w, q = torch.ones(Ns), torch.ones(Ns)

    def item(**over):
        s = make_stepper(p, ConstBath(const=0.0), **over)
        itr = iterate(ys=[y], g_targets=[g_t], weights=[w], qs=[q], gs=[torch.ones(Ns)])
        return s._pin_batch(condition_s, itr)[0]

    num = item(pins=dict(number=True, energy=False))
    assert len(num) == 6 and num[4].rows.shape[1] == 1

    both = item(pins=dict(number=True, energy=True))
    assert both[4].rows.shape[1] == 2

    off = item(pins=dict(number=False, energy=False))
    assert off[4] is None  # no constraint -> the plain unconstrained GN


def test_pin_channel_works_with_mlp_head():
    """The rank-k solve needs only autodiff moment gradients, so it pins an MLP-predicted mixture
    exactly -- where the analytic reparametrizations do not exist at all."""
    torch.manual_seed(0)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)

    def net(in_channels, out_channels):
        return MLP(in_channels, out_channels, hidden_channels=16, hidden_layers=2)

    p = direct_particle(mass=2.0, n_dist=5, force_mlp=True, net=net)
    rs = torch.zeros(Ns, 0)
    p.prepare(rs)
    assert p.supports_pins and not hasattr(p.net, "generator_params")

    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    E = p.get_energy(y).reshape(-1).detach()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach()
    target = g0 * (1.02 + 0.01 * torch.tanh(E - E.mean()))
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t

    s = make_stepper(
        p,
        ConstBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),  # Np >> Ns: the MLP-head regime
        pins=dict(number=True, energy=True),
    )
    run_pin_solve(s, rs, [y], [target])
    n, ebar, g = moments(p, rs, y, q, E)
    assert n == pytest.approx(n_t, rel=1e-8)
    assert ebar == pytest.approx(ebar_t, rel=1e-8)
    assert torch.isfinite(g).all() and s.pins.diag[0].skipped == 0.0


def test_solve_motion_recorded_when_pin_off():
    """With both pins off the gn checkpoint is still computed, so solve_mot must carry the
    unconstrained solve's real moment motion rather than a zero hole."""
    torch.manual_seed(0)
    p, _ = eta_particle(Ns=64)
    # small std -> the residual sits above the MC floor, so the step really iterates (a noop exit
    # takes no shape step at all and would leave the checkpoint at 0 for the honest reason)
    s = make_stepper(
        p, ConstBath(const=0.3, std=1e-2), batchsize=64, pins=dict(number=False, energy=False)
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(64, 0))

    s.run_step(0.0, 0.05)
    tel = s.tel
    assert tel._open_species.get("pin_n") == [0.0] and tel._open_species.get("pin_E") == [0.0]
    assert abs(tel._open_species.get("solve_mot_n")[0]) > 1e-6  # the shape solve did move n
    assert abs(tel._open_species.get("solve_mot_E")[0]) > 1e-6
    assert s.pins.diag[0].pin_n == 0.0 and s.pins.diag[0].pin_E == 0.0
    assert s.pins.diag[0].skipped == 0.0


def test_gn_pin_zero_for_species_without_supports_pins():
    """A species with no pin channel never participates in the checkpoint decomposition."""
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    eta_p, _ = eta_particle(Ns=8)
    particles = [toy, eta_p]
    s = make_stepper(particles, ConstBath(const=[0.3, 0.3]), pins=dict(number=True, energy=True))
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))

    s.run_step(0.0, 0.05)
    assert s.pins.diag[0].solve_mot_n == 0.0 and s.pins.diag[0].pin_n == 0.0


def test_shape_direction_is_pin_free_end_to_end():
    """The channel neutralizes the solver's direction: the step carries exactly zero moment content
    where the same solve without it moves the moments by O(1). The realized moments still drift at
    second order, which is why Pins.solve re-measures them."""
    torch.manual_seed(0)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition_s = eta_particle(Ns=Ns)
    s = make_stepper(p, ConstBath(const=0.0), batchsize=Ns, pins=dict(number=True, energy=True))
    target = p.fit_quantity(condition_s, y).reshape(-1).detach() * 1.05

    w, g, q = s._gn_inputs(p, condition_s, y)
    itr = iterate(ys=[y], g_targets=[target], weights=[w], qs=[q], gs=[g.reshape(-1)])
    ch = s._pin_batch(condition_s, itr)[0][4]

    op = s.optimizer._build_op(0, condition_s, y)
    r = op.values - target
    d_free = s.optimizer._direction(0, op, r, w, None)
    d_pin = s.optimizer._direction(0, op, r, w, ch)

    assert float((ch._M @ d_free).abs().max()) > 1e-3  # unconstrained: the moments move
    torch.testing.assert_close(ch._M @ d_pin, torch.zeros(2), rtol=0, atol=1e-12)


def test_noop_exit_runs_the_pin_channel():
    """A noop applies no shape step, so without the moment solve it would advance logx transporting
    nothing -- and the drift it drops is one-signed physics, not zero-mean noise."""
    torch.manual_seed(0)
    p, _ = eta_particle(Ns=8)
    s = make_stepper(p, ConstBath(const=0.02, std=50.0), pins=dict(number=True, energy=True))
    p.set_logx(0.0)
    p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.05)
    assert res["flag"] == "noop" and res["converged"] and res["iters"] == 1
    assert abs(s.tel._open_species.get("drift_n")[0]) > 1e-6  # transported, not dropped
    assert abs(s.pins.diag[0].pin_n) > 1e-6 and s.pins.diag[0].skipped == 0.0


def test_rejected_exit_does_not_run_the_pin_channel():
    """A rejected exit must leave theta where the last applied iteration put it, or a retry would
    compound a step that is being thrown away. Species 1 is pin-capable; the stall comes from 0."""
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    eta_p, _ = eta_particle(Ns=8)
    particles = [toy, eta_p]
    s = make_stepper(
        particles,
        LinearBath([toy, toy], lam=40),
        picard=dict(max_iters=10),
        pins=dict(number=True, energy=True),
    )
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.1)
    assert res["flag"] == "stall" and not res["converged"]
    assert s.pins.diag[1].pin_n == 0.0 and s.pins.diag[1].solve_mot_n == 0.0


def test_a_loose_pin_tol_leaves_the_moments_off_target_at_that_tol():
    """`pin_tol` is the achieved moment accuracy and `pin_res` is where it landed: a loose tol exits
    satisfied at a bad residual and freezes the moments there, compounding over a march."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = eta_particle(Ns=Ns, is_boson=False)
    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    target = 1.3 * p.fit_quantity(rs, y).reshape(-1).detach()
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False, tol=1e-3))
    run_pin_solve(s, rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    off = abs(float((g / q).sum()) / float((target / q).sum()) - 1.0)

    assert 1e-9 < off <= 1e-3  # stopped at its own tol, decades short of a converged pin
    assert s.pins.diag[0].res == pytest.approx(off, rel=0.5)


def test_a_rank_filtered_pin_gram_freezes_the_moments_and_says_so(caplog):
    """An rcond past the Gram's spectrum leaves rank 0, which skips the move entirely -- the one pin
    failure a run can flag by itself."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = eta_particle(Ns=Ns, is_boson=False)
    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    target = 1.3 * p.fit_quantity(rs, y).reshape(-1).detach()
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False, rcond=1e100))
    with caplog.at_level("WARNING"):
        run_pin_solve(s, rs, [y], [target])
        s.pins.sync(accumulate=True)  # where the march raises it, and the only rank-safe place
    g = p.fit_quantity(rs, y).reshape(-1).detach()

    assert float((g / q).sum()) != pytest.approx(float((target / q).sum()), rel=1e-6)
    assert s.pins.diag[0].skipped == 1.0
    assert any("pin refused" in r.message for r in caplog.records)


def test_pin_record_emits_the_achieved_residual():
    """`record` is the only path the npz sees, so `pin_res` has to arrive through it."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = eta_particle(Ns=Ns, is_boson=False)
    target = 1.3 * p.fit_quantity(rs, y).reshape(-1).detach()
    s = make_stepper(p, ConstBath(const=0.0), pins=dict(number=True, energy=False))
    run_pin_solve(s, rs, [y], [target])
    s.pins.sync(accumulate=True)
    tel = Telemetry(1)
    s.pins.record(tel, [1.0], [1.0])
    tel.end_step(0.0)

    assert tel.step["pin_res"] == [s.pins.diag[0].res]
    assert tel.step["pin_skipped"] == [0.0]


@pytest.mark.parametrize("diag_shift", [1e-8, 1e-4, 1e-2])
def test_pinned_moments_land_on_target_at_any_conditioning(diag_shift):
    """The neutralized shape step plus the pin solve reach the same moments however the natgrad
    inverse is damped: only the shape may differ. The target is reachable, since an unreachable one
    is refused whole and would land identically at every conditioning for the wrong reason."""
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rs = eta_particle(Ns=Ns, is_boson=False)
    q = p0.outer_log_prob(y).reshape(-1).exp().detach()
    E = p0.get_energy(y).reshape(-1).detach()

    p_ref, _ = eta_particle(Ns=Ns, is_boson=False)
    sharpen_rate(p_ref, 0.3)
    gp = p_ref.net.generator_params
    gp.data.copy_(p_ref.generator.mixture.shift_log_norm(gp.data, 0.2))
    p_ref.prepare(rs)
    t = p_ref.fit_quantity(rs, y).reshape(-1).detach()
    n_t = float((t / q).sum())
    ebar_t = float((E * t / q).sum()) / n_t

    p, _ = eta_particle(Ns=Ns, is_boson=False)
    s = make_stepper(
        p,
        ConstBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=diag_shift),
        pins=dict(number=True, energy=True),
    )
    run_pin_solve(s, rs, [y], [t])
    n, ebar, _ = moments(p, rs, y, q, E)

    assert not s.pins.diag[0].skipped  # a refused move would make this test vacuous
    assert n == pytest.approx(n_t, rel=s.pins.tol)
    assert ebar == pytest.approx(ebar_t, rel=s.pins.tol)


def test_pin_activity_survives_the_exit_iteration_that_clears_the_diag():
    """The pin curves must come off `total`, not off `diag`: the exit iteration does not pin, so
    run_step clears diag before record runs."""
    torch.manual_seed(0)
    p, _ = eta_particle(Ns=64)
    s = make_stepper(
        p, ConstBath(const=0.3, std=1e-2), batchsize=64, pins=dict(number=True, energy=True)
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(64, 0))

    s.run_step(0.0, 0.05)
    tel = s.tel
    assert all(
        d.iters == 0.0 and d.length == 0.0 for d in s.pins.diag
    )  # cleared, as the march does
    assert tel._open_step["pin_iters"] > 0  # ... yet the step still reports the solve that ran
    assert tel._open_step["pin_len"] > 0
    assert 0 < tel._open_step["pin_res"] <= s.pins.tol  # landed at its own tolerance
    assert tel._open_step["pin_skipped"] == 0.0
