"""The stepper's pin channel: the pin solve lands the moment targets."""

import pytest
import torch

from beans.mlp import MLP
from beans.natgrad import GramEighSolver
from beans.natgrad.moments import MomentEquations, MomentTarget, live_moments
from beans.natgrad.pins import Pins

from ...conftest import direct_particle, mlp_particle
from .conftest import (
    ConstBath,
    iterate,
    make_stepper,
)

NS = 256


def draw(p):
    """(NS,) rows from the particle's own outer law, as the march draws them: the pins' IS rows
    then estimate the closed-form moments they steer."""
    torch.manual_seed(1)
    return p.sample_outer(1)[0].reshape(-1).detach()


def eta_particle(Ns=NS, statistics="bose"):
    """A prepared massive direct-head particle, pinned."""
    torch.manual_seed(0)
    p = direct_particle(mass=2.0, statistics=statistics, n_dist=5)
    condition_s = torch.zeros(Ns, 0)
    p.prepare(condition_s)
    return p, condition_s


def run_pin_solve(s, condition_s, y, move, changes=(False, False, False)):
    """The production sequence minus the shape step: species 0's MomentTarget at the factors
    1 + move (one per pinned kind) on the number and the kinetic energy per particle (a T-only
    head: the energy), its batch bound, then the pin solve; changes (per moment set) puts that
    part's state on the rows, else it is the closed form."""
    p = s.particles[0]
    w, g, q, _, _, _, row_weight, _ = s._gn_inputs(p, condition_s, y, y)
    n_k, e_k = live_moments(p, condition_s)
    dropped = (False,) * 3
    equations = MomentEquations.build(p, s._kinds[0], y, row_weight, n_k, e_k, changes, dropped)
    move = torch.as_tensor(move, dtype=torch.float64).reshape(-1)
    if s._kinds[0] == ("n", "ec"):  # the centred energy's move: (1 + dn) x the kinetic factor - 1
        move = torch.stack([move[0], (1 + move[0]) * move[1]])
    state = equations.functional(p, condition_s, dict(p.named_parameters()))
    tgt = MomentTarget(equations, state, move, torch.zeros_like(move), move)
    itr = iterate(
        ys=[y],
        condition=condition_s,
        g_targets=[g],
        weights=[w],
        qs=[q],
        gs=[g.reshape(-1)],
        err_stds=[torch.zeros_like(g)],
        moment_targets=[tgt],
    )
    s.pins.build(itr.ys, itr.moment_targets, itr.weights, itr.gs)
    s.optimizer.step_batch(s._pin_batch(itr), apply=False)
    s.pins.solve(condition_s)
    return tgt


def closed(p, condition_s):
    """(n, kinetic energy per particle) in closed form, at the live theta."""
    n, e = live_moments(p, condition_s)
    return float(n.mean()), float((e / n - p.mass).mean())


def test_a_rows_pin_lands_its_rows_moments_on_target():
    """Where a process changes the moments, the pin state is the fit's IS moments on the iterate's
    rows: the solve lands them on the target to TOL, the closed forms within the rows' IS error."""
    p, rs = eta_particle(statistics="fermi")
    n0, _ = closed(p, rs)
    s = make_stepper(p, ConstBath(const=0.0))
    tgt = run_pin_solve(s, rs, draw(p), [0.2, 0.0], changes=(True, True, True))
    assert s.pins.last[0].refusal is None
    state = tgt.equations.functional(p, rs, dict(p.named_parameters()))
    torch.testing.assert_close(state, tgt.target, rtol=0, atol=Pins.TOL)
    assert closed(p, rs)[0] == pytest.approx(1.2 * n0, rel=0.05)


def test_pin_channel_works_with_mlp_head():
    """The rank-k pin solve reaches both closed-form moments for an MLP-predicted mixture."""
    torch.manual_seed(0)

    def net(in_channels, out_channels):
        return MLP(in_channels, out_channels, hidden_channels=16, hidden_layers=2)

    p = mlp_particle(mass=2.0, n_dist=5, net=net)
    rs = torch.zeros(NS, 1)
    p.prepare(rs)
    n0, kin0 = closed(p, rs)
    s = make_stepper(
        p,
        ConstBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),  # Np >> Ns: the MLP-head regime
        condition0=torch.zeros(1, 1),
        pins={},
    )
    run_pin_solve(s, rs, draw(p), [0.02, 0.01])
    n, kin = closed(p, rs)
    assert n == pytest.approx(1.02 * n0, rel=1e-7)
    assert kin == pytest.approx(1.01 * kin0, rel=1e-7)
    assert s.pins.last[0].refusal is None
