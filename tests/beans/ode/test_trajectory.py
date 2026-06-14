"""ParameterTrajectory: snapshot/restore-nearest + log-x interpolation + state_dict round-trip."""

import math

import torch

from beans.ode import ParameterTrajectory
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


def _particle():
    return LearnedParticle(
        num_rho=0,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )


def test_trajectory_roundtrip_and_nearest():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p = _particle()
    traj = ParameterTrajectory(p)

    saved = {}
    for x in [1.0, 2.0, 5.0, 10.0]:
        with torch.no_grad():
            p.net.generator_params.copy_(torch.full_like(p.net.generator_params, x))
        traj.snapshot(math.log(x))  # keyed by logx
        saved[x] = p.net.generator_params.detach().clone()

    with torch.no_grad():
        p.net.generator_params.copy_(torch.full_like(p.net.generator_params, -99.0))

    rho = torch.zeros(1, 0)
    li = traj.restore_nearest(math.log(3.0), rho)
    assert li == math.log(2.0)
    torch.testing.assert_close(p.net.generator_params, saved[2.0], rtol=0, atol=0)
    assert p._logx == math.log(3.0)  # the requested logx, not the snapshot's
    assert p._state is not None

    sd = traj.state_dict()
    traj2 = ParameterTrajectory(p)
    traj2.load_state_dict(sd)
    assert traj2.logxs == [math.log(x) for x in [1.0, 2.0, 5.0, 10.0]]
    torch.testing.assert_close(
        traj2._snaps[math.log(5.0)]["net.generator_params"], saved[5.0], rtol=0, atol=0
    )


def test_trajectory_interpolated():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p = _particle()
    traj = ParameterTrajectory(p)
    rho = torch.zeros(1, 0)

    # params all 0.0 at logx=0, all 10.0 at logx=1
    for logx, val in [(0.0, 0.0), (1.0, 10.0)]:
        with torch.no_grad():
            p.net.generator_params.copy_(torch.full_like(p.net.generator_params, val))
        traj.snapshot(logx)

    # linear-in-logx blend at logx=0.5 -> params ~ 5.0
    bracket = traj.restore_interpolated(0.5, rho)
    assert bracket == (0.0, 1.0)
    torch.testing.assert_close(
        p.net.generator_params, torch.full_like(p.net.generator_params, 5.0), rtol=0, atol=1e-9
    )
    assert p._logx == 0.5
    assert p._state is not None

    # below the bracket -> falls back to restore_nearest
    li = traj.restore_interpolated(-1.0, rho)
    assert li == 0.0
    torch.testing.assert_close(
        p.net.generator_params, torch.zeros_like(p.net.generator_params), rtol=0, atol=0
    )
