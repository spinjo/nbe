"""ParameterTrajectory: snapshot/restore-nearest + log-x interpolation + state_dict round-trip."""

import math

import torch

from beans.ode import ParameterTrajectory
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _particle():
    return LearnedParticle(
        condition_dim=0,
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

    condition = torch.zeros(1, 0)
    li = traj.restore_nearest(math.log(3.0), condition)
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
