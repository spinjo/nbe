"""ParameterTrajectory: snapshot / restore-nearest / state_dict round-trip."""

import math
from functools import partial

import torch

from beans.ode import ParameterTrajectory

from ...conftest import direct_particle

_particle = partial(direct_particle, n_dist=5)


def test_trajectory_roundtrip_and_nearest():
    """Snapshots restore the nearest logx below the request and survive a state_dict round trip."""
    torch.manual_seed(0)
    p = _particle()
    condition = torch.zeros(1, 0)
    traj = ParameterTrajectory(p, [p], condition)

    saved = {}
    for x in [1.0, 2.0, 5.0, 10.0]:
        with torch.no_grad():
            p.net.generator_params.copy_(torch.full_like(p.net.generator_params, x))
        traj.snapshot(math.log(x))  # keyed by logx
        saved[x] = p.net.generator_params.detach().clone()

    with torch.no_grad():
        p.net.generator_params.copy_(torch.full_like(p.net.generator_params, -99.0))

    li = traj.restore_nearest(math.log(3.0))
    assert li == math.log(2.0)
    torch.testing.assert_close(p.net.generator_params, saved[2.0], rtol=0, atol=0)
    assert p.logx == math.log(3.0)  # the requested logx, not the snapshot's
    assert p._state is not None

    sd = traj.state_dict()
    traj2 = ParameterTrajectory(p, [p], condition)
    traj2.load_state_dict(sd, p.net.generator_params.device)
    assert traj2.logxs == [math.log(x) for x in [1.0, 2.0, 5.0, 10.0]]
    torch.testing.assert_close(
        traj2._snaps[math.log(5.0)]["net.generator_params"], saved[5.0], rtol=0, atol=0
    )
