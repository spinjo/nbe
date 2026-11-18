"""ParameterTrajectory: snapshot / restore-nearest / state_dict round-trip."""

import math
from functools import partial

import torch

from beans.ode import ParameterTrajectory

from ...conftest import direct_particle

_particle = partial(direct_particle, n_dist=5)


def test_trajectory_roundtrip_and_nearest():
    """Restore loads the snapshot nearest the request; snapshots survive a state_dict round trip."""
    torch.manual_seed(0)
    p = _particle()
    condition = torch.zeros(1, 0)
    traj = ParameterTrajectory(p, [p], condition)

    saved = {}
    for x in [1.0, 2.0, 5.0, 10.0]:
        with torch.no_grad():
            p.net.generator_params.copy_(torch.full_like(p.net.generator_params, x))
        traj.snapshot(math.log(x))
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
    traj2.load_state_dict(sd)
    assert traj2.logxs == [math.log(x) for x in [1.0, 2.0, 5.0, 10.0]]
    torch.testing.assert_close(
        traj2.params.snaps[math.log(5.0)]["net.generator_params"], saved[5.0], rtol=0, atol=0
    )


class _Flows:
    """MadnisFlows stand-in: one process whose flow state is a single tensor."""

    def __init__(self):
        self.w = torch.zeros(3)

    def state_dict(self):
        return {"proc": {"w": self.w}}

    def load_state_dict(self, state):
        self.w.copy_(state["proc"]["w"])


def test_trajectory_records_flows_without_rolling_them_back():
    """Flow snapshots are copies that survive a round trip, also into a trajectory that records
    none; a rollback leaves the flows."""
    p = _particle()
    condition = torch.zeros(1, 0)
    flows = _Flows()
    traj = ParameterTrajectory(p, [p], condition, flows=flows, record_flows=True)
    for x in [1.0, 2.0, 5.0]:
        flows.w.fill_(x)
        traj.snapshot(math.log(x))

    traj.restore_nearest(math.log(2.0))
    torch.testing.assert_close(flows.w, torch.full((3,), 5.0), rtol=0, atol=0)

    traj2 = ParameterTrajectory(p, [p], condition, flows=flows)
    traj2.load_state_dict(traj.state_dict())
    traj2.snapshot(math.log(7.0))  # not recording: the loaded flow snapshots stay as they are
    assert traj2.flows.logxs == [math.log(x) for x in [1.0, 2.0, 5.0]]
    assert traj2.flows.restore_nearest(math.log(1.5)) == math.log(2.0)
    torch.testing.assert_close(flows.w, torch.full((3,), 2.0), rtol=0, atol=0)
