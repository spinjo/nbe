"""Detached snapshots by logx: distribution functions for rollback, MadNIS flows for eval."""

import torch


def _copy(state, device):
    """Detached copy of a nested state_dict, moved to device (None keeps each tensor's own)."""
    if isinstance(state, torch.Tensor):
        return state.detach().to(device=device, copy=True)
    return {k: _copy(v, device) for k, v in state.items()}


class StateSnapshots:
    """state_dict copies of one part (anything with state_dict / load_state_dict) by logx."""

    def __init__(self, part, device=None):
        self.part = part
        self.device = device
        self.snaps = {}

    def snapshot(self, logx):
        state = self.part.state_dict()
        if state:  # nothing to record yet, e.g. MadNIS flows before their lazy build
            self.snaps[float(logx)] = _copy(state, self.device)

    def restore_nearest(self, logx):
        nearest = min(self.snaps, key=lambda snap_logx: abs(snap_logx - logx))
        self.part.load_state_dict(self.snaps[nearest])
        return nearest

    @property
    def logxs(self):
        return sorted(self.snaps)


class ParameterTrajectory:
    def __init__(self, module, particles, condition, flows=None, record_flows=False):
        self.module = module
        self.particles = particles
        self.condition = condition
        self.record_flows = record_flows
        self.params = StateSnapshots(module)
        # on the host: flow snapshots of a whole march are large
        self.flows = StateSnapshots(flows, device="cpu")

    def snapshot(self, logx):
        self.params.snapshot(logx)
        self.snapshot_flows(logx)

    def snapshot_flows(self, logx):
        """Only with record_flows; flow snapshots loaded from a state are kept either way."""
        if self.record_flows:
            self.flows.snapshot(logx)

    def restore_nearest(self, logx):
        """Restore the distribution functions only: the flows keep what the march taught them."""
        nearest = self.params.restore_nearest(logx)
        for particle in self.particles:
            particle.set_logx(logx)
            particle.prepare(self.condition)
        return nearest

    @property
    def logxs(self):
        return self.params.logxs

    def state_dict(self):
        return {"snaps": self.params.snaps, "flow_snaps": self.flows.snaps}

    def load_state_dict(self, state):
        self.params.snaps = state["snaps"]
        self.flows.snaps = state.get("flow_snaps", {})  # absent in older states
