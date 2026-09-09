"""Detached state_dict snapshots keyed by committed logx, restored for march rollback and eval."""


class ParameterTrajectory:
    def __init__(self, module, particles, condition):
        self.module = module
        self.particles = particles
        self.condition = condition
        self._snaps = {}

    def snapshot(self, logx):
        self._snaps[float(logx)] = {
            k: v.detach().clone() for k, v in self.module.state_dict().items()
        }

    def restore_nearest(self, logx):
        nearest = min(self._snaps, key=lambda snap_logx: abs(snap_logx - logx))
        self.module.load_state_dict(self._snaps[nearest])
        for particle in self.particles:
            particle.set_logx(logx)
            particle.prepare(self.condition)
        return nearest

    @property
    def logxs(self):
        return sorted(self._snaps)

    def state_dict(self):
        return {"snaps": self._snaps}

    def load_state_dict(self, sd, device):
        self._snaps = {
            logx: {k: v.to(device) for k, v in snap.items()} for logx, snap in sd["snaps"].items()
        }
