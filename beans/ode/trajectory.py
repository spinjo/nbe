"""Detached state_dict snapshots keyed by committed logx, restored for post-march inference."""


class ParameterTrajectory:
    def __init__(self, module, particles):
        self.module = module
        self.particles = list(particles)
        self._snaps = {}

    def snapshot(self, logx):
        self._snaps[float(logx)] = {
            k: v.detach().clone() for k, v in self.module.state_dict().items()
        }

    # exact restores only: the gamma mixture's label-swap redundancy defeats a per-tensor lerp
    def restore_nearest(self, logx, condition):
        nearest = min(self._snaps, key=lambda snap_logx: abs(snap_logx - logx))
        self.module.load_state_dict(self._snaps[nearest])
        for particle in self.particles:
            particle.set_logx(logx)
            particle.prepare(condition)
        return nearest

    @property
    def logxs(self):
        return sorted(self._snaps)

    def state_dict(self):
        return {"snaps": dict(self._snaps)}

    def load_state_dict(self, sd, device):
        self._snaps = {
            logx: {k: v.to(device) for k, v in snap.items()} for logx, snap in sd["snaps"].items()
        }
