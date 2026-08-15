"""Records detached state_dict snapshots keyed by committed logx; restores them for post-march inference.

`module` is snapshotted (a single particle or the ModuleList of N coupled species); `particles` is the
list to set_logx/prepare on restore (the ModuleList container has none, so it's passed explicitly).
Restores are exact: the gamma mixture's label-swap redundancy makes a per-tensor lerp between adjacent
snapshots unreliable, so there is no interpolating variant."""


class ParameterTrajectory:
    def __init__(self, module, particles=None):
        self.module = module
        self.particles = list(particles) if particles is not None else [module]
        self._snaps = {}

    def snapshot(self, logx):
        self._snaps[float(logx)] = {
            k: v.detach().clone() for k, v in self.module.state_dict().items()
        }

    def restore_nearest(self, logx, condition):
        if not self._snaps:
            raise RuntimeError("restore_nearest on an empty trajectory: snapshot logx0 first")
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

    def load_state_dict(self, sd, device=None):
        # device: adopt a checkpoint's CPU snapshots onto the run's device, sparing every restore a copy
        self._snaps = {
            logx: {k: (v if device is None else v.to(device)) for k, v in snap.items()}
            for logx, snap in sd["snaps"].items()
        }
