"""Records detached state_dict snapshots keyed by committed logx; restores them for post-march inference.

`module` is snapshotted (a single particle or the ModuleList of N coupled species); `particles` is the
list to set_logx/prepare on restore (the ModuleList container has none, so it's passed explicitly).
Restores are always exact: the gamma mixture's label-swap redundancy makes a per-tensor lerp between
adjacent snapshots unreliable, so there is no interpolating variant."""


class ParameterTrajectory:
    def __init__(self, module, particles=None):
        self.module = module
        self.particles = list(particles) if particles is not None else [module]
        self._snaps = {}  # logx (float) -> detached state_dict clone

    def snapshot(self, logx):
        self._snaps[float(logx)] = {
            k: v.detach().clone() for k, v in self.module.state_dict().items()
        }

    def restore_nearest(self, logx, condition):
        # exact (no blending); used by the _march retry rollback
        if not self._snaps:
            raise RuntimeError("restore_nearest on an empty trajectory: snapshot logx0 first")
        li = min(self._snaps, key=lambda lc: abs(lc - logx))
        self.module.load_state_dict(self._snaps[li])
        for p in self.particles:
            p.set_logx(logx)
            p.prepare(condition)
        return li

    @property
    def logxs(self):
        return sorted(self._snaps)

    def state_dict(self):
        return {"snaps": dict(self._snaps)}

    def load_state_dict(self, sd, device=None):
        # device: adopt a checkpoint's CPU snapshots onto the run's device, so a warm-started march
        # does not pay a host->device copy on every restore
        self._snaps = {
            lc: {k: (v if device is None else v.to(device)) for k, v in snap.items()}
            for lc, snap in sd["snaps"].items()
        }
