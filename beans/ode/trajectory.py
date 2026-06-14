"""Records detached state_dict snapshots keyed by committed logx; restores them for post-march inference.

`module` is snapshotted (a single particle or the ModuleList of N coupled species); `particles` is the
list to set_logx/prepare on restore (the ModuleList container has none, so it's passed explicitly).
Param-space interpolation is opt-in: the gamma mixture's label-swap redundancy makes a per-tensor lerp
between adjacent snapshots unreliable (~20% n error where the representation reshuffles)."""

import torch


class ParameterTrajectory:
    def __init__(self, module, particles=None):
        self.module = module
        self.particles = list(particles) if particles is not None else [module]
        self._snaps = {}  # logx (float) -> detached state_dict clone

    def snapshot(self, logx):
        self._snaps[float(logx)] = {
            k: v.detach().clone() for k, v in self.module.state_dict().items()
        }

    def restore_nearest(self, logx, rho):
        # exact (no blending); used by the _march retry rollback
        li = min(self._snaps, key=lambda lc: abs(lc - logx))
        self.module.load_state_dict(self._snaps[li])
        for p in self.particles:
            p.set_logx(logx)
            p.prepare(rho)
        return li

    def restore_interpolated(self, logx, rho):
        # param-space lerp in logx between the bracketing snapshots; out of bracket (or <2) -> nearest
        logxs = self.logxs
        if len(logxs) < 2 or logx <= logxs[0] or logx >= logxs[-1]:
            return self.restore_nearest(logx, rho)
        hi = next(lc for lc in logxs if lc >= logx)
        lo = max(lc for lc in logxs if lc <= logx)
        if lo == hi:
            return self.restore_nearest(logx, rho)
        t = (logx - lo) / (hi - lo)
        slo, shi = self._snaps[lo], self._snaps[hi]
        dt = torch.get_default_dtype()  # lerp needs float; cast back to each tensor's stored dtype
        blended = {k: torch.lerp(slo[k].to(dt), shi[k].to(dt), t).to(slo[k].dtype) for k in slo}
        self.module.load_state_dict(blended)
        for p in self.particles:
            p.set_logx(logx)
            p.prepare(rho)
        return (lo, hi)

    @property
    def logxs(self):
        return sorted(self._snaps)

    def state_dict(self):
        return {"snaps": dict(self._snaps)}

    def load_state_dict(self, sd):
        self._snaps = dict(sd["snaps"])
