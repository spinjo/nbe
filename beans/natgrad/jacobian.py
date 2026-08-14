from __future__ import annotations

import torch
import torch.func


class PerSampleJacobian:
    """Per-sample Jacobian of a pure scalar function, ``J[s, :] = d fn / dtheta``.

    ``fn(theta, *args_s) -> scalar`` must be ``torch.func``-pure (no BatchNorm, no dim-0 reductions,
    no data-dependent control flow). ``args`` are ``(Ns, ...)`` tensors vmapped over dim 0; ``theta``
    is shared (``in_dims=None``), so the chain rule through the net runs inside ``grad``. ``theta``
    and ``unflatten`` both use the OPTIMIZER-owned key order, which is what makes the flat R^Np
    vector the solver returns unpack correctly.
    """

    def __init__(self, fn, theta, args, unflatten):
        self.fn = fn
        self.theta = theta
        self.args = args
        self.unflatten = unflatten
        self._in_dims = (None,) + (0,) * len(args)
        self._cache = None  # (values, J), filled by the FIRST value_and_jac() call

    def _batched(self, theta, chunk_size=None):  # -> (Ns,)
        return torch.func.vmap(self.fn, in_dims=self._in_dims, chunk_size=chunk_size)(
            theta, *self.args
        )

    def values(self, chunk_size=None):
        """(Ns,) at the LIVE theta -- line search re-evaluates after in-place writes."""
        return self._batched(self.theta, chunk_size)

    def value_and_jac(self, chunk_size=None):
        """(values (Ns,), J (Ns, Np)) at the theta of the FIRST call, cached; the op is rebuilt each
        step and consumed before theta writes (which is why ``values()`` must re-evaluate). Later
        calls return the cache, so a changed ``chunk_size`` has no effect."""
        if self._cache is None:
            rows = torch.func.vmap(
                torch.func.grad_and_value(self.fn), in_dims=self._in_dims, chunk_size=chunk_size
            )
            grads, values = rows(self.theta, *self.args)
            # column order = theta key order == unflatten's name order
            J = torch.cat([grads[n].reshape(values.shape[0], -1) for n in self.theta], dim=-1)
            self._cache = (values, J)
        return self._cache

    def assemble(self, chunk_size=None):
        """J (Ns, Np) only; the solver entry point."""
        return self.value_and_jac(chunk_size)[1]
