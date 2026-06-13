from __future__ import annotations

import torch
import torch.func


class PerSampleJacobian:
    """Per-sample Jacobian of a pure scalar function, ``J[s, :] = d fn / dtheta``.

    ``args`` are ``(Ns, ...)`` tensors vmapped over dim 0; ``theta`` is shared (``in_dims=None``),
    so the chain rule through the net runs inside ``grad``. ``fn`` must be ``torch.func``-pure: no
    BatchNorm, no dim-0 reductions, no data-dependent control flow.

    Parameters
    ----------
    fn : callable
        ``fn(theta, *args_s) -> scalar``; theta enters only as parameters.
    theta : dict
        Live parameter views, in the optimizer-owned key order.
    args : tuple of Tensor
        Per-sample ``(Ns, ...)`` constants, vmapped over dim 0.
    flatten, unflatten : callable
        Maps between the theta pytree and ``R^Np`` in the optimizer-owned order.
    """

    def __init__(self, fn, theta, args, flatten, unflatten):
        self.fn = fn
        self.theta = theta
        self.args = args
        self.flatten = flatten
        self.unflatten = unflatten
        self._in_dims = (None,) + (0,) * len(args)
        self._cache = None  # (values, J) at the construction-time theta

    def _batched(self, theta):  # -> (Ns,)
        return torch.func.vmap(self.fn, in_dims=self._in_dims)(theta, *self.args)

    def values(self):
        """(Ns,) at the LIVE theta -- line search re-evaluates after in-place writes."""
        return self._batched(self.theta)

    def value_and_jac(self, chunk_size=None):
        """(values (Ns,), J (Ns, Np)), cached; the op is rebuilt each step, consumed before theta writes."""
        if self._cache is None:
            rows = torch.func.vmap(
                torch.func.grad_and_value(self.fn), in_dims=self._in_dims, chunk_size=chunk_size
            )
            grads, values = rows(self.theta, *self.args)
            # column order = theta key order == flatten's name order
            J = torch.cat([grads[n].reshape(values.shape[0], -1) for n in self.theta], dim=-1)
            self._cache = (values, J)
        return self._cache

    def assemble(self, chunk_size=None):
        """J (Ns, Np) only; the solver entry point."""
        return self.value_and_jac(chunk_size)[1]

    def matvec(self, v):
        """J @ v: theta pytree -> (Ns,), in one jvp."""
        return torch.func.jvp(self._batched, (self.theta,), (v,))[1]

    def rmatvec(self, u):
        """J^T @ u: (Ns,) -> theta pytree; the sample sum is the vjp itself."""
        _, vjp_fn = torch.func.vjp(self._batched, self.theta)
        return vjp_fn(u)[0]
