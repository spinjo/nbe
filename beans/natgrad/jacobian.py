from __future__ import annotations

import torch
import torch.func


class PerSampleJacobian:
    """Per-sample Jacobian of a pure scalar density, ``J[s, :] = d[fn / shared] / dtheta``.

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
    shared : callable, optional
        ``shared(theta) -> scalar`` divisor (the fermion norm), applied once per evaluation with a
        rank-1 product-rule correction in ``value_and_jac``. ``None`` leaves the density undivided.
    """

    def __init__(self, fn, theta, args, flatten, unflatten, shared=None):
        self.fn = fn
        self.theta = theta
        self.args = args
        self.flatten = flatten
        self.unflatten = unflatten
        self.shared = shared
        self._in_dims = (None,) + (0,) * len(args)
        self._cache = None  # (values, J) at the construction-time theta

    def _batched(self, theta):  # -> (Ns,)
        values = torch.func.vmap(self.fn, in_dims=self._in_dims)(theta, *self.args)
        if self.shared is not None:
            values = values / self.shared(theta)
        return values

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
            if self.shared is not None:
                # d(q/n)/dtheta = J_q/n - q grad(n) / n^2
                grad_n, n = torch.func.grad_and_value(self.shared)(self.theta)
                g = torch.cat([grad_n[k].reshape(-1) for k in self.theta])
                J = J / n - values.unsqueeze(-1) * g.unsqueeze(0) / n**2
                values = values / n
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
