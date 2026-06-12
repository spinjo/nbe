from __future__ import annotations

import torch
import torch.func


class PerSampleJacobian:
    """J[s, :] = d fn(theta; args_s) / d theta for a pure per-sample scalar fn.

    fn(theta_dict, *args_s) -> scalar; args are (Ns, ...) tensors vmapped over dim 0; theta is
    shared (in_dims=None), so the old factored J_alpha @ J_theta chain rule happens inside grad.
    fn must be torch.func-pure: no BatchNorm / dim-0 reductions, no data-dependent control flow.
    value_and_jac is the future torch.compile boundary (PLAN_v2).
    """

    def __init__(self, fn, theta, args, flatten, unflatten):
        self.fn = fn
        self.theta = theta  # dict: live theta views (optimizer-owned order)
        self.args = args  # tuple of (Ns, ...) tensors
        self.flatten = flatten  # theta-pytree -> R^Np (optimizer-owned order)
        self.unflatten = unflatten  # R^Np -> theta-pytree
        self._in_dims = (None,) + (0,) * len(args)
        self._cache = None  # (values, J) at construction-time theta

    def _batched(self, theta):  # -> (Ns,)
        return torch.func.vmap(self.fn, in_dims=self._in_dims)(theta, *self.args)

    def values(self):
        """(Ns,) at the LIVE theta -- line search re-evaluates after in-place writes."""
        return self._batched(self.theta)

    def value_and_jac(self, chunk_size=None):
        """values (Ns,), J (Ns, Np); cached (the op is rebuilt each step, consumed before theta writes)."""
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
        return self.value_and_jac(chunk_size)[1]

    def matvec(self, v):  # theta-pytree -> (Ns,): J @ v in one jvp
        return torch.func.jvp(self._batched, (self.theta,), (v,))[1]

    def rmatvec(self, u):  # (Ns,) -> theta-pytree: J^T @ u; the sample sum is the vjp itself
        _, vjp_fn = torch.func.vjp(self._batched, self.theta)
        return vjp_fn(u)[0]
