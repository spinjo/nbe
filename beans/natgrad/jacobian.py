from __future__ import annotations

import torch
import torch.func


class FunctionSpaceJacobian:
    def __init__(self, model, params, rho_batch, J_alpha, flatten, unflatten):
        self.model = model
        self.params = params            # dict(named_parameters()): live theta views
        self.rho = rho_batch            # (Ns, num_rho)
        self.J_alpha = J_alpha          # (Ns, Na)
        self.flatten = flatten          # theta-pytree -> R^Np (optimizer-owned order)
        self.unflatten = unflatten      # R^Np -> theta-pytree

    def _alpha_of(self, rho_s):
        # requires no BatchNorm / dim-0 reductions (per-sample unsqueeze/squeeze would be wrong)
        def fn(p):
            return torch.func.functional_call(self.model, p, (rho_s.unsqueeze(0),)).squeeze(0)
        return fn

    def matvec(self, v):
        def jvp_one(rho_s, Ja_s):
            _, jt_v = torch.func.jvp(self._alpha_of(rho_s), (self.params,), (v,))
            return (Ja_s * jt_v).sum()            # J_alpha_s @ (Jtheta_s v)
        return torch.func.vmap(jvp_one, in_dims=(0, 0))(self.rho, self.J_alpha)

    def rmatvec(self, u):
        """J^T @ u (theta-pytree). Seed u_s * J_alpha_s^T, then sum over samples."""
        def vjp_one(rho_s, Ja_s, u_s):
            _, vjp_fn = torch.func.vjp(self._alpha_of(rho_s), self.params)   # rebuilt per rho_s
            (grad_p,) = vjp_fn(u_s * Ja_s)
            return grad_p
        per_sample = torch.func.vmap(vjp_one, in_dims=(0, 0, 0))(self.rho, self.J_alpha, u)
        return {k: per_sample[k].sum(0) for k in per_sample}

    def assemble(self, chunk_size=None):
        """Dense J (Ns, Np): J_alpha_s^T rows, stacked (not summed). chunk_size caps the vmap tape."""
        def row(rho_s, Ja_s):
            _, vjp_fn = torch.func.vjp(self._alpha_of(rho_s), self.params)
            (grad_p,) = vjp_fn(Ja_s)              # one row of J
            return self.flatten(grad_p)
        return torch.func.vmap(row, in_dims=(0, 0), chunk_size=chunk_size)(self.rho, self.J_alpha)
