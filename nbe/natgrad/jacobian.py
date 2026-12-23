import torch
import torch.func


@torch.compile
def _per_sample(fn, with_grad, chunk_size, theta, *args):
    f = torch.func.grad_and_value(fn) if with_grad else fn
    in_dims = (None,) + (0,) * len(args)
    return torch.func.vmap(f, in_dims=in_dims, chunk_size=chunk_size)(theta, *args)


# its own compile cache: the Jacobian's variants and these share no graph
@torch.compile
def per_sample_values(module, params, *args):
    """(B,) module's per-sample forward at the parameter dict params, vmapped over dim 0 of the
    (B, ...) args, compiled as one region (a compiled function called under an eager vmap runs
    eager); differentiable in params."""

    def fn(theta, *args_s):
        return torch.func.functional_call(module, theta, args_s)

    return torch.func.vmap(fn, in_dims=(None,) + (0,) * len(args))(params, *args)


class PerSampleJacobian:
    """Per-sample Jacobian J[s, :] = d fn / dtheta of a vmap-pure scalar fn(theta, *args_s).

    args are (B, ...) tensors vmapped over dim 0; theta is shared and read live, so values (B,)
    and J (B, Np) are frozen at construction while evaluate() re-reads theta.
    """

    def __init__(self, fn, theta, args, chunk_size=None):
        self.fn = fn
        self.theta = theta
        self.args = args
        self.chunk_size = chunk_size
        grads, self.values = _per_sample(fn, True, chunk_size, theta, *args)
        self.J = torch.cat([grads[n].reshape(self.values.shape[0], -1) for n in theta], dim=-1)

    def evaluate(self):
        """(B,) at the live theta."""
        return _per_sample(self.fn, False, self.chunk_size, self.theta, *self.args)
