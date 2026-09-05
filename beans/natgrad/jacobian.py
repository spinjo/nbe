import torch
import torch.func


class PerSampleJacobian:
    """Per-sample Jacobian of a pure scalar function, J[s, :] = d fn / dtheta.

    fn(theta, *args_s) -> scalar must be torch.func-pure: no BatchNorm, no dim-0 reductions, no
    data-dependent control flow. args are (Ns, ...) tensors vmapped over dim 0, theta is shared.
    values (Ns,) and J (Ns, Np) are taken at the theta of construction; evaluate() re-reads it.
    """

    def __init__(self, fn, theta, args, chunk_size=None):
        self.fn = fn
        self.theta = theta
        self.args = args
        self.chunk_size = chunk_size
        self._in_dims = (None,) + (0,) * len(args)
        grads, self.values = self._vmap(torch.func.grad_and_value(fn))
        self.J = torch.cat([grads[n].reshape(self.values.shape[0], -1) for n in theta], dim=-1)

    def _vmap(self, f):
        return torch.func.vmap(f, in_dims=self._in_dims, chunk_size=self.chunk_size)(
            self.theta, *self.args
        )

    def evaluate(self):
        """(Ns,) at the live theta."""
        return self._vmap(self.fn)
