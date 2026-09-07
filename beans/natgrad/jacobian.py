import torch
import torch.func


class PerSampleJacobian:
    """Per-sample Jacobian J[s, :] = d fn / dtheta of a vmap-pure scalar fn(theta, *args_s).

    args are (Ns, ...) tensors vmapped over dim 0; theta is shared and read live, so values (Ns,)
    and J (Ns, Np) are frozen at construction while evaluate() re-reads theta.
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
