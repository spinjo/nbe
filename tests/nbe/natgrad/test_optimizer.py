"""NaturalGradientOptimizer: the line search and the influence rows."""

import torch
import torch.func
from torch import nn

from nbe.natgrad import AssembledSVDSolver, NaturalGradientOptimizer
from nbe.particle import _DirectParams


class ToyParticle(nn.Module):
    """p(y; theta) = exp(sum_k alpha_k exp(-k y)) with alpha = net(condition), no constants."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, condition, y):
        alpha = self.net(condition.unsqueeze(0)).squeeze(0)
        k = torch.arange(alpha.shape[-1], dtype=y.dtype, device=y.device)
        return torch.exp((alpha * torch.exp(-k * y)).sum())

    def natgrad_constants(self, condition):
        return ()

    def density(self, condition, y):
        return torch.func.vmap(self)(condition, y)


def _overshoot_case(Na=4, B=8, seed=5):
    """A target far above the toy density: the full Gauss-Newton step of exp(linear) overshoots."""
    torch.manual_seed(seed)
    p = ToyParticle(_DirectParams(num_params=Na, init_scale=0.1))
    condition, y = torch.empty(B, 0), torch.linspace(0.2, 2.0, B)
    with torch.no_grad():
        target = 30.0 * p.density(condition, y)
    return p, condition, y, target


def test_the_influence_is_the_applied_steps_first_order_row_weights():
    """read . J (theta_new - theta) == influence . (target - values) for the step the line search
    applied (here shortened), J the particle's autograd Jacobian at the old theta; fit_residual
    is target - values less J of the full direction."""
    p, cond, y, target = _overshoot_case()
    param = p.net.generator_params
    torch.manual_seed(1)
    read = torch.randn(y.numel())
    weights = 0.5 + torch.rand(y.numel())
    theta = param.detach().clone()

    def density(t):
        def one(c, yy):
            return torch.func.functional_call(p, {"net.generator_params": t}, (c, yy))

        return torch.func.vmap(one)(cond, y)

    J = torch.func.jacrev(density)(theta)
    g = p.density(cond, y).detach()
    opt = NaturalGradientOptimizer([p], solver=AssembledSVDSolver(diag_shift=1e-3), lr=1.0)
    info = opt.step_batch([(cond, y, target, weights, None, None, read)])
    assert 0.0 < info["step_scale"][0] < 1.0
    full = (param.detach() - theta) / info["step_scale"][0]
    torch.testing.assert_close(target - g - J @ full, info["fit_residual"][0])
    moved = read @ (J @ (param.detach() - theta))
    torch.testing.assert_close(moved, info["influence"][0] @ (target - g), rtol=1e-9, atol=0)
