import pytest
import torch

from beans.momentum import MomentumParametrization


@pytest.mark.parametrize("alpha", [1.0, 2.0, 3.0, 5.0])
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, 5.0])
def test_parametrization(alpha, beta, N=1000):
    torch.set_default_dtype(torch.float64)

    parametrization = MomentumParametrization(alpha=alpha, beta=beta)
    u = torch.rand(N)

    # test invertibility
    y = parametrization.u_to_y(u)
    u_prime = parametrization.y_to_u(y)
    y_prime = parametrization.u_to_y(u_prime)
    torch.testing.assert_close(u, u_prime, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(y, y_prime, rtol=1e-6, atol=1e-6)

    # test jacobians
    y.requires_grad_()
    u_prime = parametrization.y_to_u(y)
    du_dy_autograd = torch.autograd.grad(u_prime, y, grad_outputs=torch.ones_like(y))[0]
    du_dy_parametrization = parametrization.du_dy(y=y)
    torch.testing.assert_close(du_dy_autograd, du_dy_parametrization, rtol=1e-6, atol=1e-6)

    u.requires_grad_()
    y = parametrization.u_to_y(u)
    dy_du_autograd = torch.autograd.grad(y, u, grad_outputs=torch.ones_like(u))[0]
    dy_du_parametrization = parametrization.dy_du(u=u)
    torch.testing.assert_close(dy_du_autograd, dy_du_parametrization, rtol=1e-6, atol=1e-6)
