"""The scaled Bessel functions z*K_1(z), z^2*K_2(z), their e^z twins, and their custom autograd."""

import scipy.special
import torch

from beans.bessel import bessel_z2k2, bessel_z2k2e, bessel_zk1, bessel_zk1e


def test_known_values():
    """Values match scipy and satisfy the identity z^2*K_2 = z^2*K_0 + 2*z*K_1."""
    z = torch.tensor([0.5, 1.0, 2.0, 5.0])
    expected_zk1 = torch.tensor(z.numpy() * scipy.special.kv(1, z.numpy()))
    torch.testing.assert_close(bessel_zk1(z), expected_zk1, atol=1e-12, rtol=1e-10)

    expected_z2k2 = torch.tensor(z.numpy() ** 2 * scipy.special.kv(2, z.numpy()))
    torch.testing.assert_close(bessel_z2k2(z), expected_z2k2, atol=1e-12, rtol=1e-10)

    k0 = torch.tensor(scipy.special.kv(0, z.numpy()))
    k1 = torch.tensor(scipy.special.kv(1, z.numpy()))
    torch.testing.assert_close(bessel_z2k2(z), z**2 * k0 + 2 * z * k1, atol=1e-12, rtol=1e-10)


def test_limits_and_finiteness():
    """z*K_1 -> 1 and z^2*K_2 -> 2 as z -> 0; values and grads stay finite up to z ~ 630."""
    z_small = torch.tensor([1e-10, 1e-15, 1e-20])
    torch.testing.assert_close(bessel_zk1(z_small), torch.ones_like(z_small), atol=1e-6, rtol=0)
    torch.testing.assert_close(bessel_z2k2(z_small), 2 + 0 * z_small, atol=1e-6, rtol=0)

    z_range = torch.logspace(-20, 2.8, 70)
    assert torch.isfinite(bessel_zk1(z_range)).all()
    assert torch.isfinite(bessel_z2k2(z_range)).all()
    for fn in (bessel_zk1, bessel_z2k2):
        z = torch.tensor([100.0, 500.0], dtype=torch.float64, requires_grad=True)
        fn(z).sum().backward()
        assert torch.isfinite(z.grad).all()


def test_gradients():
    """The custom backward passes torch.autograd.gradcheck."""
    z = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    torch.autograd.gradcheck(bessel_zk1, z.clone().requires_grad_(True))
    torch.autograd.gradcheck(bessel_z2k2, z.clone().requires_grad_(True))


def test_exponentially_scaled_twins():
    """e^z times the plain ones, finite where K underflows, gradcheck to second order."""
    z = torch.tensor([0.5, 2.0, 20.0, 300.0])
    torch.testing.assert_close(bessel_zk1e(z), z.exp() * bessel_zk1(z), rtol=1e-12, atol=0)
    torch.testing.assert_close(bessel_z2k2e(z), z.exp() * bessel_z2k2(z), rtol=1e-12, atol=0)
    z_far = torch.tensor([800.0, 1e4])
    assert (bessel_zk1e(z_far) > 0).all() and (bessel_z2k2e(z_far) > 0).all()
    zg = torch.tensor([0.3, 2.0, 40.0], dtype=torch.float64, requires_grad=True)
    for fn in (bessel_zk1e, bessel_z2k2e):
        torch.autograd.gradcheck(fn, zg)
        torch.autograd.gradgradcheck(fn, zg)
