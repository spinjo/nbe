import scipy.special
import torch

from beans.bessel import bessel_z2k2, bessel_zk1


def test_known_values():
    """Values match scipy and satisfy the identity z^2*K_2 = z^2*K_0 + 2*z*K_1."""
    z = torch.tensor([0.5, 1.0, 2.0, 5.0])

    # z*K_1(z)
    expected_zk1 = torch.tensor(z.numpy() * scipy.special.kv(1, z.numpy()))
    torch.testing.assert_close(bessel_zk1(z), expected_zk1, atol=1e-12, rtol=1e-10)

    # z^2*K_2(z)
    expected_z2k2 = torch.tensor(z.numpy() ** 2 * scipy.special.kv(2, z.numpy()))
    torch.testing.assert_close(bessel_z2k2(z), expected_z2k2, atol=1e-12, rtol=1e-10)

    # underlying identity: z^2*K_2(z) = z^2*K_0(z) + 2*z*K_1(z)
    k0 = torch.tensor(scipy.special.kv(0, z.numpy()))
    k1 = torch.tensor(scipy.special.kv(1, z.numpy()))
    torch.testing.assert_close(bessel_z2k2(z), z**2 * k0 + 2 * z * k1, atol=1e-12, rtol=1e-10)


def test_scaled_small_z():
    """Scaled variants approach 1 and 2 as z -> 0 and remain finite throughout."""
    z_small = torch.tensor([1e-10, 1e-15, 1e-20])

    # z*K_1(z) -> 1 as z -> 0
    torch.testing.assert_close(bessel_zk1(z_small), torch.ones_like(z_small), atol=1e-6, rtol=0)

    # z^2*K_2(z) -> 2 as z -> 0
    torch.testing.assert_close(
        bessel_z2k2(z_small), 2 * torch.ones_like(z_small), atol=1e-6, rtol=0
    )

    # finite for the full range from very small to moderate z
    z_range = torch.logspace(-20, 1, 50)
    assert torch.isfinite(bessel_zk1(z_range)).all()
    assert torch.isfinite(bessel_z2k2(z_range)).all()


def test_gradients():
    """Backward pass is correct via torch.autograd.gradcheck."""
    z = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)

    torch.autograd.gradcheck(bessel_zk1, z.clone().requires_grad_(True))
    torch.autograd.gradcheck(bessel_z2k2, z.clone().requires_grad_(True))


def test_no_nan():
    """No NaN or Inf for large z; gradients at large z remain finite."""
    # large z: functions decay to 0 (underflow), must not become NaN
    large_z = torch.logspace(0, 2.8, 20)  # up to ~630
    assert torch.isfinite(bessel_zk1(large_z)).all()
    assert torch.isfinite(bessel_z2k2(large_z)).all()

    # backward at large z: gradients should be finite
    z_large = torch.tensor([100.0, 500.0], dtype=torch.float64, requires_grad=True)
    bessel_zk1(z_large).sum().backward()
    assert torch.isfinite(z_large.grad).all()

    z_large = torch.tensor([100.0, 500.0], dtype=torch.float64, requires_grad=True)
    bessel_z2k2(z_large).sum().backward()
    assert torch.isfinite(z_large.grad).all()


def test_negative_z_is_nan():
    """K_n is undefined for z < 0, so the floor must not hand back a plausible number."""
    z = torch.tensor([-1.0, -1e-30])

    assert torch.isnan(bessel_zk1(z)).all()
    assert torch.isnan(bessel_z2k2(z)).all()
