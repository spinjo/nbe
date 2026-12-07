"""The scaled Bessel functions e^z*z*K_1(z) and e^z*z^2*K_2(z) and their custom autograd."""

import scipy.special
import torch

from beans.bessel import bessel_z2k2e, bessel_zk1e


def test_known_values():
    """Values match scipy's kve, including where K itself underflows."""
    z = torch.tensor([0.5, 1.0, 2.0, 5.0, 20.0, 300.0, 800.0, 1e4])
    zn = z.numpy()
    expected_zk1 = torch.tensor(zn * scipy.special.kve(1, zn))
    torch.testing.assert_close(bessel_zk1e(z), expected_zk1, atol=0, rtol=1e-12)
    expected_z2k2 = torch.tensor(zn**2 * scipy.special.kve(2, zn))
    torch.testing.assert_close(bessel_z2k2e(z), expected_z2k2, atol=0, rtol=1e-10)


def test_gradients():
    """The custom backward passes gradcheck to second order."""
    z = torch.tensor([0.3, 2.0, 40.0], dtype=torch.float64, requires_grad=True)
    for fn in (bessel_zk1e, bessel_z2k2e):
        torch.autograd.gradcheck(fn, z)
        torch.autograd.gradgradcheck(fn, z)
