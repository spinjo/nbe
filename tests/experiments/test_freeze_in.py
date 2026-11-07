"""FreezeInIC: the x0 freeze-in seed table (experiments/freeze_in.py)."""

import math

import torch
from scipy.integrate import quad

from experiments.freeze_in import FreezeInIC


def test_freeze_in_ic_against_quadrature():
    """A power-law kappa is exact in the log-log table, inside and past its nodes, and the per-row
    ln(n/n_eq) matches an independent quadrature of y^2 f_eq (1 - e^-kappa s)."""
    a, p = 0.3, 0.45  # kappa rises with y; the quad grid starts at 1e-4, below the nodes
    y = torch.logspace(-2.5, 2.0, 19, dtype=torch.float64)
    ic = FreezeInIC(y, a * y**p, lambda q: 1.0 / torch.expm1(q))
    probe = torch.tensor([1e-3, 0.37, 5.0, 300.0], dtype=torch.float64)
    torch.testing.assert_close(ic.kappa(probe), a * probe**p, rtol=1e-12, atol=0.0)
    s = torch.tensor([1e-6, 1e-2, 1.0, 30.0], dtype=torch.float64)
    got = ic.log_number(s)

    def number(fn):
        return sum(quad(fn, lo, hi, limit=200)[0] for lo, hi in ((0, 1), (1, 20), (20, 200)))

    n_eq = number(lambda q: q**2 / math.expm1(q))
    for si, gi in zip(s.tolist(), got.tolist(), strict=True):
        n = number(lambda q, si=si: q**2 / math.expm1(q) * -math.expm1(-a * q**p * si))
        assert abs(gi - math.log(n / n_eq)) < 1e-6


class _Boson:
    """Massive boson with a fit f; only what from_terms reads."""

    def __init__(self, mass, f_fit):
        self.mass, self.f_fit, self.sign, self.tiny = mass, f_fit, 1, 1e-30

    def get_energy(self, y):
        return (y**2 + self.mass**2).sqrt()

    def _equilibrium_f(self, y):
        return 1.0 / (self.get_energy(y).exp() - self.sign)


class _Term:
    """Gain of a production term on leg 0 (the observed one, bath idx 0) with a partner leg
    (bath idx 1, f = 1 unless overridden): g(y) f_partner times the observed leg's 1 + sign f."""

    idxs_in = (0, 1)

    def __init__(self, particle, g):
        self.particle, self.g = particle, g
        self.seen = []

    def collision_contribution(self, nsamples, y1, occupancies=None):
        p, occ = self.particle, occupancies or {}
        self.seen.append(sorted(occ))
        f1 = occ[0](y1) if 0 in occ else p.f_fit
        f2 = occ[1](y1) if 1 in occ else 1.0
        return {"gain": self.g(y1) * f2 * (1 + p.sign * f1) * torch.ones(1, nsamples)}


def test_from_terms_drops_the_observed_one_plus_f():
    """kappa = sum of gains / (2 r E H f_eq), f_eq Bose, the observed leg at f = 0 (its 1 + f
    gone, sign untouched), partner states passed through; a node without gain sits at tiny."""
    particle = _Boson(mass=0.5, f_fit=3.7)
    y = torch.logspace(-2.0, 1.0, 7, dtype=torch.float64)
    g = [lambda q: 0.2 * q, lambda q: torch.where(q > 1.0, 0.05 * q**2, 0.0)]
    hubble, r = 1.3, 3
    terms = [_Term(particle, gj) for gj in g]
    ic = FreezeInIC.from_terms(particle, terms, y, hubble, r, 4)
    assert particle.sign == 1 and terms[0].seen[0] == [0]
    want = (g[0](y) + g[1](y)) / (2 * r * particle.get_energy(y) * hubble)
    want = want / particle._equilibrium_f(y)
    torch.testing.assert_close(ic.log_kappa.exp(), want, rtol=1e-12, atol=0.0)
    half = FreezeInIC.from_terms(
        particle, terms, y, hubble, r, 4, occupancies={1: lambda q: 0.5 + 0 * q}
    )
    assert terms[0].seen[-1] == [0, 1]
    torch.testing.assert_close(half.log_kappa.exp(), 0.5 * want, rtol=1e-12, atol=0.0)
