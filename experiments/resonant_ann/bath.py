"""Resonant annihilation through a narrow s-channel vector A (2103.01944 Sec. 5.1, DRAKE's VRES model):
chi (index 0: a Dirac fermion, chibar an identical copy folded into the same f, dofs 2) against one Dirac flavour f
(index 1) in equilibrium at the SM temperature, mu = 0. Clock logx = ln x_clock, x_clock = x0 a; momenta comoving in
T_ref/a, so m_chi = x_clock and an invariant over x_clock^2 is in units of m_chi^2 (experiments.gstar.SMClock).
The |M|^2 are spin-summed over every leg (beans' 1/g1 convention), in units m_chi = 1; chi's dofs count chi alone, so
chi chibar -> f fbar, observed at both chi legs (Bath.set_reactions: chibar is chi's f), carries 1/2:
  m_A^2 = 4/(1 + delta), Gamma = gamma_t m_A constant (Eq. (20), footnote 9), rho = sqrt(g_chi g_f).
delta and rho are floats, or callables of chi's condition giving them per row (a conditional march over delta)."""

import math

import torch

from beans.bath import Bath, Operator, Reaction
from beans.kinematics import minkowski_inner
from beans.particle import EquilibriumParticle


def mediator_mass2(delta):
    """m_A^2 / m_chi^2 from delta = (2 m_chi / m_A)^2 - 1."""
    return 4.0 / (1.0 + delta)


def msq_annihilation(s, t, r, delta, gamma_t, rho):
    """chi chibar -> f fbar through A (impl D2): 8 rho^4 |P(s)|^2 [(t - M)^2 + (u - M)^2 + 2 s M], M = 1 + r^2,
    |P|^2 = 1/((s - m_A^2)^2 + m_A^2 Gamma^2). Its angle average (16/3) rho^4 (s + 2)(s + 2 r^2) |P|^2 is Eq. (19)."""
    M = 1.0 + r * r
    u = 2.0 * M - s - t
    mA2 = mediator_mass2(delta)
    return (
        8.0
        * rho**4
        * ((t - M) ** 2 + (u - M) ** 2 + 2.0 * s * M)
        / ((s - mA2) ** 2 + (mA2 * gamma_t) ** 2)
    )


def msq_elastic(s, t, r, delta, rho):
    """chi f -> chi f plus chi fbar -> chi fbar (impl D4): 16 rho^4 [(s - M)^2 + (u - M)^2 + 2 t M] / (t - m_A^2)^2,
    = Eq. (21) with omega = (s - 1 - r^2)/2 (f's energy in the chi rest frame); the t-channel A carries no width."""
    M = 1.0 + r * r
    u = 2.0 * M - s - t
    return (
        16.0
        * rho**4
        * ((s - M) ** 2 + (u - M) ** 2 + 2.0 * t * M)
        / (t - mediator_mass2(delta)) ** 2
    )


def partner_fermion(r, clock, **kwargs):
    """f at the SM temperature tau(a), mu = 0 (impl D3): a Dirac fermion of mass r x_clock (mass0 = 1), dofs 2; its
    antiparticle legs are drawn from the same f."""
    partner = EquilibriumParticle(
        mass=r, mass0=1.0, temperature=1.0, dofs=2, statistics="fermi", **kwargs
    )
    partner.clock = clock
    return partner


def at_rows(v, condition, ndim=1):
    """A model parameter: a float, or a callable of the condition giving it per row, shaped (B,) + (1,) * (ndim - 1)."""
    if not callable(v):
        return v
    return v(condition).reshape(-1, *([1] * (ndim - 1)))


class _Invariants(Reaction):
    """s and t = (p_a - p_c)^2 of an a b -> c d event in units of m_chi^2; delta and rho per row (at_rows)."""

    def _params(self):
        c = self.particles[0].condition
        return at_rows(self.delta, c, 2), at_rows(self.rho, c, 2)

    def _st(self, p):
        a, b, c, _ = p.unbind(-2)
        x2 = math.exp(2 * self.particles[0].logx)
        return minkowski_inner(a + b, a + b) / x2, minkowski_inner(a - c, a - c) / x2


class Annihilation(_Invariants):
    def __init__(self, particles, r, delta, gamma_t, rho):
        super().__init__((0, 0), (1, 1), particles)
        self.r, self.delta, self.gamma_t, self.rho = r, delta, gamma_t, rho
        chi = self.particles[
            0
        ]  # m_A^2 in momentum units: m_chi^2 = chi.mass^2 per row (impl N1, N2)
        self.set_s_channel(
            lambda: mediator_mass2(at_rows(delta, chi.condition)) * chi.mass.square(), gamma_t
        )

    def get_amplitude(self, p):
        s, t = self._st(p)
        delta, rho = self._params()
        return msq_annihilation(s, t, self.r, delta, self.gamma_t, rho) / 2


class Elastic(_Invariants):
    def __init__(self, particles, r, delta, rho, scale=1.0):
        super().__init__((0, 1), (0, 1), particles)
        self.r, self.delta, self.rho, self.scale = r, delta, rho, scale

    def get_amplitude(self, p):
        s, t = self._st(p)
        delta, rho = self._params()
        return self.scale * msq_elastic(s, t, self.r, delta, rho)


class FokkerPlanck(Operator):
    """chi f <-> chi f in DRAKE's Fokker-Planck limit (2103.01944 Eq. (5), impl D12): at chi's momentum p,
    df/dt = (gamma / 2) [T E f'' + (2 T E / p + p + T p / E) f' + 3 f], T the bath's (clock.tau), E chi's energy, gamma
    = gamma_of(logx) (Eq. (6)), a rate. Deterministic: f, f', f'' by autograd of chi's get_f at the row. Linear in f,
    so a pin mode m's response is the operator on f m. kappa = gamma E / (2 T), the operator's diffusion T E gamma / 2
    over one bath temperature of momentum (the shortest scale the FP limit describes), the order of the exact elastic's
    loss rate (~gamma m / T) the march holds. Elastic: it conserves chi's number."""

    def __init__(self, chi, gamma_of, clock):
        self.chi, self.gamma_of, self.clock = chi, gamma_of, clock

    def conserves(self, ip):
        return True, False

    @staticmethod
    def _d(F, wrt, keep=True):
        """dF/dwrt per row (rows independent), 0 where F does not depend on it."""
        if not F.requires_grad:
            return torch.zeros_like(wrt)
        (d,) = torch.autograd.grad(
            F.sum(), wrt, create_graph=keep, retain_graph=True, allow_unused=True
        )
        return torch.zeros_like(wrt) if d is None else d

    @classmethod
    def _mode_derivatives(cls, m, y, u, f1, f2):
        """(m, m', m'') of a pin mode m(y, u) along u = f(y): chain rule on its partials, so f's derivatives (the
        costly double backward through the mixture) are taken once for every mode."""
        m_y, m_u = cls._d(m, y), cls._d(m, u)
        m_yy, m_yu, m_uu = cls._d(m_y, y, False), cls._d(m_y, u, False), cls._d(m_u, u, False)
        d1 = m_y + m_u * f1
        d2 = m_yy + 2 * m_yu * f1 + m_uu * f1 * f1 + m_u * f2
        return m.detach(), d1.detach(), d2.detach()

    def derivatives(self, y, get_f=None):
        """(f, f', f'') of chi's get_f (or get_f) at the rows y (Ns, 1)."""
        get_f = get_f or self.chi.get_f
        # eager: f'' is a double backward, which compiled kernels (the mixture's) do not support
        with torch.enable_grad(), torch.compiler.set_stance("force_eager"):
            yg = y.detach().clone().requires_grad_(True)
            fg = get_f(yg)
            f1g = self._d(fg, yg)
            f2 = self._d(f1g, yg, False).detach()
        return fg.detach(), f1g.detach(), f2

    def apply(self, y, F, F1, F2):
        """df/dt of the operator on a function with values (F, F', F'') at the rows y (Ns, 1)."""
        chi = self.chi
        T, gamma = self.clock.tau(chi.logx), self.gamma_of(chi.logx)
        E = chi.get_energy(y)
        drift = 2 * T * E / y + y + T * y / E
        return 0.5 * gamma * (T * E * F2 + drift * F1 + 3 * F)

    def rates(self, y, hubble, pinned=None):
        chi = self.chi
        y = y.detach().reshape(-1, 1)
        f, f1, f2 = self.derivatives(y)
        net = self.apply(y, f, f1, f2).reshape(-1) / hubble
        T, gamma = self.clock.tau(chi.logx), self.gamma_of(chi.logx)
        kappa = (gamma * chi.get_energy(y) / (2 * T)).reshape(-1) / hubble
        # no gain / loss split: the breakdown shows the net
        out = {"net": net, "gain": net, "loss": torch.zeros_like(net), "kappa": kappa}
        if pinned is not None:
            rows = []
            for ip, particle in pinned:
                resp = net.new_zeros(2, len(net))
                if ip == 0:  # d ln f = m: the operator on f m
                    with torch.enable_grad(), torch.compiler.set_stance("force_eager"):
                        yy, u = y.clone().requires_grad_(True), f.clone().requires_grad_(True)
                        for k, mk in enumerate(particle.pin_modes(yy, u).unbind(-1)):
                            m, m1, m2 = self._mode_derivatives(mk, yy, u, f1, f2)
                            on_fm = self.apply(
                                y, f * m, f1 * m + f * m1, f2 * m + 2 * f1 * m1 + f * m2
                            )
                            resp[k] = on_fm.reshape(-1) / hubble
                rows.append(resp)
            out["response"] = torch.cat(rows)
        return out


class ResonantAnnBath(Bath):
    """chi chibar <-> f fbar (Annihilation) and chi f <-> chi f (Elastic), both observed at chi (impl D2, D4, D5:
    A is not a species, no self-scattering). r = m_f / m_chi, gamma_t = Gamma_A / m_A: floats; delta, rho: floats or
    per-row callables (at_rows);
    elastic_scale multiplies the elastic |M|^2 (1: the model; a diagnostic of the elastic strength, impl Sd1);
    fokker_planck: None (the exact elastic term), or gamma_of(logx) for DRAKE's FP operator in its place (FokkerPlanck)."""

    def __init__(
        self,
        particles,
        r,
        delta,
        gamma_t,
        rho,
        clock,
        madnis=None,
        elastic_scale=1.0,
        fokker_planck=None,
    ):
        super().__init__(particles, madnis=madnis, clock=clock)
        assert len(self.particles) == 2
        reactions = [Annihilation(self.particles, r, delta, gamma_t, rho)]
        if fokker_planck is None:
            reactions.append(Elastic(self.particles, r, delta, rho, elastic_scale))
        else:
            assert elastic_scale == 1.0, "elastic_scale acts on the exact term only"
        self.set_reactions(reactions, observed=(0,))
        if fokker_planck is not None:
            self.add_operator(0, FokkerPlanck(self.particles[0], fokker_planck, clock))
