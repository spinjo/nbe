"""Bath of vanilla N1 leptogenesis: the learned N1 (index 0), the massless equilibrium l, Phi, q3,
t, and N1 <-> l Phi plus the Delta L = 1 top scatterings of 2605 Eq. (25), 2 C_s + 4 C_t.

B-L is the lepton asymmetry in kinetic equilibrium, f_(l-lbar) = (4/3) N_B-L f_l^eq (HPW): its rate
is the lepton's collision term linearised in f_(l-lbar), on the N-observed events."""

import math

import torch
from madspace import TPropagatorMapping

from beans.bath import RadiationBath, Reaction
from beans.generator import pad_like
from beans.kinematics import minkowski_inner
from beans.particle import EquilibriumParticle

from . import amplitudes as amp

LEPTON, HIGGS, QUARK, TOP = 1, 2, 3, 4
# (statistics, dofs); the dofs only label the species, H runs on the constant g*
PARTNERS = {LEPTON: ("fermi", 2), HIGGS: ("bose", 2), QUARK: ("fermi", 6), TOP: ("fermi", 3)}


class _Mapped(list):
    det = None


class UnitScaledMapping(TPropagatorMapping):
    """madspace's t-channel map in the energy unit 1/lam, lam = 0.1/sqrt(a): madspace puts the
    massless t-pole at m^2 = -1e-2 of its own unit, i.e. at a in T units. Momenta come back in T
    units; the massless 2-body det is dimensionless."""

    def __init__(self, a, **mapping):
        super().__init__(**mapping)
        self.a = a  # a(): the pole's scale in T^2 units

    def map_forward(self, inputs):
        k, lam = self.random_dim(), 0.1 / math.sqrt(self.a())
        res = super().map_forward([*inputs[:k], *(x * lam for x in inputs[k:])])
        out = _Mapped([*(torch.as_tensor(q) / lam for q in list(res)[:-1]), None])
        out.det = torch.as_tensor(res.det)
        return out

    def map_inverse(self, inputs):
        lam = 0.1 / math.sqrt(self.a())
        return super().map_inverse([x * lam for x in inputs])


def per_row(v, particles, like):
    """A coupling: the float v, or v(condition) on the condition rows, padded to like's axes."""
    return pad_like(v(particles[0].condition).reshape(-1), like) if callable(v) else v


def make_partners():
    return [
        EquilibriumParticle(mass=0.0, statistics=s, temperature=1.0, dofs=d, mass0=1.0)
        for s, d in PARTNERS.values()
    ]


class LeptoProcess(Reaction):
    bl_factor = 1.0  # multiplies the process's B-L washout
    source = False  # only the decay violates CP (2605 Eq. (26))
    seed_power = 1  # the relaxation rate grows like z^seed_power below z0


def asymmetry(term, p, pinned=()):
    """(src, wash, response) per event of a LeptoProcess observed at N (a CollisionTerm): src =
    loss_N - gain_N (eps per N destroyed), wash = kappa_l (2/3) f_l with kappa_l = -d net_l/df_l;
    response {particle: (d src, d wash)} (..., M) to the pin modes of each pinned (bath idx,
    particle)."""
    source = term.reaction.source
    ys, fs, blocked = term.occupations(p)
    _, gain, loss, _ = term.statistical_factors(fs, blocked)
    tilts = {q: term.leg_response(ys, fs, blocked, ip, q) for ip, q in pinned}
    moves = {
        q: (gain.unsqueeze(-1) * r_gain, loss.unsqueeze(-1) * r_loss)
        for q, (r_gain, r_loss) in tilts.items()
        if r_gain is not None
    }
    src = loss - gain if source else torch.zeros_like(loss)
    d_src = {
        q: d_loss - d_gain if source else torch.zeros_like(d_loss)
        for q, (d_gain, d_loss) in moves.items()
    }
    j = term.legs.index(LEPTON)
    if j >= len(term.idxs_in):  # l across from the observed N: l gains what N loses
        gain, loss = loss, gain
        moves = {q: (d_loss, d_gain) for q, (d_gain, d_loss) in moves.items()}
    odds = fs[j] / (1 - fs[j])
    wash = (gain * odds + loss) * (2 / 3)
    response = {
        q: (d_src[q], (d_gain * odds.unsqueeze(-1) + d_loss) * (2 / 3))
        for q, (d_gain, d_loss) in moves.items()
    }
    return src, wash, response


class N1Decay(LeptoProcess):
    """N1 -> l Phi, both CP channels."""

    source = True
    seed_power = 3

    def __init__(self, particles, K, hm):
        super().__init__((0,), (LEPTON, HIGGS), particles)
        self.K, self.hm = K, hm

    def get_amplitude(self, p):
        z = pad_like(self.particles[0].mass, p[..., 0, 0])
        return amp.decay_amplitude_sq(per_row(self.K, self.particles, z), self.hm, z)


class SChannel(LeptoProcess):
    """N l -> t q3-bar and its CP image (x 2), |M_s|^2 of HPW A.3."""

    bl_factor = 2.0  # 2605 Eq. (26): twice the CP-pair count in the B-L washout
    # |M_s|^2 is flat in t
    mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.0)

    def __init__(self, particles, prefactor):
        super().__init__((0, LEPTON), (TOP, QUARK), particles)
        self.prefactor = prefactor

    def get_amplitude(self, p):
        pn, pl, pt, pq = p.unbind(-2)
        s = minkowski_inner(pn + pl, pn + pl)
        num = minkowski_inner(pn, pl) * minkowski_inner(pt, pq)
        pre = per_row(self.prefactor, self.particles, num)
        return 2 * pre * num / s.square().clamp(min=self.tiny)


class TChannel(LeptoProcess):
    """N q3 -> l t, N t-bar -> l q3-bar and CP images (equal |M|^2 for massless q3, t: x 4), |M_t|^2
    of HPW A.63 with HPW's cut |k| >= |k0| + a_h M on the exchanged Phi, k = p_N - p_l."""

    bl_factor = 2.0  # 2605 Eq. (26): twice the CP-pair count in the B-L washout

    def __init__(self, particles, prefactor, a_h):
        super().__init__((0, QUARK), (LEPTON, TOP), particles)
        self.prefactor, self.a_h = prefactor, a_h
        self.mapping = UnitScaledMapping(
            lambda: a_h * float(particles[0].mass.max()),
            integration_order=[0],
            invariant_power=0.7,
        )

    def get_amplitude(self, p):
        pn, pq, pl, pt = p.unbind(-2)
        k = pn - pl
        t = minkowski_inner(k, k)
        num = minkowski_inner(pn, pl) * minkowski_inner(pq, pt)
        pre = per_row(self.prefactor, self.particles, num)
        mu = self.a_h * pad_like(self.particles[0].mass, t)
        keep = k[..., 1:].norm(dim=-1) - k[..., 0].abs() >= mu
        return torch.where(keep, 4 * pre * num / t.square().clamp(min=self.tiny), 0.0)


class LeptoBath(RadiationBath):
    """K: a float, or a callable of the condition rows."""

    def __init__(self, particles, mP, gstar, K, a_h, madnis=None):
        super().__init__(particles, mP=mP, gstar=gstar, madnis=madnis)  # N1 left out of H
        assert len(self.particles) == 1 + len(PARTNERS)
        self.hm = self.h_rad / mP  # H(M)/M
        hm = self.hm
        pre = (
            (lambda c: amp.scattering_prefactor(K(c), hm))
            if callable(K)
            else amp.scattering_prefactor(K, hm)
        )
        reactions = [
            N1Decay(self.particles, K, hm),
            SChannel(self.particles, pre),
            TChannel(self.particles, pre, a_h),
        ]
        self.set_reactions(reactions, observed=(0,))

    @torch.no_grad()
    def asymmetry_kernels(self, y, weights, nsamples, rows=1):
        """(S, W, var_S, var_W, response) of dN_B-L/dz = eps S - N_B-L W at the prepared z, the
        first four (rows,); y (B, 1) the y_N quadrature nodes with weights (B,), every species
        prepared at B rows, row-major: rows condition rows x B/rows nodes. response {particle:
        (dS, dW)} (rows, M) to the pin modes of each pinned species, on the same draws."""
        n1 = self.particles[0]
        e1 = n1.get_energy(y).squeeze(-1)
        # d^3p_N/(2 pi)^3/(2 E_N)/(h_M n_gamma): dN/dz per event weight
        measure = weights * y.squeeze(-1) ** 2 / (self.hm * amp.N_GAMMA)
        measure = measure / (2 * math.pi**2) / (2 * e1)
        out = torch.zeros(4, rows, dtype=y.dtype, device=y.device)
        response = {}  # {particle: [dS, dW]}
        for proc in self.process_list:
            draw = proc.sample_inner(nsamples, y)
            p, det = draw.p, draw.det
            w = proc.count * torch.where(det > 0, proc.get_amplitude(p), 0.0) * det
            src, wash, moves = asymmetry(proc, p, self.pinned)
            bl_factor = proc.reaction.bl_factor
            for k, t in enumerate((w * src, bl_factor * w * wash)):
                mean, m2, n = self._chunk_stats(t, draw.strata)
                out[k] += (mean * measure).reshape(rows, -1).sum(-1)
                out[2 + k] += (m2 / ((n - 1) * n) * measure.square()).reshape(rows, -1).sum(-1)
            for q, (d_src, d_wash) in moves.items():
                acc = response.setdefault(q, [0.0, 0.0])
                for k, t in enumerate((d_src, bl_factor * d_wash)):
                    mean = (w.unsqueeze(-1) * t).mean(-2) * measure.unsqueeze(-1)
                    acc[k] = acc[k] + mean.reshape(rows, -1, t.shape[-1]).sum(1)
        return (*out.unbind(), {q: tuple(v) for q, v in response.items()})
