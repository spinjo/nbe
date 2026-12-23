"""MeV reheating by X decaying into the EM plasma (1908.10189; 2609.31833 Setup I; 2501.01369):
a^4 rho_X = rho0 (a/a0) e^{1-g}, g = 1 + (Gamma/H0)(s - 1), s X's learned clock (1908 Eq. 2.35)."""

import math

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from experiments.logger import LOGGER
from experiments.neff import mixing as mx
from experiments.neff.analytic import neff_from_densities
from experiments.neff.bath import NeffATAO, NeffNoMixing
from experiments.neff.experiment import (
    NeffATAOExperiment,
    NeffNoMixingExperiment,
    neutrino_fd,
)
from nbe.bath import MomentSource
from nbe.condition import ConditionPrior, LogAxis
from nbe.particle import ZETA3
from nbe.scalar import LearnedScalar, ScalarRate

M_PL = 2.435e21  # reduced Planck mass [MeV], 1908 Eq. (2.38)
G_STAR = 10.75  # 1908 Eq. (2.37): e+-, gamma, three nu at T_RH
GL_T, GL_W = np.polynomial.legendre.leggauss(8)  # X's heat per step (ReheatingBath._x_heat)


def decay_rate(t_rh):
    """Gamma_X = 3 H(T_RH) [MeV] in a radiation bath of g* = 10.75, 1908 Eqs. (2.37)-(2.38)."""
    return 3.0 * math.sqrt(G_STAR * math.pi**2 / 90.0) * t_rh**2 / M_PL


def r_dist(rho, number, dofs):
    """1908 Eq. (3.6): (rho/n) / (3.15 T_eff), T_eff the FD temperature of n per helicity dof;
    scale-free, so comoving densities serve."""
    t_eff = (4.0 * math.pi**2 * number / (3.0 * ZETA3 * dofs)) ** (1.0 / 3.0)
    return rho / number / (3.15 * t_eff)


def _lagrange(nodes, t):
    """(len(t), len(nodes)) Lagrange basis through `nodes` at t, and its derivative."""
    others = [np.delete(nodes, i) for i in range(len(nodes))]
    cs = [np.poly(o) / np.prod(x - o) for x, o in zip(nodes, others, strict=True)]
    return (
        np.stack([np.polyval(c, t) for c in cs], 1),
        np.stack([np.polyval(np.polyder(c), t) for c in cs], 1),
    )


class ClockScalar(LearnedScalar):
    """X's clock s = 1 + H0 (t - t0), marched as lam = 1 + ln(s/s0): linear in logx where s is a
    power of x, so the step error estimate vanishes there."""

    def to_value(self, lam):
        return self.value0 * torch.exp(lam - 1.0)

    def slope(self, lam):
        return self.to_value(lam)


class ReheatingBath:
    """Bath mixin over a NeffBathBase: X's energy in H and its decay flux in the EM source, once
    bind_clock has bound X's clock s."""

    _x_iterate = None  # (stepper, condition, dlogx, frozen, history) of the live iterate

    def bind_clock(self, clock, rho_rad0, logx0, t_rh):
        """Bind X's clock s (rate H0/H), the radiation's comoving a^4 rho at logx0 (one T for every
        row) and t_rh(condition) -> (B,) T_RH [MeV]."""
        self.x_clock, self.rho_rad0, self.t_rh = clock, float(rho_rad0), t_rh
        self.x_logx0 = float(logx0)
        clock.rate = self.clock_rate
        # the radiation's physical H at logx0 [MeV]: rho = rho_rad0 / a0^4, a0 = x0/m_e
        a0 = math.exp(self.x_logx0) / self.mass0
        self.h_rad0 = math.sqrt(8 * math.pi / 3 * self.rho_rad0) / (self.mP * a0**2)

    def gamma_rad0(self, condition):
        """(B,) Gamma/H_rad at logx0 per row, H_rad of the radiation alone."""
        return decay_rate(self.t_rh(condition)) / self.h_rad0

    def rho_x0(self, condition):
        """(B,) comoving a^4 rho_X at logx0, the radiation X's decay products (decaying-matter
        attractor, leading order): rho_X/rho_rad = (5/2 H_rad/Gamma)^2."""
        return self.rho_rad0 * (2.5 / self.gamma_rad0(condition)) ** 2

    def gamma0(self, condition):
        """(B,) Gamma/H0 per row, H0 = H at logx0 with rho_X: g = 1 + gamma0 (s - 1)."""
        ratio = self.rho_x0(condition) / self.rho_rad0
        return self.gamma_rad0(condition) / torch.sqrt(1.0 + ratio)

    def depth(self, condition, params=None):
        """(B,) X's decay depth g = 1 + Gamma (t - t0) at s's live parameters or a snapshot."""
        return 1.0 + self.gamma0(condition) * (self.x_clock.values(condition, params) - 1.0)

    def rho_x(self, condition, params=None):
        """(B,) comoving a^4 rho_X at the electron's logx, at s's live parameters or a frozen
        snapshot: a^4 rho of a pressureless species grows like a; an exact zero once decayed."""
        g = self.depth(condition, params)
        a_ratio = math.exp(self.electron.logx - self.x_logx0)
        return self.rho_x0(condition) * a_ratio * torch.exp(1.0 - g)

    def get_hubble(self):
        # H^2 = 8 pi/3 grav (rho_bath + rho_X); the base sums the bath particles
        h = super().get_hubble()
        x = math.exp(self.electron.logx)
        grav = (self.mass0 / (self.mP * x)) ** 2
        rho_x = self.rho_x(self.electron.condition).view(-1, 1, 1)
        return (h.square() + 8 * math.pi / 3 * grav * rho_x).sqrt()

    def clock_rate(self, condition):
        """s's exact ScalarRate ds/dlogx = H0/H = (Gamma/H)/gamma0 on the electron's rows."""
        a = math.exp(self.electron.logx) / self.mass0
        decay_over_hubble = decay_rate(self.t_rh(condition)) * a / self.get_hubble().reshape(-1)
        return ScalarRate(decay_over_hubble / self.gamma0(condition), response={})

    def _x_rungs(self, stepper, dlogx, frozen, history):
        """(coef, weights, steps, rungs): the scheme's history weights, the steps back from the
        live logx and s's frozen parameter rungs they weigh."""
        j = stepper.particles.index(self.x_clock)
        olds, dlogx_prevs = history
        coef, weights = stepper.scheme.history_weights(dlogx, dlogx_prevs)
        rungs = [frozen[0][j], *(None if c is None else c[j].params for c in olds)]
        steps = (dlogx, *dlogx_prevs)[: len(weights)]
        return coef, weights, steps, rungs[: len(weights)]

    @torch.no_grad()
    def _x_flux(self, stepper, condition, dlogx, frozen, history, it):
        """X's flux per row as the node reads a coupled flux, X's exact heat in place of rho_X's
        change: -sum_k w_k D_k/coef with D_k from rung k (_x_heat), so the heat adds no truncation
        error. Iterate 0 outside the joint step seeds from s's frozen rungs."""
        coef, weights, steps, rungs = self._x_rungs(stepper, dlogx, frozen, history)
        if it == 0 and not self.node_joined():  # the live fit is still the warm start
            rhos = [self.rho_x(condition, r) for r in rungs]
            return (sum(w * rho for w, rho in zip(weights, rhos, strict=True)) - rhos[0]) / coef
        heat = self._x_heat(condition, steps, self._depths(condition, rungs))
        return -sum(w * d for w, d in zip(weights, heat, strict=True)) / coef

    def _depths(self, condition, rungs):
        """(k + 1, B) g at the live parameters, then at each of s's rungs."""
        return torch.stack([self.depth(condition, p) for p in (None, *rungs)])

    @torch.no_grad()
    def source_moments(self, like):
        # X's heat reads s's live depth, so the node responds to s's relative move a (s joins the
        # moment step with the node): sum_k w_k dD_k/da / coef, dg/da = gamma0 lam ds/dlam
        out = super().source_moments(like)
        if self._x_iterate is None:  # a pretrain outside the march: no live iterate
            return out
        stepper, condition, dlogx, frozen, history = self._x_iterate
        coef, weights, steps, rungs = self._x_rungs(stepper, dlogx, frozen, history)
        clock = self.x_clock
        lam = clock.lams(condition)
        g = self._depths(condition, rungs)
        dg = torch.zeros_like(g)
        dg[0] = self.gamma0(condition) * lam * clock.slope(lam)
        _, dheat = torch.func.jvp(lambda gs: self._x_heat(condition, steps, gs), (g,), (dg,))
        dsrc = sum(w * d for w, d in zip(weights, dheat, strict=True)) / coef
        return MomentSource({**out.response, clock: (dsrc * like).unsqueeze(-1)})

    def _x_heat(self, condition, steps, g):
        """(k, B) X's comoving heat D_i = rho0 int (a/a0) e^{1-g} dg from rung i to the live logx,
        g (k + 1, B) at the live point and the rungs (_depths) interpolated in logx (smooth where
        e^{1-g} is steep), 8-point Gauss-Legendre per step."""
        nodes = np.concatenate([[0.0], -np.cumsum(steps)])  # logx - live logx
        # e^{1-g} relative to the oldest rung (the smallest g): exponents <= 0, 0 once decayed
        g_ref, g = g[-1], g - g[-1]
        segs = []
        for lo, hi in zip(nodes[1:], nodes[:-1], strict=True):
            t = 0.5 * (hi - lo) * GL_T + 0.5 * (hi + lo)
            basis = _lagrange(nodes, t)
            b, db = (torch.as_tensor(m, dtype=g.dtype, device=g.device) for m in basis)
            w = torch.as_tensor(0.5 * (hi - lo) * GL_W * np.exp(t), dtype=g.dtype, device=g.device)
            segs.append((w[:, None] * torch.exp(-(b @ g)) * (db @ g)).sum(0))
        a_live = math.exp(self.electron.logx - self.x_logx0)
        rho_ref = self.rho_x0(condition) * a_live * torch.exp(1.0 - g_ref)
        return rho_ref * torch.cumsum(torch.stack(segs), 0)

    @torch.no_grad()
    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        super().before_assemble(stepper, condition, dlogx, frozen, history, it)
        # read by source_moments; X's flux is exact, so source_std gets no term
        self._x_iterate = (stepper, condition, dlogx, frozen, history)
        self._node_flux["X"] = self._x_flux(stepper, condition, dlogx, frozen, history, it)


class NeffReheatingBath(ReheatingBath, NeffNoMixing):
    pass


class NeffReheatingATAOBath(ReheatingBath, NeffATAO):
    pass


class ReheatingExperiment:
    """Experiment mixin for a neff march while X decays into EM (Setup I): the T_RH axis, X's clock
    s (bound in _make_bath) and the per-T_RH endpoint readouts."""

    def init_physics_post(self):
        super().init_physics_post()
        assert not self.em_only, "X heats EM through the neutrino flux coupling"
        self.T_EM_asymptote = math.nan  # entropy conservation fails under the injection

    def _marched(self):
        return [*super()._marched(), self.x_clock]

    def _marched_ips(self):
        return [*super()._marched_ips(), None]  # X's scalar steps outside the bath

    def _trajectory_modules(self):
        # a march snapshot carries the scalar's parameters; a restore prepares it with the species
        return [*super()._trajectory_modules(), self.x_clock]

    @torch.no_grad()
    def _endpoints(self):
        """N_eff, per-species R_dist (per helicity dof), T_EM/T0 and rho_X/(rho_gamma + rho_QED)
        per eval row; ends at condition0."""
        condition = self.eval_conditions
        self._prepare_all(condition)
        # rho_gamma + rho_QED: neff's N_eff denominator
        rho_em = self.photon.get_energy_density() + self.electron.qed_energy_density
        rho_x = self.bath.rho_x(condition).reshape(rho_em.shape)
        out = {
            "T_EM_ratio": self.electron.get_temperature() / self.electron.temperature,
            "rho_x_over_rho_gamma": rho_x / rho_em,
        }
        rho_tot = torch.zeros_like(rho_em)
        for label, p in zip(self.SPECIES_LABELS, self.particles, strict=True):
            rho, n = p.get_energy_density(), p.get_number_density()
            rho_tot = rho_tot + rho
            out[f"r_dist_{label}"] = r_dist(rho, n, p.dofs)
        out["neff"] = neff_from_densities(rho_tot, rho_em)
        self._prepare_all(self.condition0)
        return {k: v.reshape(-1).tolist() for k, v in out.items()}

    def _condition_counts(self):
        return {"T_RH": int(self.cfg.evaluation.num_t_rh)}, None

    def init_physics_pre(self):
        super().init_physics_pre()
        # T_RH(c) = t_rh_mev * 10**(width*c); width 0 marches one T_RH
        r = self.cfg.model.reheating
        width = float(r.log_t_rh_width)
        self.condition_prior = ConditionPrior(T_RH=LogAxis(width) if width else None)
        if not width:
            # a single-T_RH run starts at T0 = min(T(logx_min), k T_RH): at k T_RH the start's
            # Gamma/H, and so its memory of the start, is the same for every T_RH
            ev, me = self.cfg.evolution, float(self.cfg.model.me)
            t0 = min(me / math.exp(float(ev.logx_min)), float(r.t0_over_t_rh) * float(r.t_rh_mev))
            with open_dict(ev):
                ev.logx_min = math.log(me / t0)
            LOGGER.info(f"Single T_RH: T0 = {t0:.4g} MeV, evolution.logx_min = {ev.logx_min:.4f}")
        dim = self.condition_prior.dim
        assert not (dim and neutrino_fd(self.cfg)), "eq_muT neutrinos have no condition channel"
        for mod in self.cfg.particles.modules:
            mod.condition_dim = dim
        for node in (self.cfg.electron_particle, self.cfg.x_scalar):
            with open_dict(node):
                node.condition_dim = dim

    def _init_march(self):
        super()._init_march()
        if "T_RH" not in self.condition_prior:
            return
        # the eval rows at evaluation.t_rh_rows, plus condition0; null keeps the num_t_rh grid
        rows = self.cfg.evaluation.t_rh_rows
        if rows is None:
            return
        c = [self._t_rh_to_c(t) for t in rows]
        assert all(abs(v) <= 1.0 for v in c), f"eval rows {list(rows)} off the T_RH axis"
        c = sorted(set(c) | {0.0})
        self.eval_conditions = torch.tensor(c, device=self.device, dtype=self.dtype).reshape(-1, 1)

    def _t_rh_to_c(self, t_rh):
        r = self.cfg.model.reheating
        return math.log10(float(t_rh) / float(r.t_rh_mev)) / float(r.log_t_rh_width)

    def t_rh(self, condition):
        """(B,) T_RH per row [MeV]."""
        t = float(self.cfg.model.reheating.t_rh_mev)
        if "T_RH" not in self.condition_prior:
            return torch.full(
                condition.shape[:1], t, dtype=condition.dtype, device=condition.device
            )
        return t * self.condition_prior.value("T_RH", condition).reshape(-1)

    def _make_bath(self, particles, **extra):
        """neff's bath plus X's clock s (s = 1 at x0), X's start from the radiation (e, nu at
        equilibrium, photon) at x0 (ReheatingBath.rho_x0)."""
        logx0 = float(self.cfg.evolution.logx_min)
        bath = super()._make_bath(particles, **extra)
        self.x_clock = instantiate(self.cfg.x_scalar).to(self.device, dtype=self.dtype)
        rho_rad = 0.0
        for p in particles:
            p.set_logx(logx0)
            p.prepare(self.condition0)
            rho_rad += float((p.equilibrium_partner or p).get_energy_density().reshape(-1)[0])
        bath.bind_clock(self.x_clock, rho_rad, logx0, self.t_rh)
        return bath

    def npz_arrays_extra(self):
        return {
            **super().npz_arrays_extra(),
            "t_rh_mev": self.t_rh(self.eval_conditions).tolist(),
            **{f"{k}_by_t_rh": v for k, v in self._endpoints().items()},
        }

    def npz_meta_extra(self):
        r = self.cfg.model.reheating
        return dict(
            **super().npz_meta_extra(),
            t_rh_mev=float(r.t_rh_mev),
            log_t_rh_width=float(r.log_t_rh_width),
            t0_mev=float(self.cfg.model.me) / math.exp(float(self.cfg.evolution.logx_min)),
            integrator=str(self.cfg.evolution.integrator),
        )

    def _report_endpoint(self):
        super()._report_endpoint()
        ends = self._endpoints()
        rows = zip(
            self.t_rh(self.eval_conditions).tolist(),
            ends["neff"],
            ends["T_EM_ratio"],
            ends["rho_x_over_rho_gamma"],
            strict=True,
        )
        LOGGER.info(
            "Per T_RH: "
            + "; ".join(
                f"T_RH={t:.3f} N_eff={n:.5f} T_EM/T0={te:.5f} rho_X/rho_g={x:.1e}"
                for t, n, te, x in rows
            )
        )


class NeffReheatingExperiment(ReheatingExperiment, NeffNoMixingExperiment):
    """Without oscillations: nu_e and nu_x = nu_mu,tau (1908's nu_sp)."""


class NeffReheatingATAOExperiment(ReheatingExperiment, NeffATAOExperiment):
    """With oscillations, ATAO-(V,0): three eigenstates (2609 nuDSMC, 2501 FortEPiaNO, 1908 with
    one angle); R_dist is also read out per flavour."""

    FLAVOUR_LABELS = tuple(f"nu_{a}" for a in mx.FLAVOURS)

    @torch.no_grad()
    def _flavour_densities(self):
        """{flavour: (rho_a, n_a)} per eval row, rho_a = sum_i w_ai rho_i, w_ai the y^3- (n: y^2-)
        weighted share of eigenstate i in flavour a on the live frame; ends at condition0."""
        self._prepare_all(self.eval_conditions)
        out = {a: [] for a in self.FLAVOUR_LABELS}
        for power, get in ((3, "get_energy_density"), (2, "get_number_density")):
            # (B, i, a): the projector's diagonal, eigenstate i's share of flavour a
            proj = self.bath.state.projector(power, self_potential=True)
            share = proj.diagonal(dim1=-3, dim2=-2)
            total = torch.stack([getattr(p, get)().reshape(-1) for p in self.particles], -1)
            for k, a in enumerate(self.FLAVOUR_LABELS):
                out[a].append((share[..., k] * total).sum(dim=-1))
        self._prepare_all(self.condition0)
        return out

    def npz_arrays_extra(self):
        dofs = self.particles[0].dofs
        return {
            **super().npz_arrays_extra(),
            **{
                f"r_dist_{a}_by_t_rh": r_dist(rho, n, dofs).tolist()
                for a, (rho, n) in self._flavour_densities().items()
            },
        }

    def npz_meta_extra(self):
        return {**super().npz_meta_extra(), "diagonal_partners": self.bath.state.diagonal_partners}
