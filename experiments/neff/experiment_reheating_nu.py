"""2609.31833 Setup II: X at rest decays into nu_a nubar_a (B_a = 1/3), the daughters at p* = m_X/2,
no inverse decays; the neff march without oscillations plus X's decay depth D as a learned scalar.

The line enters the nu equations as a source: X's released number per species and dlogx, on a
Gamma(line_conc) profile of mean y* = p*/T_ref, the nu family's sharpest component, so number and
energy are exact. It is a Bath source: under reverse_sampling_outer also a reverse channel, its rows
drawn from that profile at its exact density, its share set beside the processes', so the rows
follow the line out of the fit's support. The daughters' Pauli blocking is the sharp line's
product rule r = (1 - f+)(1 - f-) = u^2/(1 + phi u): u = 1 - f+ the occupation ahead of the line,
phi the daughters it offers per state it sweeps. f+ is the fit at y* minus the line's own deposit
there, which the source lays and the rows' relaxation rate erodes. The EM node receives the weak
exchange alone: the line's exact energy leaves the summed nu flux, and X's pressureless energy
sits in H."""

import dataclasses
import math

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.bath import Operator
from beans.particle import LearnedParticle
from beans.scalar import ScalarRate
from experiments.eval_utils import validation_grid
from experiments.logger import LOGGER
from experiments.neff.bath import NeffNoMixing
from experiments.neff.experiment import NeffNoMixingExperiment
from experiments.neff.experiment_reheating import XDecayExperiment

HBAR = 6.582119569e-22  # MeV s
T_START_MEV = 20.0  # Eq. (98)'s abundance is given here, and the march starts here
N_FLAVOURS = 3
NEFF_SM = 3.044  # 2609's Delta N_eff reference
GL_T, GL_W = np.polynomial.legendre.leggauss(8)  # the line's deposit per committed interval


def abundance(m_x_mev, a_tau_mev):
    """Y_X = n_X/s at 20 MeV, 2609 Eq. (98): m_X Y_X = A_tau x/(1 + x^4)^(1/4), x = m_X/10 MeV."""
    x = m_x_mev / 10.0
    return a_tau_mev * x / (1.0 + x**4) ** 0.25 / m_x_mev


@torch.no_grad()
def entropy_density(particles):
    """sum (rho + P)/T on row 0 of the prepared particles at equilibrium: a learned species'
    partner, an equilibrium species itself (the EM node with its QED EoS)."""
    s = 0.0
    for p in particles:
        q = p.equilibrium_partner if isinstance(p, LearnedParticle) else p
        rho, P = (float(v().reshape(-1)[0]) for v in (q.get_energy_density, q.get_pressure_density))
        s += (rho + P) / float(q.get_temperature().reshape(-1)[0])
    return s


def blocked_share(u0, phi, alpha):
    """r solving r = u^2/(1 + phi u) at u = u0 + alpha r: the sharp line's product rule
    (1 - f+)(1 - f-), u = 1 - f+ ahead of the line, f- = f+ + phi r behind it (a state under the
    line gains phi in 1/(1 - f)). alpha r is the live step's own deposit at the line, <= phi r."""
    b = 1.0 + u0 * (phi - 2.0 * alpha)
    return 2.0 * u0.square() / (b + (b.square() + 4.0 * alpha * (phi - alpha) * u0.square()).sqrt())


@dataclasses.dataclass(frozen=True)
class LineRates:
    """X's decay on the prepared rows, all (N,): Gamma/H, n_X, and per nu bath index the blocking r,
    the released number Ndot = 2 n_X (Gamma/H) B r per dlogx, the fit at y*, the occupation f+
    ahead of the line and phi, the daughters offered per state swept."""

    y_star: float
    decay_over_hubble: torch.Tensor
    n_x: torch.Tensor
    blocking: dict
    released: dict
    f_fit: dict
    f_plus: dict
    phi: dict

    def energy(self):
        """sum Ndot y*: the line's energy per dlogx (massless daughters)."""
        return sum(self.released.values()) * self.y_star


class LineSource(Operator):
    """The line at nu species ip as a Bath operator, a pure gain whose product law is the line
    profile: X decays at rest whatever the nu occupy. What it reads (the blocking at y*) lags one
    Picard iterate."""

    law = True

    def __init__(self, bath, ip):
        self.bath, self.ip = bath, ip

    def rates(self, y, hubble, pinned=None):
        gain = self.bath.line_rate(self.ip, y)
        zero = torch.zeros_like(gain)
        return {"net": gain, "gain": gain, "loss": zero, "kappa": zero}

    def sample(self, n):
        return self.bath.line_law().sample((n,))

    def density(self, y):
        return self.bath.line_pdf(y)


class ReheatingNuBath:
    """Bath mixin over a NeffBathBase: X in H, its depth's blocked rate, the line at the nu rows
    and the line's energy out of the EM node's flux, once bind_x has bound the depth."""

    def bind_x(self, depth, *, m_x, tau_s, n_x0, logx0, line_conc):
        """depth: the LearnedScalar D (1 at logx0), dD/dlogx its bound rate; n_x0 comoving n_X at
        logx0 [T_ref^3]; m_x [MeV], tau_s [s]."""
        self.x_depth = depth
        depth.rate = self.depth_rate
        self.m_x, self.gamma_x = float(m_x), HBAR / float(tau_s)
        self.n_x0, self.x_logx0, self.line_conc = float(n_x0), float(logx0), float(line_conc)
        # B per species: one flavour per 2 dofs (nu + nubar, one helicity each)
        dofs = {ip: float(self.particles[ip].dofs) for ip in self.nu_ips}
        assert sum(dofs.values()) == 2 * N_FLAVOURS, f"nu dofs {dofs}: three flavours of 2"
        self.branching = {ip: d / (2 * N_FLAVOURS) for ip, d in dofs.items()}
        self._line_audit = {}
        self._kappa_line = dict.fromkeys(self.nu_ips, 0.0)
        self._deposits = {ip: [] for ip in self.nu_ips}  # committed (logx, Ndot, K)
        self._deposit_stack = {}
        for ip in self.nu_ips:
            self.add_operator(ip, LineSource(self, ip))

    def y_star(self):
        """The daughters' comoving momentum p*/T_ref at the electron's logx, T_ref = mass0/x."""
        return 0.5 * self.m_x * math.exp(self.electron.logx) / self.mass0

    def n_x(self, condition, params=None):
        """(N,) comoving n_X = n_X0 e^{1 - D} at D's live parameters or a frozen snapshot."""
        return self.n_x0 * torch.exp(1.0 - self.x_depth.values(condition, params))

    def rho_x(self, condition, params=None):
        """(N,) comoving a^4 rho_X = (m_X/T_ref) n_X at the electron's logx: X is at rest."""
        return self.m_x * math.exp(self.electron.logx) / self.mass0 * self.n_x(condition, params)

    def get_hubble(self):
        # H^2 = 8 pi/3 grav (rho_bath + rho_X); the base sums the bath particles
        h = super().get_hubble()
        grav = (self.mass0 / (self.mP * math.exp(self.electron.logx))) ** 2
        rho_x = self.rho_x(self.electron.condition).view(-1, 1, 1)
        return (h.square() + 8 * math.pi / 3 * grav * rho_x).sqrt()

    def line_rates(self):
        """LineRates on the prepared rows, at the live fits (get_hubble is the comoving a H): f+ =
        the fit at y* minus the line's own deposit there, the live step's part in closed form."""
        logx = self.electron.logx
        a = math.exp(logx) / self.mass0
        decay_over_hubble = self.gamma_x * a / self.get_hubble().reshape(-1)
        n_x = self.n_x(self.electron.condition)
        y_star = self.y_star()
        out = {k: {} for k in ("blocking", "released", "f_fit", "f_plus", "phi")}
        for ip in self.nu_ips:
            p = self.particles[ip]
            f_fit = p.get_f(torch.full_like(n_x, y_star).unsqueeze(-1)).reshape(-1)
            per_r = 2.0 * n_x * decay_over_hubble * self.branching[ip]  # Ndot at r = 1
            to_f = 2 * math.pi**2 / (p.dofs * y_star**3)  # number per dlogx -> f at the line
            past, w_prev, w_live, ndot_prev = self._deposit_weights(ip, logx, n_x)
            u0 = (1.0 - f_fit + to_f * (past + w_prev * ndot_prev)).clamp(0.0, 1.0)
            phi, alpha = to_f * per_r, to_f * w_live * per_r
            r = blocked_share(u0, phi, alpha)
            for k, v in zip(out, (r, per_r * r, f_fit, 1.0 - u0 - alpha * r, phi), strict=True):
                out[k][ip] = v
        return LineRates(y_star, decay_over_hubble, n_x, **out)

    def _profile_kernel(self, lag):
        """y times the density of the line profile laid lag e-folds ago, read at today's y*."""
        c = self.line_conc
        return torch.exp(c * math.log(c) - math.lgamma(c) + c * (lag - 1.0 - torch.expm1(lag)))

    def _deposit_weights(self, ip, logx, like):
        """The line's deposit at y*(logx) in number per dlogx, int Ndot(l) q(logx - l) e^{-(K(logx)
        - K(l))} dl with K = int kappa_bar dlogx, as (past (N,), w_prev, w_live, Ndot_prev (N,)):
        the committed intervals' part and the live interval's weights on its two ends. Ndot is
        linear and 8-point Gauss-Legendre per interval; over the live one, the last kappa_bar."""
        zero = torch.zeros_like(like)
        stack = self._deposit_stack.get(ip)
        if stack is None:
            return zero, 0.0, 0.0, zero
        ls, ndots, ks = stack
        s = like.new_tensor((GL_T + 1.0) / 2.0)
        gw = like.new_tensor(GL_W / 2.0)
        k_now = ks[-1] + self._kappa_line[ip] * (logx - ls[-1])
        h = (ls[1:] - ls[:-1]).unsqueeze(-1)
        nodes = ls[:-1].unsqueeze(-1) + h * s
        k_nodes = ks[:-1].unsqueeze(-1) + (ks[1:] - ks[:-1]).unsqueeze(-1) * s
        w = h * gw * self._profile_kernel(logx - nodes) * torch.exp(k_nodes - k_now)
        past = ((w * (1.0 - s)).sum(-1) @ ndots[:-1] + (w * s).sum(-1) @ ndots[1:]).reshape(-1)
        h_live = logx - float(ls[-1])
        nodes = ls[-1] + h_live * s
        w = h_live * gw * self._profile_kernel(logx - nodes)
        w = w * torch.exp(-self._kappa_line[ip] * (logx - nodes))
        return past, float((w * (1.0 - s)).sum()), float((w * s).sum()), ndots[-1]

    @torch.no_grad()
    def commit_line(self):
        """Append the committed step's released number to each nu species' deposit history."""
        lr = self.line_rates()
        for ip in self.nu_ips:
            self._append_deposit(ip, self.electron.logx, lr.released[ip])

    def _append_deposit(self, ip, logx, ndot):
        """One committed entry (logx, Ndot, K), K grown by the last kappa_bar over the interval."""
        entries = self._deposits[ip]
        k = entries[-1][2] + self._kappa_line[ip] * (logx - entries[-1][0]) if entries else 0.0
        entries.append((logx, ndot.clone(), k))
        self._deposit_stack[ip] = (
            ndot.new_tensor([e[0] for e in entries]),
            torch.stack([e[1] for e in entries]),
            ndot.new_tensor([e[2] for e in entries]),
        )

    def depth_rate(self, condition):
        """D's ScalarRate dD/dlogx = (Gamma/H) sum_a B_a r_a: exact, no stiffness (r reads the nu
        fits, H every density)."""
        lr = self.line_rates()
        rate = lr.decay_over_hubble * sum(b * lr.blocking[ip] for ip, b in self.branching.items())
        return ScalarRate(rate, response={})

    def line_law(self):
        """The line profile in y: Gamma of shape line_conc and mean y*."""
        conc = self.electron.condition.new_tensor(self.line_conc)
        return torch.distributions.Gamma(conc, conc / self.y_star(), validate_args=False)

    def line_pdf(self, y):
        return self.line_law().log_prob(y).exp()

    def line_rate(self, ip, y):
        """(Ns,) the line's gain df/dlogx at the nu rows y: (2 pi^2/dofs) Ndot Gamma_pdf(y;
        line_conc, y*)/y^2, i.e. Ndot in number."""
        p, lr = self.particles[ip], self.line_rates()
        return (2 * math.pi**2 / p.dofs) * lr.released[ip] * self.line_pdf(y) / y**2

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, rows=None):
        term = super().get_collision_step_term(y1, nsamples, ip, accumulate, rows)
        if ip in self.nu_ips:
            self._audit_line(ip, y1.reshape(-1), term.row_weight, term.kappa)
        return term

    def _audit_line(self, ip, y, row_weight, kappa):
        """The rows' IS estimate of the line profile's number and energy (1 if they hold it) at
        their 1/density row_weight (None: the outer law p), the rows inside +-2 sd of it, and
        kappa_bar, the rows' relaxation rate on f weighted by the profile (erodes the deposit)."""
        if row_weight is None:
            row_weight = 1.0 / self.particles[ip].outer_log_prob(y).reshape(-1).exp()
        pdf, y_star = self.line_pdf(y), self.y_star()
        on_line = pdf * row_weight
        if kappa is not None and float(on_line.sum()) > 0.0:
            self._kappa_line[ip] = float((on_line * kappa.reshape(-1)).sum() / on_line.sum())
        in_window = (torch.log(y / y_star).abs() < 2.0 / math.sqrt(self.line_conc)).sum()
        self._line_audit[ip] = torch.stack(
            [
                (pdf * row_weight).mean(),
                (y * pdf * row_weight).mean() / y_star,
                in_window.to(y.dtype),
            ]
        )

    @torch.no_grad()
    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        super().before_assemble(stepper, condition, dlogx, frozen, history, it)
        # the nu fluxes carry the line's energy, which X releases: the node sees the exchange alone
        if self.coupling_source_ips():
            self._node_flux["X"] = -self.line_rates().energy()

    @torch.no_grad()
    def closure_source(self, condition):
        q = super().closure_source(condition)
        return q - self.line_rates().energy() if self.coupling_source_ips() else q

    @torch.no_grad()
    def line_audit(self):
        """The last iterate's line meters on row 0: y*, D, the line's energy per dlogx, max phi u,
        and per nu bath index (r, IS number and energy coverage, rows in the window, the fit at y*,
        f+, kappa_bar, the fit 3 profile widths ahead of the line)."""
        lr = self.line_rates()
        phi_u = max(float((lr.phi[ip] * (1.0 - lr.f_plus[ip])).max()) for ip in self.nu_ips)
        ahead = lr.n_x.new_full((1, 1), lr.y_star * math.exp(3.0 / math.sqrt(self.line_conc)))
        per = {
            ip: (
                float(lr.blocking[ip][0]),
                *(float(v) for v in self._line_audit[ip]),
                float(lr.f_fit[ip][0]),
                float(lr.f_plus[ip][0]),
                self._kappa_line[ip],
                float(self.particles[ip].get_f(ahead).reshape(-1)[0]),
            )
            for ip in self.nu_ips
            if ip in self._line_audit
        }
        depth = float(self.x_depth.values(self.electron.condition)[0])
        return dict(y_star=lr.y_star, D=depth, energy=float(lr.energy()[0]), phi_u=phi_u, per=per)


class NeffReheatingNuBath(ReheatingNuBath, NeffNoMixing):
    pass


class ReheatingNuExperiment(XDecayExperiment):
    """XDecayExperiment for Setup II: one row (m_X, tau), X's depth D the marched scalar."""

    def init_physics_pre(self):
        super().init_physics_pre()
        ev, me = self.cfg.evolution, float(self.cfg.model.me)
        with open_dict(ev):
            ev.logx_min = math.log(me / T_START_MEV)
        LOGGER.info(f"Setup II: T0 = {T_START_MEV} MeV, evolution.logx_min = {ev.logx_min:.5f}")

    def _init_snapshot(self):
        """The mid-march spectra where T_gamma falls through t_gamma_mev (2609 Fig. Setup-II-spec:
        m_X 100, T_gamma 1 MeV at tau 0.1 s, 0.5 MeV at 1 s); None when off."""
        t_gamma = self.cfg.evaluation.snapshot.t_gamma_mev
        if t_gamma is None:
            return None
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        return dict(
            condition=self.condition0.clone(), z=z, t_gamma=float(t_gamma), prev=None, logx=None
        )

    def _make_bath(self, particles, **extra):
        """neff's bath plus X's depth D (1 at x0) and n_X0 = Y_X s0, s0 of e (QED), photon and the
        nu at equilibrium at x0, X excluded (2609 Eq. 98)."""
        r = self.cfg.model.reheating_nu
        logx0 = float(self.cfg.evolution.logx_min)
        bath = super()._make_bath(particles, **extra)
        self.x_clock = instantiate(self.cfg.x_scalar).to(self.device, dtype=self.dtype)
        for p in particles:
            p.set_logx(logx0)
            p.prepare(self.condition0)
        self.y_x = abundance(float(r.m_x_mev), float(r.a_tau_mev))
        n_x0 = self.y_x * entropy_density(particles)
        bath.bind_x(
            self.x_clock,
            m_x=r.m_x_mev,
            tau_s=r.tau_s,
            n_x0=n_x0,
            logx0=logx0,
            line_conc=r.line_conc,
        )
        with torch.no_grad():
            rho_ratio = float(bath.rho_x(self.condition0)[0]) / sum(
                float((p.equilibrium_partner or p).get_energy_density().reshape(-1)[0])
                for p in particles
            )
        LOGGER.info(
            f"Setup II: m_X = {r.m_x_mev} MeV, tau = {r.tau_s} s, Y_X = {self.y_x:.4e}, "
            f"rho_X/rho_rad = {rho_ratio:.3e} at x0, y* = {bath.y_star():.4g}"
        )
        self._line_steps = []
        return bath

    def _append_march_curves(self, logx, dlogx, state):
        super()._append_march_curves(logx, dlogx, state)
        if dlogx is not None:
            self._line_steps.append((logx, dlogx, self.bath.line_audit()))
        self.bath.commit_line()

    def _line_arrays(self):
        """Per committed step: logx, y*, D, the line's energy per dlogx, max phi u, and per nu
        species r, the number / energy coverage, the rows in the window, the fit at y*, f+,
        kappa_bar and the fit ahead of the line."""
        steps = self._line_steps
        out = {
            "line_logx": [s[0] for s in steps],
            "line_dlogx": [s[1] for s in steps],
            **{f"line_{k}": [s[2][k] for s in steps] for k in ("y_star", "D", "energy", "phi_u")},
        }
        keys = ("r", "cov_n", "cov_e", "rows", "f_fit", "f_plus", "kappa", "f_ahead")
        for label, ip in zip(self.SPECIES_LABELS, self.bath.nu_ips, strict=True):
            for i, k in enumerate(keys):
                out[f"line_{k}_{label}"] = [s[2]["per"][ip][i] for s in steps]
        return out

    def _held_energy_share(self):
        """Per species, the line's injected energy weighted by the rows' energy coverage over the
        injected energy: the share the rows held (the rest landed in the EM node)."""
        steps = self._line_steps
        total = sum(s[1] * s[2]["energy"] for s in steps)
        out = {}
        for label, ip in zip(self.SPECIES_LABELS, self.bath.nu_ips, strict=True):
            held = sum(s[1] * s[2]["energy"] * s[2]["per"][ip][2] for s in steps)
            out[label] = held / total if total else math.nan
        return out

    def _endpoint(self):
        """The endpoint readouts on the one row."""
        return {k: v[0] for k, v in self._endpoints().items()}

    def npz_arrays_extra(self):
        return {
            **super().npz_arrays_extra(),
            **self._endpoint(),
            **self._line_arrays(),
            **self._snapshot_arrays(),
        }

    def npz_meta_extra(self):
        r = self.cfg.model.reheating_nu
        return dict(
            **super().npz_meta_extra(),
            m_x_mev=float(r.m_x_mev),
            tau_s=float(r.tau_s),
            a_tau_mev=float(r.a_tau_mev),
            y_x=self.y_x,
            line_conc=float(r.line_conc),
            t0_mev=T_START_MEV,
            snapshot_t_gamma_mev=self.cfg.evaluation.snapshot.t_gamma_mev,
            g_measure=str(self.cfg.training.g_measure),
            integrator=str(self.cfg.evolution.integrator),
        )

    def _report_endpoint(self):
        super()._report_endpoint()
        r, end = self.cfg.model.reheating_nu, self._endpoint()
        held = self._held_energy_share()
        LOGGER.info(
            f"Setup II m_X={r.m_x_mev} tau={r.tau_s}: N_eff={end['neff']:.5f} "
            f"(Delta N_eff={end['neff'] - NEFF_SM:+.5f}), T_EM/T0={end['T_EM_ratio']:.5f}, "
            f"rho_X/rho_g={end['rho_x_over_rho_gamma']:.1e}; line energy held by the rows: "
            + ", ".join(f"{k} {v:.4f}" for k, v in held.items())
        )


class NeffReheatingNuExperiment(ReheatingNuExperiment, NeffNoMixingExperiment):
    """Without oscillations: nu_e and nu_x = nu_mu,tau."""
