"""MeV-scale reheating by a decaying X (arXiv:1908.10189; 2609.31833 Setup I, 2501.01369): the neff
march plus X, one conditional march over log T_RH.

X is pressureless and decays into the EM plasma alone, so comoving a^4 rho_X = rho0 (a/a0) e^{1-g}
with the decay depth g = 1 + Gamma (t - t0) (1908 Eq. 2.35). X's clock is a LearnedScalar on the
T_RH condition, s = 1 + H0 (t - t0) with g = 1 + (Gamma/H0)(s - 1): s grows like a power of x and
at a given logx differs across the rows by O(1), while g's scale Gamma/H0 spans ~T_RH^4. X starts
dominant, with the radiation its own decay products (rho_rad/rho_X = (2/5) Gamma/H, the decaying-matter
attractor's leading order), so the start temperature is a convergence parameter."""

import math

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from beans.bath import MomentSource
from beans.condition import ConditionPrior, LogAxis
from beans.particle import ZETA3
from beans.scalar import LearnedScalar, ScalarRate
from experiments.eval_utils import validation_grid
from experiments.logger import LOGGER
from experiments.neff import mixing as mx
from experiments.neff.analytic import neff_from_densities
from experiments.neff.bath import NeffATAO, NeffNoMixing
from experiments.neff.experiment import (
    NeffATAOExperiment,
    NeffNoMixingExperiment,
    neutrino_fd,
)

M_PL = 2.435e21  # reduced Planck mass [MeV], 1908 Eq. (2.38)
G_STAR = 10.75  # 1908 Eq. (2.37): e+-, gamma, three nu at T_RH
GL_T, GL_W = np.polynomial.legendre.leggauss(8)  # X's heat per step (ReheatingBath._x_heat)


def decay_rate(t_rh):
    """Gamma_X = 3 H(T_RH) [MeV] in a radiation bath of g* = 10.75, 1908 Eqs. (2.37)-(2.38)."""
    return 3.0 * math.sqrt(G_STAR * math.pi**2 / 90.0) * t_rh**2 / M_PL


def crossing(t_prev, t_cur, target):
    """Weight w in (0, 1] of the step on which T falls through target, linear in log T; None when
    the step does not bracket it."""
    if not t_cur <= target < t_prev:
        return None
    return math.log(t_prev / target) / math.log(t_prev / t_cur)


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
    """X's clock s = 1 + H0 (t - t0), marched as lam = 1 + ln(s/s0): lam is linear in logx where s
    follows a power of x, and there the step's error estimate vanishes. An error in lam is a
    relative error of s, held to the noise-free band rtol |lam|."""

    def to_value(self, lam):
        return self.value0 * torch.exp(lam - 1.0)

    def slope(self, lam, s):
        return s


class ReheatingBath:
    """Bath mixin over a NeffBathBase: X's energy in H and its decay flux in the EM source, once
    bind_clock has bound X's clock s."""

    _x_iterate = None  # (stepper, condition, dlogx, frozen, history, it) of the live iterate

    def bind_clock(self, clock, rho_rad0, logx0, t_rh):
        """clock: the LearnedScalar s = 1 + H0 (t - t0), its rate H0/H; rho_rad0 = comoving a^4 rho
        of the radiation at logx0 (every row starts at the same T); t_rh(condition) -> (N,) T_RH per
        row [MeV]."""
        self.x_clock, self.rho_rad0, self.t_rh = clock, float(rho_rad0), t_rh
        self.x_logx0 = float(logx0)
        clock.rate = self.clock_rate
        # the radiation's physical H at logx0 [MeV]: rho = rho_rad0 / a0^4, a0 = x0/m_e
        a0 = math.exp(self.x_logx0) / self.mass0
        self.h_rad0 = math.sqrt(8 * math.pi / 3 * self.rho_rad0) / (self.mP * a0**2)

    def gamma_rad0(self, condition):
        """(N,) Gamma/H_rad at logx0 per row, H_rad of the radiation alone."""
        return decay_rate(self.t_rh(condition)) / self.h_rad0

    def rho_x0(self, condition):
        """(N,) comoving a^4 rho_X at logx0: X dominant, the radiation its decay products,
        rho_rad/rho_X = (2/5) Gamma/H_X = (3/5) Gamma t0 (H_X = 2/(3 t0) of X alone; = 4 M^2/(3 t0^2)
        for rho_X), so rho_X/rho_rad = (5/2 H_rad/Gamma)^2. The decaying-matter attractor's leading
        order, off the attractor by ~3e-3 (Gamma/H_rad)^4 (8e-4 at T_RH = T0/2)."""
        return self.rho_rad0 * (2.5 / self.gamma_rad0(condition)) ** 2

    def gamma0(self, condition):
        """(N,) Gamma/H0 per row, H0 = H at logx0 with rho_X: g = 1 + gamma0 (s - 1)."""
        ratio = self.rho_x0(condition) / self.rho_rad0
        return self.gamma_rad0(condition) / torch.sqrt(1.0 + ratio)

    def depth(self, condition, params=None):
        """(N,) X's decay depth g = 1 + Gamma (t - t0) at s's live parameters or a snapshot."""
        return 1.0 + self.gamma0(condition) * (self.x_clock.values(condition, params) - 1.0)

    def rho_x(self, condition, params=None):
        """(N,) comoving a^4 rho_X at the electron's logx, at s's live parameters or a frozen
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
        """s's ScalarRate ds/dlogx = H0/H = (Gamma/H)/gamma0 per row, on the electron's prepared
        rows: exact, and it reads every unknown, s too, through H alone. get_hubble is the comoving
        a H, Gamma the physical rate."""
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
        """X's flux per row as the EM node's scheme reads a coupled flux, [rho(fit) -
        rho(history)]/coef, with X's exact heat in place of rho_X's change: -sum_k w_k D_k/coef,
        D_k = X's heat from rung k to the live logx (_x_heat). Since sum_k w_k = 1, the node marches
        rho_EM minus X's cumulative heat, so the heat adds no truncation error; the step-error
        estimate still sees it, and overstates the error while X decays.
        Iterate 0 seeds as the coupled species do, from s's frozen rungs at the live logx; in the
        joint moment step the heat is exact from the start, s's move the step's (source_moments)."""
        coef, weights, steps, rungs = self._x_rungs(stepper, dlogx, frozen, history)
        if it == 0 and not self.node_joined():  # the live fit is still the warm start
            rhos = [self.rho_x(condition, r) for r in rungs]
            return (sum(w * rho for w, rho in zip(weights, rhos, strict=True)) - rhos[0]) / coef
        heat = self._x_heat(condition, steps, self._depths(condition, rungs))
        return -sum(w * d for w, d in zip(weights, heat, strict=True)) / coef

    def _depths(self, condition, rungs):
        """(k + 1, N) g at the live parameters, then at each of s's rungs."""
        return torch.stack([self.depth(condition, p) for p in (None, *rungs)])

    @torch.no_grad()
    def source_moments(self, like):
        # X's heat reads s's live depth, so the node responds to s's relative move a (s joins the
        # moment step with the node): sum_k w_k dD_k/da / coef, dg/da = gamma0 lam ds/dlam
        out = super().source_moments(like)
        if self._x_iterate is None:  # a pretrain outside the march: no live iterate
            return out
        stepper, condition, dlogx, frozen, history, _ = self._x_iterate
        coef, weights, steps, rungs = self._x_rungs(stepper, dlogx, frozen, history)
        clock = self.x_clock
        lam = clock.lams(condition)
        g = self._depths(condition, rungs)
        dg = torch.zeros_like(g)
        dg[0] = self.gamma0(condition) * lam * clock.slope(lam, clock.to_value(lam))
        _, dheat = torch.func.jvp(lambda gs: self._x_heat(condition, steps, gs), (g,), (dg,))
        dsrc = sum(w * d for w, d in zip(weights, dheat, strict=True)) / coef
        return MomentSource({**out.response, clock: (dsrc * like).unsqueeze(-1)})

    def _x_heat(self, condition, steps, g):
        """(k, N) X's comoving heat D_i = int a^4 rho_X (Gamma/H) dlogx = rho0 int (a/a0) e^{1-g} dg
        from rung i (logx = live - steps[0] - ... - steps[i]) to the live logx, per row; g (k + 1,
        N) the depth at the live point and the k rungs (_depths), whose polynomial in logx
        interpolates it, 8-point Gauss-Legendre per step. g is smooth (dg/dlogx = Gamma/H) where
        e^{1-g} is steep, so the interpolant through the scheme's rungs (CN: a cubic, BDF4: a
        quartic) holds the heat far below the step error."""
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
        # read by source_moments and closure_source; X's flux is exact, so source_std gets no term
        self._x_iterate = (stepper, condition, dlogx, frozen, history, it)
        self._node_flux["X"] = self._x_flux(stepper, condition, dlogx, frozen, history, it)

    @torch.no_grad()
    def closure_source(self, condition):
        stepper, _, dlogx, frozen, history, it = self._x_iterate
        q = super().closure_source(condition)
        return q + self._x_flux(stepper, condition, dlogx, frozen, history, it)


class NeffReheatingBath(ReheatingBath, NeffNoMixing):
    pass


class NeffReheatingATAOBath(ReheatingBath, NeffATAO):
    pass


class XDecayExperiment:
    """Experiment mixin over a neff march while X decays into the plasma: X's scalar (x_clock,
    bound in the subclass's _make_bath) marched beside the species, X's energy in the closure,
    the mid-march snapshot (the subclass's _init_snapshot) and the endpoint readouts per eval
    control point."""

    def neff_expected(self):
        return None, None  # no closed form with the X injection

    def _prepared(self, condition):
        for p in (self.electron, self.photon, *self.particles):
            p.prepare(condition)

    def init_physics_post(self):
        super().init_physics_post()
        assert self.bath.em_coupling and not self.em_only, "X heats EM through the coupling"
        self.T_EM_asymptote = math.nan  # entropy conservation fails under the injection
        self._snap = self._init_snapshot()

    def _append_march_curves(self, logx, dlogx, state):
        super()._append_march_curves(logx, dlogx, state)
        if self._snap is not None and self._snap["logx"] is None:
            self._snapshot_step(logx)

    @torch.no_grad()
    def _snapshot_step(self, logx):
        """f(z T_EM) of the snapshot row at this committed step; at the crossing, interpolated
        linearly in log T_gamma between the bracketing steps. Ends at condition0."""
        s = self._snap
        self._prepared(s["condition"])
        t_em = self.electron.get_temperature().reshape(-1, 1)
        # T_gamma = (T_EM / T_ref) m_e / x, T_ref = the EM node's reference temperature
        t_gamma = (
            float(t_em / self.electron.temperature) * float(self.cfg.model.me) / math.exp(logx)
        )
        f = {k: v.reshape(-1) for k, v in self._row_spectra(s["z"] * t_em).items()}
        self._prepared(self.condition0)
        prev, s["prev"] = s["prev"], (logx, t_gamma, f)
        w = None if prev is None else crossing(prev[1], t_gamma, s["t_gamma"])
        if w is None:
            return
        s["logx"] = prev[0] + w * (logx - prev[0])
        s["f"] = {k: torch.lerp(prev[2][k], f[k], w) for k in f}
        LOGGER.info(f"Snapshot: T_gamma = {s['t_gamma']} MeV at logx = {s['logx']:.4f}")

    def _row_spectra(self, y):
        """{label: f(y)} per species on the prepared rows, y (N, n)."""
        return {
            label: p.get_f(y) for label, p in zip(self.SPECIES_LABELS, self.particles, strict=True)
        }

    def _snapshot_arrays(self):
        s = self._snap
        if s is None or s["logx"] is None:
            return {}
        return {
            "snapshot_logx": s["logx"],
            "z_over_T_EM": s["z"].tolist(),
            **{f"snapshot_f_{k}": v.tolist() for k, v in s["f"].items()},
        }

    def _marched(self):
        return [*super()._marched(), self.x_clock]

    def _marched_ips(self):
        return [*super()._marched_ips(), None]  # X's scalar steps outside the bath

    def _trajectory_modules(self):
        # a march snapshot carries the scalar's parameters; a restore prepares it with the species
        return [*super()._trajectory_modules(), self.x_clock]

    def _closure_fit_extra(self, dlogx):
        # X's decay flux sits in Q; X's energy counts in the coupled energy, less its redshift
        # work W_x = int rho_X dlogx (per closure row, at the logx the base prepared)
        c, rho_x = self._closure, self.bath.rho_x(self._closure_rows)
        c["W_x"] = 0.0 if dlogx is None else c["W_x"] + 0.5 * (c["prev_rho_x"] + rho_x) * dlogx
        c["prev_rho_x"] = rho_x
        return rho_x - c["W_x"]

    @torch.no_grad()
    def _endpoints(self):
        """N_eff, per-species R_dist, T_EM/T0 and rho_X/(rho_gamma + rho_QED) (the key
        rho_x_over_rho_gamma), lists over the eval control points; ends at condition0. R_dist is
        per helicity dof (Eq. 3.6), so dofs 2 and 4 compare."""
        condition = self.eval_conditions
        self._prepared(condition)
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
        self._prepared(self.condition0)
        return {k: v.reshape(-1).tolist() for k, v in out.items()}


class ReheatingExperiment(XDecayExperiment):
    """XDecayExperiment for Setup I (X -> EM): the T_RH axis, X's clock s, the per-T_RH readouts."""

    def _condition_counts(self):
        return {"T_RH": int(self.cfg.evaluation.num_t_rh)}, None

    def init_physics_pre(self):
        super().init_physics_pre()
        # T_RH(c) = t_rh_mev * 10**(width*c); width 0 marches one T_RH
        r = self.cfg.model.reheating
        width = float(r.log_t_rh_width)
        self.condition_prior = ConditionPrior(T_RH=LogAxis(width) if width else None)
        if not width:
            # a direct row starts at T0 = min(T(logx_min), k T_RH): at k T_RH the start's Gamma/H,
            # and so its memory of the start, is the same for every T_RH
            ev, me = self.cfg.evolution, float(self.cfg.model.me)
            t0 = min(me / math.exp(float(ev.logx_min)), float(r.t0_over_t_rh) * float(r.t_rh_mev))
            with open_dict(ev):
                ev.logx_min = math.log(me / t0)
            LOGGER.info(f"Direct row: T0 = {t0:.4g} MeV, evolution.logx_min = {ev.logx_min:.4f}")
        dim = self.condition_prior.dim
        assert not (dim and neutrino_fd(self.cfg)), (
            "equilibrium_fd neutrinos have no condition channel"
        )
        for mod in self.cfg.particles.modules:
            mod.condition_dim = dim
        for node in (self.cfg.electron_particle, self.cfg.x_scalar):
            with open_dict(node):
                node.condition_dim = dim

    def _init_march(self):
        super()._init_march()
        if "T_RH" not in self.condition_prior:
            return
        # the eval rows at the direct rows' T_RH, to grade row by row, plus condition0
        rows = self.cfg.evaluation.t_rh_rows
        c = [self._t_rh_to_c(t) for t in rows]
        assert all(abs(v) <= 1.0 for v in c), f"eval rows {list(rows)} off the T_RH axis"
        c = sorted(set(c) | {0.0})
        self.eval_conditions = torch.tensor(c, device=self.device, dtype=self.dtype).reshape(-1, 1)

    def _t_rh_to_c(self, t_rh):
        r = self.cfg.model.reheating
        return math.log10(float(t_rh) / float(r.t_rh_mev)) / float(r.log_t_rh_width)

    def _init_snapshot(self):
        """The mid-march spectra of one T_RH row where T_gamma falls through t_gamma_mev (2609 Fig.
        Setup-I: T_gamma ~ 1 MeV, T_RH = 2.65 MeV); None when off."""
        s, r = self.cfg.evaluation.snapshot, self.cfg.model.reheating
        if s.t_rh_mev is None:
            return None
        condition = self.condition0.clone()
        if "T_RH" in self.condition_prior:
            c = self._t_rh_to_c(s.t_rh_mev)
            assert abs(c) <= 1.0, f"snapshot T_RH {s.t_rh_mev} off the T_RH axis"
            condition[:, 0] = c
        else:
            assert math.isclose(float(s.t_rh_mev), float(r.t_rh_mev)), "snapshot T_RH != T_RH"
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        return dict(condition=condition, z=z, t_gamma=float(s.t_gamma_mev), prev=None, logx=None)

    def t_rh(self, condition):
        """(N,) T_RH per row [MeV]."""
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

    @torch.no_grad()
    def _trajectory_by_t_rh(self):
        """The endpoint readouts per eval control point at every snapshot logx, (n_logx, n_rows):
        where along the march a row's error builds; leaves the march at its end state."""
        logxs = self.trajectory.logxs
        keys = ("T_EM_ratio", "neff", "rho_x_over_rho_gamma")
        rows = {k: [] for k in keys}
        for logx in logxs:
            self.trajectory.restore_nearest(logx)
            ends = self._endpoints()
            for k in keys:
                rows[k].append(ends[k])
        self.trajectory.restore_nearest(logxs[-1])
        return {"traj_logx": logxs, **{f"{k}_traj_by_t_rh": v for k, v in rows.items()}}

    def npz_arrays_extra(self):
        return {
            **super().npz_arrays_extra(),
            "t_rh_mev": self.t_rh(self.eval_conditions).tolist(),
            **{f"{k}_by_t_rh": v for k, v in self._endpoints().items()},
            **(self._trajectory_by_t_rh() if self.trajectory.logxs else {}),
            **self._snapshot_arrays(),
        }

    def npz_meta_extra(self):
        r, s = self.cfg.model.reheating, self.cfg.evaluation.snapshot
        return dict(
            **super().npz_meta_extra(),
            t_rh_mev=float(r.t_rh_mev),
            log_t_rh_width=float(r.log_t_rh_width),
            t0_mev=float(self.cfg.model.me) / math.exp(float(self.cfg.evolution.logx_min)),
            snapshot_t_rh_mev=None if s.t_rh_mev is None else float(s.t_rh_mev),
            snapshot_t_gamma_mev=float(s.t_gamma_mev),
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
    one angle); the snapshot spectra and R_dist are also read out per flavour."""

    FLAVOUR_LABELS = tuple(f"nu_{a}" for a in mx.FLAVOURS)

    def _flavour_f(self, y):
        """(..., 3) f_a(y) = sum_i V_ai(y)^2 f_i(y) (FPV 4.4) on the live frame of the rows."""
        _, V = self.bath.frame.frame(y)
        return (V.square() * self.bath.state.occupancies(y).unsqueeze(-2)).sum(dim=-1)

    def _row_spectra(self, y):
        f = self._flavour_f(y)
        return {
            **super()._row_spectra(y),
            **{a: f[..., k] for k, a in enumerate(self.FLAVOUR_LABELS)},
        }

    @torch.no_grad()
    def _flavour_densities(self):
        """{flavour: (rho_a, n_a)} per eval row: rho_a = sum_i w_ai rho_i, with w_ai the y^3-
        (number: y^2-) weighted share of eigenstate i in flavour a on the live frame (z grid
        quadrature; exact in vacuum, where w_ai = |U_ai|^2), so sum_a rho_a = rho_total; ends at
        condition0."""
        self._prepared(self.eval_conditions)
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device, self.dtype)
        y = z * self.electron.get_temperature().reshape(-1, 1)
        _, V = self.bath.frame.frame(y)
        f = self.bath.state.occupancies(y)  # (N, n, 3)
        out = {a: [] for a in self.FLAVOUR_LABELS}
        for power, get in ((3, "get_energy_density"), (2, "get_number_density")):
            wf = (z**power)[:, None] * f  # (N, n, 3)
            norm = torch.trapezoid(wf, z, dim=1).clamp(min=self.electron.tiny)
            total = torch.stack([getattr(p, get)().reshape(-1) for p in self.particles], -1)
            for k, a in enumerate(self.FLAVOUR_LABELS):
                share = torch.trapezoid(V[..., k, :].square() * wf, z, dim=1) / norm
                out[a].append((share * total).sum(dim=-1))
        self._prepared(self.condition0)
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
