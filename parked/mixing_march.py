"""PARKED: the FULL mixing approach -- all 9 components of F marched as one coupled sector (v5).

Nothing in the production path imports this module. It is kept because marching the off-diagonals
is still a goal: the shipped V6 path derives them from the quasi-static attractor, which stacks two
approximations the literature bounds but does not eliminate -- adiabatic elimination (= FPV
2008.01074's ATAO, 1e-6 on Neff) and the damping form of the off-diagonal collision integral
(Bennett et al. 2012.02726, |dNeff| <~ 1e-4). Only the v5 sector makes NEITHER, so it stays the
reference the closure is eventually measured against.

WHAT IS STILL LIVE (so part of the full approach costs nothing to resurrect):
  * `parked/signed_particle.py` -- SignedLearnedParticle + the signed dictionary/moment machinery
  * `experiments/neff/mixing.py` -- the whole flavour algebra and all four process kernels
  * `experiments/neff/experiment.py` -- the `post_pretrain` hook

WHAT MUST BE REINSTATED (removed in the V6 cleanup; the authoritative copies are in git, on the
uncommitted tree at 024ceae, and the design is NEFF_MIXING_PLAN.md §4.5 / §5 / §0.1-A1,A5,A8):
  1. `beans/bath.py`: the three hooks `coupled_sector()` (returns None by default),
     `get_sector_step_terms(y1, nsamples, accumulate)` and `set_committed_sector_step_term(y, s_eff)`.
  2. `beans/ode/stepper.py`:
     - `__init__`: `self._sector = self._resolve_sector()` and `self._sector_flux = {}`
     - `_resolve_sector()`: reads `bath.coupled_sector()`, asserts `scheme.l_stable` and that every
       member has `g_power == 1`, returns `{"js": [...], "draw_j": ...}`
     - `_q_particle(j)`: sector members' q is the DRAW species' density, not their own envelope's
     - `_old_g(p, ctx, y_c, j, rung)`: the frozen committed snapshot at the resampled y
     - `_sector_step(ctx)`: ONE `_draw_outer` on the draw species, ONE `get_sector_step_terms`, the
       stacked (Ns, m) history/live/g_live, ONE `scheme.build` with the matrix kappa, then
       `s_eff = live.step_term - _relax_apply(kappa, g_target - g_live)` pushed JOINTLY via
       `set_committed_sector_step_term`, and `self._sector_flux` for the ESS meter
     - the Picard loop: assemble the sector first and `continue` past those j in the per-species loop
     - the ESS meter: `self._sector_flux.get(j, s.step_term)` instead of `s.step_term`
  3. `experiments/neff/bath.py`: swap `NeffMixing`'s per-species entry for the sector one below.
  4. `experiments/neff/experiment.py`: the `init_sector` hook and the `self.sector_particles` /
     `self.sector_ips` plumbing -- marched-and-trajectory lists, the `in_energy_budget` guards on
     the N_eff sums, and `stamp_g_measure` over the sector members.
  5. `experiments/march_experiment.py`: the `_measured_extra()` hook (species outside
     `self.particles` that count toward the summed n/e meters), summed into `post_pretrain`'s
     n_start/e_start and `_march_moments`' n/e/n_eq.
  6. `beans/ode/schemes.py`: the matrix-kappa branch, now inlined to its scalar form in `_assemble`
     -- re-split it into `_relax_apply` / `_relax_solve` / `_relax_noise`, restore the `l_stable`
     flags and CrankNicolson's matrix refusal (tests/beans/ode/test_matrix_patankar.py).
  7. `beans/particle.py`: the five hooks `parked/signed_particle.py` overrides, and their explicit
     component-table moment entry points in `beans/generator.py`; see that module's docstring.

The classes here are the v5 code verbatim, rebased on the current `mixing.py` names; they import
cleanly but only RUN once (1)-(3) are back.
"""

import math

import torch

from beans.bath import Bath, CollisionStepTerm
from experiments.neff import mixing as mx
from experiments.neff.bath import NeffBathBase
from parked.signed_particle import signed_components_g


class FlavourSector:
    """The 9 marched components of F, in COMPONENTS order, plus the flavour-matrix accessors the
    collision terms and the bath need. `bath_ips` are their indices in the bath's particle list;
    `draw_ip` is the diagonal every free neutrino leg samples from (§2.2.3, §5)."""

    def __init__(self, particles, bath_ips, draw_ip):
        assert len(particles) == mx.N_COMPONENTS and len(bath_ips) == mx.N_COMPONENTS
        self.particles = list(particles)
        self.bath_ips = list(bath_ips)
        self.draw_ip = draw_ip
        self.diag = [self.particles[k] for k in mx.DIAG_COMPONENTS]
        self.offdiag = [self.particles[k] for k in mx.OFFDIAG_COMPONENTS]

    def index_of(self, ip: int) -> int:
        # the sector path never uses the per-term `flavour` index, but MixingCollisionTerm resolves
        # it through this surface, so keep the mapping well-defined for every member
        return self.bath_ips.index(ip)

    def occupancies(self, y: torch.Tensor):
        """(..., 9) the occupancies f of every component at `y`, in COMPONENTS order. The six
        off-diagonals share one frozen dictionary, so they cost a single basis evaluation."""
        cols = [None] * mx.N_COMPONENTS
        for k, p in zip(mx.DIAG_COMPONENTS, self.diag, strict=True):
            cols[k] = p.get_f(y)
        y2 = y.clamp(min=self.particles[0].y_min).unsqueeze(-1) ** 2
        off = signed_components_g(self.offdiag, y) / y2
        for j, k in enumerate(mx.OFFDIAG_COMPONENTS):
            cols[k] = off[..., j]
        return torch.stack(cols, dim=-1)

    def matrices(self, y: torch.Tensor):
        """(R, I) flavour matrices of the occupancies at `y`."""
        return mx.to_matrices(self.occupancies(y))

    def g(self, y: torch.Tensor):
        """(..., 9) the marched g = y^2 f, the stepper's fitted units."""
        return self.occupancies(y) * y.clamp(min=self.particles[0].y_min).unsqueeze(-1) ** 2

    def psd_violation(self, y: torch.Tensor):
        """max over y of (|F_ab| / sqrt(R_aa R_bb) - 1)+ : a SOFT physics sanity check.

        F's eigenvalues live in [0, 1], so Cauchy-Schwarz bounds every off-diagonal by the geometric
        mean of its two diagonals. The signed representation does not enforce it, so meter it."""
        real, imag = self.matrices(y)
        d = real.diagonal(dim1=-2, dim2=-1).clamp(min=0.0)
        mag = (real**2 + imag**2).sqrt()
        bound = (d.unsqueeze(-1) * d.unsqueeze(-2)).sqrt()
        pairs = [(a, b) for a, b, _ in mx.COMPONENTS if a != b]
        worst = 0.0
        for a, b in dict.fromkeys(pairs):
            ratio = mag[..., a, b] / bound[..., a, b].clamp(min=torch.finfo(mag.dtype).tiny)
            worst = max(worst, float((ratio - 1.0).clamp(min=0.0).max()))
        return worst

    def rho_nu(self):
        """The eq. 101 matrix rho_nu = 2 int d^3p/(2pi)^3 p Re[F] -- the R components' own energy
        densities (dofs=2 folds eq. 101's factor 2). Built from R ONLY: an I-moment here would
        silently generate the [i H_I, .] terms the theory does not have."""
        e = [self.particles[k].get_energy_density().detach().reshape(-1).mean() for k in range(6)]
        rows = (
            torch.stack([e[0], e[3], e[4]]),
            torch.stack([e[3], e[1], e[5]]),
            torch.stack([e[4], e[5], e[2]]),
        )
        return torch.stack(rows, dim=-2)


class SectorMixingCollisionTerm(mx.MixingCollisionTerm):
    """A QKE process evaluated for the WHOLE sector at once (A1).

    ``collision_contribution`` emits an ``(Ns, 9, N)`` integrand (and its kappa twin) from ONE
    phase-space draw -- the matrix kernels give every component from the same sample, so the sector
    costs 4 draws per Picard iterate, not 4 x 9 (NEFF_MIXING_PLAN.md §1.5 as amended).
    """

    def __init__(self, *args, sector: FlavourSector, **kwargs):
        kwargs["closure"] = sector  # `matrices(y)` is the only surface the kernels use
        super().__init__(*args, **kwargs)
        self.sector = sector

    def _init_madnis(self, device, cfg, state=None, seed_index=0):
        raise NotImplementedError(
            "MadNIS flow unsupported for the sector march: the (Ns, 9, N) matrix integrand has no "
            "single training weight (needs component-reduced training)"
        )

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        p, det = self.sample_phase_space(nsamples, y1=y1, for_training=for_training)
        ys = self._leg_momenta(p)
        re_g, im_g, re_l, im_l = self.kernels(p, ys)
        R1, I1 = self.sector.matrices(ys[0])
        re, im = mx.collision_re_im(re_g, im_g, re_l, im_l, R1, I1)
        c = mx.from_matrices(re, im)  # (Ns, N, 9)
        det_c = det.unsqueeze(-1)
        self.results = {"integrand": (self.multiplicity * c * det_c).movedim(-1, -2)}
        if with_kappa:
            kappa = mx.kappa_components(re_g, re_l)
            self.results["integrand_kappa"] = (self.multiplicity * kappa * det_c).movedim(-1, -2)
        if breakdown:  # gain/loss split of a matrix state: report the own-component diagonal only
            self.results["integrand_pls"] = self.results["integrand"]
            self.results["integrand_mns"] = torch.zeros_like(self.results["integrand"])


class SectorNuSelf(SectorMixingCollisionTerm, mx.MixingNuSelf):
    pass


class SectorNuPair(SectorMixingCollisionTerm, mx.MixingNuPair):
    pass


class SectorNuElectron(SectorMixingCollisionTerm, mx.MixingNuElectron):
    pass


class SectorNuAnnihilation(SectorMixingCollisionTerm, mx.MixingNuAnnihilation):
    pass


class NeffMixingSectorMixin:
    """The v5 `NeffMixing` body: bath layout ``[e=0, R_ee=1, ..., I_mutau=9, photon=10]``, one
    shared draw, one matrix-Patankar solve, one JOINT EM flux ratio (A5).

    Mix into `NeffBathBase` and build the sector + processes in `__init__` (see the module
    docstring for the stepper/bath hooks that must be back for this to run).
    """

    _SECTOR_KEY = "sector"

    @property
    def flux_keys(self):
        return (self._SECTOR_KEY,)

    def coupled_sector(self):
        return self.sector

    def _h_eff(self, y):
        e = self.electron
        a = math.exp(e.logx) / e.mass0
        vac = self.osc.vacuum(a, dtype=y.dtype, device=y.device)
        rho_e = float(e.get_energy_density().mean())
        p_e = float(e.get_pressure_density().mean())
        return mx.h_eff(
            y,
            vac,
            rho_e + p_e,
            self.sector.rho_nu(),
            self.osc.c_w(a),
            self.osc.c_z(a),
            y_min=e.tiny,
        )

    @torch.no_grad()
    def get_sector_step_terms(self, y1, nsamples, accumulate=1):
        y1 = y1.reshape(-1, 1)
        self.madnis.build(y1.device)
        y = y1.squeeze(-1)
        E1 = self.particles[self.sector.draw_ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        n_local = self._split_nsamples(nsamples)

        def chunk():  # one inner-MC draw -> per-inner-sample (net, kappa) C/H, both (Ns, 9, N)
            integrand, kappa = 0.0, 0.0
            for proc in self.process_list:
                proc.collision_contribution(n_local, y1=y1, breakdown=False, with_kappa=True)
                integrand = integrand + proc.results["integrand"]
                kappa = kappa + proc.results["integrand_kappa"]
            denom = (2 * E1 * H).unsqueeze(-1)
            return integrand / denom, kappa / denom

        if accumulate == 1:
            net_ch, kappa_ch = chunk()
            c_over_h, std = self._reduce_mc_stats(*self._chunk_stats(net_ch))
            kappa_over_h = kappa_ch.mean(dim=-1)
        else:
            stats, kappas = None, []
            for _ in range(accumulate):
                net_ch, kappa_ch = chunk()
                new_stats = self._chunk_stats(net_ch)
                stats = new_stats if stats is None else self._combine_stats(stats, new_stats)
                kappas.append(kappa_ch.mean(dim=-1))
            c_over_h, std = self._reduce_mc_stats(*stats)
            kappa_over_h = torch.stack(kappas).mean(dim=0)

        weight = (y**2).unsqueeze(-1)  # every component is fitted in number units (g_power=1)
        D = kappa_over_h.clamp(min=0.0)
        step = weight * c_over_h
        K = torch.diag_embed(D)
        if self.osc.osc_scale:
            # deterministic, momentum-local, no 1/(2E1) and no MC std; acts identically on f and g
            h_eff = self._h_eff(y)
            hub = H.reshape(-1)
            step = step + mx.osc_step(self.sector.g(y), h_eff, hub)
            K = K + mx.omega_matrix(h_eff, hub)
        terms = [
            CollisionStepTerm(
                step_term=step[:, k],
                std=(weight * std)[:, k],
                c_over_h=c_over_h[:, k],
                kappa=D[:, k],
            )
            for k in range(mx.N_COMPONENTS)
        ]
        if self.em_coupling:  # live flux, until the scheme hands the committed one back
            flux = self._sector_flux(y, step)
            self._nu_flux[self._SECTOR_KEY] = self._nu_flux_raw[self._SECTOR_KEY] = flux
        return terms, K

    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        if self.em_marched and ip == self.em_ip:
            return self._em_step_term(y1)
        if ip in self.sector.bath_ips:  # single-species entry (telemetry redraws); slice the sector
            terms, _ = self.get_sector_step_terms(y1, nsamples, accumulate=accumulate)
            return terms[self.sector.bath_ips.index(ip)]
        return Bath.get_collision_step_term(
            self, y1, nsamples, ip=ip, accumulate=accumulate, for_training=for_training
        )

    def set_committed_step_term(self, ip, y, step_term):
        pass  # sector members commit jointly (set_committed_sector_step_term)

    @torch.no_grad()
    def set_committed_sector_step_term(self, y, s_eff):
        if self.em_coupling:
            self._nu_flux[self._SECTOR_KEY] = self._sector_flux(y.reshape(-1), s_eff)

    @torch.no_grad()
    def sector_diagnostics(self, y):
        """Per-step sector meters (NEFF_MIXING_PLAN.md §6.9-§6.11): the adiabaticity margin, the
        PSD/Cauchy-Schwarz soft check, and the rotation stiffness the scalar hkappa cannot see."""
        y = y.reshape(-1)
        hub = self.get_hubble().reshape(-1)
        h_eff = self._h_eff(y)
        omega = mx.omega_matrix(h_eff, hub) if self.osc.osc_scale else None
        return {
            "gap_over_H": float((mx.h_eff_gap(h_eff) / hub).min()),
            "psd_violation": self.sector.psd_violation(y),
            "osc_rate": 0.0 if omega is None else float(omega.abs().amax(dim=(-2, -1)).median()),
        }

    def _sector_flux(self, y, s_eff):
        """d(rho_nu)/dlogx for the whole sector as ONE joint ratio estimator over the 3 diagonals.

        Per-species ratios (a separate denominator each) would NOT cancel the oscillation's
        pointwise trace-free flux; concatenating numerators and denominators before the division
        restores that cancellation exactly, which is what makes the shared draw worth having (§4.2).
        """
        p = self.particles[self.sector.draw_ip]
        y = y.reshape(-1)
        E = p.get_energy(y).reshape(-1)
        power = p.g_power
        q = p.outer_log_prob(y).reshape(-1).exp()
        diag = list(mx.DIAG_COMPONENTS)
        g = self.sector.g(y)[..., diag]
        s = s_eff[..., diag]
        if power != 1:  # boundary-convert the native step to number units, as _nu_flux_of does
            s = s * E.clamp(min=p.tiny).unsqueeze(-1) ** (1 - power)
        flux_E, se_frac = self._ratio_flux(
            E.repeat(len(diag)),
            torch.cat([s[:, k] / q for k in range(len(diag))]),
            torch.cat([g[:, k] / q for k in range(len(diag))]),
        )
        rho_nu = sum(
            float(self.particles[self.sector.bath_ips[k]].get_energy_density().mean()) for k in diag
        )
        return flux_E * rho_nu, se_frac * abs(rho_nu)


class NeffMixingSector(NeffMixingSectorMixin, NeffBathBase):
    """The concrete v5 bath. `get_sector_step_terms` / `_h_eff` work standalone (that is all the
    T2g driver needs); a full march additionally needs the stepper/bath hooks of the module
    docstring."""

    def __init__(
        self,
        me=0.51099895,
        GF=1.1663787e-11,
        sin2w=0.23871,
        *args,
        processes="self",
        osc_scale=1.0,
        m_W=mx.M_W,
        m_Z=mx.M_Z,
        dm2_21=mx.DM2_21,
        dm2_31=mx.DM2_31,
        sin2_th12=mx.SIN2_TH12,
        sin2_th13=mx.SIN2_TH13,
        sin2_th23=mx.SIN2_TH23,
        **kwargs,
    ):
        super().__init__(me, GF, sin2w, *args, **kwargs)
        assert processes in ("self", "elastic", "all"), f"processes={processes} not supported"
        self.processes = processes
        ips = list(range(1, 1 + mx.N_COMPONENTS))
        assert len(self.particles) > ips[-1], (
            f"the sector needs the {mx.N_COMPONENTS} flavour components at bath indices {ips}"
        )
        self.sector = FlavourSector(
            [self.particles[i] for i in ips], ips, draw_ip=ips[mx.DIAG_COMPONENTS[0]]
        )
        self.osc = mx.Couplings(
            GF,
            m_W=m_W,
            m_Z=m_Z,
            dm2_21=dm2_21,
            dm2_31=dm2_31,
            osc_scale=osc_scale,
            sin2_th12=sin2_th12,
            sin2_th13=sin2_th13,
            sin2_th23=sin2_th23,
        )
        kw = {
            "particles": self.particles,
            "sector": self.sector,
            "me": me,
            "GF": GF,
            "sin2w": sin2w,
        }
        nu, em = self.sector.draw_ip, self.em_ip
        # free neutrino legs sample the R_ee DIAGONAL; the kernels then read the full F matrix there
        procs = [
            SectorNuSelf(idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5, **kw),
            SectorNuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), **kw),
        ]
        if processes in ("elastic", "all"):
            procs.append(SectorNuElectron(idxs_in=(nu, em), idxs_out=(nu, em), **kw))
        if processes == "all":
            procs.append(SectorNuAnnihilation(idxs_in=(nu, nu), idxs_out=(em, em), **kw))
        self.process_list = procs
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        self._nu_ips = []  # the sector replaces the per-species flux path (see flux_keys)


# --- the experiment-side hooks the sector needs (v5 NeffMixingExperiment, verbatim) ---------------
#
#     def init_sector(self, nu_particles):
#         m = self.cfg.model
#         gen_kwargs = dict(self.cfg.particles.modules[0].generator_kwargs)
#         self.sector_particles = [
#             SignedLearnedParticle(
#                 mass=m.neutrino.mass, temperature=m.neutrino.temperature, dofs=m.neutrino.dofs,
#                 mass0=m.neutrino.mass0, eps_floor=float(m.mixing.eps_floor),
#                 generator_kwargs=gen_kwargs,
#             ).to(self.device, dtype=self.dtype)
#             for _ in mx.OFFDIAG_COMPONENTS
#         ]
#         block = [*nu_particles, *self.sector_particles]   # bath order == COMPONENTS order
#         self.sector_ips = [1 + len(nu_particles) + i for i in range(len(self.sector_particles))]
#         return block
#
#     def post_pretrain(self):
#         """Freeze the shared dictionary off the pretrained R_ee and assert the constructed zero."""
#         m = self.cfg.model.mixing
#         donor = self.particles[0]
#         donor.set_logx(self.logx0)
#         donor.prepare(self.condition0)
#         for p in self.sector_particles:
#             p.install_dictionary(
#                 donor, rate_scales=tuple(m.dict_rate_scales),
#                 conc_shifts=tuple(m.dict_conc_shifts), conc_powers=tuple(m.dict_conc_powers),
#                 dedup_rtol=float(m.dict_dedup_rtol),
#             )
#             p.set_logx(self.logx0)
#             p.prepare(self.condition0)
#             y = self.val_grid
#             assert float(p.signed_g(y.reshape(1, -1)).abs().max()) == 0.0
#             assert bool((p.envelope_g(y.reshape(1, -1)) > 0).all())
#             p.sample(8)
#
# and the config keys it consumed: mixing.eps_floor, mixing.dict_rate_scales / dict_conc_shifts /
# dict_conc_powers / dict_dedup_rtol, plus `evolution.integrator: bdf2` (the sector's L-stability
# pin, §4.1) and `particles.modules` carrying only the three diagonals.
