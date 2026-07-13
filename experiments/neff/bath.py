"""Collision operator for the Neff system: a learned neutrino + trained EM-sector equilibrium particles
(electron + photon sharing one temperature DOF), coupled by weak processes. The shared T_EM is marched
by an exact per-step 1-D energy-balance solve (em_freeze / em_step_update); the photon is a real bath
particle, so the base Bath.get_hubble sums the correct total (no analytic photon term needed)."""

import math

import torch

from beans.bath import Bath, CollisionTerm
from beans.kinematics import minkowski_inner
from experiments.logger import LOGGER


class NeffNoMixing(Bath):
    def __init__(
        self,
        me=0.5110,
        GF=1.1664e-11,
        *args,
        processes="self",
        em_coupling=False,
        em_solve_tol=1e-12,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ["none", "self", "elastic", "all"], (
            f"processes={processes} not supported"
        )
        self.processes = processes
        self.me = me
        self.couplings = {"me": me, "GF": GF}
        self.em_coupling = bool(em_coupling)  # subtract flux_E*rho_nu in the T_EM solve (Run C)
        self.em_solve_tol = em_solve_tol  # log-T bisection tolerance for the stepper hook
        # two-endpoint rho_EM history for the BDF2 balance, advanced ONLY on a committed step
        # (em_commit); None -> self-start (implicit Euler). Rollback-safe: a held/rejected step never
        # commits, and em_freeze recomputes rho_EM_n from the restored electron T each attempt.
        self._em_rho_nm1 = None  # rho_EM at logx_{n-1} (the committed step before last)
        self._em_coupling_prev = 0.0  # committed coupling_source at logx_n (CN old-endpoint weight)
        self.electron = self.particles[0]  # electron is always bath particle 0
        # the photon is the unique boson (electron/neutrino are fermions); None in configs without one
        self.photon = next((p for p in self.particles if p.is_boson), None)

        if processes == "none":  # EM-only (Run A): no collisions at all
            self.process_list = []
            self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        else:
            kwargs = {"particles": self.particles, **self.couplings}
            nue_nue = NeutrinoElectronScattering(**kwargs)
            nunu_ee = NeutrinoElectronAnnihilation(**kwargs)
            nunu_nunu = NeutrinoSelfInteraction(**kwargs)
            self.process_list = [nunu_nunu]
            if processes in ["elastic", "all"]:
                self.process_list += [nue_nue]
            if processes == "all":
                self.process_list += [nunu_ee]
            self.process_list_by_particle = {0: [], 1: self.process_list}

        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")

    # --- EM sector: exact per-step T_EM solve of the integrated energy balance ---------------------
    # d(rho_EM)/dlogx = (rho_e - 3 P_e) - coupling_source, with rho_EM = rho_gamma + rho_e and
    # rho_e - 3 P_e = 2 m_e(x)^2 eta_e (exact, particle.py). Written into the shared T DOF; the photon
    # rides the same parameter. coupling_source (the nu->EM energy transfer flux_E * rho_nu) is 0 for
    # Runs A/B; Run C passes the current-iterate flux from the stepper hook (em_coupling=True).
    def _em_moments(self, T, m):
        # (rho_e, P_e, rho_gamma) as floats at scalar comoving temperature T and electron mass m
        gp = self.electron.net.generator_params
        Tt = torch.tensor([[T]], device=gp.device, dtype=gp.dtype)
        mt = torch.tensor([[m]], device=gp.device, dtype=gp.dtype)
        zero = torch.zeros_like(Tt)
        _, _, rho_e, P_e, _ = self.electron._get_equi_moments(
            temperature=Tt, chemical_potential=zero, mass=mt
        )
        rho_gamma = math.pi**2 / 15 * T**4
        return float(rho_e), float(P_e), rho_gamma

    def em_freeze(self, logx_minus, logx_new):
        # capture the committed old-endpoint state (T_old + baseline rho_EM and analytic source). Runs
        # every attempt from the restored/warm-started params, so rollback-safe (no surviving EM state).
        T_old = float(self.electron.get_temperature().reshape(-1)[0])
        x_old = math.exp(logx_minus)
        m_old = x_old * self.me / self.mass0
        rho_e, P_e, rho_g = self._em_moments(T_old, m_old)
        self._em_T_old = T_old
        self._em_rho_old = rho_e + rho_g
        self._em_src_old = rho_e - 3 * P_e  # = 2 m_e^2 eta_e

    def em_step_update(self, logx_minus, logx_new, coeffs, coupling_source=0.0, tol=1e-12):
        # solve the scheme-consistent integrated balance (schemes.EMBalance coeffs) for T_new by
        # bisection on log T (T_EM rises monotonically toward (11/4)^(1/3) T0), then write it:
        #   rho_EM(T_new) = c_n*rho_EM_n + c_nm1*rho_EM_{n-1}
        #                   + h*( w_old*(src_old - coupling_old) + w_new*(src_new(T) - coupling_new) )
        dlogx = logx_new - logx_minus
        x_new = math.exp(logx_new)
        m_new = x_new * self.me / self.mass0
        T0 = self.electron.temperature
        c_n, c_nm1, w_old, w_new = coeffs
        if c_nm1 != 0.0 and self._em_rho_nm1 is None:  # no history yet -> implicit-Euler self-start
            c_n, c_nm1, w_old, w_new = 1.0, 0.0, 0.0, 1.0
        rho_nm1 = self._em_rho_nm1 if c_nm1 != 0.0 else 0.0
        hist = c_n * self._em_rho_old + c_nm1 * rho_nm1
        # coupling endpoint follows the scheme's live-source endpoint (new endpoint when w_new>0,
        # old endpoint for explicit Euler) so the freshly measured flux always lands in a
        # nonzero-weighted slot.
        if w_new != 0.0:
            coupling_old, coupling_new = self._em_coupling_prev, coupling_source
        else:
            coupling_old, coupling_new = coupling_source, 0.0
        src_terms_old = w_old * (self._em_src_old - coupling_old)

        def g(T):
            rho_e, P_e, rho_g = self._em_moments(T, m_new)
            src_new = rho_e - 3 * P_e
            rhs = hist + dlogx * (src_terms_old + w_new * (src_new - coupling_new))
            return (rho_e + rho_g) - rhs

        lo, hi = 0.9 * self._em_T_old, 1.5 * T0  # bracket about [0.9 T_old, 1.5 T0]
        g_lo, g_hi = g(lo), g(hi)
        if (
            g_lo >= 0.0
        ):  # root at/below lo: a >10% single-step T_EM drop. In the smooth Runs A/B T_EM
            # rises monotonically, so this only fires on MC / coupling noise -- clamp to lo, but warn.
            LOGGER.warning(
                f"EM T_EM solve hit the lower bracket at logx={logx_new:.4f} "
                f"(T_new<={lo / self._em_T_old:.3f}*T_old, a >10% single-step drop); clamped to {lo:.4g}"
            )
            T_new = lo
        elif g_hi <= 0.0:  # solve saturates the upper bracket: warn, do not silently return 1.5*T0
            LOGGER.warning(
                f"EM T_EM solve saturated the upper bracket at logx={logx_new:.4f} "
                f"(T_new>={hi / T0:.3f}*T0); the energy balance did not close within [0.9 T_old, 1.5 T0]"
            )
            T_new = hi
        else:
            u_lo, u_hi = math.log(lo), math.log(hi)
            for _ in range(200):
                u_mid = 0.5 * (u_lo + u_hi)
                if g(math.exp(u_mid)) < 0.0:
                    u_lo = u_mid
                else:
                    u_hi = u_mid
                if u_hi - u_lo < tol:
                    break
            T_new = math.exp(0.5 * (u_lo + u_hi))

        with torch.no_grad():
            self.electron.net.generator_params[0] = math.log(T_new / T0)
        self.electron.prepare(self.electron.rho)
        if self.photon is not None:
            self.photon.prepare(self.photon.rho)
        # stash the committed-endpoint moments for the closure telemetry (read by the experiment on
        # committed steps only; the last call before a yielded step is the accepted iterate).
        rho_e, P_e, rho_g = self._em_moments(T_new, m_new)
        rho_EM_new = rho_e + rho_g
        # BDF2 Milne-style local-error predictor for T_EM (matches schemes.BDF2.build) so the
        # controller sees EM error at the same level as the neutrino; None when there's no
        # two-solution history.
        rho_EM_pred = None
        if c_nm1 != 0.0:
            w = (1.0 - w_new) / (2.0 * w_new - 1.0)  # invert c=(1+w)/(1+2w); matches em_balance's w
            rho_EM_pred = self._em_rho_old + w * (self._em_rho_old - self._em_rho_nm1)
        self._em_last = {
            "src_new": rho_e - 3 * P_e,  # = 2 m_e^2 eta_e, the W integrand at x_new
            "coupling_source": coupling_source,  # flux_E*rho_nu, the Q integrand (0 for Runs A/B)
            "rho_EM": rho_EM_new,  # trained rho_EM at the committed endpoint
            "rho_EM_pred": rho_EM_pred,  # linear-extrapolation predictor (None if no history)
        }
        return T_new

    def em_commit(self):
        # advance the two-endpoint rho_EM history on an ACCEPTED step (called by run_march, in lockstep
        # with the stepper's own old_solution/dlogx_prev carry): this step's rho_EM_n (captured by
        # em_freeze from the committed old-endpoint T) becomes next step's rho_EM_{n-1}. The step size
        # itself is not carried here -- the balance reads dlogx_prev from the stepper (same lockstep).
        self._em_rho_nm1 = self._em_rho_old
        self._em_coupling_prev = self._em_last["coupling_source"]


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF

    def _comoving_couplings(self):
        # The collision integral is evaluated in COMOVING momenta (y = a*p_phys, a = x/mass0), so every
        # dimensionful coupling in the amplitude must be comoving too, else |M|^2 picks up a spurious
        # power of a. The amplitude is a dimensionless physical scalar |M|^2(p_phys, me, GF); expressed
        # in comoving invariants Y_ij = minkowski(y_i, y_j) = a^2 (p_i.p_j)_phys it is
        #   |M|^2 = 8 GF^2 (mass0/x)^4 (Y14 Y23 + Y12 Y34 - (a me)^2 Y13) = 8 GF_com^2 (... - me_com^2 ...)
        # with GF_com = GF (mass0/x)^2 and me_com = a me = x me/mass0 (the framework's comoving mass).
        e = self.particles[0]  # electron is always bath particle 0
        a = math.exp(e._logx) / e.mass0
        return self.GF**2 / a**4, (a * self.me) ** 2  # (GF_com^2, me_com^2)


class NeutrinoElectronScattering(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 0),
            idxs_out=(1, 0),
            **kwargs,
        )

    def get_amplitude(self, p):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p1_p3 = minkowski_inner(p1, p3)
        p1_p4 = minkowski_inner(p1, p4)
        p2_p3 = minkowski_inner(p2, p3)
        p3_p4 = minkowski_inner(p3, p4)

        gf2, me2 = self._comoving_couplings()
        amplitude = 8 * gf2 * (p1_p4 * p2_p3 + p1_p2 * p3_p4 - me2 * p1_p3)
        return amplitude, 0.0


class NeutrinoElectronAnnihilation(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 1),
            idxs_out=(0, 0),
            **kwargs,
        )

    def get_amplitude(self, p):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p1_p3 = minkowski_inner(p1, p3)
        p1_p4 = minkowski_inner(p1, p4)
        p2_p3 = minkowski_inner(p2, p3)
        p2_p4 = minkowski_inner(p2, p4)

        gf2, me2 = self._comoving_couplings()
        amplitude = 8 * gf2 * (p1_p4 * p2_p3 + p1_p3 * p2_p4 + me2 * p1_p2)
        return amplitude, 0.0


class NeutrinoSelfInteraction(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 1),
            idxs_out=(1, 1),
            **kwargs,
        )

    def get_amplitude(self, p):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p3_p4 = minkowski_inner(p3, p4)

        gf2, _ = self._comoving_couplings()  # massless self-interaction: only the GF rescale
        amplitude = 32 * gf2 * p1_p2 * p3_p4
        return amplitude, 0.0
