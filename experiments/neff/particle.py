"""EM-sector pseudo-species for the Neff march.

`EMParticle` is the electron equilibrium node, but its natgrad FIT quantity is the shared EM energy
density ``rho_EM(T) = rho_e(T) + rho_gamma(T)`` (a single moment, not a per-momentum ``y^2 f``). This
turns the EM energy balance (eq. 243) into a plain Boltzmann step for the one ``log(T_EM/T0)`` parameter,
solved by the standard Picard / natgrad / PI machinery. The photon stays a separate bath particle, so
``get_energy_density`` never carries it (no double count) -- it carries the electron plus whatever the
QED/BSM branches below add, while the fit target carries the photon too.

With ``qed_order > 0`` the finite-T QED EoS corrections of ``qed.py`` are added to the whole EM bath
through the electron: to the fit quantity (which QED-corrects the T <-> rho_EM inversion) and to the
energy/pressure moments (which QED-corrects the trace source and the Hubble rate).

``BSMEMParticle`` reuses those two touch points to put extra massive equilibrium species into the EM
bath (the BSM scenario of experiments/neff/experiment.py's NeffIIAExperiment).
"""

import math

import torch

from beans.particle import EquilibriumParticle, boson_rho_P
from beans.quadrature import get_nodes_weights
from experiments.neff.qed import QED_ORDERS, make_qed_nodes, qed_correction


class EMParticle(EquilibriumParticle):
    def __init__(
        self,
        *args,
        photon_dofs: int = 2,
        qed_order: int = 0,
        qed_num_quad_2d: int = 32,
        **kwargs,
    ):
        kwargs.setdefault("learn_temperature", True)
        super().__init__(*args, **kwargs)
        if self.num_rho:
            # conditional T_EM(rho) = the config's MLP head; zeroed output layer -> T(rho) = T0 at
            # init, like the direct parameter's init_scale=0
            with torch.no_grad():
                self.net.output_layer.weight.zero_()
                self.net.output_layer.bias.zero_()
        # the EM fit is solved to the noise-free tolerance each Picard iterate, so the configured
        # diag_shift (tuned for the noisy neutrino MLPs) must not damp it -- see optimizer._direction
        self.solver_diag_shift = 1e-12
        assert not self.is_boson, "EMParticle wraps the (fermionic) electron"
        assert self.learn_temperature and not self.learn_chemical_potential, (
            "EMParticle marches the single log(T_EM/T0) parameter"
        )
        self._photon_dofs = float(photon_dofs)
        # fixed quadrature nodes for the differentiable, control-flow-free electron energy moment (mu=0,
        # so the degenerate escalation in _get_equi_moments is unneeded and would break vmap+grad).
        # The rule is frozen at construction rather than re-chosen per call, since m/T crosses the
        # laguerre/hermgauss threshold as x evolves. persistent=False: run constants (state_dict() is
        # unchanged, so existing checkpoints still load).
        nodes, weights = get_nodes_weights(self.num_quad, use_hermgauss=self._use_hermgauss)
        self.register_buffer("_em_nodes", nodes, persistent=False)
        self.register_buffer("_em_weights", weights, persistent=False)
        # opt the EM species out of the pin channels: T is the fit target, so a
        # number/energy pin on it would be circular. Every pin path gates on p.supports_pins.
        self.supports_pins = False
        # finite-T QED EoS corrections (qed.py): off by default, so qed_order=0 reproduces the
        # ideal-gas EM sector exactly. The 2D log-kernel nodes are run constants; persistent=False
        # keeps state_dict() unchanged so existing checkpoints still load.
        self._qed_order = int(qed_order)
        assert self._qed_order in QED_ORDERS, f"qed_order={qed_order} not in {QED_ORDERS}"
        if self._qed_order:
            assert self.dofs == 4, "qed.py bakes in the e+- dofs=4 moment prefactor"
            for name, buf in zip(
                ("_qed_z01", "_qed_uz", "_qed_t", "_qed_tw"),
                make_qed_nodes(qed_num_quad_2d),
                strict=True,
            ):
                self.register_buffer(name, buf, persistent=False)

    def _photon_energy(self, T):
        # massless boson energy density: dofs * pi^2/30 * T^4 (dofs=2 -> pi^2/15 * T^4)
        return self._photon_dofs * math.pi**2 / 30.0 * T**4

    def _electron_energy(self, T, mass):
        # differentiable rho_e(T) = 3 P_e + 2 m^2 eta_e via Gauss-Hermite (the EM-source quadrature;
        # see the class docstring), mu=0 (mirrors the fermion branch of
        # EquilibriumParticle._get_equi_moments without the data-dependent escalation).
        zeta = self._em_nodes
        w = self._em_weights
        mass_T = mass / T
        sqrt = (zeta * (zeta + 2 * mass_T)).sqrt()
        pauli = torch.sigmoid(zeta + mass_T)  # mu_T = 0
        common = self.dofs / (2 * math.pi**2) * torch.exp(-mass_T)
        eta = (w * sqrt * pauli).sum(-1) * common * T**2 / 2
        pressure = (w * sqrt * zeta * (zeta + 2 * mass_T) * pauli).sum(-1) * common * T**4 / 3
        return 3 * pressure + 2 * mass**2 * eta

    def qed_eos(self, T, mass):
        # (rho_QED, P_QED) for the whole EM bath, attached to the electron (the photon stays pure);
        # zeros at qed_order=0, where the node buffers do not exist.
        if not self._qed_order:
            zero = torch.zeros_like(T)
            return zero, zero
        return qed_correction(
            T,
            mass,
            self._qed_order,
            self._em_nodes,
            self._em_weights,
            self._qed_z01,
            self._qed_uz,
            self._qed_t,
            self._qed_tw,
        )

    def qed_eos_reference(self):
        """`qed_eos` as a standalone (T, mass) callable for the entropy reference, or None when the
        corrections are off. The reference builds its scalars on the default device; hop them over."""
        if not self._qed_order:
            return None
        dev = self._em_nodes.device
        return lambda T, mass: self.qed_eos(T.to(dev), mass.to(dev))

    def _rho_em(self, T, mass, control=None):
        # `control` is the (num_rho,) / (Ns, num_rho) control point; unused here, threaded for the
        # conditional BSM subclass, whose species masses depend on it.
        rho = self._electron_energy(T, mass) + self._photon_energy(T)
        if self._qed_order:
            # the natgrad T <-> rho_EM inversion is an exact Newton solve on an autodiff Jacobian,
            # so correcting the fit quantity is all that is needed -- no drho_QED/dT by hand.
            rho = rho + self.qed_eos(T, mass)[0]
        return rho

    def prepare(self, rho: torch.Tensor):
        super().prepare(rho)
        if self._qed_order:
            # keeps the moment accessors in step with _rho_em: the EM energy-balance source
            # (NeffBathBase._em_step_term) and the Hubble rho_total both read them. eta/number stay
            # ideal -- the QED piece is not a 2 m^2 eta trace. Shapes are per-rho (n,) like the
            # stored moments; an (n,1) would broadcast the densities out to (n,n).
            rho_qed, P_qed = self.qed_eos(self.get_temperature(), self.mass)
            self.energy_density = self.energy_density + rho_qed
            self.pressure_density = self.pressure_density + P_qed

    # --- natgrad fit surface: g := rho_EM(T(theta)), a single moment (per-sample scalar; y unused) ---
    def forward(self, rho: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        params = self.net(rho.unsqueeze(0)).squeeze(0)
        T, _ = self._T_mu_from_params(params, mass)
        return self._rho_em(T, mass, rho)

    def fit_quantity(self, rho: torch.Tensor, y: torch.Tensor):
        return torch.func.vmap(self)(rho, y, *self.natgrad_constants(rho))

    def sample(self, nsamples: int):
        # dummy nodes for the OUTER fit surface only: the fit is at the moment level (rho_EM is
        # y-independent), so q = 1 and every outer slot carries the same scalar equation. Collision
        # partner draws go through sample_partner/partner_log_prob, which stay physical.
        y = self.rho.new_ones(self.rho.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def get_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)

    # free-incoming-leg draws in bath.sample_phase_space need REAL electron momenta: route the
    # partner surface past the moment-level dummies to the physical FD sampler. The parent sampler
    # attaches its log_prob through the (here dummied) virtual get_log_prob, so recompute it
    # non-virtually on the drawn momenta.
    def sample_partner(self, nsamples: int):
        y, _ = EquilibriumParticle.sample(self, nsamples)
        return y, EquilibriumParticle.get_log_prob(self, y)

    def partner_log_prob(self, y: torch.Tensor):
        return EquilibriumParticle.get_log_prob(self, y)

    # sample()/get_log_prob are dummies (moment-level fit, q=1), so the energy-tilted outer surface must
    # be the identity too -- otherwise a number/energy g_measure would draw real electron momenta with a
    # bogus E/<E> density. Mirror the base contract (see AbstractParticle.outer_log_prob).
    def sample_outer(self, nsamples: int, power: int | None = None):
        return self.sample(nsamples)

    def outer_log_prob(self, y: torch.Tensor, power: int | None = None):
        return self.get_log_prob(y)

    # same identity contract for the stratified sampler: no real Gamma-mixture law to declare.
    def stratified_law(self, measure: str):
        return None


class BSMEMParticle(EMParticle):
    """EMParticle plus extra massive equilibrium bosons in the EM bath (arXiv:2603.22391 scenario iia:
    a complex scalar phi with dofs=2 and a kinetically mixed dark photon A' with dofs=3).

    `bsm_species` is a list of {dofs, mass, is_boson[, r_scaled]} at mu=0 and T_EM, `mass` in the
    electron's mass units (MeV in the neff configs); r_scaled species additionally carry the
    conditional mass factor r(rho)/r_mid (see bsm_r_factor). They enter through the SAME two touch
    points as the QED EoS: the
    fit quantity (so the T <-> rho_EM inversion sees them) and the (rho, P) moments (so the trace
    source and the Hubble rate do). No collision processes: Gamma_A'/H ~ 1e10 (eps/1e-5)^2 makes the
    equilibrium ansatz exact, and neither species couples to neutrinos.

    An empty `bsm_species` is bit-identical to EMParticle on every path."""

    def __init__(
        self,
        *args,
        bsm_species=(),
        bsm_n_dist: int = 100,
        bsm_mass_width: float = 0.0,
        bsm_r_bounds=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # log-uniform mass conditioning: every species' mass is scaled by 10**(width*rho[...,0]).
        # width=0 -> the scale is a plain 1.0 and every path is the unconditional one.
        self._bsm_width = float(bsm_mass_width)
        assert self._bsm_width >= 0.0, "bsm_mass_width is a half-width in decades, so >= 0"
        assert not (self._bsm_width and not self.num_rho), (
            "bsm_mass_width > 0 needs a rho channel on the EM head"
        )
        # r conditioning: rho column 1 maps linearly onto r in [lo, hi] (UniformRho), and the
        # species flagged r_scaled carry an extra mass factor r(rho)/r_mid -- their baked ratio
        # must use the MID r, so rho=0 is the unconditional run. None -> r fixed by construction.
        self._bsm_r_bounds = (
            tuple(float(v) for v in bsm_r_bounds) if bsm_r_bounds is not None else None
        )
        if self._bsm_r_bounds is not None:
            lo, hi = self._bsm_r_bounds
            assert hi > lo > 0.0, "bsm_r_bounds must be an increasing positive (lo, hi)"
            assert self.num_rho >= 2, "bsm_r_bounds needs a second rho channel (num_rho=2)"
        # the comoving BSM mass is the comoving ELECTRON mass times m_i/m_e: `mass` (the x-clock
        # carrier threaded into _rho_em/prepare) is the only mass these paths see.
        me = float(torch.as_tensor(self._mass).reshape(-1)[0])
        dofs, ratios, r_scaled = [], [], []
        for spec in bsm_species:
            assert bool(spec["is_boson"]), "only bosonic BSM species are implemented"
            assert float(spec["mass"]) > 0.0, "a massless BSM species belongs in photon_dofs"
            dofs.append(float(spec["dofs"]))
            ratios.append(float(spec["mass"]) / me)
            r_scaled.append(bool(spec["r_scaled"]) if "r_scaled" in spec else False)
        self._bsm_r_scaled = tuple(r_scaled)  # plain bools: a buffer read would sync per forward
        assert self._bsm_r_bounds is None or any(self._bsm_r_scaled), (
            "bsm_r_bounds set but no species is r_scaled"
        )
        self._n_bsm = len(dofs)
        if self._n_bsm:
            # run constants; persistent=False keeps state_dict() unchanged (checkpoints still load)
            for name, val in (
                ("_bsm_k", torch.arange(1, bsm_n_dist + 1).double()),
                ("_bsm_dofs", torch.tensor(dofs).double()),
                ("_bsm_ratio", torch.tensor(ratios).double()),
            ):
                self.register_buffer(name, val, persistent=False)

    def bsm_mass_scale(self, control):
        """Per-control-point mass factor 10**(width*rho) of the log-uniform mass prior; a plain 1.0
        when unconditional. `control` is (num_rho,) under vmap and (Ns, num_rho) batched."""
        if not self._bsm_width or control is None or control.shape[-1] == 0:
            return 1.0
        return 10.0 ** (self._bsm_width * control[..., 0])

    def bsm_r_factor(self, control):
        """Per-control-point factor r(rho)/r_mid carried by the r_scaled species' mass; a plain 1.0
        when the r axis is off. Same shape discipline as bsm_mass_scale."""
        if self._bsm_r_bounds is None or control is None or control.shape[-1] < 2:
            return 1.0
        lo, hi = self._bsm_r_bounds
        mid = 0.5 * (hi + lo)
        return (mid + 0.5 * (hi - lo) * control[..., 1]) / mid

    def bsm_rho_P(self, T, mass, scale=1.0, r_factor=1.0):
        """(rho, P) summed over the BSM species at the electron's comoving mass `mass`, with every
        species mass scaled by `scale` (the mass-prior factor) and the r_scaled ones additionally by
        `r_factor`. Zeros (shaped like T, not a bare 0) when there are none, so the callers' shapes
        never change."""
        if not self._n_bsm:
            zero = torch.zeros_like(T)
            return zero, zero
        rho_tot = P_tot = None
        for i in range(self._n_bsm):  # 2 species: an explicit loop beats a broadcast axis here
            m_i = mass * self._bsm_ratio[i] * scale
            if self._bsm_r_scaled[i]:
                m_i = m_i * r_factor
            rho_i, P_i = boson_rho_P(T, m_i, self._bsm_dofs[i], self._bsm_k)
            rho_tot = rho_i if rho_tot is None else rho_tot + rho_i
            P_tot = P_i if P_tot is None else P_tot + P_i
        return rho_tot, P_tot

    def bsm_reference(self, scale: float = 1.0, r: float | None = None):
        """`bsm_rho_P` as a standalone (T, mass) callable at one mass-prior `scale` and (optionally)
        one physical ratio `r`, or None with no BSM species. Mirrors qed_eos_reference(), and shares
        the march's own k-truncation. Conditional runs take one reference per control point."""
        if not self._n_bsm:
            return None
        r_factor = 1.0
        if r is not None:
            assert self._bsm_r_bounds is not None, "an r-resolved reference needs bsm_r_bounds"
            lo, hi = self._bsm_r_bounds
            r_factor = float(r) / (0.5 * (hi + lo))
        dev = self._bsm_k.device
        return lambda T, mass: self.bsm_rho_P(
            T.to(dev), mass.to(dev), scale=scale, r_factor=r_factor
        )

    def _rho_em(self, T, mass, control=None):
        # same argument as the QED branch: the inversion is an exact Newton solve on an autodiff
        # Jacobian, so correcting the fit quantity is all that is needed -- no drho_BSM/dT by hand.
        scale = self.bsm_mass_scale(control)
        return (
            super()._rho_em(T, mass, control)
            + self.bsm_rho_P(T, mass, scale, self.bsm_r_factor(control))[0]
        )

    def prepare(self, rho: torch.Tensor):
        super().prepare(rho)
        if self._n_bsm:
            # keeps the moment accessors in step with _rho_em (see EMParticle.prepare for who reads
            # them). eta/number stay the ideal electron's: the BSM piece is a separate species, not
            # part of the e+- 2 m^2 eta trace.
            scale = self.bsm_mass_scale(rho)
            rho_bsm, P_bsm = self.bsm_rho_P(
                self.get_temperature(), self.mass, scale, self.bsm_r_factor(rho)
            )
            self.energy_density = self.energy_density + rho_bsm
            self.pressure_density = self.pressure_density + P_bsm
