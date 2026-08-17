"""PARKED: the signed matrix-component species of the FULL (marched off-diagonal) mixing approach.

Nothing in the production path imports this module. It is kept — live, importable and unit-tested —
because marching the flavour off-diagonals is still a goal: `NEFF_MIXING_PLAN.md` v6 replaces them
with the analytic quasi-static closure (adiabatic elimination + off-diagonal damping approximation),
which is an approximation the literature bounds at |dNeff| <~ 1e-4, not an exact treatment.

To bring the full approach back, this module is the representation half; the machinery half is
listed in `experiments/neff/mixing_march.py`'s docstring (stepper sector path + bath hooks).

The five framework hooks this class overrides -- `weight_quantity`, `limits_step`, `number_floor`,
`energy_floor`, `in_energy_budget` -- have been REMOVED from `beans/particle.py`; the stepper and
`beans/bath.py` now inline their defaults. So have `GammaMixture._power_moment` /
`_general_moment`, the explicit-component-table entry points this module feeds SIGNED weights,
now folded back into `power_moment` / `general_moment`. All of it must be reinstated with this
module; `beans/ode/stepper.py`'s `_fisher_weight` also has to regain its particle/y arguments.
"""

import math

import torch
import torch.nn.functional as F

from beans.generator import GammaMixture, RelativeKineticEnergyGenerator
from beans.particle import (
    LearnedParticle,
    ParticleState,
    _DirectParams,
    _pad_like,
)
from beans.quadrature import resolve_use_hermgauss


def weighted_moment(
    manager,
    weights: torch.Tensor,
    conc: torch.Tensor,
    rate: torch.Tensor,
    g_func_y: callable,
    mass_T: torch.Tensor,
):
    """sum_k weights_k * E_{p_k}[g] over explicit component tables, i.e. RelativeKineticEnergyGenerator
    .general_moment without the params unpacking -- so `weights` may be SIGNED (the moment is linear
    in them, and the cancellation then happens node-by-node instead of between two separate
    quadratures). `manager` is the RelativeKineticEnergyGenerator whose grid/quadrature is used.
    """
    use_hermgauss = resolve_use_hermgauss(
        manager.generator.quadrature, mass_T=mass_T, mT_crit=manager.generator.mT_crit
    )
    if mass_T.ndim:
        mass_T = mass_T.reshape(-1, 1)

    def g_func_kin_T(kin_T):
        return g_func_y(manager._y_from_kin_T(kin_T, mass_T))

    return manager.generator._general_moment(
        g_func_kin_T, weights, conc, rate, use_hermgauss=use_hermgauss
    )


class SignedLearnedParticle(LearnedParticle):
    """A SIGNED component of a coupled matrix state (NEFF_MIXING_PLAN.md §2).

    The fitted quantity is ``g(y) = sum_k a_k phi_k(y)`` over a FROZEN dictionary of Gamma-mixture
    component shapes; the raw signed amplitudes ``a_k`` are the only parameters, so the fit is
    EXACTLY linear in theta (one weighted linear solve -- no flat directions, no basin lottery) and
    ``a = 0`` is a regular point with a full-rank Jacobian (``dg/da_k = phi_k != 0``).

    The sampler side runs on the derived ENVELOPE mixture ``q propto sum_k (|a_k| + eps*w_k) phi_k``:
    a plain positive GammaMixture over the same dictionary, so sample/log_prob/tilts/moments are all
    the validated mixture code on derived params. Two exact consequences:
      * ``|g| <= g_env`` pointwise (triangle inequality) -- IS ratios are bounded by construction;
      * the ``(|a_k| + eps*w_k)`` normalization cancels between the envelope weights and the
        envelope's own scale, leaving ``g`` exactly linear in ``a``.
    ``eps > 0`` is STRUCTURAL, not a variance knob: it keeps the envelope's logit finite at a = 0.

    ``is_boson=True`` selects the Pauli-free sampler paths -- a flavour-matrix entry is not an
    occupancy, and the fermion blocking lives entirely inside the collision kernels. The equilibrium
    surface is meaningless here and raises rather than returning a Bose reference nobody wants.
    """

    def __init__(self, *args, eps_floor: float = 1e-3, **kwargs):
        kwargs["is_boson"] = True  # no Pauli step: a matrix entry, not an occupancy
        kwargs["condition_dim"] = 0  # direct signed amplitudes only
        super().__init__(*args, **kwargs)
        assert self._mass == 0.0, (
            "SignedLearnedParticle assumes a massless species, so the dictionary basis (which "
            "carries the equilibrium-partner eta reference) is x-independent"
        )
        assert self.g_power == 1, "the signed dictionary is stated in number units (g = y^2 f)"
        assert eps_floor > 0.0, (
            "eps_floor must be > 0: it is the envelope's only support at the constructed zero a = 0"
        )
        self.eps_floor = float(eps_floor)
        self.supports_pins = False  # 'number' is not a conserved meter for an off-diagonal
        self.in_energy_budget = False  # rho_total is the TRACE; off-diagonals contribute nothing
        self.n_dict = 0
        self._a = None  # (B, n_dict) prepared amplitudes
        self._eta_ref = None  # equilibrium-partner eta: the dictionary's fixed scale

    # --- frozen dictionary ------------------------------------------------------------------------

    @staticmethod
    def _raw_to_conc(raw, src):
        # GammaMixture._unpack_params' conc map, applied to a raw channel of ANY length (the deduped
        # table is shorter than the donor's, so _unpack_params itself cannot be reused here)
        arg = F.softplus(src.conc_std * raw.clamp(max=GammaMixture.MAX_RAW))
        conc = 1.0 + arg * (src.conc_mean - 1.0) / math.log(2.0)
        return conc.clamp(min=src._conc_min, max=src._conc_max)

    @staticmethod
    def _conc_to_raw(conc, src):
        # its inverse, so an EXACT target concentration can be stored as a raw channel
        arg = (conc - 1.0).clamp(min=1e-12) * math.log(2.0) / (src.conc_mean - 1.0)
        return torch.expm1(arg).clamp(min=1e-30).log() / src.conc_std

    @torch.no_grad()
    def install_dictionary(
        self,
        donor,
        *,
        rate_scales=(0.8, 1.25),
        conc_shifts=(-0.5, 0.5),
        conc_powers=(),
        dedup_rtol: float = 1e-3,
    ):
        """Freeze the g-space dictionary from a pretrained donor's mixture (§2.1).

        The donor's components are DEDUPED first -- every diagonal of the sector pretrains to the
        same equilibrium, so a parent-union basis would be permanently rank-deficient -- and then
        augmented with rate-scaled, conc-shifted and z^k-tilted copies: the shape directions the
        frozen equilibrium span lacks. Shapes stay frozen; only the amplitudes are learned.

        Call once, after the diagonals' pretrain and before any optimizer sees this particle.
        """
        assert not self.n_dict, "install_dictionary() is a one-shot freeze; it was already called"
        src = donor.generator.generator
        raw = donor.net.generator_params.detach().reshape(-1, 3).clone()
        _, conc, rate = src._unpack_params(raw.reshape(-1))
        weights = torch.log_softmax(raw[:, 0].clamp(max=GammaMixture.MAX_RAW), dim=0).exp()

        keep = []
        for i in range(raw.shape[0]):
            dup = any(
                (conc[i] - conc[j]).abs() <= dedup_rtol * conc[j].abs()
                and (rate[i] - rate[j]).abs() <= dedup_rtol * rate[j].abs()
                for j in keep
            )
            if not dup:
                keep.append(i)
        base_raw, base_w = raw[keep], weights[keep]

        tables, floors = [base_raw], [base_w]
        for scale in rate_scales:
            aug = base_raw.clone()
            aug[:, 1] += math.log(scale) / src.rate_std  # rate = exp(p*std)*mean
            tables.append(aug)
            floors.append(base_w)
        for shift in conc_shifts:
            aug = base_raw.clone()
            aug[:, 2] += shift
            tables.append(aug)
            floors.append(base_w)
        # EXACT z^k tilts: Gamma(c, r) * z^k is Gamma(c+k, r), so conc+k spans the momentum-power
        # rescalings of the parent shape. OFF by default: the T2g driver measured no improvement
        # (the residual it would address turned out to be MC noise on the damping, not a missing
        # direction) and each power nearly doubles n_dict. Kept for the case T4 changes that.
        if conc_powers:
            base_conc = self._raw_to_conc(base_raw[:, 2], src)
            for k in conc_powers:
                aug = base_raw.clone()
                aug[:, 2] = self._conc_to_raw(base_conc + float(k), src)
                tables.append(aug)
                floors.append(base_w)
        table = torch.cat(tables, dim=0)
        floor = torch.cat(floors, dim=0)

        self.n_dict = int(table.shape[0])
        # a fresh mixture at the dictionary's width, sharing the donor's raw-channel conventions so
        # the stored raw (rate, conc) channels decode to exactly the donor's shapes
        inner = GammaMixture(
            n_dist=self.n_dict,
            conc_mean=src.conc_mean,
            conc_std=src.conc_std,
            rate_mean=src.rate_mean,
            rate_std=src.rate_std,
            num_quad=src.num_quad,
            quadrature=src.quadrature,
            mT_crit=src.mT_crit,
        )
        inner._rate_min, inner._rate_max = src._rate_min, src._rate_max
        inner._conc_min, inner._conc_max = src._conc_min, src._conc_max
        self.generator = RelativeKineticEnergyGenerator(inner, self.temperature).to(
            table.device, table.dtype
        )
        self.register_buffer("_dict_raw", table[:, 1:].contiguous())  # (n_dict, 2) rate, conc
        self.register_buffer("_floor_w", (floor / floor.sum().clamp(min=self.tiny)).contiguous())
        unit = torch.cat([torch.zeros_like(table[:, :1]), self._dict_raw], dim=-1)
        self.register_buffer("_unit_params", unit.reshape(-1).contiguous())
        # the SAME clamped shapes _unpack_params would derive, for the signed-moment quadrature
        _, conc_k, rate_k = inner._unpack_params(self._unit_params)
        self.register_buffer("_dict_conc", conc_k.contiguous())
        self.register_buffer("_dict_rate", rate_k.contiguous())
        self.net = _DirectParams(self.n_dict, init_scale=0.0).to(table.device, table.dtype)
        self._state = None

    def _require_dictionary(self):
        assert self.n_dict, f"{type(self).__name__}: install_dictionary() has not been called"

    def _mixture_params(self, weights: torch.Tensor):
        # (B, n_dict) NON-NEGATIVE weights -> the (B, 3*n_dict) raw mixture buffer whose unpacked
        # shapes are the frozen dictionary and whose logits are log(weights). log(0) -> -inf is the
        # correct zero-weight branch (RelativeKineticEnergyGenerator.tilt_energy relies on the same).
        logits = weights.clamp(min=0.0).log()
        raw = self._dict_raw.expand(*weights.shape[:-1], self.n_dict, 2)
        return torch.cat([logits.unsqueeze(-1), raw], dim=-1).reshape(*weights.shape[:-1], -1)

    def _envelope_weights(self, a: torch.Tensor):
        return a.abs() + self.eps_floor * self._floor_w

    # --- prepared state ----------------------------------------------------------------------------

    def prepare(self, condition: torch.Tensor):
        self._require_dictionary()
        self.equilibrium_partner.prepare(condition)
        self.condition = condition
        self.mass = self.get_mass()
        mass_T = self.mass.unsqueeze(-1) / self.temperature  # (B, 1)
        a = self.net(condition).detach()
        gen_params = self._mixture_params(self._envelope_weights(a))
        _, corr = self._params_and_corr(gen_params)
        eta_bare = self._eta_bare(self.equilibrium_partner.eta_density, corr)
        self.unit_map_scale = self._compute_unit_map_scale(gen_params)
        self._a = a
        self._eta_ref = self.equilibrium_partner.eta_density.detach()
        self._state = ParticleState(gen_params, mass_T, eta_bare)

    # --- the signed model ---------------------------------------------------------------------------

    def forward(self, condition, y, mass_T, eta_equi):
        """Per-sample g = sum_k a_k phi_k(y), linear in theta (see the class docstring)."""
        a = self.net(condition.unsqueeze(0)).squeeze(0)
        return (a * self._basis_core(y, mass_T, eta_equi, self._unit_params)).sum(-1)

    def _basis_core(self, y, mass_T, eta_ref, params):
        # phi_k(y) = y^2 * eta_ref * exp(log p_k(y) + log C_eta(y)), the frozen g-space dictionary.
        # `params` carries zero logits, so log_prob_components returns log p_k - log n_dict and the
        # 1/n_dict exactly matches the envelope's own eta_bare = eta_ref * sum_k w_k / n_dict.
        yc = y.clamp(min=self.y_min)
        lp = self.generator.log_prob_components(params, yc, mass_T)
        log_C = self._log_C_eta(yc, self._energy(y, mass_T))
        return (y**2).unsqueeze(-1) * eta_ref * (lp + log_C.unsqueeze(-1)).clamp(max=100).exp()

    def basis(self, y: torch.Tensor):
        """(..., n_dict) frozen dictionary on the prepared batch."""
        s = self._state
        eta = _pad_like(self._eta_ref, y).unsqueeze(-1)
        params = self._unit_params.expand(s.gen_params.shape[0], -1)
        return self._basis_core(y, s.mass_T, eta, params)

    def _aligned_a(self, y: torch.Tensor):
        a = self._a
        return a.reshape(a.shape[0], *([1] * (y.ndim - 1)), a.shape[-1])

    def signed_g(self, y: torch.Tensor):
        return (self.basis(y) * self._aligned_a(y)).sum(-1)

    def envelope_g(self, y: torch.Tensor):
        """The positive envelope y^2*f_env >= |signed_g| pointwise (the coverage bound of §2.2.2)."""
        return y**2 * self._get_f_bare(y)

    def get_f(self, y: torch.Tensor):
        return self.signed_g(y) / y.clamp(min=self.y_min) ** 2

    def get_f_components(self, y: torch.Tensor):
        return self.basis(y) * self._aligned_a(y) / y.clamp(min=self.y_min).unsqueeze(-1) ** 2

    def weight_quantity(self, g: torch.Tensor, y: torch.Tensor):
        return self.envelope_g(y).reshape(g.shape)

    # --- signed analytic moments (§2.2.6) ------------------------------------------------------------

    @torch.no_grad()
    def _signed_moment(self, g_func):
        # eta_ref * sum_k (a_k/n_dict) * E_{p_k}[g]: exactly linear in a, one quadrature, so a
        # near-cancelling moment keeps its ABSOLUTE accuracy (see weighted_moment).
        s = self._state
        w = self._a / self.n_dict
        conc = self._dict_conc.expand_as(w)
        rate = self._dict_rate.expand_as(w)
        return self._eta_ref * weighted_moment(self.generator, w, conc, rate, g_func, s.mass_T)

    @torch.no_grad()
    def _amplitude_moment(self, power: int):
        # sum_k (a_k/n_dict) * E_{p_k}[z^power], EXACT (Gamma closed form, signed weights). The
        # species is massless, so y = T*z and the four physical moments are all z-powers -- no
        # quadrature error reaches the rho_nu matrix that H_eff is rebuilt from.
        w = self._a / self.n_dict
        return self.generator.generator._power_moment(
            power, w, self._dict_conc.expand_as(w), self._dict_rate.expand_as(w)
        )

    def get_eta_density(self):
        return self._eta_ref * self._amplitude_moment(0)

    def get_number_density(self):
        return self._eta_ref * 2 * self.temperature * self._amplitude_moment(1)

    def get_energy_density(self):
        return self._eta_ref * 2 * self.temperature**2 * self._amplitude_moment(2)

    def get_pressure_density(self):
        return self._eta_ref * (2 / 3) * self.temperature**2 * self._amplitude_moment(2)

    def number_floor(self) -> float:
        return abs(float(LearnedParticle.get_number_density(self).mean()))

    def energy_floor(self) -> float:
        return abs(float(LearnedParticle.get_energy_density(self).mean()))

    # --- surfaces that are meaningless for a matrix entry --------------------------------------------

    def limits_step(self) -> bool:
        # the off-diagonals relax onto the quasi-static attractor in ONE step at h*|K| >> 1 (§4.4);
        # that jump is the physics, not an integration error, and it does not shrink with dt
        return False

    def _equilibrium_f(self, y: torch.Tensor):
        raise NotImplementedError(
            "a signed matrix component has no equilibrium reference; its boundary condition is the "
            "CONSTRUCTED zero a = 0 (NEFF_MIXING_PLAN.md §2.4), not a fitted equilibrium"
        )

    def get_Fdeg(self):
        raise NotImplementedError("Fdeg is a degeneracy factor of an occupancy, not of F_ab")


def signed_components_g(particles, y: torch.Tensor):
    """g = y^2 f for a list of SignedLearnedParticle SHARING one frozen dictionary, stacked on the
    last axis. The dictionary basis is evaluated ONCE and contracted with the stacked amplitudes, so
    N species cost one mixture evaluation plus an (N, n_dict) contraction instead of N evaluations.
    """
    head = particles[0]
    for p in particles[1:]:
        assert p.n_dict == head.n_dict and torch.equal(p._dict_raw, head._dict_raw), (
            "signed_components_g needs every species on the SAME frozen dictionary"
        )
    phi = head.basis(y)  # (..., n_dict)
    a = torch.stack([p._aligned_a(y) for p in particles], dim=0)  # (n_species, B, 1.., n_dict)
    return (phi.unsqueeze(0) * a).sum(-1).movedim(0, -1)
