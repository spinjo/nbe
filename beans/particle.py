import json
import math
import warnings
from dataclasses import dataclass

import torch
import torch.distributions as D
import torch.func
import torch.nn.functional as F
from torch.nn import Module, Parameter

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.generator import (
    GammaMixture,
    RelativeKineticEnergyGenerator,
    solve_weibull_k,
    z_from_unit,
    z_from_unit_scaled,
    z_from_unit_weibull,
    z_to_unit,
    z_to_unit_scaled,
    z_to_unit_weibull,
)
from beans.quadrature import get_nodes_weights, resolve_use_hermgauss
from beans.stratified import StratifiedLaw, _rows_identical

UNIT_MAP_KINDS = ("exp", "scaled_exp", "weibull")

# g_measure selects which g_p(y) = y^2*E(y)^(p-1)*f(y) is fitted/sampled: eta(p=0)->2*eta,
# number(p=1, default)->n, energy(p=2)->rho. Physics is p-invariant; p only reweights the
# natgrad metric and outer-sampling variance.
G_MEASURE_POWERS = {"eta": 0, "number": 1, "energy": 2}


def _pad_like(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # (B,) -> (B, 1, ..., 1) to broadcast against ref's trailing axes
    return t.reshape(t.shape[0], *([1] * (ref.ndim - 1)))


@dataclass(frozen=True)
class ParticleState:
    """Prepared per-control-point state of a LearnedParticle, batched (B, ...)."""

    gen_params: torch.Tensor  # (B, Na) mixture params
    mass_T: torch.Tensor  # (B, 1) effective mass / temperature
    eta_bare: torch.Tensor  # (B,) eta_equi*exp(corr); full eta = eta_bare*norm
    norm: torch.Tensor | None = None  # (B,) fermion Pauli normalization; None for bosons


class _DirectParams(Module):
    """One (out,) Parameter broadcast over the (Ns,) rho batch; forward has no rho dependence."""

    def __init__(
        self,
        num_params: int,
        init_scale: float,
    ):
        super().__init__()
        assert num_params > 0, "num_params must be positive"
        self.generator_params = Parameter(init_scale * torch.randn(num_params))

    def forward(self, rho: torch.Tensor) -> torch.Tensor:
        return self.generator_params.expand(rho.shape[0], -1)


class DegenerateProposalError(RuntimeError):
    """Rejection sampling could not fill some rows because the proposal collapsed (NaN/degenerate
    params, ~0 acceptance). Distinct from a generic RuntimeError so the march can treat it as an
    un-steppable state (graceful MARCH INCOMPLETE) rather than a code bug that must crash."""


def _rejection_sample(nsamples, propose, max_rounds=200):
    samples, accept = propose()
    batchsize = samples.shape[0]
    device, dtype = samples.device, samples.dtype
    result = torch.empty(batchsize, nsamples + 1, device=device, dtype=dtype)
    counts = torch.zeros(batchsize, dtype=torch.long, device=device)

    for _ in range(max_rounds):
        cumcount = accept.long().cumsum(dim=-1) - 1
        abs_pos = counts.unsqueeze(-1) + cumcount
        valid = accept & (abs_pos < nsamples)
        idx = torch.where(valid, abs_pos, torch.full_like(abs_pos, nsamples))
        result.scatter_(-1, idx, samples)
        counts = counts + valid.sum(dim=-1)
        if counts.min().item() >= nsamples:
            break
        samples, accept = propose()
    else:
        stuck = (counts < nsamples).nonzero(as_tuple=True)[0].tolist()
        raise DegenerateProposalError(
            f"_rejection_sample: {len(stuck)}/{batchsize} rows still short of {nsamples} samples "
            f"after {max_rounds} rounds (rows {stuck[:10]}{'...' if len(stuck) > 10 else ''}); "
            "acceptance probability is ~0 for these rows -- likely NaN/degenerate proposal params."
        )

    return result[:, :nsamples]


class AbstractParticle(Module):
    def __init__(
        self,
        mass: float,
        is_boson: bool,
        temperature: float,
        dofs: int = 1,
        mass0: float = 1.0,
        chem_pot: float = 0.0,
        unit_map: str = "exp",
        g_measure: str = "number",
    ):
        super().__init__()
        self._mass = mass
        self.mass0 = mass0
        self._temperature = temperature
        self.chem_pot = chem_pot
        self._is_boson = is_boson
        self.sign = 1 if is_boson else -1
        self._dofs = dofs

        # pin gate: True on species whose (n, <E>) the moment channel constrains to the target's
        # (set by the learnable subclasses below). The moment solve needs only autodiff moment
        # gradients, so any head qualifies; non-learnable / reference partners stay False, as does any
        # species whose fit target IS a moment (pinning it would be circular).
        self.supports_pins = False
        # False on a species whose moments are NOT a physical energy/number content of the bath (a
        # signed off-diagonal of a coupled matrix state: rho_total is the TRACE). Bath.get_hubble
        # and the experiment-level conservation sums filter on it.
        self.in_energy_budget = True

        assert g_measure in G_MEASURE_POWERS, (
            f"g_measure must be one of {tuple(G_MEASURE_POWERS)}, got {g_measure!r}"
        )
        self.g_measure = g_measure
        self.g_power = G_MEASURE_POWERS[g_measure]  # p in {0, 1, 2}

        assert unit_map in UNIT_MAP_KINDS, (
            f"unit_map must be one of {UNIT_MAP_KINDS}, got {unit_map!r}"
        )
        self.unit_map = unit_map
        self._unit_map_params = (
            None  # (B,)-tensors for dynamic kinds; set by prepare(). None for "exp"
        )

        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny ** 0.2  # stay away from overflow
        self.y_min = self.eps

        def zero_self_energy():
            return 0.0

        self._self_energy_func = zero_self_energy
        self._has_self_energy = False  # True once a non-trivial self-energy is set
        self._logx = 0.0  # log freeze-out clock (logx=0 <-> x=1)
        self.rho = None  # set by prepare()
        self.mass = None  # set by prepare(); theta-independent
        self._degenerate_warned = False  # one-shot guard for the degenerate-fermion warning

    def _warn_once(self, msg: str):
        if self._degenerate_warned:
            return
        self._degenerate_warned = True
        warnings.warn(msg, stacklevel=3)

    def __repr__(self):
        stat = "Boson" if self.is_boson else "Fermion"
        return f"{stat}(mphys={self._mass},dofs={self.dofs},T0={self.temperature:.2e})"

    @property
    def is_boson(self):
        return self._is_boson

    @property
    def dofs(self):
        return self._dofs

    @property
    def temperature(self):
        return self._temperature

    def get_temperature(self):
        return self.temperature * self.rho.new_ones(self.rho.shape[0])

    def get_chemical_potential(self):
        return self.chem_pot * self.rho.new_ones(self.rho.shape[0])

    def set_self_energy_func(self, func):
        # func() returns the thermal self-energy Pi (units mass^2)
        self._self_energy_func = func
        self._has_self_energy = True

    def set_logx(self, logx: float):
        # set before prepare() (mass flows into the ParticleState cache)
        self._logx = float(logx)

    def get_mass(self, neglect_thermal=False):
        assert self._self_energy_func is not None, "Self-energy function not set"
        x = math.exp(self._logx) * self.rho.new_ones(self.rho.shape[0])
        vacuum_mass = x * self._mass / self.mass0
        # m_eff^2 = m_vac^2 + Pi (linear self-energy)
        self_energy = 0.0 if neglect_thermal else self._self_energy_func()
        effective_mass = (vacuum_mass**2 + self_energy).clamp(min=self.tiny).sqrt()
        return effective_mass

    @staticmethod
    def _energy_core(y: torch.Tensor, mass: torch.Tensor, tiny: float):
        return (y**2 + mass**2).clamp(min=tiny).sqrt()

    def get_energy(self, y: torch.Tensor):
        return self._energy_core(y, _pad_like(self.mass, y), self.tiny)

    def _log_C_eta(self, y: torch.Tensor, energy: torch.Tensor):
        # C_eta = 4 pi^2 E/(dofs y^2); callers pass their own clamped y and energy
        return math.log(4 * math.pi**2 / self.dofs) + energy.log() - 2 * y.log()

    def get_log_C_eta(self, y: torch.Tensor):
        y = y.clamp(min=self.y_min)
        return self._log_C_eta(y, self.get_energy(y))

    def g_weight(self, y: torch.Tensor):
        # y^2 * E(y)^(p-1), the y-dependent (theta-independent) factor turning f into g_p.
        # p=1 is the plain y^2 identity (no energy factor at all).
        y2 = y**2
        if self.g_power == 1:
            return y2
        E = self.get_energy(y).clamp(min=self.tiny)
        return y2 / E if self.g_power == 0 else y2 * E

    def f_from_g(self, g: torch.Tensor, y: torch.Tensor):
        # inverse of g_weight: f = g / (y^2 * E^(p-1))
        return g / self.g_weight(y).clamp(min=self.tiny)

    def equilibrium_g(self, y: torch.Tensor):
        # equilibrium_y2f generalized to the active g_measure -- the pretrain/validation target.
        return self.g_weight(y) * self._equilibrium_f(y)

    def sampling_energy_norm(self, power: int):
        # <E^power> under the base sampling density q propto y^2 f / E, via the density ratio
        # g_power/(2*eta). Generic fallback; LearnedParticle overrides per-power for exactness.
        if power == 0:
            return (
                self.get_eta_density()
                .reshape(-1)
                .new_ones(self.get_eta_density().reshape(-1).shape)
            )
        eta = self.get_eta_density().reshape(-1).clamp(min=self.tiny)
        if power == 1:
            return self.get_number_density().reshape(-1) / (2 * eta)
        if power == 2:
            return self.get_energy_density().reshape(-1) / (2 * eta)
        raise ValueError(f"sampling_energy_norm supports power in {{0,1,2}}, got {power!r}")

    def mean_sampling_energy(self):
        # <E> under the outer sampling density q propto y^2 f / E; = number_density / (2 eta_density)
        # (dofs/2pi^2 cancels). Normalizer of the energy-tilted outer law q' propto y^2 f (power=1).
        return self.sampling_energy_norm(1)

    def outer_log_prob(self, y: torch.Tensor, power: int | None = None):
        # log density of the E^power-tilted outer sampler q_power propto y^2 E^(power-1) f (power=None
        # -> self.g_power); power=0 reduces to get_log_prob exactly. CONTRACT: a subclass overriding
        # sample()/get_log_prob() must override sample_outer()/outer_log_prob()/stratified_law()
        # consistently, else the draw/density surfaces disagree.
        p = self.g_power if power is None else power
        if p == 0:
            return self.get_log_prob(y)
        mE = _pad_like(self.sampling_energy_norm(p), y).clamp(min=self.tiny)
        return self.get_log_prob(y) + p * self.get_energy(y).clamp(min=self.y_min).log() - mE.log()

    def stratified_law(self, measure: str) -> StratifiedLaw | None:
        # declares q(z) = M(z)*w(z)/Z in kin/T space for beans.stratified.sample_stratified;
        # None (default) -> not stratifiable, iid fallback. Same override contract as
        # sample_outer/outer_log_prob above.
        return None

    def sample_partner(self, nsamples: int):
        # physical-momentum draw for a free incoming COLLISION leg (bath.sample_phase_space). Split
        # from sample() so a species whose own outer fit uses a degenerate draw (e.g. a moment-level
        # fit with dummy y) still provides real momenta as a collision partner.
        return self.sample(nsamples)

    def partner_log_prob(self, y: torch.Tensor):
        # density companion of sample_partner (same split contract).
        return self.get_log_prob(y)

    # The four hooks below (plus in_energy_budget above) exist for a SIGNED matrix-component
    # species; no shipped species overrides them, and every default here is the pre-hook behaviour
    # bit-for-bit. They stay because beans/signed_particle.py -- parked, not deleted -- needs them.

    def weight_quantity(self, g: torch.Tensor, y: torch.Tensor):
        # POSITIVE quantity the Fisher-Rao weight w = 1/(q*.) is built from. Default: the fitted g
        # itself (a pure passthrough -- byte-identical arithmetic). A species whose g is SIGNED
        # returns its positive envelope instead, so every w = 1/(q*g) consumer (GN metric, solve
        # loss, CFL length, moment rows) keeps a positive-definite metric.
        return g

    def limits_step(self) -> bool:
        # Whether this species' local error / Fisher-Rao move may REJECT a step. False for a species
        # quasi-statically slaved to the others: its step-to-step motion is the adiabatic projection
        # onto an attractor, not a truncation error, so it does not shrink with dt and would veto
        # every step (a state starting at exactly zero has relative move 1 by construction). The
        # species it is slaved to still gate dt.
        return True

    def number_floor(self) -> float:
        # Positive floor for the RELATIVE abundance meters (Picard n-convergence, per-step dn). 0 ->
        # unchanged |n| normalization; a signed species whose n crosses zero returns its envelope
        # abundance, else |dn|/|n| diverges and the shared n-conv exit becomes unreachable.
        return 0.0

    def energy_floor(self) -> float:
        # number_floor's energy twin (telemetry-only).
        return 0.0

    def _z_to_unit(self, z: torch.Tensor):
        # dispatch on self.unit_map; the dynamic kinds pad prepare()'s params to broadcast with z.
        if self.unit_map == "exp":
            return z_to_unit(z)
        if self._unit_map_params is None:
            raise RuntimeError(
                f"unit_map={self.unit_map!r} needs prepare() to set dynamic map params"
            )
        if self.unit_map == "scaled_exp":
            (b,) = (_pad_like(p, z) for p in self._unit_map_params)
            return z_to_unit_scaled(z, b)
        b, k = (_pad_like(p, z) for p in self._unit_map_params)
        return z_to_unit_weibull(z, b, k)

    def _z_from_unit(self, u: torch.Tensor):
        if self.unit_map == "exp":
            return z_from_unit(u)
        if self._unit_map_params is None:
            raise RuntimeError(
                f"unit_map={self.unit_map!r} needs prepare() to set dynamic map params"
            )
        if self.unit_map == "scaled_exp":
            (b,) = (_pad_like(p, u) for p in self._unit_map_params)
            return z_from_unit_scaled(u, b)
        b, k = (_pad_like(p, u) for p in self._unit_map_params)
        return z_from_unit_weibull(u, b, k)

    def map_to_unit(self, y: torch.Tensor):
        # momentum y -> unit-cube coordinate u (MadNIS flow base), with log|du/dy|. z = kin/T,
        # kin = y^2/(E+m); log|du/dy| = log|du/dz| + log y - log E - log T. The z<->u leg is unit_map.
        y = y.clamp(min=self.y_min)
        mass = _pad_like(self.mass, y)
        energy = self._energy_core(y, mass, self.tiny)
        z = y**2 / (energy + mass) / self.temperature
        u, log_ddz = self._z_to_unit(z)
        return u, log_ddz + y.log() - energy.log() - math.log(self.temperature)

    def map_from_unit(self, u: torch.Tensor):
        # inverse of map_to_unit: u -> y, with log|dy/du| = -log|du/dy| evaluated at y(u).
        z, log_dz_du = self._z_from_unit(u)
        mass = _pad_like(self.mass, u)
        kin = self.temperature * z
        y = (kin * (kin + 2 * mass)).clamp(min=self.tiny).sqrt()
        energy = self._energy_core(y, mass, self.tiny)
        log_det_du = (
            log_dz_du + energy.log() + math.log(self.temperature) - y.clamp(min=self.y_min).log()
        )
        return y, log_det_du

    def _equilibrium_f(self, y: torch.Tensor):
        # exact closed-form equilibrium occupancy at the fixed (T0, mu) boundary (massless, mu=0
        # reduces to y/T bit-exactly). The pretrain/validation target, independent of learned params.
        energy = self.get_energy(y)
        return 1.0 / (((energy - self.chem_pot) / self.temperature).exp() - self.sign)

    def equilibrium_y2f(self, y: torch.Tensor):
        # alias == equilibrium_g at the default g_measure="number" (p=1)
        return self.equilibrium_g(y)

    def equilibrium_density(self, y: torch.Tensor, exact_eta: bool = False):
        # exact closed-form density (Bose k-series too inaccurate at small y/T)
        energy = self.get_energy(y)
        eta_true = _pad_like(self._equilibrium_eta(exact_eta), y)
        return self.dofs * y**2 / (4 * math.pi**2 * energy * eta_true) * self._equilibrium_f(y)

    def _equilibrium_eta(self, exact_eta: bool = False):
        # default: partner's live eta_density. exact_eta swaps the analytic dofs*T^2/24 for the
        # massless boson, whose partner Bose k-series sits ~0.6% low at n_dist=100. Diagnostic-only.
        eta = self.equilibrium_partner.eta_density
        if not exact_eta or not self.is_boson or self._mass != 0 or self.chem_pot != 0:
            return eta
        return eta.new_full(eta.shape, self.dofs * self.temperature**2 / 24)


class LearnedParticle(AbstractParticle):
    def __init__(
        self,
        net: Module | None = None,
        *args,
        num_rho: int = 0,
        force_mlp: bool = False,
        generator_init_scale: float = 0.1,
        pauli_oversample: float = 2,
        generator_kwargs={},
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.equilibrium_partner = EquilibriumParticle(
            mass=self._mass,
            is_boson=self.is_boson,
            temperature=self.temperature,
            dofs=self.dofs,
            mass0=self.mass0,
            chem_pot=self.chem_pot,
        )
        if not self.is_boson:
            self.pauli_oversample = pauli_oversample

        inner_generator = GammaMixture(**generator_kwargs)
        self.generator = RelativeKineticEnergyGenerator(inner_generator, self.temperature)

        self.num_rho = num_rho
        # kept so reinit_generator_params redraws exactly what __init__ drew
        self.generator_init_scale = generator_init_scale
        self.force_mlp = force_mlp and num_rho == 0  # force_mlp is a num_rho==0 concept
        out_channels = (
            inner_generator.num_params
        )  # corr lives IN the logits (log_norm), no +1 channel
        # the moment channel reads only autodiff moment gradients, so every head qualifies
        self.supports_pins = True
        if num_rho == 0 and not self.force_mlp:
            self.net = _DirectParams(
                inner_generator.num_params,
                generator_init_scale,
            )
            with torch.no_grad():  # zero corr at init
                gp = self.net.generator_params
                delta = float(inner_generator.log_norm(gp)) - math.log(inner_generator.n_dist)
                gp.copy_(inner_generator.shift_log_norm(gp, -delta))
        elif self.force_mlp:
            self.net = net(in_channels=0, out_channels=out_channels)
        else:
            self.net = net(in_channels=num_rho, out_channels=out_channels)

        self._state: ParticleState | None = None

    @property
    def eta_density(self):
        # == full eta for bosons; full eta = eta_bare*norm for fermions
        return None if self._state is None else self._state.eta_bare

    @property
    def norm(self):
        return None if self._state is None else self._state.norm

    def set_logx(self, logx: float):
        super().set_logx(logx)
        self.equilibrium_partner.set_logx(logx)  # so eta_equi tracks x too

    def _split_params(self, params: torch.Tensor):
        # corr is a DERIVED scalar, not a separate channel: corr = log_norm(params) - log(n_dist)
        # (logsumexp of the raw mixture logits minus its zero-init reference). GammaMixture.reweight
        # shifts log_norm by exactly +log Z(b), so corr automatically carries reweight's normalization.
        inner = self.generator.generator
        corr = self.generator.log_norm(params) - math.log(inner.n_dist)
        return params, corr

    @staticmethod
    def _eta_bare(eta_equi: torch.Tensor, eta_log_corr: torch.Tensor, max: float = 20):
        # Fermion: corr != 0 at equilibrium by construction -- the bare distribution reproducing
        # Fermi-Dirac is Maxwell-Boltzmann, whose bare eta differs from the FD eta_equi reference.
        return eta_equi * eta_log_corr.clamp(min=-max, max=max).exp()

    def forward(
        self,
        rho: torch.Tensor,
        y: torch.Tensor,
        mass_T: torch.Tensor,
        eta_equi: torch.Tensor,
    ):
        """Pure per-sample y^2*f for natgrad: rho (num_rho,), y/mass_T/eta_equi scalars -> scalar.

        theta enters only via module params (functional_call substitutes them); net must stay
        per-sample-safe (no BatchNorm / dim-0 reductions); batched = vmap. eta_bare = eta_equi*exp(corr),
        corr derived from the mixture logits (_split_params)."""
        gen_params, eta_log_corr = self._split_params(self.net(rho.unsqueeze(0)).squeeze(0))
        eta_bare = self._eta_bare(eta_equi, eta_log_corr)
        f_bare = self._f_bare(gen_params, mass_T, eta_bare, y)
        f = f_bare if self.is_boson else f_bare / (1 + f_bare)
        if self.g_power == 1:  # byte-identical fast path (no energy factor at all)
            return y**2 * f
        # per-sample E via the vmap-safe _energy(y, mass_T), NOT get_energy/self.mass (whole-batch state,
        # unsafe under vmap's per-sample trace)
        E = self._energy(y, mass_T).clamp(min=self.tiny)
        return (y**2 / E if self.g_power == 0 else y**2 * E) * f

    def _energy(self, y, mass_T):
        # mass_T = m/T, aligned to y like _pad_like: 0-d scalar -> vmap path, 1-D y pairs diagonally
        # (B == len(y)), 2-D y keeps the (B, 1) column.
        if mass_T.ndim:
            mass_T = _pad_like(mass_T.reshape(mass_T.shape[0]), y)
        return self._energy_core(y, mass_T * self.temperature, self.tiny)

    def _log_prob_bare(self, gen_params, y, mass_T):
        return self.generator.log_prob(gen_params, y.clamp(min=self.y_min), mass_T)

    def _f_bare_params(self, log_prob, y, mass_T, eta_bare, max: float = 100):
        # eta_bare must already broadcast with y
        log_C_eta = self._log_C_eta(y.clamp(min=self.y_min), self._energy(y, mass_T))
        return eta_bare * (log_prob + log_C_eta).clamp(max=max).exp()

    def _f_bare(self, gen_params, mass_T, eta_bare, y):
        return self._f_bare_params(self._log_prob_bare(gen_params, y, mass_T), y, mass_T, eta_bare)

    def _fermion_norm(self, gen_params, mass_T, eta_bare):
        # int q = E_p_bare[1/(1+f_bare)]; fermion sampling/density normalization
        def g_func(yq):
            return 1 / (1 + self._f_bare(gen_params, mass_T, eta_bare, yq))

        return self.generator.general_moment(gen_params, g_func, mass_T)

    def natgrad_constants(self, rho: torch.Tensor):
        """theta-independent per-sample constants for forward, detached. eta_equi is the reference
        scale forward rebuilds eta_bare = eta_equi*exp(corr) from."""
        n = rho.shape[0]
        assert self.mass is not None and self.mass.shape[0] in (1, n), (
            "natgrad_constants needs prepare() at one control point (optionally batched over identical "
            "samples, B==Ns, as the ODE stepper does)"
        )
        mass_T = (self.mass / self.temperature).expand(n).detach()
        eta_equi = self.equilibrium_partner.eta_density.expand(n).detach()
        return mass_T, eta_equi

    def fit_quantity(self, rho: torch.Tensor, y: torch.Tensor):
        # batched, autograd-differentiable twin of the per-sample forward
        return torch.func.vmap(self)(rho, y, *self.natgrad_constants(rho))

    @torch.no_grad()
    def apply_eta_log_shift(self, delta: float):
        # shift corr (== log_norm(params) - log(n_dist)) by delta via a uniform logit shift (scales
        # eta_bare by exp(delta), softmax-invariant on the normalized mixture weights -- see
        # GammaMixture.shift_log_norm).
        gp = getattr(self.net, "generator_params", None)
        if gp is not None:  # direct params: shift the raw buffer
            gp[:] = self.generator.shift_log_norm(gp, delta)
            return
        # MLP head: the same uniform logit shift lives in the output bias' logit channels (0::3 of
        # the flat (n_dist, 3) layout), which offsets log_norm by delta at EVERY rho at once.
        out = getattr(self.net, "output_layer", None)
        if out is None or out.bias is None:
            raise NotImplementedError(
                f"corr shift needs net.generator_params or net.output_layer; "
                f"{type(self.net).__name__} has neither"
            )
        out.bias[0::3] += delta

    @torch.no_grad()
    def apply_energy_shift(self, b: float):
        # Cool/heat by the exact exp(-beta*E) reweight (b=beta*T) as a REPARAMETRIZATION of the mixture
        # buffer (generator.reweight), so sample/log_prob/moments stay consistent. b>0 cools.
        # Direct-params net only (needs the raw generator_params buffer).
        gp = getattr(self.net, "generator_params", None)
        if gp is None:
            raise NotImplementedError(
                f"energy reweight reparametrization needs net.generator_params; "
                f"{type(self.net).__name__} lacks it (direct-params net only)"
            )
        gp[:] = self.generator.reweight(gp, b)

    @torch.no_grad()
    def reinit_generator_params(self, sub_seed: int | None = None):
        # redraw the head from scratch, mirroring __init__'s own draw -- in-place so the optimizer's
        # registered Parameter identity survives a mid-experiment retry.
        gp = getattr(self.net, "generator_params", None)
        if gp is None:
            reinit = getattr(self.net, "reinit", None)  # MLP head: redraw every layer
            if reinit is None:
                raise NotImplementedError(
                    f"reinit needs net.generator_params or net.reinit; "
                    f"{type(self.net).__name__} has neither"
                )
            reinit(sub_seed)
            return
        if sub_seed is not None:
            torch.random.manual_seed(sub_seed)
        gp[:] = self.generator_init_scale * torch.randn_like(gp)
        inner = self.generator.generator
        delta = float(self.generator.log_norm(gp)) - math.log(inner.n_dist)
        gp[:] = self.generator.shift_log_norm(gp, -delta)

    @torch.no_grad()
    def energy_reweight_response(
        self, rho: torch.Tensor, y: torch.Tensor, g: torch.Tensor, b: float
    ):
        # predict y^2*f after apply_energy_shift(b) without mutating params (the stepper's fermion
        # energy-pin root-finder). log(f_bare) shifts by exactly -b*z (z=(E-m)/T0); rho is unused,
        # kept for the shared particle-type interface.
        # CONTRACT: g (in) and the return value are always in NUMBER units (y^2*f), independent of
        # self.g_measure -- callers (stepper pins) boundary-convert to number units before calling.
        y = y.reshape(-1)
        g = g.reshape(-1)
        E = self.get_energy(y).reshape(-1)
        z = (E - float(self.mass.reshape(-1)[0])) / self.temperature

        log_ratio = (-b * z).clamp(max=100)
        if self.is_boson:
            f_bare = g / y**2
            return y**2 * f_bare * log_ratio.exp()
        f = (g / y**2).clamp(min=self.tiny, max=1 - 1e-9)
        f_bare_new = (f / (1 - f)) * log_ratio.exp()
        return y**2 * f_bare_new / (1 + f_bare_new)

    @torch.no_grad()
    def _compute_unit_map_params(self, gen_params: torch.Tensor):
        # per-control-point map params from the bare mixture's own moments; detached (sampling-side
        # map only, not part of the differentiable y^2*f fit). Targets the bare mixture, not the
        # 1/(1+f_bare) Pauli-corrected fermion density -- an importance map, so a mismatch is variance not bias.
        gen_params = gen_params.detach()
        inner = self.generator.generator  # GammaMixture
        m1 = inner.power_moment(gen_params, 1).clamp(min=self.tiny)
        if self.unit_map == "scaled_exp":
            return (1.0 / m1,)
        m2 = inner.power_moment(gen_params, 2)
        cv2 = (m2 - m1**2).clamp(min=self.tiny) / m1**2
        k = solve_weibull_k(cv2)
        b = torch.lgamma(1 + 1 / k).exp() / m1
        return (b, k)

    def prepare(self, rho: torch.Tensor):
        self.equilibrium_partner.prepare(rho)
        self.rho = rho
        self.mass = self.get_mass()
        mass_T = self.mass.unsqueeze(-1) / self.temperature  # (B, 1)

        gen_params, eta_log_corr = self._split_params(self.net(rho))
        eta_bare = self._eta_bare(self.equilibrium_partner.eta_density, eta_log_corr)

        if self.unit_map != "exp":
            self._unit_map_params = self._compute_unit_map_params(gen_params)

        if self.is_boson:
            self._state = ParticleState(gen_params, mass_T, eta_bare)
            return

        # fermion: norm for sampling/density diagnostics only (decoupled from the y^2*f loss)
        norm = self._fermion_norm(gen_params, mass_T, eta_bare.unsqueeze(-1))
        self._state = ParticleState(gen_params, mass_T, eta_bare, norm)

    @staticmethod
    def migrate_legacy_generator_params(old: torch.Tensor) -> torch.Tensor:
        """Old direct-params format: a leading eta-correction channel c, then the (3*n_dist,)
        Gamma-mixture buffer. New format has no leading channel (corr is derived, see _split_params);
        migrate by stripping channel 0 and adding its value uniformly to every logit channel (index
        i%3==0 in the (n_dist, 3) layout) -- softmax-invariant, so log_norm (hence corr) shifts by
        exactly c, an exact round-trip."""
        c = float(old[0])
        new = old[1:].clone()
        new[0::3] += c
        return new

    def export_state(self):
        out = {}
        gen = self.generator.generator
        log_weights, conc, rate = gen._unpack_params(self._state.gen_params)
        weights = log_weights.exp()
        for i_rho in range(self.rho.shape[0]):
            entry = {"eta_density": self._state.eta_bare[i_rho].cpu().item()}
            _, idx = torch.sort(-weights[i_rho])
            entry["mixture"] = [
                {
                    "weights": weights[i_rho][idx[i_ev]].cpu().item(),
                    "rate": rate[i_rho][idx[i_ev]].cpu().item(),
                    "conc": conc[i_rho][idx[i_ev]].cpu().item(),
                }
                for i_ev in range(weights.shape[-1])
            ]
            out[f"rho={i_rho}"] = entry
        return out

    @torch.no_grad()
    def export_mixture(self, y: torch.Tensor, meta=None):
        """export_state's array-valued sibling, np.savez-ready (B=1): g_p, its analytic target and
        per-component split on `y`, plus the weight-sorted mixture. `meta` adds provenance fields."""
        assert self.rho.shape[0] == 1, f"export_mixture expects B=1, got B={self.rho.shape[0]}"
        yb = y.reshape(1, -1)
        g_weight = self.g_weight(y)
        g_learned = g_weight * self.get_f(yb).squeeze(0)
        g_components = g_weight.unsqueeze(-1) * self.get_f_components(yb).squeeze(0)
        log_weights, conc, rate = self.generator.generator._unpack_params(self._state.gen_params)
        weights = log_weights.exp().squeeze(0)
        _, idx = torch.sort(-weights)  # descending weight, as export_state orders it
        info = {
            "is_boson": bool(self.is_boson),
            "mass": self.get_mass().mean().item(),
            "m_over_T": self.get_mass().mean().item() / self.temperature,
            "temperature": self.temperature,
            "dofs": self.dofs,
            "chem_pot": float(self.chem_pot),
            "n_dist": int(weights.shape[-1]),
            "g_measure": self.g_measure,
            "g_power": int(self.g_power),
            **(meta or {}),
        }
        return {
            "y": y.detach().cpu().numpy(),
            "z": (y / self.temperature).detach().cpu().numpy(),
            "g_learned": g_learned.detach().cpu().numpy(),
            "g_true": self.equilibrium_g(y).detach().cpu().numpy(),
            "g_components": g_components[:, idx].T.detach().cpu().numpy(),  # (n_dist, len(y))
            "weights": weights[idx].detach().cpu().numpy(),
            "conc": conc.squeeze(0)[idx].detach().cpu().numpy(),
            "rate": rate.squeeze(0)[idx].detach().cpu().numpy(),
            "eta_density": self._state.eta_bare.detach().cpu().numpy(),
            "meta": json.dumps(info),
        }

    def _physical_moment(self, g_func: callable):
        # E_p_bare[g*w] with w = 1/(1+f_bare); converts bare-measure moments to physical-f (w==1 boson).
        # The energy reweight, when applied, lives in gen_params, so the mixture already carries it.
        s = self._state
        if self.is_boson:
            return self.generator.general_moment(s.gen_params, g_func, s.mass_T)

        def g_weighted(y):
            return g_func(y) / (1 + self._get_f_bare(y))

        return self.generator.general_moment(s.gen_params, g_weighted, s.mass_T)

    def _y2_moment(self):
        s = self._state
        if self.is_boson:  # the energy reweight is baked into gen_params -> closed form stays exact
            return self.generator.square_moment(s.gen_params, s.mass_T)
        return self._physical_moment(lambda y: y**2)

    def loop_moment(self, g_func, extra_dims, num_quad=None):
        # E_gen[g] for the NLO loop integral; g_func(y) broadcasts over extra_dims external
        # phase-space axes. Uses the generator proposal (not the physical-f reweight).
        s = self._state
        return self.generator.general_moment(
            s.gen_params, g_func, s.mass_T, num_quad=num_quad, extra_dims=extra_dims
        )

    def get_eta_density(self):
        eta_density_bare = self._get_eta_density_bare()
        if self.is_boson:
            return eta_density_bare
        else:
            return eta_density_bare * self.norm

    def get_energy_density(self):
        mass2_weight = self.mass**2 if self.is_boson else self.norm * self.mass**2
        return 2 * self._get_eta_density_bare() * (mass2_weight + self._y2_moment())

    def get_pressure_density(self):
        return 2 / 3 * self._get_eta_density_bare() * self._y2_moment()

    def get_number_density(self):
        energy_moment = self._physical_moment(lambda y: 2 * self.get_energy(y))
        return self._get_eta_density_bare() * energy_moment

    def get_Fdeg(self):
        def g_func(y):
            return 2 * self.get_energy(y) * (1 + self.sign * self.get_f(y))

        Fdeg_moment = self._physical_moment(g_func)
        number_density = self.get_number_density()
        return Fdeg_moment * self._get_eta_density_bare() / number_density.clamp(min=self.tiny)

    def sample(self, nsamples: int):
        s = self._state
        if self.is_boson:
            samples = self.generator.sample(s.gen_params, s.mass_T, nsamples)
        else:
            # norm = mean Pauli acceptance; a tiny min => degenerate occupancy (f->1) and the
            # fixed-round rejection loop can run dry. Warn before it does.
            accept_floor = 1.0 / (self.pauli_oversample * 200)  # ~ 1/(factor * max_rounds)
            norm_min = None if s.norm is None else float(s.norm.detach().min())
            if norm_min is not None and norm_min < accept_floor:
                self._warn_once(
                    f"Fermion sample() mean acceptance {norm_min:.2e} < {accept_floor:.2e} "
                    "(degenerate occupancy f->1); rejection sampling may exhaust its rounds."
                )

            n_try = int(math.ceil(self.pauli_oversample * nsamples))

            def propose():
                samples_bare = self.generator.sample(s.gen_params, s.mass_T, n_try)
                unweighting_factor = 1 / (1 + self._get_f_bare(samples_bare))
                accept = unweighting_factor > torch.rand_like(unweighting_factor)
                return samples_bare, accept

            samples = _rejection_sample(nsamples, propose)

        samples = samples.detach()
        log_probs = self.get_log_prob(samples)
        return samples, log_probs

    def sampling_energy_norm(self, power: int):
        # boson: exact closed form <E^power> (power=1: m_eff + T*power_moment(1); power=2:
        # m_eff^2 + square_moment). fermion falls through to the generic base-density-ratio fallback.
        if not self.is_boson or power == 0:
            return super().sampling_energy_norm(power)
        s = self._state
        m_eff = (s.mass_T * self.temperature).reshape(-1)
        if power == 1:
            return m_eff + self.temperature * self.generator.generator.power_moment(
                s.gen_params, 1
            ).reshape(-1)
        if power == 2:
            return m_eff**2 + self.generator.square_moment(s.gen_params, s.mass_T)
        raise ValueError(f"sampling_energy_norm supports power in {{0,1,2}}, got {power!r}")

    def sample_outer(self, nsamples: int, power: int | None = None):
        """E^power-tilted outer draw: y ~ q_power propto y^2 E^(power-1) f (power=None -> self.g_power),
        vs sample()'s base q propto y^2 f / E (power=0). Exact for power in {1,2}: q_power = q*E^power/
        <E^power> is a closed Gamma mixture (tilt_energy), so no rejection beyond the fermion Pauli
        step. Returns (y, log_q) like sample()."""
        p = self.g_power if power is None else power
        if p == 0:
            return self.sample(nsamples)
        s = self._state
        inner = self.generator.generator
        lw, conc, rate, _ = self.generator.tilt_energy(s.gen_params, s.mass_T, power=p)

        def _draw(n):
            z = inner._sample(lw, conc, rate, n)
            return self.generator._y_from_kin_T(z, self.generator._align_mass_T(s.mass_T, z))

        if self.is_boson:
            samples = _draw(nsamples)
        else:
            accept_floor = 1.0 / (self.pauli_oversample * 200)
            norm_min = None if s.norm is None else float(s.norm.detach().min())
            if norm_min is not None and norm_min < accept_floor:
                self._warn_once(
                    f"Fermion sample_outer() mean acceptance {norm_min:.2e} < {accept_floor:.2e} "
                    "(degenerate occupancy f->1); rejection sampling may exhaust its rounds."
                )
            n_try = int(math.ceil(self.pauli_oversample * nsamples))

            def propose():
                samples_bare = _draw(n_try)
                unweighting_factor = 1 / (1 + self._get_f_bare(samples_bare))
                accept = unweighting_factor > torch.rand_like(unweighting_factor)
                return samples_bare, accept

            samples = _rejection_sample(nsamples, propose)

        samples = samples.detach()
        return samples, self.outer_log_prob(samples, power=p)

    def stratified_law(self, measure: str) -> StratifiedLaw | None:
        # boson: w==1 (bare mixture IS the law). fermion: same mixture weighted by the Pauli
        # acceptance 1/(1+f_bare); eta_bare rides along in extra_row_tensors since it can vary per row.
        # Direct-params particles share gen_params, and if mass_T/eta_bare are also uniform every row's
        # law is identical -- slice to row 0 (n_rows carries the true count through for the sampler).
        s = self._state
        if s is None:
            return None
        inner = self.generator.generator
        mass_T = s.mass_T.reshape(-1)
        n_rows = mass_T.shape[0]
        gen_params, eta_bare = s.gen_params, s.eta_bare
        if (
            self.num_rho == 0
            and not self.force_mlp
            and all(_rows_identical(t) for t in (mass_T, eta_bare))
        ):
            gen_params, mass_T, eta_bare = gen_params[:1], mass_T[:1], eta_bare[:1]
        temperature = mass_T.new_full(mass_T.shape, float(self.temperature))
        power = G_MEASURE_POWERS.get(measure)
        if power is None:
            raise ValueError(f"unknown stratified measure {measure!r}")
        if power == 0:
            log_weights, conc, rate = inner._unpack_params(gen_params)
        else:
            log_weights, conc, rate, _ = self.generator.tilt_energy(gen_params, mass_T, power=power)
        if self.is_boson:
            return StratifiedLaw(
                log_weights, conc, rate, temperature, mass_T, y_min=self.y_min, n_rows=n_rows
            )

        def weight_fn(z):
            y = self.generator._y_from_kin_T(z, self.generator._align_mass_T(mass_T, z))
            f_bare = self._f_bare(gen_params, mass_T, _pad_like(eta_bare, y), y)
            return 1.0 / (1.0 + f_bare)

        return StratifiedLaw(
            log_weights,
            conc,
            rate,
            temperature,
            mass_T,
            weight_fn=weight_fn,
            y_min=self.y_min,
            extra_row_tensors=(eta_bare,),
            n_rows=n_rows,
        )

    def _state_inputs(self, y: torch.Tensor):
        # prepared (gen_params, mass_T, eta_bare) shaped to broadcast with y
        s = self._state
        return s.gen_params, s.mass_T, _pad_like(s.eta_bare, y)

    def get_log_prob(self, y: torch.Tensor):
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        log_prob = self._log_prob_bare(gen_params, y, mass_T)
        if self.is_boson:
            return log_prob
        f_bare = self._f_bare_params(log_prob, y, mass_T, eta_bare)
        norm = _pad_like(self._state.norm.clamp(min=self.tiny), y)
        return log_prob - torch.log1p(f_bare) - norm.log()

    def get_f(self, y: torch.Tensor):
        # physical occupation: boson f_bare (the energy reweight is already in gen_params -> f_bare),
        # fermion f_bare/(1+f_bare)
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        f_bare = self._f_bare(gen_params, mass_T, eta_bare, y)
        if not self.is_boson:
            return f_bare / (1 + f_bare)
        return f_bare

    def get_f_components(self, y: torch.Tensor):
        """Additive terms of get_f: (..., n_dist), exact since f_bare is linear in the mixture and
        the fermion Pauli factor 1/(1+f_bare) is common to every term."""
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        log_prob = self.generator.log_prob_components(gen_params, y.clamp(min=self.y_min), mass_T)
        f_comp = self._f_bare_params(log_prob, y.unsqueeze(-1), mass_T, eta_bare.unsqueeze(-1))
        if not self.is_boson:
            return f_comp / (1 + f_comp.sum(dim=-1, keepdim=True))
        return f_comp

    def _get_eta_density_bare(self):
        return self._state.eta_bare

    def _get_f_bare(self, y: torch.Tensor):
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        return self._f_bare(gen_params, mass_T, eta_bare, y)


class EquilibriumParticle(AbstractParticle):
    def __init__(
        self,
        *args,
        net: Module | None = None,
        learn_temperature: bool = False,
        learn_chemical_potential: bool = False,
        num_rho: int = 0,
        n_dist: int = 100,
        num_quad: int = 16,
        quadrature: str = "adaptive",
        mT_crit: float = 0.1,
        pauli_oversample: float = 2,
        envelope_oversample: float = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.is_boson:
            assert self.chem_pot <= 0.0, "For chem_pot>=0 the moment series diverges"

        self.num_quad = num_quad
        self.quadrature = quadrature
        self.mT_crit = mT_crit
        # fermion-moment quadrature rule: "laggauss", "hermgauss", or "adaptive" (by mass/T vs
        # mT_crit), resolved ONCE here from construction-time mass/T. A species whose T sweeps across
        # the crossover should set "hermgauss" explicitly. Boson moments are closed-form (Bessel).
        m_over_T = float(torch.as_tensor(self._mass).abs().max()) / float(
            torch.as_tensor(self._temperature).abs().max()
        )
        self._use_hermgauss = bool(
            resolve_use_hermgauss(quadrature, mass_T=m_over_T, mT_crit=mT_crit)
        )
        self.envelope_oversample = envelope_oversample
        self.learn_temperature = True if learn_chemical_potential else learn_temperature
        self.learn_chemical_potential = learn_chemical_potential
        self.learnable = self.learn_temperature or self.learn_chemical_potential
        self.num_rho = num_rho
        self._n_dist = n_dist

        self.register_buffer("_gamma_2_conc", torch.tensor(2.0))
        self.register_buffer("_gamma_2_rate", torch.tensor(1.0))
        self.register_buffer("_gamma_32_conc", torch.tensor(1.5))
        self.register_buffer("_gamma_32_rate", torch.tensor(1.0))

        if self.is_boson:
            k = torch.arange(1, n_dist + 1).double().unsqueeze(0)
            self.register_buffer("k", k)
        else:
            self.pauli_oversample = pauli_oversample

        # A learnable (T, mu) EquilibriumParticle is a cheap LearnedParticle variant: the same natgrad
        # fit surface (forward / natgrad_constants / fit_quantity) drives the optimizer + ODEStepper
        # with only 1-2 trainable params. num_rho==0 -> direct nn.Parameter, init 0 so the boundary
        # starts at (T0, mu~0). supports_pins marks (T, mu) as the moment channel's coordinates --
        # a shared net is driven by its owner, so only an owned net qualifies.
        self.equilibrium_partner = None
        if self.learnable:
            out_channels = 2 if learn_chemical_potential else 1
            if num_rho == 0:
                if isinstance(net, Module):  # share another species' existing T DOF
                    assert net.generator_params.shape[-1] == out_channels, (
                        "shared net's parameter width must match this particle's (T[, mu]) channels"
                    )
                    self.net = net
                else:
                    self.net = _DirectParams(out_channels, init_scale=0.0)
                    self.supports_pins = True
            else:
                assert net is not None, "learnable EquilibriumParticle with num_rho>0 needs a net"
                self.net = net(in_channels=num_rho, out_channels=out_channels)
                self.supports_pins = True
            # fixed (T0, mu0) reference partner (the n_eq reference for the pretrain gates and
            # x-dependence plots). Non-learnable, so its own equilibrium_partner stays None (no recursion).
            self.equilibrium_partner = EquilibriumParticle(
                mass=self._mass,
                is_boson=self.is_boson,
                temperature=self._temperature,
                dofs=self.dofs,
                mass0=self.mass0,
                chem_pot=self.chem_pot,
                n_dist=n_dist,
                num_quad=num_quad,
                quadrature=quadrature,
                mT_crit=mT_crit,
                pauli_oversample=pauli_oversample,
                envelope_oversample=envelope_oversample,
            )

        # state set by prepare()
        self.eta_density = None
        self.number_density = None
        self.energy_density = None
        self.pressure_density = None
        self.Fdeg = None
        self.mix = None
        self.mix_number = None  # k-categorical for the E^1-tilted outer sampler (sample_outer)
        self.mix_energy = None  # k-categorical for the E^2-tilted outer sampler (sample_outer)
        self._temperature_per_rho = None  # used iff learn_temperature
        self._chem_pot_per_rho = None  # used iff learn_chemical_potential

    # Degenerate-fermion regime: deg = (mu-m)/T above which the fixed Laguerre quadrature and the MB
    # rejection sampler start to degrade (empirically ~0.1% moment error by deg~8; escalate + warn).
    _DEGENERATE_DEG = 6.0
    _DEGENERATE_NLAG = 128  # exact to deg~30; cached, under laggauss NUM_MAX (186 for fp64)

    @staticmethod
    def _energy_tilt_terms(mass: torch.Tensor, Tk: torch.Tensor, sigma: torch.Tensor, power: int):
        """Exact E^power tilt of the rejection sampler's Gamma(2,1)/Gamma(3/2,1) zeta-envelope mixture
        (E = mass + Tk*zeta), via binomial expansion into 2*(power+1) Gamma components.

        Returns (concs: list[float], comp_w: Tensor stacked on the last axis); comp_w.sum(-1) is the
        exact E[E^power]_env normalizer, comp_w the unnormalized per-component envelope proposal."""
        terms_w, terms_c = [], []
        for pi_b, c_b in ((1 - sigma, 2.0), (sigma, 1.5)):
            rising = 1.0
            for j in range(power + 1):
                terms_w.append(pi_b * math.comb(power, j) * rising * mass ** (power - j) * Tk**j)
                terms_c.append(c_b + j)
                rising = rising * (c_b + j)
        return terms_c, torch.stack(terms_w, dim=-1).clamp(min=0)

    def _warn_degenerate(self, deg: float, context: str):
        self._warn_once(
            f"Degenerate fermion (mu-m)/T={deg:.1f} > {self._DEGENERATE_DEG}: {context}."
        )

    def _eta_eq_at_mass(self, mass: torch.Tensor):
        # eta_density of the equilibrium at a trial effective mass (T, mu fixed)
        m = mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        chem_pot = self.get_chemical_potential().unsqueeze(-1)
        return self._get_equi_moments(temperature=temperature, chemical_potential=chem_pot, mass=m)[
            0
        ]

    def _solve_thermal_mass(self, max_iters: int = 50, omega: float = 0.5, tol: float = 1e-12):
        """Self-consistent m^2 = m_vac^2 + Pi(eta_eq(m)) by damped fixed-point on the EXACT analytic
        eta_eq(m). A robust contraction (eta_eq varies slowly, the sqrt damps the feedback) -> a few
        iterations, decoupled from the network."""
        m_vac = self.get_mass(neglect_thermal=True)
        mass = m_vac
        for _ in range(max_iters):
            self.eta_density = self._eta_eq_at_mass(mass)  # scratch eta read by _self_energy_func
            update = (
                1 - omega
            ) * mass + omega * self.get_mass()  # get_mass = sqrt(m_vac^2 + Pi(eta))
            converged = (update - mass).abs().max() <= tol * mass.abs().clamp(min=tol).max()
            mass = update
            if converged:
                break
        return mass

    _TRAW_CLAMP = 50.0  # clamp on the log-temperature channel (exp guard)

    def _T_mu_from_params(self, params: torch.Tensor, mass: torch.Tensor):
        """(T, mu) from the net output, shared by prepare() (batched) and forward() (per-sample).
        params[..., 0] is log(T/T0); params[..., 1] (when learning chem pot) is mu/T0 pre-clamp. The
        boson condensate clamp mu = m - softplus(m - mu) keeps mu < mass. Non-learned coordinates fall
        back to the fixed T0 / chem_pot."""
        T = (
            self.temperature
            * params[..., 0].clamp(min=-self._TRAW_CLAMP, max=self._TRAW_CLAMP).exp()
        )
        if self.learn_chemical_potential:
            mu = self.temperature * params[..., 1]
            if self.is_boson:  # require mu < mass to avoid the Bose-Einstein condensate divergence
                mu = mass - F.softplus(mass - mu)
        else:
            mu = self.chem_pot * torch.ones_like(T)
        return T, mu

    def prepare(self, rho: torch.Tensor):
        self.rho = rho
        if (
            self.equilibrium_partner is not None
        ):  # the fixed (T0, mu0) n_eq reference tracks the same x
            self.equilibrium_partner.prepare(rho)
        if self._has_self_energy:
            assert not (self.learn_temperature or self.learn_chemical_potential), (
                "thermal self-energy solve assumes fixed T, mu"
            )
            self.mass = self._solve_thermal_mass()
        else:
            self.mass = self.get_mass(neglect_thermal=True)
        mass = self.mass

        if self.learnable:
            T, mu = self._T_mu_from_params(self.net(rho), mass)
            self._temperature_per_rho = T
            if self.learn_chemical_potential:
                self._chem_pot_per_rho = mu

        mass = mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        chem_pot = self.get_chemical_potential().unsqueeze(-1)

        eta_density, number_density, energy_density, pressure_density, f2_moment = (
            self._get_equi_moments(temperature=temperature, chemical_potential=chem_pot, mass=mass)
        )
        self.eta_density = eta_density
        self.number_density = number_density
        self.energy_density = energy_density
        self.pressure_density = pressure_density
        self.Fdeg = 1 + self.sign * f2_moment / number_density.clamp(min=self.tiny)

        if self.is_boson:
            full_mass = self.mass.unsqueeze(-1)  # = m_eff* (self-consistent) or vacuum mass
            mu_T = chem_pot / temperature
            arg = self.k * full_mass / temperature  # a_k = k*m/T
            # log_weights is the raw (pre-acceptance) k-categorical, built so that after
            # _rejection_sample's k-dependent acceptance the accepted k-marginal is propto eta_k.
            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            log_weights = self.k * mu_T - arg - 2 * self.k.log() + torch.log1p(sqrt_piarg2)
            self.mix = D.Categorical(logits=log_weights, validate_args=False)
            # mix_number: reweight log_weights by the E^1-tilted envelope's mass norm_env = E[E]_env,
            # so the accepted k-marginal under sample_outer's number-tilted draw is propto number_k.
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
            norm_env = full_mass + (temperature / self.k) * (2 - 0.5 * sigma)
            self.mix_number = D.Categorical(
                logits=log_weights + norm_env.clamp(min=self.tiny).log(), validate_args=False
            )
            # mix_energy: same construction one power up (E^2 tilt); norm_env2 = E[E^2]_env via
            # _energy_tilt_terms.
            _, comp_w2 = self._energy_tilt_terms(full_mass, temperature / self.k, sigma, 2)
            norm_env2 = comp_w2.sum(-1)
            self.mix_energy = D.Categorical(
                logits=log_weights + norm_env2.clamp(min=self.tiny).log(), validate_args=False
            )

    def set_logx(self, logx: float):
        super().set_logx(logx)
        if self.equilibrium_partner is not None:
            self.equilibrium_partner.set_logx(logx)  # keep the n_eq reference on the same x-clock

    # --- natural-gradient fit surface (learnable T, mu only; mirrors LearnedParticle) --------------
    def forward(self, rho: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        """Pure per-sample y^2*f for natgrad: rho (num_rho,), y/mass scalars -> scalar. (T, mu) are
        rebuilt from the net here so vmap+grad and the frozen-previous-solution eval see the
        substituted params. Closed-form single-term occupancy."""
        params = self.net(rho.unsqueeze(0)).squeeze(0)
        T, mu = self._T_mu_from_params(params, mass)
        energy = self._energy_core(y, mass, self.tiny)
        arg = (energy - mu) / T
        if self.is_boson:
            f = 1.0 / torch.expm1(arg.clamp(min=self.tiny))
        else:
            f = torch.sigmoid(-arg)  # Fermi-Dirac 1/(exp(arg)+1)
        if self.g_power == 1:  # byte-identical fast path (no energy factor at all)
            return y**2 * f
        E = energy.clamp(min=self.tiny)  # already vmap-safe (built from the per-sample mass arg)
        return (y**2 / E if self.g_power == 0 else y**2 * E) * f

    def natgrad_constants(self, rho: torch.Tensor):
        # theta-independent per-sample constant: the (x-set, network-independent) effective mass.
        n = rho.shape[0]
        assert self.mass is not None and self.mass.shape[0] in (1, n), (
            "natgrad_constants needs prepare() at one control point (optionally batched over identical "
            "samples, B==Ns, as the ODE stepper does)"
        )
        return (self.mass.expand(n).detach(),)

    def fit_quantity(self, rho: torch.Tensor, y: torch.Tensor):
        # batched, autograd-differentiable twin of the per-sample forward
        return torch.func.vmap(self)(rho, y, *self.natgrad_constants(rho))

    @torch.no_grad()
    def apply_eta_log_shift(self, delta: float):
        """Number pin via the chemical-potential channel; delta is the stepper's log-fugacity shift.

        Fermion: closed-form mu -> mu + T*delta. Boson: fugacity-scaling would push mu past the
        condensate, so instead bisect the raw mu channel to scale the number density by exp(delta).
        Both need learn_chemical_potential; shift -> 0 at the fixed point (Picard-path only)."""
        if not self.learn_chemical_potential:
            raise NotImplementedError(
                "EquilibriumParticle number pin needs learn_chemical_potential (a mu channel)"
            )
        gp = self.net.generator_params
        if (
            not self.is_boson
        ):  # exact fugacity shift: mu += T_live*delta, i.e. mu_raw += delta*T_live/T0
            T_live = float(self.get_temperature().reshape(-1)[0])
            gp[1] += delta * T_live / self.temperature
            return
        T = float(self.get_temperature().reshape(-1)[0])
        mass = float(self.mass.reshape(-1)[0])
        n_now = float(self.number_density.reshape(-1)[0])
        if n_now <= self.tiny:
            return
        n_target = n_now * math.exp(delta)
        Tt = torch.tensor([[T]], dtype=gp.dtype, device=gp.device)
        mt = torch.tensor([[mass]], dtype=gp.dtype, device=gp.device)

        def n_of_muraw(mu_raw: float) -> float:  # boson path: apply the condensate clamp mu < mass
            mu = self.temperature * mu_raw
            mu = mass - float(F.softplus(torch.tensor(mass - mu)))
            mut = torch.tensor([[mu]], dtype=gp.dtype, device=gp.device)
            return float(self._get_equi_moments(temperature=Tt, chemical_potential=mut, mass=mt)[1])

        mu_raw = float(gp[1])
        lo, hi = mu_raw, mu_raw
        # bracket the target: n increasing in mu_raw, so walk the appropriate bound out geometrically
        step = 1.0
        if n_of_muraw(mu_raw) < n_target:
            hi = mu_raw + step
            for _ in range(60):
                if n_of_muraw(hi) >= n_target:
                    break
                lo, hi = hi, hi + step
                step *= 2.0
        else:
            lo = mu_raw - step
            for _ in range(60):
                if n_of_muraw(lo) <= n_target:
                    break
                hi, lo = lo, lo - step
                step *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if n_of_muraw(mid) < n_target:
                lo = mid
            else:
                hi = mid
        gp[1] = 0.5 * (lo + hi)

    @torch.no_grad()
    def apply_energy_shift(self, b: float):
        # Energy pin: cool/heat by the exp(-b*E) reweight, realized on the T DOF as T -> T/(1+b)
        # (b>0 cools). The mu channel (number pin) re-fixes n afterward each Picard iter; b -> 0 at the
        # fixed point. Needs learn_temperature (the T channel; always true when learning chem pot).
        if not self.learn_temperature or b <= -1.0:
            return
        self.net.generator_params[0] += -math.log1p(b)

    @torch.no_grad()
    def energy_reweight_response(
        self, rho: torch.Tensor, y: torch.Tensor, g: torch.Tensor, b: float
    ):
        # predict y^2*f AFTER apply_energy_shift(b) (T -> T/(1+b), mu fixed), WITHOUT mutating params.
        # Fermion FD occupancy is a pure logit scaling: logit(f) -> (1+b)*logit(f); boson never reaches
        # this predictor (uses the closed-form exp(-b*z) path instead).
        # CONTRACT: g (in) and the return value are always in NUMBER units (y^2*f).
        if self.is_boson:
            raise NotImplementedError(
                "boson energy pin uses the closed-form exp(-b*z) path, not energy_reweight_response"
            )
        y = y.reshape(-1)
        g = g.reshape(-1)
        f = (g / y**2).clamp(min=self.tiny, max=1 - 1e-9)
        logit_f = f.log() - torch.log1p(-f)
        return y**2 * torch.sigmoid((1 + b) * logit_f)

    def _get_equi_moments(self, temperature, chemical_potential, mass):
        mass_T = mass / temperature
        mu_T = chemical_potential / temperature

        if self.is_boson:
            arg = self.k * mass_T
            common = self.dofs * torch.exp(self.k * mu_T) / (2 * math.pi**2)

            zk1 = bessel_zk1(arg)
            z2k2 = bessel_z2k2(arg)

            eta_density = temperature**2 * common / (2 * self.k**2) * zk1
            number_density = temperature**3 * common / self.k**3 * z2k2
            pressure_density = temperature**4 * common / self.k**4 * z2k2
            eta_density = eta_density.sum(dim=-1, keepdim=True)
            f2_moment = (number_density * (self.k - 1)).sum(dim=-1, keepdim=True)
            number_density = number_density.sum(dim=-1, keepdim=True)
            pressure_density = pressure_density.sum(dim=-1, keepdim=True)
        else:
            # Degenerate fermion (deg = (mu-m)/T large): the Fermi surface sits at zeta~deg, off the
            # Laguerre nodes' exp(-zeta) support -> escalate node count (16 loses ~0.1% by deg~8; 128
            # exact to deg~30). No node count fixes the exp(deg) overflow past deg~709.
            n_lag = self.num_quad
            deg = float((mu_T - mass_T).max())
            if deg > self._DEGENERATE_DEG:
                n_lag = max(self.num_quad, self._DEGENERATE_NLAG)
                self._warn_degenerate(
                    deg, "moment quadrature escalated; may overflow past (mu-m)/T~700"
                )
            lg_nodes, lg_weights = get_nodes_weights(
                n_lag, dtype=mass_T.dtype, device=mass_T.device, use_hermgauss=self._use_hermgauss
            )
            zeta = lg_nodes.unsqueeze(0)
            lg_weights = lg_weights.unsqueeze(0)

            sqrt = (zeta * (zeta + 2 * mass_T)).sqrt()
            pauli = torch.sigmoid(zeta + mass_T - mu_T)
            common = self.dofs / (2 * math.pi**2) * torch.exp(mu_T - mass_T)

            eta_density = (lg_weights * sqrt * pauli).sum(dim=-1, keepdim=True)
            eta_density *= common * temperature**2 / 2
            number_density = (lg_weights * (zeta + mass_T) * sqrt * pauli).sum(dim=-1, keepdim=True)
            number_density *= common * temperature**3
            pressure_density = (lg_weights * sqrt * zeta * (zeta + 2 * mass_T) * pauli).sum(
                dim=-1, keepdim=True
            )
            pressure_density *= common * temperature**4 / 3
            f2_moment = (lg_weights * (zeta + mass_T) * sqrt * pauli**2 * torch.exp(-zeta)).sum(
                dim=-1, keepdim=True
            )
            f2_moment *= common * torch.exp(mu_T - mass_T) * temperature**3
        energy_density = 3 * pressure_density + 2 * mass**2 * eta_density

        eta_density = eta_density.squeeze(-1)
        number_density = number_density.squeeze(-1)
        energy_density = energy_density.squeeze(-1)
        pressure_density = pressure_density.squeeze(-1)
        f2_moment = f2_moment.squeeze(-1)
        return eta_density, number_density, energy_density, pressure_density, f2_moment

    def get_temperature(self):
        if self.learn_temperature:
            return self._temperature_per_rho
        return self.temperature * self.rho.new_ones(self.rho.shape[0])

    def get_chemical_potential(self):
        if self.learn_chemical_potential:
            return self._chem_pot_per_rho
        return self.chem_pot * self.rho.new_ones(self.rho.shape[0])

    def get_eta_density(self):
        return self.eta_density

    def get_number_density(self):
        return self.number_density

    def get_energy_density(self):
        return self.energy_density

    def get_pressure_density(self):
        return self.pressure_density

    def get_Fdeg(self):
        return self.Fdeg

    def sample(self, nsamples: int):
        mass = self.get_mass().unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature

        if (
            not self.is_boson
        ):  # MB envelope acceptance collapses ~exp(-(mu-m)/T) in the degenerate regime
            deg = float((mu_T - mass_T).max())
            if deg > self._DEGENERATE_DEG:
                self._warn_degenerate(
                    deg, "MB rejection sampler acceptance ~exp(-deg), may exhaust rounds"
                )

        batchsize = self.rho.shape[0]
        device = self.rho.device
        dtype = self.rho.dtype

        gamma_2 = D.Gamma(self._gamma_2_conc, self._gamma_2_rate, validate_args=False)
        gamma_32 = D.Gamma(self._gamma_32_conc, self._gamma_32_rate, validate_args=False)

        def propose():
            n_try = self.envelope_oversample * nsamples
            n_try = n_try * self.pauli_oversample if not self.is_boson else n_try
            n_try = int(math.ceil(n_try))

            if self.is_boson:
                k_idx = self.mix.sample((n_try,)).transpose(0, 1)
                k_val = (k_idx + 1).to(dtype=dtype)
            else:
                k_val = torch.ones(batchsize, n_try, device=device, dtype=dtype)
            arg = k_val * mass_T

            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
            use_32 = torch.rand(batchsize, n_try, device=device) < sigma
            zeta = torch.where(
                use_32,
                gamma_32.sample((batchsize, n_try)),
                gamma_2.sample((batchsize, n_try)),
            )

            # envelope rejection for both; extra Pauli step for fermions
            zeta, arg = zeta.clamp(min=self.eps), arg.clamp(min=self.eps)
            A = (zeta + 2 * arg).sqrt() / (zeta.sqrt() + (2 * arg).sqrt())
            accept = torch.rand_like(A) < A
            if not self.is_boson:
                pauli = torch.sigmoid(zeta + mass_T - mu_T)
                accept = accept & (torch.rand_like(pauli) < pauli)

            kin_T = zeta / k_val
            y = temperature * (kin_T * (kin_T + 2 * mass_T)).sqrt()
            return y, accept

        samples = _rejection_sample(nsamples, propose)
        samples = samples.detach()
        log_probs = self.get_log_prob(samples)
        return samples, log_probs

    def sample_outer(self, nsamples: int, power: int | None = None):
        """E^power-tilted outer draw: y ~ q_power propto y^2 E^(power-1) f (power=None -> self.g_power),
        vs sample()'s base q propto y^2 f / E (power=0). Acceptance A and the Pauli step are UNCHANGED
        by the tilt; only the k-categorical (self.mix_number/mix_energy) and the zeta envelope
        (_energy_tilt_terms) change. Returns (y, log_q)."""
        p = self.g_power if power is None else power
        if p == 0:
            return self.sample(nsamples)
        mass = self.get_mass().unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature

        if not self.is_boson:
            deg = float((mu_T - mass_T).max())
            if deg > self._DEGENERATE_DEG:
                self._warn_degenerate(
                    deg, "MB rejection sampler acceptance ~exp(-deg), may exhaust rounds"
                )

        batchsize = self.rho.shape[0]
        device = self.rho.device
        dtype = self.rho.dtype
        mix = {1: self.mix_number, 2: self.mix_energy}.get(p) if self.is_boson else None

        def propose():
            n_try = self.envelope_oversample * nsamples
            n_try = n_try * self.pauli_oversample if not self.is_boson else n_try
            n_try = int(math.ceil(n_try))

            if self.is_boson:
                k_idx = mix.sample((n_try,)).transpose(0, 1)
                k_val = (k_idx + 1).to(dtype=dtype)
            else:
                k_val = torch.ones(batchsize, n_try, device=device, dtype=dtype)
            arg = k_val * mass_T

            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)  # Gamma(3/2) share of the untilted envelope
            Tk = temperature / k_val
            concs_list, comp_w = self._energy_tilt_terms(mass, Tk, sigma, p)
            comp = D.Categorical(probs=comp_w, validate_args=False).sample()  # (batch, n_try)
            concs_t = mass.new_tensor(concs_list)
            zeta = torch._standard_gamma(concs_t[comp])  # rate 1

            zeta, arg = zeta.clamp(min=self.eps), arg.clamp(min=self.eps)
            A = (zeta + 2 * arg).sqrt() / (zeta.sqrt() + (2 * arg).sqrt())  # unchanged by the tilt
            accept = torch.rand_like(A) < A
            if not self.is_boson:
                pauli = torch.sigmoid(zeta + mass_T - mu_T)
                accept = accept & (torch.rand_like(pauli) < pauli)

            kin_T = zeta / k_val
            y = temperature * (kin_T * (kin_T + 2 * mass_T)).sqrt()
            return y, accept

        samples = _rejection_sample(nsamples, propose).detach()
        return samples, self.outer_log_prob(samples, power=p)

    def stratified_law(self, measure: str) -> StratifiedLaw | None:
        # Every equilibrium law is, in z=kin/T space, a per-k envelope Gamma mixture times a shared
        # acceptance weight A(z) (k-independent once written in z=zeta/k). Fermion adds the Pauli
        # factor sigmoid(z+a-mu_T). Massless boson: A==1 -> w=None (exact closed form). Direct (T, mu)
        # particles share one law across every row -- slice to row 0 (n_rows carries the true count).
        if self.rho is None:
            return None
        mass = self.get_mass().unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature
        n_rows = mass.shape[0]
        Ns = n_rows
        if self.num_rho == 0:  # direct (T, mu) params -> every row shares them
            mass, temperature, mass_T, mu_T, Ns = mass[:1], temperature[:1], mass_T[:1], mu_T[:1], 1

        power = G_MEASURE_POWERS.get(measure)
        if power is None:
            raise ValueError(f"unknown stratified measure {measure!r}")

        if self.is_boson:
            k_vec = self.k.expand(Ns, -1)  # (Ns, n_dist)
            arg = k_vec * mass_T
            log_pi = {0: self.mix, 1: self.mix_number, 2: self.mix_energy}[power].logits
            if Ns == 1:
                log_pi = log_pi[:1]
        else:
            k_vec = mass.new_ones(Ns, 1)
            arg = mass_T
            log_pi = torch.zeros_like(k_vec)  # trivial (single, k==1) marginal

        sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
        sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
        n_k = k_vec.shape[-1]

        if power == 0:
            log_p = torch.stack([torch.log1p(-sigma), sigma.clamp(min=self.tiny).log()], dim=-1)
            concs = mass.new_tensor([2.0, 1.5])
        else:
            Tk = temperature / k_vec
            concs_list, comp_w = self._energy_tilt_terms(mass, Tk, sigma, power)
            # (Ns, n_k, 2*(power+1)) -- matches sample_outer's comp_w construction
            norm_k = comp_w.sum(-1).clamp(min=self.tiny)
            log_p = (comp_w / norm_k.unsqueeze(-1)).clamp(min=self.tiny).log()
            concs = mass.new_tensor(concs_list)
        n_c = concs.shape[0]
        log_weights = (log_pi.unsqueeze(-1) + log_p).reshape(Ns, -1)
        conc = concs.view(1, 1, n_c).expand(Ns, n_k, n_c).reshape(Ns, -1)
        rate = k_vec.unsqueeze(-1).expand(Ns, n_k, n_c).reshape(Ns, -1)

        a_row, mu_T_row, temperature_row = (
            mass_T.reshape(-1),
            mu_T.reshape(-1),
            temperature.reshape(-1),
        )
        massless = bool(
            (a_row.abs() < 1e-20).all()
        )  # get_mass floors an exact 0 to ~1e-31, not 0.0

        weight_fn = None
        if not massless and self.is_boson:

            def weight_fn(z):
                a = _pad_like(a_row, z)
                return (z + 2 * a).sqrt() / (z.sqrt() + (2 * a).sqrt())
        elif not self.is_boson:

            def weight_fn(z):
                mu = _pad_like(mu_T_row, z)
                if massless:
                    return torch.sigmoid(z - mu)
                a = _pad_like(a_row, z)
                A = (z + 2 * a).sqrt() / (z.sqrt() + (2 * a).sqrt())
                return A * torch.sigmoid(z + a - mu)

        return StratifiedLaw(
            log_weights,
            conc,
            rate,
            temperature_row,
            a_row,
            weight_fn=weight_fn,
            y_min=self.y_min,
            n_rows=n_rows,
        )

    def get_log_prob(self, y: torch.Tensor):
        y = y.clamp(min=self.y_min)
        f = self.get_f(y)
        eta_density = _pad_like(self.eta_density, y)
        log_C_eta = self.get_log_C_eta(y)
        return f.clamp(min=self.tiny).log() - log_C_eta - eta_density.clamp(min=self.tiny).log()

    def get_f(self, y: torch.Tensor):
        energy = self.get_energy(y)
        temperature = _pad_like(self.get_temperature(), y)
        chem_pot = _pad_like(self.get_chemical_potential(), y)
        arg = (energy - chem_pot) / temperature
        if self.is_boson:
            k = self.k.reshape(1, self.k.shape[-1], *([1] * (arg.ndim - 1)))
            terms = torch.exp(-k * arg.unsqueeze(1))
            f = terms.sum(dim=1)
        else:
            f = torch.sigmoid(-arg)  # Fermi-Dirac 1/(exp(arg)+1)
        return f
