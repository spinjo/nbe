import json
import math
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
    standard_gamma,
    z_from_unit,
    z_to_unit,
)
from beans.quadrature import get_nodes_weights, resolve_use_hermgauss
from beans.stratified import StratifiedLaw

# THE TILT (canonical statement; the rest of the tree points here).
#
#     g_p(y) = y^2 * E(y)^(p-1) * f(y) = g_0(y) * E(y)^p,   g_0 = y^2*f/E (y-integral 2*eta)
#
# g_measure names the measure the run fits and samples in, g_power is its exponent p. One p drives the
# fitted quantity (fit_quantity/g_weight), the outer sampling density (q_p propto g_p, so the fitted
# moment's IS estimate has zero variance), the collision step term, and the E^(1-p) untilt back to
# physical units at the pin/telemetry boundary (to_number_units). Physics is p-invariant.
G_MEASURE_POWERS = {"eta": 0, "number": 1, "energy": 2}


def tilt_weight(y2: torch.Tensor, E: torch.Tensor, p: int) -> torch.Tensor:
    # the tilted eta weight y^2*E^(p-1); callers clamp E. p == 1 never touches E
    if p == 1:
        return y2
    return y2 / E if p == 0 else y2 * E


def _pad_like(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # (B,) -> (B, 1, ..., 1) to broadcast against ref's trailing axes
    return t.reshape(t.shape[0], *([1] * (ref.ndim - 1)))


def rows_identical(t: torch.Tensor) -> bool:
    """True iff every row of t is the same. stride(0)==0 (an expand()-view of one shared row -- the
    direct-params march case) proves it from tensor metadata with no GPU sync; only a genuinely
    materialized multi-row tensor falls through to the syncing torch.equal check."""
    if t.shape[0] == 1 or t.stride(0) == 0:
        return True
    return bool(torch.equal(t, t[:1].expand_as(t)))


@dataclass(frozen=True)
class ParticleState:
    """Prepared per-control-point state of a LearnedParticle, batched (B, ...)."""

    gen_params: torch.Tensor  # (B, GammaMixture.num_params) mixture params
    mass_T: torch.Tensor  # (B, 1) effective mass / temperature
    eta_bare: torch.Tensor  # (B,) eta_equi*exp(corr); full eta = eta_bare*norm
    norm: torch.Tensor | None = None  # (B,) fermion Pauli normalization; None for bosons
    # the "adaptive" quadrature policy, resolved once per prepare(): it only moves with mass_T, and
    # per general_moment call it costs a device sync worth up to +90% of a fermion moment cycle
    use_hermgauss: object = None


class _DirectParams(Module):
    """One (out,) Parameter broadcast over the condition batch; forward has no condition dependence."""

    def __init__(self, num_params: int, init_scale: float):
        super().__init__()
        assert num_params > 0, "num_params must be positive"
        self.generator_params = Parameter(init_scale * torch.randn(num_params))

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.generator_params.expand(condition.shape[0], -1)


class DegenerateProposalError(RuntimeError):
    """Rejection sampling ran dry (NaN/degenerate proposal params, ~0 acceptance). Its own type so the
    march can stop gracefully (MARCH INCOMPLETE) instead of crashing on it."""


def _rejection_sample(nsamples, propose, max_rounds=200):
    samples, accept = propose()
    batchsize = samples.shape[0]
    device, dtype = samples.device, samples.dtype
    result = torch.empty(
        batchsize, nsamples + 1, device=device, dtype=dtype
    )  # index nsamples = trash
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
        short = int((counts < nsamples).sum())
        raise DegenerateProposalError(
            f"{short}/{batchsize} rows short of {nsamples} samples after {max_rounds} rounds: "
            "acceptance probability is ~0 (NaN or degenerate proposal params)."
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
        self.g_measure = g_measure  # validated by the setter; g_power derives from it

        # True on species whose (n, <E>) the pin channel constrains to the target's; set by the
        # learnable subclasses. A reference partner, or a species whose fit target IS a moment, stays
        # False (pinning that would be circular).
        self.supports_pins = False
        # False on a species whose moments are NOT a physical energy/number content of the bath (a
        # signed off-diagonal of a coupled matrix state: rho_total is the TRACE). Bath.get_hubble
        # and the experiment-level conservation sums filter on it.
        self.in_energy_budget = True

        finfo = torch.finfo(torch.get_default_dtype())
        self.eps = finfo.eps
        self.tiny = finfo.tiny**0.2  # stay away from overflow
        self.y_min = self.eps

        # per-control-point scale of the z <-> unit-cube map (generator.z_to_unit); the learned
        # species refit it each prepare(), keeping the cube coordinate uniform as the march cools
        self.unit_map_scale = torch.ones(1)

        self._self_energy_func = lambda: 0.0
        self._has_self_energy = False  # True once a non-trivial self-energy is set
        # True to source the self-energy's occupation from the equilibrium partner instead of the
        # learned state (the pretrain fixed point); the experiment flips it for the march
        self.use_equilibrium_self_energy = False
        self._logx = 0.0  # log freeze-out clock (logx=0 <-> x=1)
        self.equilibrium_partner = None  # non-learned reference; None = be your own reference
        self.generator = None  # y-proposal; None on species carrying no mixture
        self.condition = None  # set by prepare()
        self.mass = None  # set by prepare(); theta-independent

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

    def reinit_generator_params(self, sub_seed: int | None = None):
        # bad-seed rescue for the pretrain-gate retry (pretrain.reinit_on_retry); only a learned
        # mixture head can redraw, and the caller reads this raise as "nothing to redraw"
        raise NotImplementedError(f"{type(self).__name__} has no re-initializable generator")

    @property
    def logx(self):
        # the freeze-out clock this particle is prepared at (logx=0 <-> x=1)
        return self._logx

    def get_temperature(self):
        return self.temperature * self.condition.new_ones(self.condition.shape[0])

    def get_chemical_potential(self):
        return self.chem_pot * self.condition.new_ones(self.condition.shape[0])

    def set_self_energy_func(self, func):
        # func() returns the thermal self-energy Pi (units mass^2)
        self._self_energy_func = func
        self._has_self_energy = True

    def set_logx(self, logx: float):
        # set before prepare() (mass flows into the ParticleState cache)
        self._logx = float(logx)

    def get_mass(self, neglect_thermal=False):
        x = math.exp(self._logx) * self.condition.new_ones(self.condition.shape[0])
        vacuum_mass = x * self._mass / self.mass0
        # m_eff^2 = m_vac^2 + Pi (linear self-energy)
        self_energy = 0.0 if neglect_thermal else self._self_energy_func()
        effective_mass = (vacuum_mass**2 + self_energy).clamp(min=self.tiny).sqrt()
        return effective_mass

    @property
    def g_measure(self) -> str:
        return self._g_measure

    @g_measure.setter
    def g_measure(self, value: str):
        # restamped onto every marched species by BaseExperiment.stamp_g_measure
        assert value in G_MEASURE_POWERS, (
            f"g_measure must be one of {tuple(G_MEASURE_POWERS)}, got {value!r}"
        )
        self._g_measure = value

    @property
    def g_power(self) -> int:
        # p in {0, 1, 2}; derived, so g_measure and g_power can never disagree
        return G_MEASURE_POWERS[self._g_measure]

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
        # y^2*E^(p-1), theta-independent, turning f into g_p. p == 1 short-circuits so E is never
        # built: get_energy pads self.mass per row and cannot broadcast against a flattened y.
        if self.g_power == 1:
            return y**2
        return tilt_weight(y**2, self.get_energy(y).clamp(min=self.tiny), self.g_power)

    def to_number_units(self, y: torch.Tensor, g: torch.Tensor):
        # untilt g_p to NUMBER units (g_p*E^(1-p)), so sum(g/q) == n and sum(E*g/q) == e hold at any p
        # -- the number pin must pin the PHYSICAL n. p == 1 is an exact no-op.
        if self.g_power == 1:
            return g
        E = self.get_energy(y.reshape(-1)).reshape(-1).clamp(min=self.eps)
        return g * E ** (1 - self.g_power)

    def equilibrium_g(self, y: torch.Tensor):
        # the g-weighted equilibrium in the tilted measure -- the pretrain/validation target
        return self.g_weight(y) * self._equilibrium_f(y)

    def live_g(self, y: torch.Tensor):
        # equilibrium_g's LIVE counterpart on a 1-D y grid, so the residual live_g - equilibrium_g is
        # one measure's g_p at any p (a bare y^2 makes that meter nonsense under eta/energy)
        return self.g_weight(y) * self.get_f(y.unsqueeze(0)).squeeze(0)

    def tilt_norm(self, power: int):
        # <E^power> under the base density q_0 propto y^2 f / E. Only power in {1, 2} reaches here;
        # generic fallback, LearnedParticle overrides for exactness.
        eta = self.get_eta_density().reshape(-1).clamp(min=self.tiny)
        density = self.get_number_density() if power == 1 else self.get_energy_density()
        return density.reshape(-1) / (2 * eta)

    def outer_log_prob(self, y: torch.Tensor):
        # log density of the tilted outer sampler q_p propto g_p, i.e. get_log_prob times E^p/<E^p>.
        # CONTRACT: a subclass overriding sample()/get_log_prob() must override sample_outer()/
        # outer_log_prob()/stratified_law() together, else the draw and density surfaces disagree.
        p = self.g_power
        if p == 0:
            return self.get_log_prob(y)
        mE = _pad_like(self.tilt_norm(p), y).clamp(min=self.tiny)
        return self.get_log_prob(y) + p * self.get_energy(y).clamp(min=self.y_min).log() - mE.log()

    def sample_outer(self, nsamples: int):
        # draw companion of outer_log_prob. Only p == 0 is generic (it IS sample()); falling back to
        # sample() at p != 0 would pair an untilted draw with outer_log_prob's tilted density.
        if self.g_power == 0:
            return self.sample(nsamples)
        raise NotImplementedError(
            f"{type(self).__name__} has no tilted outer sampler for g_measure={self.g_measure!r}"
        )

    def stratified_law(self) -> StratifiedLaw | None:
        # q(z) = M(z)*w(z)/Z in kin/T space for stratified.sample_stratified, in the particle's own
        # tilted measure; None -> not stratifiable, iid fallback. Same override contract as above.
        return None

    def sample_partner(self, nsamples: int):
        # physical-momentum draw for a free incoming COLLISION leg (bath.sample_phase_space); split
        # from sample() so a species fitting at moment level with dummy y still supplies real momenta
        return self.sample(nsamples)

    def partner_log_prob(self, y: torch.Tensor):
        # density companion of sample_partner (same split contract)
        return self.get_log_prob(y)

    # The four hooks below (plus in_energy_budget) exist for a SIGNED matrix-component species; every
    # default is the pre-hook behaviour bit-for-bit. They stay for parked/signed_particle.py.

    def weight_quantity(self, g: torch.Tensor, y: torch.Tensor):
        # POSITIVE quantity the Fisher-Rao weight w = 1/(q*.) is built from; a SIGNED g returns its
        # envelope instead, keeping every w = 1/(q*g) consumer positive-definite
        return g

    def limits_step(self) -> bool:
        # whether this species' local error may REJECT a step. False for a species quasi-statically
        # slaved to another: its motion is an adiabatic projection, does not shrink with dt, and
        # would veto every step. The species it is slaved to still gates dt.
        return True

    def number_floor(self) -> float:
        # positive floor for the RELATIVE abundance meters; 0 -> plain |n|. A signed species whose n
        # crosses zero returns its envelope abundance, else |dn|/|n| diverges.
        return 0.0

    def energy_floor(self) -> float:
        # number_floor's energy twin (telemetry-only)
        return 0.0

    def _z_to_unit(self, z: torch.Tensor):
        return z_to_unit(z, _pad_like(self.unit_map_scale, z))

    def _z_from_unit(self, u: torch.Tensor):
        return z_from_unit(u, _pad_like(self.unit_map_scale, u))

    def map_to_unit(self, y: torch.Tensor):
        # momentum y -> unit-cube coordinate u (MadNIS flow base), with log|du/dy|. z = kin/T,
        # kin = y^2/(E+m). T is the LIVE per-row temperature: for a learned-T species the static
        # config value drifts tens of percent along the march, scaling the flow's base coordinate.
        y = y.clamp(min=self.y_min)
        mass = _pad_like(self.mass, y)
        temperature = _pad_like(self.get_temperature(), y)
        energy = self._energy_core(y, mass, self.tiny)
        z = y**2 / (energy + mass) / temperature
        u, log_ddz = self._z_to_unit(z)
        return u, log_ddz + y.log() - energy.log() - temperature.log()

    def map_from_unit(self, u: torch.Tensor):
        # inverse of map_to_unit: u -> y, with log|dy/du| = -log|du/dy| evaluated at y(u).
        z, log_dz_du = self._z_from_unit(u)
        mass = _pad_like(self.mass, u)
        temperature = _pad_like(self.get_temperature(), u)
        kin = temperature * z
        y = (kin * (kin + 2 * mass)).clamp(min=self.tiny).sqrt()
        energy = self._energy_core(y, mass, self.tiny)
        log_det_du = log_dz_du + energy.log() + temperature.log() - y.clamp(min=self.y_min).log()
        return y, log_det_du

    def _equilibrium_f(self, y: torch.Tensor):
        # exact closed-form equilibrium occupancy at the fixed (T0, mu) boundary; the
        # pretrain/validation target, independent of learned params
        energy = self.get_energy(y)
        return 1.0 / (((energy - self.chem_pot) / self.temperature).exp() - self.sign)

    def equilibrium_density(self, y: torch.Tensor, exact_eta: bool = False):
        # exact closed-form density (Bose k-series too inaccurate at small y/T)
        energy = self.get_energy(y)
        eta_true = _pad_like(self._equilibrium_eta(exact_eta), y)
        return self.dofs * y**2 / (4 * math.pi**2 * energy * eta_true) * self._equilibrium_f(y)

    def _equilibrium_eta(self, exact_eta: bool = False):
        # default: partner's live eta_density (own, without a partner). exact_eta swaps the analytic
        # dofs*T^2/24 for the massless boson, whose Bose k-series sits ~0.6% low at n_dist=100.
        eta = (self.equilibrium_partner or self).eta_density
        if not exact_eta or not self.is_boson or self._mass != 0 or self.chem_pot != 0:
            return eta
        return eta.new_full(eta.shape, self.dofs * self.temperature**2 / 24)


class LearnedParticle(AbstractParticle):
    def __init__(
        self,
        net: Module | None = None,
        *args,
        condition_dim: int = 0,
        force_mlp: bool = False,
        generator_init_scale: float = 0.1,
        pauli_oversample: float = 2,
        generator_kwargs=None,
        partner_kwargs=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # partner_kwargs reaches the reference partner's own quadrature knobs (n_dist, num_quad, ...);
        # generator_kwargs goes to the GammaMixture below and never here
        self.equilibrium_partner = EquilibriumParticle(
            mass=self._mass,
            is_boson=self.is_boson,
            temperature=self.temperature,
            dofs=self.dofs,
            mass0=self.mass0,
            chem_pot=self.chem_pot,
            **(partner_kwargs or {}),
        )
        if not self.is_boson:
            self.pauli_oversample = pauli_oversample

        inner_generator = GammaMixture(**(generator_kwargs or {}))
        self.generator = RelativeKineticEnergyGenerator(inner_generator, self.temperature)
        self.condition_dim = condition_dim
        self.generator_init_scale = generator_init_scale  # so reinit redraws what __init__ drew
        self.force_mlp = force_mlp and condition_dim == 0  # force_mlp is a condition_dim==0 concept
        self.supports_pins = True  # the pin channel reads autodiff moment gradients, any head works

        if condition_dim == 0 and not self.force_mlp:
            self.net = _DirectParams(inner_generator.num_params, generator_init_scale)
            self._zero_corr(self.net.generator_params)
        else:  # corr lives IN the logits (log_norm), so the head needs no extra channel
            in_channels = 0 if self.force_mlp else condition_dim
            self.net = net(in_channels=in_channels, out_channels=inner_generator.num_params)

        self._state: ParticleState | None = None

    @property
    def eta_density(self):
        # CAUTION: the BARE eta. A fermion's full eta is eta_bare*norm, which get_eta_density()
        # returns; EquilibriumParticle's same-named attribute is already the FULL eta.
        return None if self._state is None else self._state.eta_bare

    @property
    def norm(self):
        return None if self._state is None else self._state.norm

    def set_logx(self, logx: float):
        super().set_logx(logx)
        self.equilibrium_partner.set_logx(logx)  # so eta_equi tracks x too

    def _params_and_corr(self, params: torch.Tensor):
        # corr is DERIVED, not a channel: corr = log_norm(params) - log(n_dist), so any uniform logit
        # shift of the raw params carries straight into corr
        inner = self.generator.generator
        return params, inner.log_norm(params) - math.log(inner.n_dist)

    @staticmethod
    def _eta_bare(eta_equi: torch.Tensor, eta_log_corr: torch.Tensor, max: float = 20):
        # fermion: corr != 0 at equilibrium by construction -- the bare distribution reproducing
        # Fermi-Dirac is Maxwell-Boltzmann, whose bare eta differs from the FD eta_equi reference
        return eta_equi * eta_log_corr.clamp(min=-max, max=max).exp()

    def forward(
        self,
        condition: torch.Tensor,
        y: torch.Tensor,
        mass_T: torch.Tensor,
        eta_equi: torch.Tensor,
    ):
        """Pure per-sample y^2*f for natgrad: condition (condition_dim,), y/mass_T/eta_equi scalars.

        theta enters only via module params (functional_call substitutes them); net must stay
        per-sample-safe (no BatchNorm / dim-0 reductions); batched = vmap."""
        gen_params, eta_log_corr = self._params_and_corr(
            self.net(condition.unsqueeze(0)).squeeze(0)
        )
        eta_bare = self._eta_bare(eta_equi, eta_log_corr)
        f_bare = self._f_bare(gen_params, mass_T, eta_bare, y)
        f = f_bare if self.is_boson else f_bare / (1 + f_bare)
        if self.g_power == 1:  # untilted-weight fast path: no energy factor is built at all
            return y**2 * f
        # per-sample E via the vmap-safe _energy, NOT get_energy/self.mass (whole-batch state)
        E = self._energy(y, mass_T).clamp(min=self.tiny)
        return tilt_weight(y**2, E, self.g_power) * f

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

    def _fermion_norm(self, gen_params, mass_T, eta_bare, use_hermgauss):
        # int q = E_p_bare[1/(1+f_bare)]; fermion sampling/density normalization
        def g_func(yq):
            return 1 / (1 + self._f_bare(gen_params, mass_T, eta_bare, yq))

        return self.generator.general_moment(
            gen_params, g_func, mass_T, use_hermgauss=use_hermgauss
        )

    def natgrad_constants(self, condition: torch.Tensor):
        # theta-independent per-sample constants for forward, detached; eta_equi is the reference
        # scale forward rebuilds eta_bare = eta_equi*exp(corr) from
        n = condition.shape[0]
        assert self.mass is not None and self.mass.shape[0] in (1, n), (
            "natgrad_constants needs prepare() at one control point (optionally batched over identical "
            "samples, B==Ns, as the ODE stepper does)"
        )
        mass_T = (self.mass / self.temperature).expand(n).detach()
        eta_equi = self.equilibrium_partner.eta_density.expand(n).detach()
        return mass_T, eta_equi

    def fit_quantity(self, condition: torch.Tensor, y: torch.Tensor):
        # batched, autograd-differentiable twin of the per-sample forward
        return torch.func.vmap(self)(condition, y, *self.natgrad_constants(condition))

    @torch.no_grad()
    def reinit_generator_params(self, sub_seed: int | None = None):
        # redraw the head from scratch, mirroring __init__'s own draw -- in-place, so the optimizer's
        # registered Parameter identity survives a mid-experiment retry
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
        gen = None
        if sub_seed is not None:  # a dedicated generator, so the run's global stream is untouched
            gen = torch.Generator(device=gp.device).manual_seed(sub_seed)
        gp[:] = self.generator_init_scale * torch.randn(
            gp.shape, generator=gen, device=gp.device, dtype=gp.dtype
        )
        self._zero_corr(gp)

    @torch.no_grad()
    def _zero_corr(self, gp: torch.Tensor):
        # shift the raw direct-params buffer so corr (== log_norm - log(n_dist)) starts at 0
        inner = self.generator.generator
        delta = float(inner.log_norm(gp)) - math.log(inner.n_dist)
        gp[:] = inner.shift_log_norm(gp, -delta)

    @torch.no_grad()
    def _compute_unit_map_scale(self, gen_params: torch.Tensor):
        # b = 1/E[z] per control point, from the bare mixture's first moment; detached (sampling-side
        # map only). Targets the bare mixture, so a fermion mismatch is variance, not bias.
        inner = self.generator.generator  # GammaMixture
        return 1.0 / inner.power_moment(gen_params.detach(), 1).clamp(min=self.tiny)

    def prepare(self, condition: torch.Tensor):
        self.equilibrium_partner.prepare(condition)
        self.condition = condition
        self.mass = self.get_mass()
        mass_T = self.mass.unsqueeze(-1) / self.temperature  # (B, 1)

        gen_params, eta_log_corr = self._params_and_corr(self.net(condition))
        eta_bare = self._eta_bare(self.equilibrium_partner.eta_density, eta_log_corr)
        self.unit_map_scale = self._compute_unit_map_scale(gen_params)

        gen = self.generator.generator
        uh = resolve_use_hermgauss(gen.quadrature, mass_T=mass_T.reshape(-1), mT_crit=gen.mT_crit)
        if self.is_boson:
            self._state = ParticleState(gen_params, mass_T, eta_bare, use_hermgauss=uh)
            return
        # fermion: norm for sampling/density diagnostics only (decoupled from the y^2*f loss)
        norm = self._fermion_norm(gen_params, mass_T, eta_bare.unsqueeze(-1), uh)
        self._state = ParticleState(gen_params, mass_T, eta_bare, norm, use_hermgauss=uh)

    def export_state(self):
        out = {}
        gen = self.generator.generator
        log_weights, conc, rate = gen._unpack_params(self._state.gen_params)
        weights = log_weights.exp()
        for i_condition in range(self.condition.shape[0]):
            entry = {"eta_density": self._state.eta_bare[i_condition].cpu().item()}
            _, idx = torch.sort(-weights[i_condition])
            entry["mixture"] = [
                {
                    "weights": weights[i_condition][idx[i_ev]].cpu().item(),
                    "rate": rate[i_condition][idx[i_ev]].cpu().item(),
                    "conc": conc[i_condition][idx[i_ev]].cpu().item(),
                }
                for i_ev in range(weights.shape[-1])
            ]
            out[f"condition={i_condition}"] = entry
        return out

    @torch.no_grad()
    def export_mixture(self, y: torch.Tensor, meta=None):
        """export_state's array-valued sibling, np.savez-ready (B=1): g_p, its analytic target and
        per-component split on `y`, plus the weight-sorted mixture. `meta` adds provenance fields."""
        assert self.condition.shape[0] == 1, (
            f"export_mixture expects B=1, got B={self.condition.shape[0]}"
        )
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
        # E_p_bare[g*w] with w = 1/(1+f_bare); converts bare-measure moments to physical-f (w==1 boson)
        s = self._state
        if not self.is_boson:
            bare = g_func

            def g_func(y):
                return bare(y) / (1 + self._get_f_bare(y))

        return self.generator.general_moment(
            s.gen_params, g_func, s.mass_T, use_hermgauss=s.use_hermgauss
        )

    def _y2_moment(self):
        s = self._state
        if self.is_boson:  # the energy reweight is baked into gen_params -> closed form stays exact
            return self.generator.square_moment(s.gen_params, s.mass_T)
        return self._physical_moment(lambda y: y**2)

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

    def _pauli_draw(self, nsamples: int, draw: callable):
        # boson: the bare draw IS the sample. fermion: unweight it by the Pauli factor 1/(1+f_bare);
        # a degenerate occupancy (f->1) collapses acceptance and _rejection_sample then runs dry.
        if self.is_boson:
            return draw(nsamples).detach()
        n_try = int(math.ceil(self.pauli_oversample * nsamples))

        def propose():
            samples_bare = draw(n_try)
            accept_prob = 1 / (1 + self._get_f_bare(samples_bare))
            return samples_bare, accept_prob > torch.rand_like(accept_prob)

        return _rejection_sample(nsamples, propose).detach()

    def sample(self, nsamples: int):
        s = self._state
        samples = self._pauli_draw(
            nsamples, lambda n: self.generator.sample(s.gen_params, s.mass_T, n)
        )
        return samples, self.get_log_prob(samples)

    def tilt_norm(self, power: int):
        # boson: exact closed form <E^power>, the same number as tilt_energy's log_norm without
        # building the expanded table. fermion falls through to the generic ratio fallback.
        if not self.is_boson:
            return super().tilt_norm(power)
        s = self._state
        m_eff = (s.mass_T * self.temperature).reshape(-1)
        if power == 1:
            return m_eff + self.temperature * self.generator.generator.power_moment(
                s.gen_params, 1
            ).reshape(-1)
        return m_eff**2 + self.generator.square_moment(s.gen_params, s.mass_T)

    def sample_outer(self, nsamples: int):
        """Tilted outer draw: y ~ q_p propto y^2 E^(p-1) f, vs sample()'s untilted q_0 propto y^2 f/E.
        Exact for p in {1,2}: E = m + T*z is affine in z, so q_p = q_0*E^p/<E^p> is again a closed
        Gamma mixture (tilt_energy) and nothing beyond the fermion Pauli step is rejected."""
        p = self.g_power
        if p == 0:
            return self.sample(nsamples)
        s = self._state
        inner = self.generator.generator
        lw, conc, rate, _ = self.generator.tilt_energy(s.gen_params, s.mass_T, power=p)

        def draw(n):
            z = inner._sample(lw, conc, rate, n)
            return self.generator._y_from_kin_T(z, self.generator._align_mass_T(s.mass_T, z))

        samples = self._pauli_draw(nsamples, draw)
        return samples, self.outer_log_prob(samples)

    def stratified_law(self) -> StratifiedLaw | None:
        # boson: w==1 (the bare mixture IS the law). fermion: same mixture weighted by the Pauli
        # acceptance 1/(1+f_bare). Direct-params particles share gen_params, so if mass_T/eta_bare are
        # uniform too every row's law is identical -- slice to row 0 (n_rows carries the true count).
        s = self._state
        if s is None:
            return None
        inner = self.generator.generator
        mass_T = s.mass_T.reshape(-1)
        n_rows = mass_T.shape[0]
        gen_params, eta_bare = s.gen_params, s.eta_bare
        if (
            self.condition_dim == 0
            and not self.force_mlp
            and all(rows_identical(t) for t in (mass_T, eta_bare))
        ):
            gen_params, mass_T, eta_bare = gen_params[:1], mass_T[:1], eta_bare[:1]
        temperature = mass_T.new_full(mass_T.shape, float(self.temperature))
        power = self.g_power
        if power == 0:  # untilted: the bare fit mixture IS the law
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
        # physical occupation: boson f_bare, fermion f_bare/(1+f_bare)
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


def boson_rho_P(temperature, mass, dofs, k):
    """(rho, P) of an ideal boson gas at mu=0, from the Bessel k-series; `k` is a (K,) index buffer.

    Shape-generic and vmap+grad safe: temperature/mass broadcast to any batch shape S (a bare scalar
    included), the k axis is appended and summed out. EquilibriumParticle._get_equi_moments computes
    the same series, but its (1, n_dist) k buffer fixes the batch rank, so it cannot serve a
    per-sample natgrad surface. Truncation is the 1/k^4 tail: K=100 is 3e-7 relative at m/T=5e-3."""
    arg = k * (mass / temperature).unsqueeze(-1)
    common = dofs / (2 * math.pi**2)  # mu=0, so the exp(k*mu/T) fugacity is out of the sum
    eta = common * temperature**2 * (bessel_zk1(arg) / (2 * k**2)).sum(-1)
    pressure = common * temperature**4 * (bessel_z2k2(arg) / k**4).sum(-1)
    return 3 * pressure + 2 * mass**2 * eta, pressure


class EquilibriumParticle(AbstractParticle):
    def __init__(
        self,
        *args,
        net: Module | None = None,
        learn_temperature: bool = False,
        learn_chemical_potential: bool = False,
        condition_dim: int = 0,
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
            # the k-series summand carries exp(k*(mu-m)/T), so it converges iff mu < mass -- which is
            # also what _T_mu_from_params enforces at runtime
            assert self.chem_pot < self._mass or self.chem_pot <= 0.0, (
                f"boson chem_pot={self.chem_pot} needs mu < mass={self._mass} for the k-series"
            )

        self.num_quad = num_quad
        self.quadrature = quadrature
        self.mT_crit = mT_crit
        self.envelope_oversample = envelope_oversample
        self.condition_dim = condition_dim
        self._n_dist = n_dist
        # fermion-moment rule, resolved ONCE at x=1; a species crossing mT_crit mid-march should set
        # "hermgauss" explicitly. mass0 divides here exactly as in get_mass. Bosons stay Bessel.
        m_over_T = abs(float(self._mass) / float(self.mass0)) / abs(float(self._temperature))
        self._use_hermgauss = bool(
            resolve_use_hermgauss(quadrature, mass_T=m_over_T, mT_crit=mT_crit)
        )
        # the mu channel is parametrized relative to T, so learning mu requires the T channel;
        # an explicit learn_temperature=False is overridden rather than rejected
        self.learn_temperature = True if learn_chemical_potential else learn_temperature
        self.learn_chemical_potential = learn_chemical_potential
        self.learnable = self.learn_temperature or self.learn_chemical_potential

        if self.is_boson:
            self.register_buffer("k", torch.arange(1, n_dist + 1).double().unsqueeze(0))
        else:
            self.pauli_oversample = pauli_oversample

        # A learnable (T, mu) EquilibriumParticle is a cheap LearnedParticle variant: the same natgrad
        # fit surface drives the optimizer + ODEStepper with only 1-2 trainable params. init 0, so the
        # boundary starts at (T0, mu~0). supports_pins marks (T, mu) as the pin channel's coordinates,
        # and only an OWNED net qualifies -- a shared one is driven by its owner.
        self.equilibrium_partner = None
        if self.learnable:
            out_channels = 2 if learn_chemical_potential else 1
            if isinstance(net, Module):  # share another species' T DOF, at any condition_dim
                gp = getattr(net, "generator_params", None)
                width = gp.shape[-1] if gp is not None else net.output_layer.out_features
                assert width == out_channels, (
                    "shared net's parameter width must match this particle's (T[, mu]) channels"
                )
                self.net = net
            else:
                self.supports_pins = True
                if condition_dim == 0:
                    self.net = _DirectParams(out_channels, init_scale=0.0)
                else:
                    assert net is not None, (
                        "learnable EquilibriumParticle needs a net at cond_dim>0"
                    )
                    self.net = net(in_channels=condition_dim, out_channels=out_channels)
            # fixed (T0, mu0) reference partner: the n_eq reference for the pretrain gates and
            # x-dependence plots. Non-learnable, so its own partner stays None (no recursion).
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
        self.mix = None
        # the tilted k-categorical for sample_outer; prepare() builds it at the particle's own
        # g_power, the sole tilt this particle is ever drawn under (None at p == 0)
        self.mix_tilt = None
        self._temperature_per_condition = None  # used iff learn_temperature
        self._chem_pot_per_condition = None  # used iff learn_chemical_potential

    # deg = (mu-m)/T above which the fixed Laguerre quadrature degrades (~0.1% moment error by deg~8)
    _DEGENERATE_DEG = 6.0
    _DEGENERATE_NLAG = 128  # exact to deg~30; quadrature.NUM_MAX caps it per rule and dtype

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

    def _is_degenerate(self, mu_T, mass_T):
        # costs one host sync, so only the moment path (where the node count branches) calls it
        return bool((mu_T - mass_T).max() > self._DEGENERATE_DEG)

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

    def prepare(self, condition: torch.Tensor):
        self.condition = condition
        if (
            self.equilibrium_partner is not None
        ):  # the fixed (T0, mu0) n_eq reference tracks the same x
            self.equilibrium_partner.prepare(condition)
        if self._has_self_energy:
            assert not (self.learn_temperature or self.learn_chemical_potential), (
                "thermal self-energy solve assumes fixed T, mu"
            )
            self.mass = self._solve_thermal_mass()
        else:
            self.mass = self.get_mass(neglect_thermal=True)
        mass = self.mass

        if self.learnable:
            T, mu = self._T_mu_from_params(self.net(condition), mass)
            self._temperature_per_condition = T
            if self.learn_chemical_potential:
                self._chem_pot_per_condition = mu

        mass = mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        chem_pot = self.get_chemical_potential().unsqueeze(-1)

        eta_density, number_density, energy_density, pressure_density = self._get_equi_moments(
            temperature=temperature, chemical_potential=chem_pot, mass=mass
        )
        self.eta_density = eta_density
        self.number_density = number_density
        self.energy_density = energy_density
        self.pressure_density = pressure_density

        if self.is_boson:
            full_mass = self.mass.unsqueeze(-1)  # = m_eff* (self-consistent) or vacuum mass
            mu_T = chem_pot / temperature
            arg = self.k * full_mass / temperature  # a_k = k*m/T
            # log_weights is the raw (pre-acceptance) k-categorical, built so that after
            # _rejection_sample's k-dependent acceptance the accepted k-marginal is propto eta_k.
            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            log_weights = self.k * mu_T - arg - 2 * self.k.log() + torch.log1p(sqrt_piarg2)
            self.mix = D.Categorical(logits=log_weights, validate_args=False)
            # only the ACTIVE g_power's tilted k-categorical is ever drawn from, so only it is built:
            # reweighting log_weights by norm_env = E[E^p]_env makes the accepted k-marginal propto g_p
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
            if self.g_power == 1:
                norm_env = full_mass + (temperature / self.k) * (2 - 0.5 * sigma)
            elif self.g_power == 2:
                norm_env = self._energy_tilt_terms(full_mass, temperature / self.k, sigma, 2)[
                    1
                ].sum(-1)
            if self.g_power:
                self.mix_tilt = D.Categorical(
                    logits=log_weights + norm_env.clamp(min=self.tiny).log(), validate_args=False
                )

    def _tilted_mix(self, power: int):
        # the k-categorical to draw from at this power; prepare() built mix_tilt at g_power
        return self.mix if power == 0 else self.mix_tilt

    def set_logx(self, logx: float):
        super().set_logx(logx)
        if self.equilibrium_partner is not None:
            self.equilibrium_partner.set_logx(logx)  # keep the n_eq reference on the same x-clock

    # --- natural-gradient fit surface (learnable T, mu only; mirrors LearnedParticle) --------------
    def forward(self, condition: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        """Pure per-sample y^2*f for natgrad: condition (condition_dim,), y/mass scalars -> scalar. (T, mu) are
        rebuilt from the net here so vmap+grad and the frozen-previous-solution eval see the
        substituted params.

        The boson occupancy is the SAME n_dist-truncated k-series get_f and every moment path uses,
        not the exact 1/expm1: the fit surface and the readout must be one function (they differ by
        ~0.6% in eta at n_dist=100, and without bound as arg -> 0)."""
        params = self.net(condition.unsqueeze(0)).squeeze(0)
        T, mu = self._T_mu_from_params(params, mass)
        energy = self._energy_core(y, mass, self.tiny)
        arg = (energy - mu) / T
        if self.is_boson:
            k = self.k.reshape(-1, *([1] * arg.ndim))  # k on a leading axis, summed out below
            f = torch.exp(-k * arg).sum(dim=0)
        else:
            f = torch.sigmoid(-arg)  # Fermi-Dirac 1/(exp(arg)+1)
        if self.g_power == 1:  # untilted-weight fast path: no energy factor is built at all
            return y**2 * f
        E = energy.clamp(min=self.tiny)  # already vmap-safe (built from the per-sample mass arg)
        return tilt_weight(y**2, E, self.g_power) * f

    def natgrad_constants(self, condition: torch.Tensor):
        # theta-independent per-sample constant: the (x-set, network-independent) effective mass.
        n = condition.shape[0]
        assert self.mass is not None and self.mass.shape[0] in (1, n), (
            "natgrad_constants needs prepare() at one control point (optionally batched over identical "
            "samples, B==Ns, as the ODE stepper does)"
        )
        return (self.mass.expand(n).detach(),)

    def fit_quantity(self, condition: torch.Tensor, y: torch.Tensor):
        # batched, autograd-differentiable twin of the per-sample forward
        return torch.func.vmap(self)(condition, y, *self.natgrad_constants(condition))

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
            number_density = number_density.sum(dim=-1, keepdim=True)
            pressure_density = pressure_density.sum(dim=-1, keepdim=True)
        else:
            # degenerate fermion: the Fermi surface sits at zeta~deg, off the Laguerre nodes'
            # exp(-zeta) support -> escalate the node count. Nothing fixes the overflow past deg~709.
            n_lag = self.num_quad
            if self._is_degenerate(mu_T, mass_T):
                n_lag = max(self.num_quad, self._DEGENERATE_NLAG)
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
        energy_density = 3 * pressure_density + 2 * mass**2 * eta_density

        eta_density = eta_density.squeeze(-1)
        number_density = number_density.squeeze(-1)
        energy_density = energy_density.squeeze(-1)
        pressure_density = pressure_density.squeeze(-1)
        return eta_density, number_density, energy_density, pressure_density

    def get_temperature(self):
        if self.learn_temperature:
            return self._temperature_per_condition
        return self.temperature * self.condition.new_ones(self.condition.shape[0])

    def get_chemical_potential(self):
        if self.learn_chemical_potential:
            return self._chem_pot_per_condition
        return self.chem_pot * self.condition.new_ones(self.condition.shape[0])

    def get_eta_density(self):
        return self.eta_density

    def get_number_density(self):
        return self.number_density

    def get_energy_density(self):
        return self.energy_density

    def get_pressure_density(self):
        return self.pressure_density

    def _envelope_draw(self, nsamples: int, power: int):
        """Rejection draw from the E^power-tilted law. The envelope acceptance A and the fermion Pauli
        step are UNCHANGED by the tilt (it multiplies target and envelope identically); only the
        k-categorical and the zeta envelope move with it.

        self.mass, not get_mass(): prepare() stored the converged thermal-mass fixed point, and
        re-evaluating the self-energy here would draw from one mass while get_log_prob normalises with
        another -- a silently biased importance weight."""
        mass = self.mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature
        batchsize, device, dtype = (
            self.condition.shape[0],
            self.condition.device,
            self.condition.dtype,
        )
        mix = self._tilted_mix(power) if self.is_boson else None

        def propose():
            n_try = self.envelope_oversample * nsamples
            n_try = n_try * self.pauli_oversample if not self.is_boson else n_try
            n_try = int(math.ceil(n_try))

            if self.is_boson:
                k_val = (mix.sample((n_try,)).transpose(0, 1) + 1).to(dtype=dtype)
            else:
                k_val = torch.ones(batchsize, n_try, device=device, dtype=dtype)
            arg = k_val * mass_T

            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)  # Gamma(3/2) share of the untilted envelope
            if power == 0:
                use_32 = torch.rand(batchsize, n_try, device=device) < sigma
                concs = torch.where(use_32, mass.new_tensor(1.5), mass.new_tensor(2.0))
            else:
                concs_list, comp_w = self._energy_tilt_terms(
                    mass, temperature / k_val, sigma, power
                )
                comp = D.Categorical(probs=comp_w, validate_args=False).sample()  # (batch, n_try)
                concs = mass.new_tensor(concs_list)[comp]
            zeta = standard_gamma(concs)  # rate 1

            zeta, arg = zeta.clamp(min=self.eps), arg.clamp(min=self.eps)
            A = (zeta + 2 * arg).sqrt() / (zeta.sqrt() + (2 * arg).sqrt())
            accept = torch.rand_like(A) < A
            if not self.is_boson:  # MB acceptance collapses ~exp(-(mu-m)/T) when degenerate
                pauli = torch.sigmoid(zeta + mass_T - mu_T)
                accept = accept & (torch.rand_like(pauli) < pauli)

            kin_T = zeta / k_val
            return temperature * (kin_T * (kin_T + 2 * mass_T)).sqrt(), accept

        return _rejection_sample(nsamples, propose).detach()

    def sample(self, nsamples: int):
        samples = self._envelope_draw(nsamples, 0)
        return samples, self.get_log_prob(samples)

    def sample_outer(self, nsamples: int):
        # tilted outer draw: y ~ q_p propto y^2 E^(p-1) f, vs sample()'s untilted q_0 propto y^2 f/E
        p = self.g_power
        if p == 0:
            return self.sample(nsamples)
        samples = self._envelope_draw(nsamples, p)
        return samples, self.outer_log_prob(samples)

    def stratified_law(self) -> StratifiedLaw | None:
        # in z=kin/T space every equilibrium law is a per-k envelope Gamma mixture times a shared
        # acceptance A(z), plus the fermion Pauli factor. Massless boson: A==1 -> w=None (exact).
        if self.condition is None:
            return None
        mass = self.mass.unsqueeze(-1)  # the converged thermal-mass fixed point, see _envelope_draw
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature
        n_rows = mass.shape[0]
        Ns = n_rows
        # collapse to one row only if the rows really are identical: condition_dim == 0 alone is not
        # enough -- a shared conditional head, or a self-energy particle, still varies across rows
        if self.condition_dim == 0 and all(
            rows_identical(t.reshape(-1)) for t in (mass_T, temperature, mu_T)
        ):
            mass, temperature, mass_T, mu_T, Ns = mass[:1], temperature[:1], mass_T[:1], mu_T[:1], 1

        power = self.g_power

        if self.is_boson:
            k_vec = self.k.expand(Ns, -1)  # (Ns, n_dist)
            arg = k_vec * mass_T
            log_pi = self._tilted_mix(power).logits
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
        # get_mass returns clamp(m^2, min=tiny).sqrt(), so an exact zero comes back as sqrt(tiny),
        # never 0.0. Compare the mass against that floor rather than an fp64-only literal.
        massless = bool((mass.reshape(-1).abs() <= math.sqrt(self.tiny) * (1 + 1e-6)).all())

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
