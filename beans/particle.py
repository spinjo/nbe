import math
from dataclasses import dataclass

import torch
import torch.distributions as D
import torch.func
import torch.nn.functional as F
from torch.nn import Module, Parameter

from beans.bessel import bessel_z2k2e, bessel_zk1e
from beans.generator import GammaMixture, RelativeKineticEnergyGenerator, pad_like
from beans.quadrature import get_nodes_weights, resolve_use_hermgauss
from beans.stratified import StratifiedLaw

# g_p(y) = y^2*E(y)^(p-1)*f(y) = g_0(y)*E(y)^p; g_power is p.
G_MEASURE_POWERS = {"eta": 0, "number": 1, "energy": 2}
ZETA3 = 1.2020569031595942


def tilt_weight(y2: torch.Tensor, E: torch.Tensor, p: int) -> torch.Tensor:
    if p == 1:
        return y2
    return y2 / E if p == 0 else y2 * E


def _normalize_logits(logits: torch.Tensor) -> torch.Tensor:
    # the stored k-categorical logits are normalized: StratifiedLaw reads them as log-probabilities
    return logits - logits.logsumexp(dim=-1, keepdim=True)


def _rows_identical(t: torch.Tensor) -> bool:
    # stride(0)==0 proves it from metadata with no GPU sync; only a materialized tensor syncs
    if t.shape[0] == 1 or t.stride(0) == 0:
        return True
    return bool(torch.equal(t, t[:1].expand_as(t)))


@dataclass(frozen=True)
class ParticleState:
    """Prepared per-control-point state of a LearnedParticle, batched (B, ...)."""

    gen_params: torch.Tensor  # (B, GammaMixture.num_params)
    mass_T: torch.Tensor  # (B, 1) effective mass / temperature
    eta_bare: torch.Tensor  # (B,) eta_ref*exp(corr); full eta = eta_bare*norm
    norm: torch.Tensor | None  # (B,) fermion Pauli normalization; None for bosons
    # resolved per prepare(); re-resolving per call costs a device sync
    use_hermgauss: bool | torch.Tensor


class _DirectParams(Module):
    """One (out,) Parameter broadcast over the condition batch; forward ignores the condition."""

    def __init__(self, num_params: int, init_scale: float):
        super().__init__()
        self.generator_params = Parameter(init_scale * torch.randn(num_params))

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.generator_params.expand(condition.shape[0], -1)


class DegenerateProposalError(RuntimeError):
    """Rejection sampling ran dry; its own type so the march can stop gracefully."""


def _rejection_sample(nsamples, propose, max_rounds=200):
    samples, accept = propose()
    batchsize = samples.shape[0]
    result = samples.new_empty(batchsize, nsamples + 1)  # index nsamples = trash
    counts = samples.new_zeros(batchsize, dtype=torch.long)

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
        g_measure: str = "number",
        track_error: bool = True,
    ):
        super().__init__()
        self._mass = mass
        self.mass0 = mass0
        self.temperature = temperature
        self.is_boson = is_boson
        self.sign = 1 if is_boson else -1
        self.dofs = dofs
        self.g_measure = g_measure

        # false where the fit target is itself a moment: pinning it to (n, <E>) would be circular
        self.supports_pins = False
        self.track_error = track_error  # false: left out of the step's embedded error
        self.prefit_number = False  # the stepper sets n onto its number balance each step

        finfo = torch.finfo(torch.get_default_dtype())
        self.eps = finfo.eps
        self.tiny = finfo.tiny**0.2  # stay away from overflow

        self.mass_shift = None  # callable -> mass^2 added to the vacuum mass, e.g. a self-energy
        self.logx = 0.0  # log freeze-out clock (logx=0 <-> x=1)
        self.equilibrium_partner = None  # non-learned reference; None = be your own reference
        self.generator = None  # y-proposal; None on species carrying no mixture
        self.condition = None  # set by prepare()
        self.mass = None  # set by prepare(); theta-independent

    def __repr__(self):
        stat = "Boson" if self.is_boson else "Fermion"
        return f"{stat}(mphys={self._mass},dofs={self.dofs},T0={self.temperature:.2e})"

    def _species_kwargs(self):
        # the species identity an equilibrium partner must copy; g_measure is deliberately not here
        return dict(
            mass=self._mass,
            is_boson=self.is_boson,
            temperature=self.temperature,
            dofs=self.dofs,
            mass0=self.mass0,
        )

    def reinit_generator_params(self, sub_seed: int | None = None):
        """Redraw the learned generator in place; a particle without one has nothing to redraw."""

    def get_temperature(self):
        return self.temperature * self.condition.new_ones(self.condition.shape[0])

    def get_chemical_potential(self):
        return self.condition.new_zeros(self.condition.shape[0])

    def set_logx(self, logx: float):
        # set before prepare() (mass flows into the ParticleState cache)
        self.logx = float(logx)
        if self.equilibrium_partner is not None:
            self.equilibrium_partner.set_logx(logx)

    def get_mass(self, vacuum=False):
        x = math.exp(self.logx) * self.condition.new_ones(self.condition.shape[0])
        vacuum_mass = x * self._mass / self.mass0
        shift = 0.0 if vacuum or self.mass_shift is None else self.mass_shift()
        return (vacuum_mass**2 + shift).clamp(min=self.tiny).sqrt()

    @property
    def g_power(self) -> int:
        # derived, so g_measure and g_power can never disagree
        return G_MEASURE_POWERS[self.g_measure]

    @staticmethod
    def _energy_core(y: torch.Tensor, mass: torch.Tensor, tiny: float):
        return (y**2 + mass**2).clamp(min=tiny).sqrt()

    def get_energy(self, y: torch.Tensor):
        return self._energy_core(y, pad_like(self.mass, y), self.tiny)

    def _log_C_eta(self, y: torch.Tensor, energy: torch.Tensor):
        # C_eta = 4 pi^2 E/(dofs y^2); callers pass their own clamped y and energy
        return math.log(4 * math.pi**2 / self.dofs) + energy.log() - 2 * y.log()

    def _tilt_y2(self, y: torch.Tensor, energy_fn):
        # y^2*E^(p-1), the g_p weight; energy_fn stays deferred so that p == 1 never builds E
        if self.g_power == 1:
            return y**2
        return tilt_weight(y**2, energy_fn().clamp(min=self.tiny), self.g_power)

    def g_weight(self, y: torch.Tensor):
        return self._tilt_y2(y, lambda: self.get_energy(y))

    def to_number_units(self, y: torch.Tensor, g: torch.Tensor):
        # untilt g_p to NUMBER units, so sum(g/q) == n and sum(E*g/q) == e hold at any p
        if self.g_power == 1:
            return g
        E = self.get_energy(y.reshape(-1)).clamp(min=self.eps)
        return g * E ** (1 - self.g_power)

    def equilibrium_g(self, y: torch.Tensor):
        # the pretrain/validation target
        return self.g_weight(y) * self._equilibrium_f(y)

    def live_g(self, y: torch.Tensor):
        # equilibrium_g's live counterpart on a 1-D y grid
        return self.g_weight(y) * self.get_f(y.unsqueeze(0)).squeeze(0)

    def tilt_norm(self, power: int):
        # <E^power> under q_0 propto y^2 f / E; LearnedParticle overrides for exactness
        eta = self.get_eta_density().reshape(-1).clamp(min=self.tiny)
        density = self.get_number_density() if power == 1 else self.get_energy_density()
        return density.reshape(-1) / (2 * eta)

    def outer_log_prob(self, y: torch.Tensor):
        # log q_p = log q_0 + log(E^p/<E^p>); override together with sample and get_log_prob
        p = self.g_power
        if p == 0:
            return self.get_log_prob(y)
        mE = pad_like(self.tilt_norm(p), y).clamp(min=self.tiny)
        return self.get_log_prob(y) + p * self.get_energy(y).clamp(min=self.eps).log() - mE.log()

    def sample_outer(self, nsamples: int):
        # draw companion of outer_log_prob; only p == 0 is generic, where it is sample() itself
        if self.g_power == 0:
            return self.sample(nsamples)
        raise NotImplementedError(
            f"{type(self).__name__} has no tilted outer sampler for g_measure={self.g_measure!r}"
        )

    def stratified_law(self) -> StratifiedLaw | None:
        # q(z) = M(z)*w(z)/Z in kin/T space, in the particle's own tilted measure; None -> iid
        return None

    def _assert_prepared_at(self, n: int):
        assert self.mass is not None and self.mass.shape[0] in (1, n), (
            "natgrad_constants needs prepare() at one control point (optionally batched over "
            "identical samples, B==Ns, as the ODE stepper does)"
        )

    @torch.compiler.set_stance("force_eager")
    def fit_quantity(self, condition: torch.Tensor, y: torch.Tensor):
        # batched, autograd-differentiable twin of the per-sample forward
        return torch.func.vmap(self)(condition, y, *self.natgrad_constants(condition))

    def _equilibrium_f(self, y: torch.Tensor):
        # exact closed-form equilibrium occupancy at the fixed (T0, mu=0) boundary
        energy = self.get_energy(y)
        return 1.0 / ((energy / self.temperature).exp() - self.sign)


class LearnedParticle(AbstractParticle):
    _INIT_SCALE = 0.1  # direct-params draw scale, shared by __init__ and reinit

    def __init__(
        self,
        net: Module | None = None,
        *args,
        condition_dim: int = 0,
        pauli_oversample: float = 2,
        generator_kwargs=None,
        eta_freezeout: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.equilibrium_partner = EquilibriumParticle(**self._species_kwargs())
        self.pauli_oversample = pauli_oversample

        # freeze-out: eta_ref = eta_eq*n_0/n_eq (n_0 massless) is comoving, so a fixed theta keeps n
        # instead of following n_eq; while the species is coupled the stepper prefits n per step
        self.eta_freezeout = eta_freezeout
        statistics = 1.0 if self.is_boson else 0.75
        self._massless_number = self.dofs * ZETA3 / math.pi**2 * self.temperature**3 * statistics
        # a head shift moves every row alike, so a conditional head keeps only the reference
        self.prefit_number = eta_freezeout and condition_dim == 0

        inner_generator = GammaMixture(**(generator_kwargs or {}))
        self.generator = RelativeKineticEnergyGenerator(inner_generator, self.temperature)
        self.condition_dim = condition_dim
        self.supports_pins = True  # the pin channel reads autodiff moment gradients, any head works

        if condition_dim == 0:
            self.net = _DirectParams(inner_generator.num_params, self._INIT_SCALE)
            self._zero_corr(self.net.generator_params)
        else:  # corr lives in the logits (log_norm), so the head needs no extra channel
            self.net = net(in_channels=condition_dim, out_channels=inner_generator.num_params)

        self._state: ParticleState | None = None

    @property
    def eta_bare(self):
        # get_eta_density returns the full eta_bare*norm
        return None if self._state is None else self._state.eta_bare

    @property
    def norm(self):
        return None if self._state is None else self._state.norm

    def _eta_log_corr(self, params: torch.Tensor):
        # corr = log_norm - log(n_dist) is derived, so a uniform logit shift carries into it
        inner = self.generator.mixture
        return inner.log_norm(params) - math.log(inner.n_dist)

    def _eta_reference(self):
        # a natgrad constant, so a frozen (params, consts) snapshot replays its own reference
        partner = self.equilibrium_partner
        if not self.eta_freezeout:
            return partner.eta_density
        return partner.eta_density * self._massless_number / partner.number_density

    @torch.no_grad()
    def shift_log_abundance(self, delta: float):
        """n -> n*e^delta at fixed shape, by a uniform logit shift."""
        head = self.net.generator_params if self.condition_dim == 0 else self.net.output_layer.bias
        head.copy_(self.generator.mixture.shift_log_norm(head, delta))

    def _eta_bare(self, eta_ref: torch.Tensor, eta_log_corr: torch.Tensor):
        # a fermion's corr is nonzero at equilibrium: the bare MB reproducing FD has its own eta;
        # under eta_freezeout corr carries the whole departure from n_0, so it is uncapped
        if not self.eta_freezeout:
            eta_log_corr = eta_log_corr.clamp(min=-20, max=20)
        return eta_ref * eta_log_corr.exp()

    def forward(
        self,
        condition: torch.Tensor,
        y: torch.Tensor,
        mass_T: torch.Tensor,
        eta_ref: torch.Tensor,
    ):
        """Per-sample g_p for vmap: scalar y/mass_T/eta_ref; net must not reduce over dim 0."""
        gen_params = self.net(condition.unsqueeze(0)).squeeze(0)
        eta_bare = self._eta_bare(eta_ref, self._eta_log_corr(gen_params))
        f = self._physical_f(self._f_bare(y, (gen_params, mass_T, eta_bare)))
        # per-sample E via the vmap-safe _energy, never get_energy, which reads whole-batch state
        return self._tilt_y2(y, lambda: self._energy(y, mass_T)) * f

    def _physical_f(self, f_bare):
        return f_bare if self.is_boson else f_bare / (1 + f_bare)

    def _energy(self, y, mass_T):
        # mass_T = m/T: 0-d on the vmap path, else one row per y row
        return self._energy_core(y, pad_like(mass_T, y) * self.temperature, self.tiny)

    @torch.compile
    def _f_bare_params(self, log_prob, y, mass_T, eta_bare):
        # eta_bare must already broadcast with y
        log_C_eta = self._log_C_eta(y.clamp(min=self.eps), self._energy(y, mass_T))
        return eta_bare * (log_prob + log_C_eta).clamp(max=100).exp()

    def _f_bare(self, y, params=None):
        # params = (gen_params, mass_T, eta_bare) broadcasting with y; None reads the prepared state
        gen_params, mass_T, eta_bare = params or self._state_inputs(y)
        log_prob = self.generator.log_prob(gen_params, y.clamp(min=self.eps), mass_T)
        return self._f_bare_params(log_prob, y, mass_T, eta_bare)

    def natgrad_constants(self, condition: torch.Tensor):
        # theta-independent per-sample constants for forward, detached
        n = condition.shape[0]
        self._assert_prepared_at(n)
        mass_T = (self.mass / self.temperature).expand(n).detach()
        eta_ref = self._eta_reference().expand(n).detach()
        return mass_T, eta_ref

    @torch.no_grad()
    def reinit_generator_params(self, sub_seed: int | None = None):
        # in-place, so the optimizer's registered Parameter identity survives a mid-experiment retry
        gp = getattr(self.net, "generator_params", None)
        if gp is None:
            self.net.reinit(sub_seed)  # MLP head: redraw every layer
            return
        gen = None
        if sub_seed is not None:  # a dedicated generator, so the run's global stream is untouched
            gen = torch.Generator(device=gp.device).manual_seed(sub_seed)
        gp[:] = self._INIT_SCALE * torch.randn(
            gp.shape, generator=gen, device=gp.device, dtype=gp.dtype
        )
        self._zero_corr(gp)

    @torch.no_grad()
    def _zero_corr(self, gp: torch.Tensor):
        # shift the raw direct-params buffer so corr (== log_norm - log(n_dist)) starts at 0
        inner = self.generator.mixture
        delta = float(inner.log_norm(gp)) - math.log(inner.n_dist)
        gp[:] = inner.shift_log_norm(gp, -delta)

    def prepare(self, condition: torch.Tensor):
        self.equilibrium_partner.prepare(condition)
        self.condition = condition
        self.mass = self.get_mass()
        mass_T = self.mass.unsqueeze(-1) / self.temperature  # (B, 1)

        gen_params = self.net(condition)
        eta_bare = self._eta_bare(self._eta_reference(), self._eta_log_corr(gen_params))

        uh = resolve_use_hermgauss(self.generator.mixture.quadrature, mass_T=mass_T.reshape(-1))
        norm = None
        if not self.is_boson:  # int q = E_p_bare[1/(1+f_bare)], for sampling only, not the loss
            params = (gen_params, mass_T, eta_bare.unsqueeze(-1))
            with torch.no_grad():
                norm = self.generator.general_moment(
                    gen_params,
                    lambda yq: 1 / (1 + self._f_bare(yq, params)),
                    mass_T,
                    use_hermgauss=uh,
                )
        self._state = ParticleState(gen_params, mass_T, eta_bare, norm, use_hermgauss=uh)

    def mixture_params(self):
        """The current gamma mixture as (normalized weights, concentration, rate)."""
        log_weights, conc, rate = self.generator.mixture._unpack_params(self._state.gen_params)
        return log_weights.exp(), conc, rate

    def _physical_moment(self, g_func: callable):
        # E_p_bare[g*w] with w = 1/(1+f_bare), converting bare moments to physical-f (w==1 boson)
        s = self._state
        weighted = g_func if self.is_boson else lambda y: g_func(y) / (1 + self._f_bare(y))
        return self.generator.general_moment(
            s.gen_params, weighted, s.mass_T, use_hermgauss=s.use_hermgauss
        )

    def _y2_moment(self):
        s = self._state
        if self.is_boson:  # the energy reweight is baked into gen_params -> closed form stays exact
            return self.generator.square_moment(s.gen_params, s.mass_T)
        return self._physical_moment(lambda y: y**2)

    def get_eta_density(self):
        return self.eta_bare if self.is_boson else self.eta_bare * self.norm

    def get_energy_density(self):
        mass2_weight = self.mass**2 if self.is_boson else self.norm * self.mass**2
        return 2 * self.eta_bare * (mass2_weight + self._y2_moment())

    def get_pressure_density(self):
        return 2 / 3 * self.eta_bare * self._y2_moment()

    def get_number_density(self):
        return self.eta_bare * self._physical_moment(lambda y: 2 * self.get_energy(y))

    def _mixture_draw(self, nsamples: int, power: int):
        # E = m + T*z is affine, so the E^p tilt is again a Gamma mixture; fermions reject by f_bare
        s = self._state
        lw, conc, rate = self._law_mixture(s.gen_params, s.mass_T, power)

        def draw(n):
            z = self.generator.mixture._sample(lw, conc, rate, n)
            return self.generator._y_from_kin_T(z, pad_like(s.mass_T, z))

        if self.is_boson:
            return draw(nsamples).detach()
        n_try = int(math.ceil(self.pauli_oversample * nsamples))

        def propose():
            samples_bare = draw(n_try)
            accept_prob = 1 / (1 + self._f_bare(samples_bare))
            return samples_bare, accept_prob > torch.rand_like(accept_prob)

        return _rejection_sample(nsamples, propose).detach()

    def sample(self, nsamples: int):
        samples = self._mixture_draw(nsamples, 0)
        return samples, self.get_log_prob(samples)

    def tilt_norm(self, power: int):
        # boson: exact closed form <E^power> without building tilt_energy's expanded table
        if not self.is_boson:
            return super().tilt_norm(power)
        s = self._state
        m_eff = (s.mass_T * self.temperature).reshape(-1)
        if power == 1:
            return m_eff + self.temperature * self.generator.mixture.power_moment(
                s.gen_params, 1
            ).reshape(-1)
        return m_eff**2 + self.generator.square_moment(s.gen_params, s.mass_T)

    def _law_mixture(self, gen_params: torch.Tensor, mass_T: torch.Tensor, power: int):
        # the outer law's Gamma mixture: the bare fit mixture at p == 0, its exact E^p tilt above
        if power == 0:
            return self.generator.mixture._unpack_params(gen_params)
        return self.generator.tilt_energy(gen_params, mass_T, power=power)[:3]

    def sample_outer(self, nsamples: int):
        samples = self._mixture_draw(nsamples, self.g_power)
        return samples, self.outer_log_prob(samples)

    def stratified_law(self) -> StratifiedLaw | None:
        # fermion weight = Pauli acceptance; direct-params rows with uniform inputs collapse to one
        s = self._state
        if s is None:
            return None
        mass_T = s.mass_T.reshape(-1)
        n_rows = mass_T.shape[0]
        gen_params, eta_bare = s.gen_params, s.eta_bare
        if self.condition_dim == 0 and all(_rows_identical(t) for t in (mass_T, eta_bare)):
            gen_params, mass_T, eta_bare = gen_params[:1], mass_T[:1], eta_bare[:1]
        temperature = mass_T.new_full(mass_T.shape, float(self.temperature))
        log_weights, conc, rate = self._law_mixture(gen_params, mass_T, self.g_power)

        weight_fn = None
        if not self.is_boson:

            def weight_fn(z):
                y = self.generator._y_from_kin_T(z, pad_like(mass_T, z))
                f_bare = self._f_bare(y, (gen_params, mass_T, pad_like(eta_bare, y)))
                return 1.0 / (1.0 + f_bare)

        return StratifiedLaw(
            log_weights,
            conc,
            rate,
            temperature,
            mass_T,
            weight_fn=weight_fn,
            n_rows=n_rows,
        )

    def _state_inputs(self, y: torch.Tensor):
        # prepared (gen_params, mass_T, eta_bare) shaped to broadcast with y
        s = self._state
        return s.gen_params, s.mass_T, pad_like(s.eta_bare, y)

    def get_log_prob(self, y: torch.Tensor):
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        log_prob = self.generator.log_prob(gen_params, y.clamp(min=self.eps), mass_T)
        if self.is_boson:
            return log_prob
        f_bare = self._f_bare_params(log_prob, y, mass_T, eta_bare)
        norm = pad_like(self._state.norm.clamp(min=self.tiny), y)
        return log_prob - torch.log1p(f_bare) - norm.log()

    def get_f(self, y: torch.Tensor):
        return self._physical_f(self._f_bare(y))


def boson_moments(temperature, chemical_potential, mass, dofs, k):
    """Ideal boson (eta, n, rho, P) as a k-series; it converges only for mu < mass."""
    T, mu, m = temperature.unsqueeze(-1), chemical_potential.unsqueeze(-1), mass.unsqueeze(-1)
    arg = k * (m / T)
    # e^(k mu/T) K(z) = e^(k (mu-m)/T) e^z K(z): finite where K underflows
    common = dofs * torch.exp(k * ((mu - m) / T)) / (2 * math.pi**2)
    zk1 = bessel_zk1e(arg)
    z2k2 = bessel_z2k2e(arg)
    eta = (T**2 * common / (2 * k**2) * zk1).sum(-1)
    number = (T**3 * common / k**3 * z2k2).sum(-1)
    pressure = (T**4 * common / k**4 * z2k2).sum(-1)
    return eta, number, 3 * pressure + 2 * mass**2 * eta, pressure


class EquilibriumParticle(AbstractParticle):
    _DEGENERATE_DEG = 6.0  # (mu-m)/T above which the fixed Laguerre quadrature degrades
    _DEGENERATE_NLAG = 128  # exact to deg~30; quadrature.NUM_MAX caps it per rule and dtype
    _TRAW_CLAMP = 50.0  # clamp on the log-temperature channel (exp guard)
    _ENVELOPE_OVERSAMPLE = 2  # proposals per requested sample before the envelope acceptance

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
        pauli_oversample: float = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_quad = num_quad
        self.pauli_oversample = pauli_oversample
        self.condition_dim = condition_dim
        # callable(particle) -> mass, for a mass_shift that reads the particle's own moments
        self.mass_solver = None
        # fermion rule resolved at x=1: a species crossing MT_CRIT mid-march must set "hermgauss"
        m_over_T = abs(self._mass / self.mass0 / self.temperature)
        self._use_hermgauss = bool(resolve_use_hermgauss(quadrature, mass_T=m_over_T))
        # mu is parametrized relative to T, so learning mu silently forces the T channel on
        self.learn_temperature = learn_temperature or learn_chemical_potential
        self.learn_chemical_potential = learn_chemical_potential

        if self.is_boson:
            self.register_buffer("k", torch.arange(1, n_dist + 1).double().unsqueeze(0))

        # a learnable (T, mu) particle is a 1-2 param natgrad fit; init 0 starts it at (T0, mu~0)
        if self.learn_temperature:
            out_channels = 2 if learn_chemical_potential else 1
            self.supports_pins = True
            if condition_dim == 0:
                self.net = _DirectParams(out_channels, init_scale=0.0)
            else:
                self.net = net(in_channels=condition_dim, out_channels=out_channels)
                with torch.no_grad():
                    self.net.output_layer.weight.zero_()
                    self.net.output_layer.bias.zero_()
            # fixed (T0, mu0) n_eq reference; non-learnable, so its own partner stays None
            self.equilibrium_partner = EquilibriumParticle(
                **self._species_kwargs(),
                n_dist=n_dist,
                num_quad=num_quad,
                quadrature=quadrature,
                pauli_oversample=pauli_oversample,
            )

        # state set by prepare()
        self.eta_density = None
        self.number_density = None
        self.energy_density = None
        self.pressure_density = None
        # normalized k-categorical logits keyed by tilt power; no tilted entry at p == 0
        self.mix_logits = {}
        self._temperature_per_condition = None  # used iff learn_temperature
        self._chem_pot_per_condition = None  # used iff learn_chemical_potential

    @staticmethod
    def _energy_tilt_terms(mass: torch.Tensor, Tk: torch.Tensor, sigma: torch.Tensor, power: int):
        """Exact E^power tilt of the Gamma(2)/Gamma(3/2) envelope; weights sum to E[E^power]_env."""
        terms_w, terms_c = [], []
        for pi_b, c_b in ((1 - sigma, 2.0), (sigma, 1.5)):
            rising = 1.0
            for j in range(power + 1):
                terms_w.append(pi_b * math.comb(power, j) * rising * mass ** (power - j) * Tk**j)
                terms_c.append(c_b + j)
                rising = rising * (c_b + j)
        return terms_c, torch.stack(terms_w, dim=-1).clamp(min=0)

    @staticmethod
    def _envelope_split(arg: torch.Tensor):
        # sqrt(pi*a/2) sets the k-categorical weight; sigma is the Gamma(3/2) share of the envelope
        sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
        return sqrt_piarg2, sqrt_piarg2 / (1 + sqrt_piarg2)

    @staticmethod
    def _pauli_block(z: torch.Tensor, mass_T: torch.Tensor, mu_T: torch.Tensor):
        # 1 - f_FD at E/T = z + mass_T
        return torch.sigmoid(z + mass_T - mu_T)

    def _occupation(self, arg: torch.Tensor):
        # f at (E-mu)/T = arg; k on a leading axis, so arg may be a vmapped scalar or a batched grid
        if not self.is_boson:
            return torch.sigmoid(-arg)
        k = self.k.reshape(-1, *([1] * arg.ndim))
        return torch.exp(-k * arg).sum(dim=0)

    def _T_mu_from_params(self, params: torch.Tensor, mass: torch.Tensor):
        # params[..., 0] is log(T/T0), params[..., 1] is mu/T0 pre-clamp
        T = (
            self.temperature
            * params[..., 0].clamp(min=-self._TRAW_CLAMP, max=self._TRAW_CLAMP).exp()
        )
        if self.learn_chemical_potential:
            mu = self.temperature * params[..., 1]
            if self.is_boson:  # require mu < mass to avoid the Bose-Einstein condensate divergence
                mu = mass - F.softplus(mass - mu)
        else:
            mu = torch.zeros_like(T)
        return T, mu

    def prepare(self, condition: torch.Tensor):
        self.condition = condition
        if self.equilibrium_partner is not None:
            self.equilibrium_partner.prepare(condition)
        if self.mass_solver is not None:
            assert not self.learn_temperature, "a self-consistent mass solve assumes fixed T, mu"
            self.mass = self.mass_solver(self)
        else:
            self.mass = self.get_mass(vacuum=True)

        if self.learn_temperature:
            T, mu = self._T_mu_from_params(self.net(condition), self.mass)
            self._temperature_per_condition = T
            if self.learn_chemical_potential:
                self._chem_pot_per_condition = mu

        mass = self.mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        chem_pot = self.get_chemical_potential().unsqueeze(-1)

        moments = self._get_equi_moments(
            temperature=temperature, chemical_potential=chem_pot, mass=mass
        )
        self.eta_density, self.number_density, self.energy_density, self.pressure_density = moments

        if self.is_boson:
            mu_T = chem_pot / temperature
            arg = self.k * mass / temperature  # a_k = k*m/T
            # the pre-acceptance k-categorical, built so the accepted k-marginal is propto eta_k
            sqrt_piarg2, sigma = self._envelope_split(arg)
            log_weights = self.k * mu_T - arg - 2 * self.k.log() + torch.log1p(sqrt_piarg2)
            self.mix_logits = {0: _normalize_logits(log_weights)}
            # norm_env = E[E^p]_env makes the accepted k-marginal propto g_p; only g_power is built
            if self.g_power:
                _, comp_w = self._energy_tilt_terms(mass, temperature / self.k, sigma, self.g_power)
                norm_env = comp_w.sum(-1).clamp(min=self.tiny).log()
                self.mix_logits[self.g_power] = _normalize_logits(log_weights + norm_env)

    def forward(self, condition: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        """Per-sample g_p for vmap; shares _occupation (the truncated k-series) with get_f."""
        params = self.net(condition.unsqueeze(0)).squeeze(0)
        T, mu = self._T_mu_from_params(params, mass)
        energy = self._energy_core(y, mass, self.tiny)  # vmap-safe: built from the per-sample mass
        return self._tilt_y2(y, lambda: energy) * self._occupation((energy - mu) / T)

    def natgrad_constants(self, condition: torch.Tensor):
        # theta-independent per-sample constant: the effective mass
        n = condition.shape[0]
        self._assert_prepared_at(n)
        return (self.mass.expand(n).detach(),)

    def _get_equi_moments(self, temperature, chemical_potential, mass):
        if self.is_boson:
            moments = boson_moments(
                temperature, chemical_potential, mass, self.dofs, self.k.reshape(-1)
            )
            return tuple(t.squeeze(-1) for t in moments)

        mass_T = mass / temperature
        mu_T = chemical_potential / temperature
        # a degenerate Fermi surface sits off the Laguerre exp(-zeta) support: escalate the nodes
        n_lag = self.num_quad
        # the host sync behind the max() is skipped unless mu is learned
        if self.learn_chemical_potential and bool((mu_T - mass_T).max() > self._DEGENERATE_DEG):
            n_lag = max(self.num_quad, self._DEGENERATE_NLAG)
        lg_nodes, lg_weights = get_nodes_weights(
            n_lag, dtype=mass_T.dtype, device=mass_T.device, use_hermgauss=self._use_hermgauss
        )
        zeta = lg_nodes.unsqueeze(0)
        lg_weights = lg_weights.unsqueeze(0)

        sqrt = (zeta * (zeta + 2 * mass_T)).sqrt()
        pauli = self._pauli_block(zeta, mass_T, mu_T)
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
        return tuple(
            t.squeeze(-1) for t in (eta_density, number_density, energy_density, pressure_density)
        )

    def get_temperature(self):
        if self.learn_temperature:
            return self._temperature_per_condition
        return super().get_temperature()

    def get_chemical_potential(self):
        if self.learn_chemical_potential:
            return self._chem_pot_per_condition
        return super().get_chemical_potential()

    def get_eta_density(self):
        return self.eta_density

    def get_number_density(self):
        return self.number_density

    def get_energy_density(self):
        return self.energy_density

    def get_pressure_density(self):
        return self.pressure_density

    def _law(self, power: int, collapse: bool) -> StratifiedLaw:
        """E^power-tilted equilibrium law in z = kin/T; collapse folds identical rows into one."""
        mass = self.mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature
        n_rows = mass.shape[0]
        n_tables = n_rows
        # condition_dim == 0 alone is not enough: a borrowed net or mass_shift still varies by row
        if (
            collapse
            and self.condition_dim == 0
            and all(_rows_identical(t.reshape(-1)) for t in (mass_T, temperature, mu_T))
        ):
            mass, temperature, mass_T, mu_T = mass[:1], temperature[:1], mass_T[:1], mu_T[:1]
            n_tables = 1

        if self.is_boson:
            k_vec = self.k.expand(n_tables, -1)  # (n_tables, n_dist)
            log_pi = self.mix_logits[power]
            if n_tables == 1:
                log_pi = log_pi[:1]
        else:
            k_vec = mass.new_ones(n_tables, 1)
            log_pi = torch.zeros_like(k_vec)  # trivial (single, k==1) marginal

        _, sigma = self._envelope_split(k_vec * mass_T)
        concs_list, comp_w = self._energy_tilt_terms(mass, temperature / k_vec, sigma, power)
        # comp_w is (n_tables, n_k, 2*(power+1))
        norm_k = comp_w.sum(-1, keepdim=True).clamp(min=self.tiny)
        log_p = (comp_w / norm_k).clamp(min=self.tiny).log()
        concs = mass.new_tensor(concs_list)
        n_k, n_c = k_vec.shape[-1], concs.shape[0]
        log_weights = (log_pi.unsqueeze(-1) + log_p).reshape(n_tables, -1)
        conc = concs.view(1, 1, n_c).expand(n_tables, n_k, n_c).reshape(n_tables, -1)
        rate = k_vec.unsqueeze(-1).expand(n_tables, n_k, n_c).reshape(n_tables, -1)

        a_row, mu_T_row = mass_T.reshape(-1), mu_T.reshape(-1)
        # get_mass floors m at sqrt(tiny), so an exact zero never comes back as 0.0
        massless = bool((mass.reshape(-1).abs() <= math.sqrt(self.tiny) * (1 + 1e-6)).all())

        weight_fn = None
        if not (self.is_boson and massless):

            def weight_fn(z):
                a = pad_like(a_row, z)
                A = (z + 2 * a).sqrt() / (z.sqrt() + (2 * a).sqrt())
                if self.is_boson:
                    return A
                return A * self._pauli_block(z, a, pad_like(mu_T_row, z))

        return StratifiedLaw(
            log_weights,
            conc,
            rate,
            temperature.reshape(-1),
            a_row,
            weight_fn=weight_fn,
            n_rows=n_rows,
        )

    def _envelope_draw(self, nsamples: int, power: int):
        """Rejection draw from _law(power), mapped z -> y."""
        law = self._law(power, collapse=False)
        mix = D.Categorical(logits=law.log_weights, validate_args=False)
        temperature, mass_T = law.temperature.unsqueeze(-1), law.mass_T.unsqueeze(-1)

        n_try = self._ENVELOPE_OVERSAMPLE * nsamples
        if not self.is_boson:  # MB acceptance collapses ~exp(-(mu-m)/T) when degenerate
            n_try = n_try * self.pauli_oversample
        n_try = int(math.ceil(n_try))

        def propose():
            idx = mix.sample((n_try,)).transpose(0, 1)  # (batch, n_try)
            conc, rate = law.conc.gather(1, idx), law.rate.gather(1, idx).to(law.conc.dtype)
            # the gamma draw underflows to 0 in the tail; z > 0 keeps the acceptance ratio finite
            z = (torch._standard_gamma(conc) / rate).clamp(min=self.eps)
            accept = (
                torch.ones_like(z, dtype=torch.bool)
                if law.weight_fn is None
                else torch.rand_like(z) < law.weight_fn(z)
            )
            return temperature * (z * (z + 2 * mass_T)).sqrt(), accept

        return _rejection_sample(nsamples, propose).detach()

    def sample(self, nsamples: int):
        samples = self._envelope_draw(nsamples, 0)
        return samples, self.get_log_prob(samples)

    def sample_outer(self, nsamples: int):
        samples = self._envelope_draw(nsamples, self.g_power)
        return samples, self.outer_log_prob(samples)

    def stratified_law(self) -> StratifiedLaw | None:
        return None if self.condition is None else self._law(self.g_power, collapse=True)

    def get_log_prob(self, y: torch.Tensor):
        y = y.clamp(min=self.eps)
        f = self.get_f(y)
        eta_density = pad_like(self.eta_density, y)
        log_C_eta = self._log_C_eta(y, self.get_energy(y))
        return f.clamp(min=self.tiny).log() - log_C_eta - eta_density.clamp(min=self.tiny).log()

    def get_f(self, y: torch.Tensor):
        temperature = pad_like(self.get_temperature(), y)
        chem_pot = pad_like(self.get_chemical_potential(), y)
        return self._occupation((self.get_energy(y) - chem_pot) / temperature)
