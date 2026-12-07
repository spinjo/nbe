import contextlib
import math
from dataclasses import dataclass

import torch
import torch.distributions as D
import torch.func
import torch.nn.functional as F
from torch.nn import Module, Parameter

from beans.bessel import bessel_z2k2e, bessel_zk1e
from beans.generator import (
    GammaMixture,
    RelativeKineticEnergyGenerator,
    kin_from_y,
    pad_like,
    sample_truncated_mixture,
    truncated_mixture_log_prob,
    window_log_mass,
    y_from_kin,
)
from beans.quadrature import MT_CRIT, get_nodes_weights, resolve_use_hermgauss

# g_p(y) = y^2*E(y)^(p-1)*f(y) = g_0(y)*E(y)^p; g_power is p.
G_MEASURE_POWERS = {"eta": 0, "number": 1, "energy": 2}
# nodes of moments_of's energy remainder at a shifted mass (fractional gamma powers, Laguerre)
_REMAINDER_QUAD = 64
ZETA3 = 1.2020569031595942
# sign of f in the 1 + sign f final-state factors: Bose enhancement, Pauli blocking, none (MB)
STATISTICS_SIGN = {"bose": 1, "fermi": -1, "boltzmann": 0}


def tilt_weight(y2: torch.Tensor, E: torch.Tensor, p: int) -> torch.Tensor:
    if p == 1:
        return y2
    return y2 / E if p == 0 else y2 * E


@dataclass(frozen=True)
class ParticleState:
    """Prepared per-control-point state of a LearnedParticle, batched (B, ...)."""

    gen_params: torch.Tensor  # (B, GammaMixture.num_params)
    mass_T: torch.Tensor  # (B, 1) effective mass / temperature
    eta_bare: torch.Tensor  # (B,) see LearnedParticle._eta_bare; full eta = eta_bare*norm
    norm: torch.Tensor | None  # (B,) fermion Pauli normalization; None without Pauli blocking
    # resolved per prepare(); re-resolving per call costs a device sync
    use_hermgauss: bool | torch.Tensor


class _DirectParams(Module):
    """One (out,) Parameter broadcast over the condition batch; forward ignores the condition."""

    def __init__(self, num_params: int, init_scale: float):
        super().__init__()
        self.generator_params = Parameter(init_scale * torch.randn(num_params))

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.generator_params.expand(condition.shape[0], -1)


def _head_bias(net: Module) -> torch.Tensor:
    """The head's output offset: the direct parameters, or an MLP's output bias."""
    return net.generator_params if isinstance(net, _DirectParams) else net.output_layer.bias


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


def per_sample_constants(consts, condition):
    """A species' natgrad constants as (B,) tensors on the rows of condition; a FrozenConstants
    snapshot is evaluated there, (1,) or 0-d constants are expanded."""
    if isinstance(consts, FrozenConstants):
        return consts.at(condition)
    b = condition.shape[0]
    return tuple(c.reshape(-1).expand(b) if c.numel() == 1 else c.reshape(-1) for c in consts)


class FrozenConstants:
    """A species' natgrad_constants frozen at clock logx, replayed on other rows: one kept value,
    or re-evaluated by constants_at where the species declares constants_per_row."""

    def __init__(self, particle, logx: float, condition: torch.Tensor):
        self.particle, self.logx, self.values = particle, float(logx), None
        if not particle.constants_per_row:
            values = particle.natgrad_constants(condition)
            assert all(bool((c == c.reshape(-1)[0]).all()) for c in values), (
                "natgrad_constants vary over the condition rows: constants_per_row is not declared"
            )
            self.values = tuple(c.reshape(-1)[:1].detach() for c in values)

    def at(self, condition: torch.Tensor):
        if self.values is None:
            return tuple(c.detach() for c in self.particle.constants_at(self.logx, condition))
        return tuple(c.expand(condition.shape[0]) for c in self.values)


class MarchedUnknown(Module):
    """What ODEStepper marches: a fit g(c, y) = forward(c, y, *natgrad_constants(c)) on rows y
    from its outer law. A species is stepped by its bath's collision term, any other unknown by
    its own step_term."""

    # the moments its pins hold, among those its parameters move independently: "n", "e"; "g"
    # where the fit is itself its moment, which joins the joint moment step beside pinned species
    pin_moments = ()
    track_error = True  # false: left out of the step's error estimate
    # true: natgrad_constants vary over the condition rows as a function of the clock and the row
    # alone (a per-row mass or clock), which constants_at evaluates
    constants_per_row = False
    solver_diag_shift = None  # natgrad damping of this unknown alone; None = the solver's

    def __init__(self):
        super().__init__()
        finfo = torch.finfo(torch.get_default_dtype())
        self.eps = finfo.eps
        self.tiny = finfo.tiny**0.2  # stay away from overflow

    def set_logx(self, logx: float):
        """Hook: move to the clock logx, before prepare()."""

    def start_at_equilibrium(self, condition: torch.Tensor):
        """Hook: put the parameters at the boundary equilibrium of the current clock; an unknown
        whose zero init already is that has nothing to do."""

    def natgrad_constants(self, condition: torch.Tensor):
        """theta-independent per-sample constants forward takes after (c, y)."""
        return ()

    def constants_at(self, logx: float, condition: torch.Tensor):
        """natgrad_constants at clock logx on the rows of condition, the live state untouched
        (FrozenConstants: a snapshot's constants at a replay's rows)."""
        return ()

    def row_mass(self, g: torch.Tensor, p: torch.Tensor):
        """(Ns,) g/p at the rows: the fit's mass over its outer law, at the prepared rows."""
        return g / p

    @torch.compiler.set_stance("force_eager")
    def fit_quantity(self, condition: torch.Tensor, y: torch.Tensor, params=None, consts=None):
        """Batched, autograd-differentiable twin of the per-sample forward, at the live parameters
        or a parameter dict, with the live natgrad_constants or a snapshot's (FrozenConstants)."""
        if consts is None:
            consts = self.natgrad_constants(condition)
        consts = per_sample_constants(consts, condition)
        if params is None:
            return torch.func.vmap(self)(condition, y, *consts)
        f = lambda c, yy, *k: torch.func.functional_call(self, params, (c, yy, *k))  # noqa: E731
        return torch.func.vmap(f)(condition, y, *consts)

    # the step recorder's per-unknown meters; None where the unknown has no moments
    def get_number_density(self):
        return None

    def get_energy_density(self):
        return None


class Window:
    """sample()'s proposal cut to the |p| window [y_lo, y_hi], (B, 1) per row or (B, n) per point;
    the cut's mass stays in the density, as any density serves an importance draw."""

    def __init__(self, particle, y_lo: torch.Tensor, y_hi: torch.Tensor):
        log_w, conc, rate, T, self.mass_T = particle._proposal_mixture()
        if not torch.is_tensor(T):  # a float fills on the device: no host copy
            T = y_lo.new_full((), T)
        self.mix, self.T = (log_w, conc, rate), pad_like(T.to(y_lo.dtype), y_lo)
        self.z_lo, self.z_hi = self._kin_T(y_lo), self._kin_T(y_hi)
        # -inf where the window holds none in fp64, so that it cannot be drawn
        self.log_mass = window_log_mass(*self.mix, self.z_lo, self.z_hi)

    def _kin_T(self, y):
        return torch.where(y.isinf(), y, kin_from_y(y / self.T, self.mass_T))

    def _log_jac(self, z):  # dz/dy = y/(E T)
        return y_from_kin(z, self.mass_T).log() - (z + self.mass_T).log() - self.T.log()

    def sample(self, nsamples: int):
        """(y, log q) (B, nsamples) of a per-row window (+inf: an empty one)."""
        z, log_q = sample_truncated_mixture(*self.mix, self.z_lo, self.z_hi, nsamples)
        return self.T * y_from_kin(z, self.mass_T), log_q + self._log_jac(z)

    def log_prob(self, y: torch.Tensor):
        """The cut density's log at y (B, n) (not masked outside the window: the caller knows
        which y lie inside); -inf where a window is empty."""
        z = self._kin_T(y)
        return truncated_mixture_log_prob(*self.mix, z, self.log_mass) + self._log_jac(z)


class AbstractParticle(MarchedUnknown):
    def __init__(
        self,
        mass: float,
        statistics: str,
        temperature: float,
        dofs: int = 1,
        mass0: float = 1.0,
        g_measure: str = "number",
        track_error: bool = True,
        pin_number: bool = True,
        pin_energy: bool = True,
    ):
        super().__init__()
        self._mass = mass
        self.mass0 = mass0
        self.temperature = temperature
        assert statistics in STATISTICS_SIGN, f"statistics {statistics!r}: bose, fermi, boltzmann"
        self.statistics = statistics
        self.sign = STATISTICS_SIGN[statistics]
        self.dofs = dofs
        self.g_measure = g_measure
        self.track_error = track_error
        self.pin_number, self.pin_energy = pin_number, pin_energy

        # callable -> mass^2 added to the vacuum mass^2, (B,) per row or a float (a self-energy, a
        # thermal (c T)^2); set before prepare(). Varying over the rows, it reads self.logx and
        # self.condition, and the species declares constants_per_row
        self.mass_shift = None
        self.logx = 0.0  # log freeze-out clock (logx=0 <-> x=1)
        self.equilibrium_partner = None  # non-learned reference; None = be your own reference
        # the bath's clock T = T0 tau(logx, condition), a float or (B,) per row (per-row energy
        # units: the species declares constants_per_row); None holds T0
        self.clock = None
        self.generator = None  # y-proposal; None on species carrying no mixture
        self.condition = None  # set by prepare()
        self.mass = None  # set by prepare(); theta-independent
        self._moments = None  # _prepared_moments' (n, e); prepare() resets it

    @property
    def is_bose(self):
        return self.sign > 0

    @property
    def is_fermi(self):
        # Pauli blocking; a boltzmann species is neither Bose nor Fermi
        return self.sign < 0

    def __repr__(self):
        stat = self.statistics.capitalize()
        return f"{stat}(mphys={self._mass},dofs={self.dofs},T0={self.temperature:.2e})"

    def _pinned(self, number: bool, energy: bool):
        """pin_moments of a head moving the number and the energy as given, less the pins off."""
        moves = (("n", number and self.pin_number), ("e", energy and self.pin_energy))
        return tuple(m for m, on in moves if on)

    def _species_kwargs(self):
        # the species identity an equilibrium partner must copy; g_measure is deliberately not here
        return dict(
            mass=self._mass,
            statistics=self.statistics,
            temperature=self.temperature,
            dofs=self.dofs,
            mass0=self.mass0,
        )

    def reinit_generator_params(self, sub_seed: int | None = None):
        """Redraw the learned generator in place; a particle without one has nothing to redraw."""

    @property
    def clock(self):
        return self._clock

    @clock.setter
    def clock(self, clock):
        # the reference sits at its owner's bath T, never at a learned one
        self._clock = clock
        if self.equilibrium_partner is not None:
            self.equilibrium_partner.clock = clock

    @contextlib.contextmanager
    def _at_clock(self, logx: float, condition: torch.Tensor):
        """The getters (get_mass, get_temperature, mass_shift) at another clock and rows; the
        prepared state stays."""
        saved = self.logx, self.condition
        self.logx, self.condition = float(logx), condition
        try:
            yield
        finally:
            self.logx, self.condition = saved

    def get_temperature(self):
        T = (
            self.temperature
            if self.clock is None
            else self.temperature * self.clock.tau(self.logx, self.condition)
        )
        return T * self.condition.new_ones(self.condition.shape[0])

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

    def row_mass(self, g: torch.Tensor, p: torch.Tensor):
        # p is g's own law, so g/p = int g dy = (2 pi^2/dofs) {2 eta, n, rho}[g_power] at every row:
        # from the moments, never the quotient of two values that underflow together in a tail
        moment = (
            lambda: 2 * self.get_eta_density(),
            self.get_number_density,
            self.get_energy_density,
        )
        return 2 * math.pi**2 / self.dofs * moment[self.g_power]().reshape(-1).expand_as(g)

    @property
    def moment_scale(self):
        """n = moment_scale * int y^2 f dy: an IS sum of number-units g/q over its rows, times
        this, estimates the closed-form moments."""
        return self.dofs / (2 * math.pi**2)

    def _mode_scale(self, f):
        # d ln f along the head's number coordinate: 1 - f (learned fermion), else 1
        return 1.0 - f if self.is_fermi else torch.ones_like(f)

    def pin_modes(self, y: torch.Tensor, f: torch.Tensor):
        """(..., len(pin_moments)) d ln f of the head's moment modes at y (leading dim the rows
        of the prepared state): s(p) for n, s(p) (E - ebar)/(ebar - m) for e beside n, s E/ebar
        for e alone (a T-only head, or the number pin off). The pin's minimum-norm move is a
        rescale + tilt in these, to O(f)."""
        s = self._mode_scale(f)
        n, e = self._prepared_moments()
        ebar = pad_like(e / n.clamp(min=self.tiny), y)
        E = self.get_energy(y)
        if "n" not in self.pin_moments:
            return (s * E / ebar).unsqueeze(-1)
        kin = (ebar - pad_like(self.mass, y)).clamp(min=self.tiny)
        return torch.stack([s, s * (E - ebar) / kin], dim=-1)[..., : len(self.pin_moments)]

    def _prepared_moments(self):
        """(n, e) (B,) of the prepared state, once per prepare: a fermion's are quadratures."""
        if self._moments is None:
            self._moments = tuple(m.reshape(-1) for m in self._number_and_energy())
        return self._moments

    def _number_and_energy(self):
        return self.get_number_density(), self.get_energy_density()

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

    def _proposal_mixture(self):
        """(log_weights, conc, rate) (B, K) in z = kin/T of sample()'s proposal, before any
        acceptance, with its T and m/T (B, 1): y = T sqrt(z (z + 2 m/T))."""
        raise NotImplementedError(f"{type(self).__name__} has no Gamma-mixture proposal")

    def window(self, y_lo: torch.Tensor, y_hi: torch.Tensor):
        """sample()'s proposal cut to [y_lo, y_hi] (Window)."""
        return Window(self, y_lo, y_hi)

    def _assert_prepared_at(self, n: int):
        assert self.mass is not None and self.mass.shape[0] in (1, n), (
            "natgrad_constants needs prepare() at one control point (optionally batched over "
            "identical samples, B==Ns, as the ODE stepper does)"
        )

    def _equilibrium_f(self, y: torch.Tensor):
        # exact closed-form equilibrium occupancy at the fixed (T0, mu=0) boundary
        energy = self.get_energy(y)
        return 1.0 / ((energy / self.temperature).exp() - self.sign)


class LearnedParticle(AbstractParticle):
    _INIT_SCALE = 0.1  # direct-params draw scale, shared by __init__ and reinit
    _PAULI_OVERSAMPLE = 2  # fermion proposals per requested sample before the Pauli acceptance

    def __init__(
        self,
        net: Module | None = None,
        *args,
        condition_dim: int = 0,
        generator_kwargs=None,
        freezeout_eta: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pin_moments = self._pinned(True, True)
        self.equilibrium_partner = EquilibriumParticle(**self._species_kwargs())
        self.freezeout_eta = freezeout_eta
        # n_0, the comoving massless number at mu = 0: freezeout_eta's number reference
        number = {"bose": ZETA3, "fermi": 0.75 * ZETA3, "boltzmann": 1.0}[self.statistics]
        self._massless_number = self.dofs * number / math.pi**2 * self.temperature**3

        inner_generator = GammaMixture(**(generator_kwargs or {}))
        self.generator = RelativeKineticEnergyGenerator(inner_generator, self.temperature)
        self.condition_dim = condition_dim

        head_size = inner_generator.num_params + int(freezeout_eta)  # its number output
        if condition_dim == 0:
            self.net = _DirectParams(head_size, self._INIT_SCALE)
            self._zero_corr(self.net.generator_params)
        else:
            self.net = net(in_channels=condition_dim, out_channels=head_size)

        self._state: ParticleState | None = None

    @property
    def eta_bare(self):
        # get_eta_density returns the full eta_bare*norm
        return None if self._state is None else self._state.eta_bare

    # freezeout_eta acts in these three methods alone: corr = ln(n/n_0), an extra output beside a
    # unit-number shape, so a fixed theta keeps n; by default corr is the logits' normalisation
    def _split_head(self, out: torch.Tensor):
        """(mixture params, corr) of a head output."""
        if self.freezeout_eta:  # the logits enter through softmax alone
            return out[..., :-1], out[..., -1]
        inner = self.generator.mixture  # a uniform logit shift carries into corr
        return out, inner.log_norm(out) - math.log(inner.n_dist)

    def _eta_bare(self, gen_params, mass_T, eta_eq, corr):
        """eta_eq e^corr, or under freezeout_eta n_0 e^corr / E_p[2E] (a Bose or MB n is n_0 e^corr,
        a fermion's to O(f)), corr clamped at half the exp range so e^(2 corr) stays finite."""
        bound = 0.5 * math.log(torch.finfo(corr.dtype).max)
        scale = corr.clamp(min=-bound, max=bound).exp()
        if not self.freezeout_eta:
            return eta_eq * scale
        mean_2E = (
            2 * (mass_T + self.generator.mixture.power_moment(gen_params, 1)) * self.temperature
        )
        return self._massless_number * scale / mean_2E

    def _shift_head_corr(self, head: torch.Tensor, delta: float):
        """corr += delta in place on a head (direct parameters or an MLP's output bias)."""
        if self.freezeout_eta:
            head[-1] += delta
        else:
            head[:] = self.generator.mixture.shift_log_norm(head, delta)

    def moments_of(self, condition: torch.Tensor, params: dict, consts: tuple, mass=None):
        """(n, e) (B,) at condition of a parameter snapshot and its natgrad_constants (per sample,
        or row-independent), by the closed forms, differentiable in params; mass (B,): e at
        E(y; mass), its own energy plus a quadrature of the small remainder (E - E_own) g."""
        net_params = {k.removeprefix("net."): v for k, v in params.items() if k.startswith("net.")}
        gen_params, corr = self._split_head(
            torch.func.functional_call(self.net, net_params, (condition,))
        )
        mass_T, eta_eq = per_sample_constants(consts, condition)
        mass_T = mass_T.reshape(-1, 1)
        m_T = mass_T.reshape(-1)
        eta_bare = self._eta_bare(gen_params, m_T, eta_eq, corr)
        T, gen = self.temperature, self.generator
        uh = resolve_use_hermgauss(gen.mixture.quadrature, mass_T=m_T)
        if not self.is_fermi:
            m1 = gen.mixture.power_moment(gen_params, 1)
            n = 2 * eta_bare * (m_T + m1) * T
            e = 2 * eta_bare * ((m_T * T) ** 2 + gen.square_moment(gen_params, mass_T))
            pauli = None
        else:
            params_f = (gen_params, mass_T, eta_bare.unsqueeze(-1))
            pauli = lambda yq: 1 / (1 + self._f_bare(yq, params_f))  # noqa: E731

            def fn(yq):  # 2 E f and 2 E^2 f in one pass
                E = self._energy(yq, mass_T)
                return torch.stack([2 * E, 2 * E.square()]) * pauli(yq)

            n, e = eta_bare * gen.general_moment(gen_params, fn, mass_T, use_hermgauss=uh)
        if mass is None:
            return n, e
        m_own2 = (mass_T * T).square()
        dm2 = mass.reshape(-1, 1).square() - m_own2

        def remainder(yq):  # 2 E_own (E - E_own) [x the Pauli weight], cancellation-free
            E_own = self._energy(yq, mass_T)
            out = 2 * E_own * dm2 / ((yq.square() + m_own2 + dm2).sqrt() + E_own)
            return out if pauli is None else out * pauli(yq)

        rem = eta_bare * gen.general_moment(
            gen_params, remainder, mass_T, use_hermgauss=uh, num_quad=_REMAINDER_QUAD
        )
        return n, e + torch.where(dm2.reshape(-1) == 0, 0.0, rem)

    def forward(
        self,
        condition: torch.Tensor,
        y: torch.Tensor,
        mass_T: torch.Tensor,
        eta_eq: torch.Tensor,
    ):
        """Per-sample g_p for vmap: scalar y/mass_T/eta_eq (natgrad_constants); net must not
        reduce over dim 0."""
        gen_params, corr = self._split_head(self.net(condition.unsqueeze(0)).squeeze(0))
        eta_bare = self._eta_bare(gen_params, mass_T, eta_eq, corr)
        f = self._physical_f(self._f_bare(y, (gen_params, mass_T, eta_bare)))
        # per-sample E via the vmap-safe _energy, never get_energy, which reads whole-batch state
        return self._tilt_y2(y, lambda: self._energy(y, mass_T)) * f

    def _physical_f(self, f_bare):
        return f_bare / (1 + f_bare) if self.is_fermi else f_bare

    def _energy(self, y, mass_T):
        # mass_T = m/T: 0-d on the vmap path, else one row per y row
        return self._energy_core(y, pad_like(mass_T, y) * self.temperature, self.tiny)

    @torch.compile
    def _f_bare_params(self, log_prob, y, mass_T, eta_bare):
        # eta_bare must already broadcast with y
        log_C_eta = self._log_C_eta(y.clamp(min=self.eps), self._energy(y, mass_T))
        return eta_bare * (log_prob + log_C_eta).exp()

    @torch.compile
    def _f_bare_kin(self, kin_prob, y, eta_bare):
        # eta_bare C_eta q_y with q_y = q_kin y/(E T): E cancels against C_eta = 4 pi^2 E/(dofs y^2)
        return eta_bare * kin_prob * (4 * math.pi**2 / (self.dofs * self.temperature)) / y

    def _f_bare(self, y, params=None):
        # params = (gen_params, mass_T, eta_bare) broadcasting with y; None reads the prepared state
        gen_params, mass_T, eta_bare = params or self._state_inputs(y)
        # the value path: no log, so an underflowing tail is an exact 0 with a finite gradient
        y = y.clamp(min=self.eps)
        return self._f_bare_kin(self.generator.kin_prob(gen_params, y, mass_T), y, eta_bare)

    def natgrad_constants(self, condition: torch.Tensor):
        # theta-independent per-sample constants for forward, detached: (m/T, eta_eq), so a frozen
        # (params, consts) snapshot replays its own reference
        n = condition.shape[0]
        self._assert_prepared_at(n)
        mass_T = (self.mass / self.temperature).expand(n).detach()
        return mass_T, self.equilibrium_partner.eta_density.expand(n).detach()

    def constants_at(self, logx: float, condition: torch.Tensor):
        with self._at_clock(logx, condition):
            mass = self.get_mass()
        eta_eq = self.equilibrium_partner.eta_density_at(logx, condition)
        return mass / self.temperature, eta_eq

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
        # corr starts at 0: eta_bare = eta_eq, or n = n_0 under freezeout_eta
        self._shift_head_corr(gp, -float(self._split_head(gp)[1]))

    @torch.no_grad()
    def shift_corr(self, delta: float):
        """f_bare -> e^delta f_bare at a fixed shape, on every row: corr += delta on the direct
        parameters or on an MLP head's output bias."""
        self._shift_head_corr(_head_bias(self.net), delta)

    def prepare(self, condition: torch.Tensor):
        self.equilibrium_partner.prepare(condition)
        self.condition, self._moments = condition, None
        self.mass = self.get_mass()
        mass_T = self.mass.unsqueeze(-1) / self.temperature  # (B, 1)

        gen_params, corr = self._split_head(self.net(condition))
        eta_eq = self.equilibrium_partner.eta_density
        eta_bare = self._eta_bare(gen_params, mass_T.reshape(-1), eta_eq, corr)

        uh = resolve_use_hermgauss(self.generator.mixture.quadrature, mass_T=mass_T.reshape(-1))
        norm = None
        if self.is_fermi:  # int q = E_p_bare[1/(1+f_bare)], for sampling only, not the loss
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
        log_weights, conc, rate = self.generator.mixture.unpack(self._state.gen_params)
        return log_weights.exp(), conc, rate

    def _physical_moment(self, g_func: callable):
        # a fermion's E_p_bare[g w], w = 1/(1+f_bare): bare moments to physical-f ones
        s = self._state
        return self.generator.general_moment(
            s.gen_params,
            lambda y: g_func(y) / (1 + self._f_bare(y)),
            s.mass_T,
            use_hermgauss=s.use_hermgauss,
        )

    def _y2_moment(self):
        s = self._state
        if not self.is_fermi:  # the energy reweight is baked into gen_params: closed form, exact
            return self.generator.square_moment(s.gen_params, s.mass_T)
        return self._physical_moment(lambda y: y**2)

    def get_eta_density(self):
        return self.eta_bare * self._state.norm if self.is_fermi else self.eta_bare

    def get_energy_density(self):
        mass2_weight = self._state.norm * self.mass**2 if self.is_fermi else self.mass**2
        return 2 * self.eta_bare * (mass2_weight + self._y2_moment())

    def get_pressure_density(self):
        return 2 / 3 * self.eta_bare * self._y2_moment()

    def get_number_density(self):
        """Bose or MB: n = 2 eta <E> in closed form, like its energy; a fermion's by quadrature."""
        if not self.is_fermi:
            return 2 * self.eta_bare * self.tilt_norm(1)
        return self.eta_bare * self._physical_moment(lambda y: 2 * self.get_energy(y))

    def _number_and_energy(self):
        if not self.is_fermi:
            return super()._number_and_energy()
        E = self.get_energy  # a fermion's two quadratures in one pass
        moments = self._physical_moment(lambda y: torch.stack([2 * E(y), 2 * E(y).square()]))
        return self.eta_bare * moments

    def _mixture_draw(self, nsamples: int, power: int):
        # E = m + T*z is affine, so the E^p tilt is again a Gamma mixture; fermions reject by f_bare
        s = self._state
        lw, conc, rate = self._law_mixture(s.gen_params, s.mass_T, power)

        def draw(n):
            z = self.generator.mixture.sample(lw, conc, rate, n)
            return self.generator._y_from_kin_T(z, pad_like(s.mass_T, z))

        if not self.is_fermi:
            return draw(nsamples).detach()
        n_try = self._PAULI_OVERSAMPLE * nsamples

        def propose():
            samples_bare = draw(n_try)
            accept_prob = 1 / (1 + self._f_bare(samples_bare))
            return samples_bare, accept_prob > torch.rand_like(accept_prob)

        return _rejection_sample(nsamples, propose).detach()

    def sample(self, nsamples: int):
        samples = self._mixture_draw(nsamples, 0)
        return samples, self.get_log_prob(samples)

    def tilt_norm(self, power: int):
        # Bose or MB: exact closed form <E^power> without building tilt_energy's expanded table
        if self.is_fermi:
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
            return self.generator.mixture.unpack(gen_params)
        return self.generator.tilt_energy(gen_params, mass_T, power=power)

    def _proposal_mixture(self):
        s = self._state
        return (*self._law_mixture(s.gen_params, s.mass_T, 0), self.temperature, s.mass_T)

    def sample_outer(self, nsamples: int):
        samples = self._mixture_draw(nsamples, self.g_power)
        return samples, self.outer_log_prob(samples)

    def _state_inputs(self, y: torch.Tensor):
        # prepared (gen_params, mass_T, eta_bare) shaped to broadcast with y
        s = self._state
        return s.gen_params, s.mass_T, pad_like(s.eta_bare, y)

    def get_log_prob(self, y: torch.Tensor):
        if self.is_fermi:
            return self.get_f_and_log_prob(y)[1]
        s = self._state
        return self.generator.log_prob(s.gen_params, y.clamp(min=self.eps), s.mass_T)

    def get_f(self, y: torch.Tensor):
        return self._physical_f(self._f_bare(y))

    def get_f_and_log_prob(self, y: torch.Tensor):
        # one mixture evaluation: f_bare = eta_bare C_eta^-1 times the mixture's density
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        log_prob = self.generator.log_prob(gen_params, y.clamp(min=self.eps), mass_T)
        f_bare = self._f_bare_params(log_prob, y, mass_T, eta_bare)
        if self.is_fermi:
            norm = pad_like(self._state.norm.clamp(min=self.tiny), y)
            log_prob = log_prob - torch.log1p(f_bare) - norm.log()
        return self._physical_f(f_bare), log_prob


def kseries_scaled_moments(temperature, chemical_potential, mass, dofs, k):
    """(log s, (eta, n, rho, P) / s) of the ideal gas f = sum_k e^(-k (E-mu)/T) over the k given,
    s = e^((mu-m)/T) its leading Boltzmann factor: the scaled moments stay finite at any m/T, where
    the moments underflow. k = 1..n_dist is the Bose gas, convergent only for mu < mass; k = 1
    alone is the Maxwell-Boltzmann gas, at any mu."""
    T, mu, m = temperature.unsqueeze(-1), chemical_potential.unsqueeze(-1), mass.unsqueeze(-1)
    log_s = (mu - m) / T
    arg = k * (m / T)
    # e^(k mu/T) K(z) = e^(k (mu-m)/T) e^z K(z): finite where K underflows; s carries k = 1
    common = dofs * torch.exp((k - 1) * log_s) / (2 * math.pi**2)
    zk1 = bessel_zk1e(arg)
    z2k2 = bessel_z2k2e(arg)
    eta = (T**2 * common / (2 * k**2) * zk1).sum(-1)
    number = (T**3 * common / k**3 * z2k2).sum(-1)
    pressure = (T**4 * common / k**4 * z2k2).sum(-1)
    return log_s.squeeze(-1), (eta, number, 3 * pressure + 2 * mass**2 * eta, pressure)


def _unscaled(log_s, scaled):
    return tuple(log_s.exp() * t for t in scaled)


def kseries_moments(temperature, chemical_potential, mass, dofs, k):
    """(eta, n, rho, P) of kseries_scaled_moments, unscaled."""
    return _unscaled(*kseries_scaled_moments(temperature, chemical_potential, mass, dofs, k))


class EquilibriumParticle(AbstractParticle):
    _DEGENERATE_DEG = 6.0  # (mu-m)/T above which the fixed Laguerre quadrature degrades
    _DEGENERATE_NLAG = 128  # exact to deg~30; quadrature.NUM_MAX caps it per rule and dtype
    _TRAW_CLAMP = 50.0  # clamp on the log-temperature channel (exp guard)
    _ENVELOPE_OVERSAMPLE = 2  # proposals per requested sample before the envelope acceptance
    _PAULI_OVERSAMPLE = 2  # extra factor for fermions: the Pauli acceptance

    def __init__(
        self,
        *args,
        net: Module | None = None,
        learn_temperature: bool = False,
        learn_chemical_potential: bool = False,
        freezeout_eta: bool = False,
        condition_dim: int = 0,
        n_dist: int = 100,
        num_quad: int = 16,
        quadrature: str = "adaptive",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_quad = num_quad
        self.condition_dim = condition_dim
        # callable(particle) -> mass, for a mass_shift that reads the particle's own moments
        self.mass_solver = None
        assert quadrature in ("laggauss", "hermgauss", "adaptive"), f"quadrature={quadrature!r}"
        self.quadrature = quadrature  # the fermion moments' rule; adaptive: per row at its m/T
        # independent channels: mu alone holds T at get_temperature() (the bath T)
        self.learn_temperature = learn_temperature
        self.learn_chemical_potential = learn_chemical_potential
        # freezeout_eta: mu's raw output is ln z = (mu - m)/T instead of mu/T0, constant for a
        # decoupled species and O(1)-independent of ln T at any m/T (start_at_equilibrium puts it
        # at mu = 0)
        if freezeout_eta and not learn_chemical_potential:
            raise ValueError("freezeout_eta holds the number through mu: learn_chemical_potential")
        self.freezeout_eta = freezeout_eta

        if not self.is_fermi:  # f = sum_k e^(-k (E-mu)/T); boltzmann is its k = 1 term alone
            n_k = n_dist if self.is_bose else 1
            self.register_buffer("k", torch.arange(1, n_k + 1).double().unsqueeze(0))

        # a learnable (T, mu) particle is a 1-2 param natgrad fit; init 0 starts it at (T0, mu~0)
        if self.learned:
            out_channels = int(self.learn_temperature) + int(learn_chemical_potential)
            # mu alone moves e only along with n, T alone n only along with e
            self.pin_moments = self._pinned(learn_chemical_potential, learn_temperature)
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
            )

        # state set by prepare()
        self.eta_density = None  # with log_eta_density, its log at any m/T
        self.number_density = None
        self.energy_density = None
        self.pressure_density = None
        # the envelope's k-categorical logits keyed by tilt power; no tilted entry at p == 0
        self.mix_logits = {}
        self._temperature_per_condition = None  # used iff learn_temperature
        self._chem_pot_per_condition = None  # used iff learn_chemical_potential

    @property
    def learned(self):
        return self.learn_temperature or self.learn_chemical_potential

    @property
    def _exact_bose(self):
        """A massless Bose species at mu = 0 runs the exact 1/expm1 law; the k-series is low at
        small y."""
        return (
            self.is_bose
            and self._mass == 0.0
            and self.mass_shift is None
            and not self.learn_chemical_potential
        )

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

    @property
    def eta_density(self):
        return self._eta_density

    @eta_density.setter
    def eta_density(self, value):
        # an eta set outside prepare (a mass solve's trial, a kinetic-mass override) brings its own
        # log; prepare then sets the exact one from the scaled moments, finite at any m/T
        self._eta_density = value
        self.log_eta_density = None if value is None else value.log()

    def _occupation(self, arg: torch.Tensor):
        # f at (E-mu)/T = arg; k on a leading axis, so arg may be a vmapped scalar or a batched grid
        if self.is_fermi:
            return torch.sigmoid(-arg)
        if self._exact_bose:
            return 1.0 / torch.expm1(arg)
        k = self.k.reshape(-1, *([1] * arg.ndim))
        return torch.exp(-k * arg).sum(dim=0)

    def _log_occupation(self, arg: torch.Tensor):
        # log f, exact where f underflows: -log expm1(a) = -(a + log(-expm1(-a))) holds digits at
        # small and large a alike
        if self.is_fermi:
            return F.logsigmoid(-arg)
        if self._exact_bose:
            return -(arg + torch.log(-torch.expm1(-arg)))
        k = self.k.reshape(-1, *([1] * arg.ndim))
        return torch.logsumexp(-k * arg, dim=0)

    def _T_mu_from_params(self, params: torch.Tensor, mass: torch.Tensor, temperature=None):
        # params[..., 0] is log(T/T0), params[..., 1] is mu/T0 (freezeout_eta: ln z = (mu - m)/T)
        # pre-clamp; mu alone sits at [..., 0]; a fixed T is get_temperature(), the bath T
        if self.learn_temperature:
            T = (
                self.temperature
                * params[..., 0].clamp(min=-self._TRAW_CLAMP, max=self._TRAW_CLAMP).exp()
            )
        else:
            T = temperature * torch.ones_like(params[..., 0])
        if not self.learn_chemical_potential:
            return T, torch.zeros_like(T)
        raw = params[..., int(self.learn_temperature)]
        if self.freezeout_eta:  # raw = ln z = (mu - m)/T
            ln_z = -F.softplus(-raw) if self.is_bose else raw  # Bose z < 1, Fermi / MB any z
            return T, mass + T * ln_z
        mu = self.temperature * raw
        if self.is_bose:  # mu < mass, no Bose-Einstein condensate divergence
            mu = mass - F.softplus(mass - mu)
        return T, mu

    def prepare(self, condition: torch.Tensor):
        self.condition, self._moments = condition, None
        if self.equilibrium_partner is not None:
            self.equilibrium_partner.prepare(condition)
        if self.mass_solver is not None:
            assert not self.learned, "a self-consistent mass solve assumes fixed T, mu"
            self.mass = self.mass_solver(self)
        else:  # a mass_shift reading no own moments (a per-row or thermal m^2) needs no solve
            self.mass = self.get_mass()

        if self.learned:
            fixed_T = None if self.learn_temperature else self.get_temperature()
            T, mu = self._T_mu_from_params(self.net(condition), self.mass, fixed_T)
            self._temperature_per_condition = T
            if self.learn_chemical_potential:
                self._chem_pot_per_condition = mu

        mass = self.mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        chem_pot = self.get_chemical_potential().unsqueeze(-1)

        log_s, scaled = self._get_equi_scaled_moments(
            temperature=temperature, chemical_potential=chem_pot, mass=mass
        )
        moments = _unscaled(log_s, scaled)
        self.eta_density, self.number_density, self.energy_density, self.pressure_density = moments
        self.log_eta_density = log_s + scaled[0].log()

        if not self.is_fermi and not self._exact_bose:  # the exact law needs no k-series
            mu_T = chem_pot / temperature
            arg = self.k * mass / temperature  # a_k = k*m/T
            # the pre-acceptance k-categorical, built so the accepted k-marginal is propto eta_k
            sqrt_piarg2, sigma = self._envelope_split(arg)
            log_weights = self.k * mu_T - arg - 2 * self.k.log() + torch.log1p(sqrt_piarg2)
            self.mix_logits = {0: log_weights}
            # norm_env = E[E^p]_env makes the accepted k-marginal propto g_p; only g_power is built
            if self.g_power:
                _, comp_w = self._energy_tilt_terms(mass, temperature / self.k, sigma, self.g_power)
                norm_env = comp_w.sum(-1).clamp(min=self.tiny).log()
                self.mix_logits[self.g_power] = log_weights + norm_env

    def forward(
        self, condition: torch.Tensor, y: torch.Tensor, mass: torch.Tensor, temperature=None
    ):
        """Per-sample g_p for vmap; shares _occupation with get_f."""
        params = self.net(condition.unsqueeze(0)).squeeze(0)
        T, mu = self._T_mu_from_params(params, mass, temperature)
        energy = self._energy_core(y, mass, self.tiny)  # vmap-safe: built from the per-sample mass
        return self._tilt_y2(y, lambda: energy) * self._occupation((energy - mu) / T)

    @torch.no_grad()
    def start_at_equilibrium(self, condition: torch.Tensor):
        """Fugacity coordinates: mu's output (direct parameter or head bias) at ln z = -m/T of the
        prepared state, i.e. mu = 0 as the (T0, mu/T0) coordinates' zero init; mean over rows."""
        if not self.freezeout_eta:
            return
        self.prepare(condition)
        xi = -(self.mass / self.get_temperature()).mean()
        if self.is_bose:  # raw with -softplus(-raw) = xi
            xi = xi - torch.log(-torch.expm1(xi))
        _head_bias(self.net)[int(self.learn_temperature)] = xi
        self.prepare(condition)

    def _mode_scale(self, f):
        # d ln f / d(mu/T) = 1 +- f
        return 1.0 + self.sign * f

    def moments_of(self, condition: torch.Tensor, params: dict, consts: tuple, mass=None):
        """(n, e) (B,) at condition of a parameter snapshot and its natgrad_constants (mass, and T
        unless learned; per sample, or row-independent), differentiable in params; mass (B,): e at
        E(y; mass), its own energy plus a quadrature of the remainder (E - E_own) f (_remainder)."""
        net_params = {k.removeprefix("net."): v for k, v in params.items() if k.startswith("net.")}
        out = torch.func.functional_call(self.net, net_params, (condition,))
        consts = per_sample_constants(consts, condition)
        m_own = consts[0]
        fixed_T = None if self.learn_temperature else consts[1]
        T, mu = self._T_mu_from_params(out, m_own, fixed_T)
        moments = self._get_equi_moments(
            temperature=T.unsqueeze(-1),
            chemical_potential=mu.unsqueeze(-1),
            mass=m_own.unsqueeze(-1),
        )
        n, e = moments[1], moments[2]
        if mass is None:
            return n, e
        dm2 = mass.reshape(-1).square() - m_own.square()
        rem = self._per_rule(m_own / T, lambda herm: self._remainder(T, m_own, mu, dm2, herm))
        return n, e + torch.where(dm2 == 0, 0.0, rem)

    def _per_rule(self, mass_T, fn):
        """fn(use_hermgauss) by the quadrature rule; adaptive: both rules, one value per row by its
        m/T, with no host sync."""
        if self.quadrature != "adaptive":
            return fn(self.quadrature == "hermgauss")
        herm = mass_T.abs() > MT_CRIT
        h, lag = fn(True), fn(False)
        if isinstance(h, tuple):
            return tuple(torch.where(herm, a, b) for a, b in zip(h, lag, strict=True))
        return torch.where(herm, h, lag)

    def _remainder(self, T, m_own, mu, dm2, use_hermgauss):
        """(B,) the energy remainder int (E - E_own) f of a mass shift dm2 = m^2 - m_own^2 by the
        quadrature rule use_hermgauss picks: zeta = (E_own - m_own)/T, y^2 dy = T^3 (zeta + m/T)
        sqrt(zeta (zeta + 2 m/T)) dzeta, the rule's weight e^-zeta taken out of f."""
        zeta, w = get_nodes_weights(
            _REMAINDER_QUAD, dtype=T.dtype, device=T.device, use_hermgauss=use_hermgauss
        )
        T_, m_T, mu_T = T.unsqueeze(-1), (m_own / T).unsqueeze(-1), (mu / T).unsqueeze(-1)
        y2 = T_.square() * zeta * (zeta + 2 * m_T)
        E_own = T_ * (zeta + m_T)
        dE = dm2.unsqueeze(-1) / (
            (y2 + m_own.unsqueeze(-1).square() + dm2.unsqueeze(-1)).sqrt() + E_own
        )
        f_lag = (self._occupation(zeta + m_T - mu_T).log() + zeta).exp()
        jac = T_**3 * (zeta + m_T) * (zeta * (zeta + 2 * m_T)).sqrt()
        return self.dofs / (2 * math.pi**2) * (w * jac * f_lag * dE).sum(-1)

    def natgrad_constants(self, condition: torch.Tensor):
        # theta-independent per-sample constants: the effective mass, and a T that is not learned
        n = condition.shape[0]
        self._assert_prepared_at(n)
        if self.learn_temperature:
            return (self.mass.expand(n).detach(),)
        return self.mass.expand(n).detach(), self.get_temperature().expand(n).detach()

    def constants_at(self, logx: float, condition: torch.Tensor):
        assert self.mass_solver is None, (
            "a self-consistent mass reads the species' state, not its rows"
        )
        with self._at_clock(logx, condition):
            mass, T = self.get_mass(), self.get_temperature()
        return (mass,) if self.learn_temperature else (mass, T)

    def eta_density_at(self, logx: float, condition: torch.Tensor):
        """(B,) eta_density of a fixed-(T, mu) reference (a learned species' equilibrium partner) at
        clock logx on the rows of condition, without prepare."""
        assert not (self.learn_temperature or self.learn_chemical_potential), "a fixed reference"
        with self._at_clock(logx, condition):
            mass, T, mu = self.get_mass(), self.get_temperature(), self.get_chemical_potential()
        log_s, scaled = self._get_equi_scaled_moments(
            temperature=T.unsqueeze(-1),
            chemical_potential=mu.unsqueeze(-1),
            mass=mass.unsqueeze(-1),
        )
        return log_s.exp() * scaled[0]

    def _get_equi_moments(self, temperature, chemical_potential, mass):
        return _unscaled(*self._get_equi_scaled_moments(temperature, chemical_potential, mass))

    def _get_equi_scaled_moments(self, temperature, chemical_potential, mass):
        """(log s, (eta, n, rho, P) / s), s = e^((mu-m)/T): the moments' Boltzmann factor apart, so
        a heavy species keeps its log moments where the moments themselves underflow."""
        if self._exact_bose:  # zeta(2), zeta(3), zeta(4) closed forms; rho = 3P
            T = temperature.squeeze(-1)
            pressure = self.dofs * math.pi**2 / 90 * T**4
            eta, number = self.dofs * T**2 / 24, self.dofs * ZETA3 / math.pi**2 * T**3
            return torch.zeros_like(T), (eta, number, 3 * pressure, pressure)
        if not self.is_fermi:
            log_s, scaled = kseries_scaled_moments(
                temperature, chemical_potential, mass, self.dofs, self.k.reshape(-1)
            )
            return log_s.squeeze(-1), tuple(t.squeeze(-1) for t in scaled)

        mass_T = mass / temperature
        mu_T = chemical_potential / temperature
        log_s = (mu_T - mass_T).squeeze(-1)
        # a degenerate Fermi surface sits off the Laguerre exp(-zeta) support: escalate the nodes
        n_lag = self.num_quad
        # the host sync behind the max() is skipped unless mu is learned
        if self.learn_chemical_potential and bool((mu_T - mass_T).max() > self._DEGENERATE_DEG):
            n_lag = max(self.num_quad, self._DEGENERATE_NLAG)
        moments = lambda herm: self._fermi_moments(  # noqa: E731
            temperature, mass, mass_T, mu_T, n_lag, herm
        )
        return log_s, self._per_rule(mass_T.squeeze(-1), moments)

    def _fermi_moments(self, temperature, mass, mass_T, mu_T, n_lag, use_hermgauss):
        # the moments over their Boltzmann factor e^(mu_T - mass_T)
        lg_nodes, lg_weights = get_nodes_weights(
            n_lag, dtype=mass_T.dtype, device=mass_T.device, use_hermgauss=use_hermgauss
        )
        zeta = lg_nodes.unsqueeze(0)
        lg_weights = lg_weights.unsqueeze(0)

        sqrt = (zeta * (zeta + 2 * mass_T)).sqrt()
        pauli = self._pauli_block(zeta, mass_T, mu_T)
        common = self.dofs / (2 * math.pi**2)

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

    def _envelope_mixture(self, mass, temperature, mass_T, power: int):
        """(logits, conc, rate) of the E^power-tilted Gamma-mixture envelope in z = kin/T, one row
        per control point: the k-categorical times each k's Gamma(2)/Gamma(3/2) tilt terms."""
        n = mass.shape[0]
        if not self.is_fermi:
            k_vec = self.k.expand(n, -1)  # (n, n_dist)
            log_pi = self.mix_logits[power]
        else:
            k_vec = mass.new_ones(n, 1)
            log_pi = torch.zeros_like(k_vec)  # trivial (single, k==1) marginal

        _, sigma = self._envelope_split(k_vec * mass_T)
        concs_list, comp_w = self._energy_tilt_terms(mass, temperature / k_vec, sigma, power)
        # comp_w is (n, n_k, 2*(power+1))
        norm_k = comp_w.sum(-1, keepdim=True).clamp(min=self.tiny)
        log_p = (comp_w / norm_k).clamp(min=self.tiny).log()
        concs = torch.cat([mass.new_full((1,), c) for c in concs_list])  # fills: no host copy
        n_k, n_c = k_vec.shape[-1], concs.shape[0]
        logits = (log_pi.unsqueeze(-1) + log_p).reshape(n, -1)
        conc = concs.view(1, 1, n_c).expand(n, n_k, n_c).reshape(n, -1)
        rate = k_vec.unsqueeze(-1).expand(n, n_k, n_c).reshape(n, -1)
        return logits, conc, rate

    def _envelope_draw(self, nsamples: int, power: int):
        """Rejection draw from the E^power-tilted equilibrium law: the Gamma-mixture envelope in z,
        accepted by the massive A-factor (times the Pauli block for fermions), mapped z -> y."""
        mass = self.mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature
        logits, conc, rate = self._envelope_mixture(mass, temperature, mass_T, power)
        mix = D.Categorical(logits=logits, validate_args=False)

        def accept_prob(z):
            A = (z + 2 * mass_T).sqrt() / (z.sqrt() + (2 * mass_T).sqrt())
            return A * self._pauli_block(z, mass_T, mu_T) if self.is_fermi else A

        n_try = self._ENVELOPE_OVERSAMPLE * nsamples
        if self.is_fermi:  # the Pauli acceptance collapses ~exp(-(mu-m)/T) when degenerate
            n_try *= self._PAULI_OVERSAMPLE

        def propose():
            idx = mix.sample((n_try,)).transpose(0, 1)  # (batch, n_try)
            conc_i, rate_i = conc.gather(1, idx), rate.gather(1, idx).to(conc.dtype)
            # the gamma draw underflows to 0 in the tail; z > 0 keeps the acceptance ratio finite
            z = (torch._standard_gamma(conc_i) / rate_i).clamp(min=self.eps)
            accept = torch.rand_like(z) < accept_prob(z)
            return temperature * y_from_kin(z, mass_T), accept

        return _rejection_sample(nsamples, propose).detach()

    def _exact_bose_draw(self, nsamples: int, power: int):
        """y = T Gamma(2+p)/k, k ~ Zipf(2+p) (Devroye's rejection): exactly y^(1+p) f_BE."""
        T = self.get_temperature().unsqueeze(-1)
        a = 2.0 + power
        b = 2.0 ** (a - 1)
        n_try = self._ENVELOPE_OVERSAMPLE * nsamples

        def propose():
            u = torch.rand(T.shape[0], n_try, dtype=T.dtype, device=T.device).clamp(min=self.tiny)
            k = torch.floor(u.pow(-1.0 / (a - 1)))
            t = (1 + 1 / k).pow(a - 1)
            accept = torch.rand_like(u) * k * (t - 1) / (b - 1) <= t / b
            z = (torch._standard_gamma(torch.full_like(u, a)) / k).clamp(min=self.eps)
            return T * z, accept

        return _rejection_sample(nsamples, propose).detach()

    def _draw(self, nsamples: int, power: int):
        if self._exact_bose:
            return self._exact_bose_draw(nsamples, power)
        return self._envelope_draw(nsamples, power)

    def sample(self, nsamples: int):
        samples = self._draw(nsamples, 0)
        return samples, self.get_log_prob(samples)

    def _proposal_mixture(self):
        mass = self.mass.unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        if self._exact_bose:  # y f_BE = sum_k e^(-k y/T) y: Gamma(2, k) at weight k^-2
            k = self.k.expand(mass.shape[0], -1)
            return -2 * k.log(), torch.full_like(k, 2.0), k, temperature, mass_T
        return (*self._envelope_mixture(mass, temperature, mass_T, 0), temperature, mass_T)

    def sample_outer(self, nsamples: int):
        samples = self._draw(nsamples, self.g_power)
        return samples, self.outer_log_prob(samples)

    def get_log_prob(self, y: torch.Tensor):
        return self.get_f_and_log_prob(y)[1]

    def get_f(self, y: torch.Tensor):
        temperature = pad_like(self.get_temperature(), y)
        chem_pot = pad_like(self.get_chemical_potential(), y)
        return self._occupation((self.get_energy(y) - chem_pot) / temperature)

    def get_f_and_log_prob(self, y: torch.Tensor):
        # one occupation series for both, in log space: the law is f over C_eta and eta, at
        # |p| >= eps, exact where f and eta underflow
        y = y.clamp(min=self.eps)
        temperature = pad_like(self.get_temperature(), y)
        chem_pot = pad_like(self.get_chemical_potential(), y)
        energy = self.get_energy(y)
        log_f = self._log_occupation((energy - chem_pot) / temperature)
        log_prob = log_f - self._log_C_eta(y, energy) - pad_like(self.log_eta_density, y)
        return log_f.exp(), log_prob
