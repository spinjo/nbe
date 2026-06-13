import math
from dataclasses import dataclass

import torch
import torch.distributions as D
import torch.func
import torch.nn.functional as F
from torch.nn import Module, Parameter

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.generator import GammaMixture, RelativeKineticEnergyGenerator, _pad_like
from beans.laggauss import get_nodes_weights


@dataclass(frozen=True)
class ParticleState:
    """The prepared per-control-point state of a LearnedParticle: everything the density kernel
    needs, owned in one place. Built once by prepare() (cached, batched (B, ...)); the natgrad
    forward() builds the same quantities per-sample from live theta instead of reading this."""

    gen_params: torch.Tensor  # (B, Na) mixture params
    mass_T: torch.Tensor  # (B, 1) effective mass / temperature
    eta_bare: torch.Tensor  # (B,) bare amplitude (dynamic eta = eta_equi/norm for fermions)
    norm: torch.Tensor | None = None  # (B,) fermion Pauli normalization; None for bosons


class _DirectParams(Module):
    """natgrad "model" at num_rho=0: one (Na,) Parameter broadcast over the (Ns,) rho batch.

    `forward` is a pure broadcast (no rho dependence), so Np == Na with an identity VJP.
    """

    def __init__(self, num_params: int, init_scale: float):
        super().__init__()
        assert num_params > 0, "num_params must be positive"
        self.generator_params = Parameter(init_scale * torch.randn(num_params))

    def forward(self, rho: torch.Tensor) -> torch.Tensor:  # (Ns, num_rho) -> (Ns, Na)
        return self.generator_params.expand(rho.shape[0], -1)


def _rejection_sample(nsamples, propose):
    samples, accept = propose()
    batchsize = samples.shape[0]
    device, dtype = samples.device, samples.dtype
    result = torch.empty(batchsize, nsamples + 1, device=device, dtype=dtype)
    counts = torch.zeros(batchsize, dtype=torch.long, device=device)

    while True:
        cumcount = accept.long().cumsum(dim=-1) - 1
        abs_pos = counts.unsqueeze(-1) + cumcount
        valid = accept & (abs_pos < nsamples)
        idx = torch.where(valid, abs_pos, torch.full_like(abs_pos, nsamples))
        result.scatter_(-1, idx, samples)
        counts = counts + valid.sum(dim=-1)
        if counts.min().item() >= nsamples:
            break
        samples, accept = propose()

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
        scale: float = 1,
    ):
        super().__init__()
        self._mass = mass
        self.mass0 = mass0
        self._temperature = temperature
        self.chem_pot = chem_pot
        self._is_boson = is_boson
        self.sign = 1 if is_boson else -1
        self._dofs = dofs

        assert scale >= 0
        self.scale = scale

        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny ** 0.2  # stay away from overflow
        self.y_min = self.eps

        def no_thermal_mass():
            return 0.0

        self._thermal_mass_func = no_thermal_mass
        self.rho = None  # set by prepare()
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

    def get_temperature(self):
        return self.temperature * self.rho.new_ones(self.rho.shape[0])

    def get_chemical_potential(self):
        return self.chem_pot * self.rho.new_ones(self.rho.shape[0])

    def set_thermal_mass_func(self, func):
        self._thermal_mass_func = func

    def get_mass(self, neglect_thermal=False):
        assert self._thermal_mass_func is not None, "Thermal mass function not set"
        # x=1 placeholder until time-dependence (phi4/neff) is reintroduced under rho semantics
        x = self.rho.new_ones(self.rho.shape[0])
        vacuum_mass = x * self._mass / self.mass0
        thermal_mass = 0.0 if neglect_thermal else self._thermal_mass_func()
        effective_mass = (vacuum_mass**2 + thermal_mass**2).clamp(min=self.tiny).sqrt()
        return effective_mass

    @staticmethod
    def _energy_core(y: torch.Tensor, mass: torch.Tensor, tiny: float):
        return (y**2 + mass**2).clamp(min=tiny).sqrt()

    def get_energy(self, y: torch.Tensor):
        return self._energy_core(y, _pad_like(self.mass, y), self.tiny)

    def _log_C_eta(self, y: torch.Tensor, energy: torch.Tensor):
        # single source for C_eta = 4 pi^2 E/(dofs y^2); callers pass their own (clamped) y and energy
        return math.log(4 * math.pi**2 / self.dofs) + energy.log() - 2 * y.log()

    def get_log_C_eta(self, y: torch.Tensor):
        y = y.clamp(min=self.y_min)
        return self._log_C_eta(y, self.get_energy(y))

    def get_Phi(self, y: torch.Tensor):
        f = self.get_f(y)
        return torch.log1p(self.sign * f) - torch.log(f)


class LearnedParticle(AbstractParticle):
    def __init__(
        self,
        net: Module | None = None,
        *args,
        num_rho: int = 0,
        force_mlp: bool = False,
        freeze_eta: bool = True,
        generator_init_scale: float = 0.1,
        fermion_sampling_factor: float = 2,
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
            scale=self.scale,
        )
        if not self.is_boson:
            self.fermion_sampling_factor = fermion_sampling_factor

        inner_generator = GammaMixture(**generator_kwargs)
        self.generator = RelativeKineticEnergyGenerator(inner_generator, self.temperature)

        self.num_rho = num_rho
        self.force_mlp = force_mlp and num_rho == 0  # force_mlp is a num_rho==0 concept
        # During pretraining (detbal) eta is NOT learned: freeze_eta=True, and the amplitude is set
        # dynamically in prepare() (eta_bare = eta_equi/norm). freeze_eta=False keeps an eta-correction
        # channel on the net for the future ODE mode (PLAN.md), where eta carries gradients; it is not
        # consistently wired to the dynamic rescale yet.
        self.freeze_eta = freeze_eta
        out_channels = inner_generator.num_params if freeze_eta else 1 + inner_generator.num_params
        if num_rho == 0 and not self.force_mlp:
            assert freeze_eta, (
                "freeze_eta=False requires an rho-dependent net (num_rho>0 or force_mlp)"
            )
            self.net = _DirectParams(inner_generator.num_params, generator_init_scale)
        elif self.force_mlp:
            # MLP at num_rho=0: bias-only first layer, deterministic output
            self.net = net(in_channels=0, out_channels=out_channels)
        else:
            self.net = net(in_channels=num_rho, out_channels=out_channels)

        # prepared state set by prepare()
        self._state: ParticleState | None = None
        self._prev_eta_bare = (
            None  # fermion: persisted across prepares for the dynamic-eta fixed point
        )

    # backward-compatible read-only views onto the prepared state
    @property
    def eta_density(self):
        # bare amplitude (== full for bosons; eta_equi/norm for fermions)
        return None if self._state is None else self._state.eta_bare

    @property
    def norm(self):
        return None if self._state is None else self._state.norm

    def _split_params(self, params: torch.Tensor):
        # eta-correction channel (first) iff learned; None marks frozen (dynamic) eta
        if self.freeze_eta:
            return params, None
        return params[..., 1:], params[..., 0]

    @staticmethod
    def _eta_bare(eta_equi: torch.Tensor, eta_log_corr: torch.Tensor | None, max: float = 20):
        if eta_log_corr is None:
            return eta_equi
        return eta_equi * eta_log_corr.clamp(min=-max, max=max).exp()

    def forward(
        self,
        rho: torch.Tensor,
        y: torch.Tensor,
        mass_T: torch.Tensor,
        eta_bare: torch.Tensor,
        norm_only: bool = False,
    ):
        """Pure per-sample density for natgrad: rho (num_rho,), y/mass_T/eta_bare scalars -> scalar.
        theta enters only via module params (functional_call substitutes them); no cache/buffer reads,
        no data-dependent control flow (branches are config-static); batched = vmap. The net must
        stay per-sample-safe (no BatchNorm / dim-0 reductions).
        Boson: the normalized density. Fermion: the unnormalized q = p_bare/(1+f_bare), or with
        norm_only=True (never vmapped) its normalization int q -- p = q/norm is assembled by density()
        and the natgrad operator's shared divisor. eta_bare is the per-sample amplitude (set by
        prepare() to eta_equi/norm so the reconstructed f is normalized to eta_equi)."""
        gen_params, _ = self._split_params(self.net(rho.unsqueeze(0)).squeeze(0))

        if self.is_boson:
            return self._log_prob_bare(gen_params, y, mass_T).exp()
        if norm_only:
            return self._fermion_norm(gen_params, mass_T, eta_bare).clamp(min=self.tiny)
        log_prob = self._log_prob_bare(gen_params, y, mass_T)
        f_bare = self._f_bare_params(log_prob, y, mass_T, eta_bare)
        return (log_prob - torch.log1p(f_bare)).exp()

    def _energy(self, y, mass_T):
        # from explicit mass_T (=m/T); same arithmetic as get_energy via _energy_core
        return self._energy_core(y, mass_T * self.temperature, self.tiny)

    def _log_prob_bare(self, gen_params, y, mass_T):
        return self.generator.log_prob(gen_params, y.clamp(min=self.y_min), mass_T)

    def _f_bare_params(self, log_prob, y, mass_T, eta_bare, max: float = 100):
        # the single bare-occupation formula; eta_bare must already broadcast with y (scalar
        # per-sample, or _pad_like'd in the cached path)
        log_C_eta = self._log_C_eta(y.clamp(min=self.y_min), self._energy(y, mass_T))
        return eta_bare * (log_prob + log_C_eta).clamp(max=max).exp()

    def _f_bare(self, gen_params, mass_T, eta_bare, y):
        # convenience: compute log_prob then f_bare
        return self._f_bare_params(self._log_prob_bare(gen_params, y, mass_T), y, mass_T, eta_bare)

    def _fermion_norm(self, gen_params, mass_T, eta_bare):
        # int q = E_p_bare[1/(1+f_bare)]; one home for prepare()'s norm and forward(norm_only)
        def g_func(yq):
            return 1 / (1 + self._f_bare(gen_params, mass_T, eta_bare, yq))

        return self.generator.general_moment(gen_params, g_func, mass_T)

    def natgrad_constants(self, rho: torch.Tensor):
        """theta-independent per-sample constants for forward, from the prepared (B=1) cache; detached:
        data, not graph. eta_bare is the dynamic amplitude set by prepare() (= eta_equi/norm); detached
        so the natgrad step holds it fixed (the eta rescale is an alternating outer update)."""
        assert self.mass is not None and self.mass.shape[0] == 1, (
            "natgrad_constants needs prepare() at one control point"
        )
        n = rho.shape[0]
        mass_T = (self.mass / self.temperature).expand(n).detach()
        eta_bare = self.eta_density.expand(n).detach()
        return mass_T, eta_bare

    def natgrad_forward_kwargs(self):
        # config-static kwargs for the operator's per-sample fn; density path takes none
        return {}

    def natgrad_shared(self, rho: torch.Tensor):
        """theta-dependent shared divisor for the natgrad operator: the fermion norm (forward returns
        the unnormalized q; p = q/norm), None for bosons. Single rho control point."""
        if self.is_boson:
            return None
        mass_T, eta_bare = self.natgrad_constants(rho)
        args = (rho[0], rho.new_zeros(()), mass_T[0], eta_bare[0])

        def shared(theta):
            return torch.func.functional_call(self, theta, args, {"norm_only": True})

        return shared

    def density(self, rho: torch.Tensor, y: torch.Tensor):
        # batched convenience over forward: (Ns, num_rho), (Ns,) -> (Ns,); validation diagnostic
        consts = self.natgrad_constants(rho)
        q = torch.func.vmap(self)(rho, y, *consts)
        if self.is_boson:
            return q
        # norm once at live params, on the autograd tape -> GD gets the exact norm gradient
        norm = self(rho[0], y[0], *(c[0] for c in consts), norm_only=True)
        return q / norm

    def prepare(self, rho: torch.Tensor):
        self.equilibrium_partner.prepare(rho)
        self.rho = rho
        self.mass = self.get_mass()
        mass_T = self.mass.unsqueeze(-1) / self.temperature  # (B, 1)

        gen_params, eta_log_corr = self._split_params(self.net(rho))
        eta_equi = self._eta_bare(self.equilibrium_partner.eta_density, eta_log_corr)

        if self.is_boson:
            self._state = ParticleState(gen_params, mass_T, eta_equi)  # no Pauli reweight (norm==1)
            return

        # Fermion: set the amplitude dynamically so the reconstructed f normalizes to eta_equi
        # (kappa -> 1). The self-consistency eta_bare * norm == eta_equi is implicit (norm depends on
        # eta_bare), so rescale once per prepare() from the persisted eta_bare; the fixed point
        # eta_bare = eta_equi/norm is reached as training converges. f = f_bare/(1+f_bare) stays <= 1.
        eta_bare = eta_equi if self._prev_eta_bare is None else self._prev_eta_bare
        norm = self._fermion_norm(gen_params, mass_T, eta_bare.unsqueeze(-1))  # at persisted
        eta_bare = (eta_equi / norm).detach()  # rescale; data, not graph
        norm = self._fermion_norm(gen_params, mass_T, eta_bare.unsqueeze(-1))  # refresh at rescaled
        self._prev_eta_bare = eta_bare
        self._state = ParticleState(gen_params, mass_T, eta_bare, norm)

    def _equilibrium_f(self, y: torch.Tensor):
        # exact closed-form equilibrium occupancy (E/T; massless reduces to y/T bit-exactly); NOT
        # equilibrium_partner.get_f() -- single source for equilibrium_density + the f diagnostic
        energy = self.get_energy(y)
        return 1.0 / ((energy / self.temperature).exp() - self.sign)

    def equilibrium_density(self, y: torch.Tensor):
        # exact closed-form density; NOT equilibrium_partner.get_log_prob().exp() (Bose k-series
        # too inaccurate at small y/T)
        energy = self.get_energy(y)
        eta_true = _pad_like(self.equilibrium_partner.eta_density, y)
        return self.dofs * y**2 / (4 * math.pi**2 * energy * eta_true) * self._equilibrium_f(y)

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

    def _physical_moment(self, g_func: callable):
        # E_p_bare[g*w] with w = 1/(1+f_bare): converts bare-measure moments to physical-f ones
        # (w == 1 for bosons)
        s = self._state
        if self.is_boson:
            return self.generator.general_moment(s.gen_params, g_func, s.mass_T)

        def g_weighted(y):
            return g_func(y) / (1 + self._get_f_bare(y))

        return self.generator.general_moment(s.gen_params, g_weighted, s.mass_T)

    def _y2_moment(self):
        # boson fast path: closed-form gamma moments
        s = self._state
        if self.is_boson:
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

    def get_Fdeg(self):
        def g_func(y):
            return 2 * self.get_energy(y) * (1 + self.sign * self.get_f(y))

        Fdeg_moment = self._physical_moment(g_func)
        number_density = self.get_number_density()
        return Fdeg_moment * self._get_eta_density_bare() / number_density.clamp(min=self.tiny)

    def get_entropy_density(self):
        def g_func(y):
            f = self.get_f(y).clamp(min=self.tiny)
            moment = -f.log() + self.sign * (1 + self.sign * f) / f * torch.log1p(self.sign * f)
            return moment * (2 * self.get_energy(y))

        return self._get_eta_density_bare() * self._physical_moment(g_func)

    def sample(self, nsamples: int):
        s = self._state
        if self.is_boson:
            samples = self.generator.sample(s.gen_params, s.mass_T, nsamples)
        else:

            def propose():
                samples_bare = self.generator.sample(
                    s.gen_params, s.mass_T, self.fermion_sampling_factor * nsamples
                )
                unweighting_factor = 1 / (1 + self._get_f_bare(samples_bare))
                accept = unweighting_factor > torch.rand_like(unweighting_factor)
                return samples_bare, accept

            samples = _rejection_sample(nsamples, propose)

        samples = samples.detach()
        log_probs = self.get_log_prob(samples)
        return samples, log_probs

    def _state_inputs(self, y: torch.Tensor):
        # prepared state (gen_params, mass_T, eta_bare) shaped to broadcast with y, for the kernel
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
        # physical occupation: boson f_bare, fermion f_bare/(1+f_bare) (the norm cancels)
        gen_params, mass_T, eta_bare = self._state_inputs(y)
        f_bare = self._f_bare(gen_params, mass_T, eta_bare, y)
        return f_bare if self.is_boson else f_bare / (1 + f_bare)

    def _get_eta_density_bare(self):
        # bare == full for bosons, differs for fermions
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
        n_dist: int = 100,
        num_laggauss: int = 64,
        fermion_sampling_factor: float = 2,
        rejection_sampling_factor: float = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.is_boson:
            assert self.chem_pot <= 0.0, "For chem_pot>=0 the moment series diverges"

        self.num_laggauss = num_laggauss
        self.rejection_sampling_factor = rejection_sampling_factor
        self.learn_temperature = True if learn_chemical_potential else learn_temperature
        self.learn_chemical_potential = learn_chemical_potential

        self.register_buffer("_gamma_2_conc", torch.tensor(2.0))
        self.register_buffer("_gamma_2_rate", torch.tensor(1.0))
        self.register_buffer("_gamma_32_conc", torch.tensor(1.5))
        self.register_buffer("_gamma_32_rate", torch.tensor(1.0))

        if self.is_boson:
            k = torch.arange(1, n_dist + 1).double().unsqueeze(0)
            self.register_buffer("k", k)
        else:
            self.fermion_sampling_factor = fermion_sampling_factor

        if learn_temperature or learn_chemical_potential:
            assert net is not None
            out_channels = 2 if learn_chemical_potential else 1
            self.net = net(out_channels=out_channels)

        # eager state set by prepare()
        self.eta_density = None
        self.number_density = None
        self.energy_density = None
        self.pressure_density = None
        self.Fdeg = None
        self.mix = None
        self._temperature_per_rho = None  # used iff learn_temperature
        self._chem_pot_per_rho = None  # used iff learn_chemical_potential

    def prepare(self, rho: torch.Tensor, max: float = 50):
        self.rho = rho
        self.mass = self.get_mass(neglect_thermal=True)
        mass = self.mass

        if self.learn_temperature or self.learn_chemical_potential:
            params = self.net(rho)
            self._temperature_per_rho = (
                self.temperature * params[..., 0].clamp(min=-max, max=max).exp()
            )
            if self.learn_chemical_potential:
                chem_pot = self.temperature * params[..., 1]
                if self.is_boson:
                    # require mu<mass for bosons to avoid Bose-Einstein condensate
                    chem_pot = mass - F.softplus(mass - chem_pot)
                self._chem_pot_per_rho = chem_pot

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
            full_mass = self.get_mass().unsqueeze(-1)
            mu_T = chem_pot / temperature
            zk1 = bessel_zk1(self.k * full_mass / temperature)
            log_weights = self.k * mu_T + zk1.clamp(min=self.tiny).log() - 2 * self.k.log()
            self.mix = D.Categorical(logits=log_weights, validate_args=False)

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
            lg_nodes, lg_weights = get_nodes_weights(
                self.num_laggauss, dtype=mass_T.dtype, device=mass_T.device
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

    def get_entropy_density(self):
        rho_e = self.energy_density
        P = self.pressure_density
        mu = self.get_chemical_potential()
        n = self.number_density
        T = self.get_temperature()
        # Euler relation s = (rho + P - mu*n) / T is exact in equilibrium
        return (rho_e + P - mu * n) / T

    def sample(self, nsamples: int):
        mass = self.get_mass().unsqueeze(-1)
        temperature = self.get_temperature().unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential().unsqueeze(-1) / temperature

        batchsize = self.rho.shape[0]
        device = self.rho.device
        dtype = self.rho.dtype

        gamma_2 = D.Gamma(self._gamma_2_conc, self._gamma_2_rate, validate_args=False)
        gamma_32 = D.Gamma(self._gamma_32_conc, self._gamma_32_rate, validate_args=False)

        def propose():
            n_try = self.rejection_sampling_factor * nsamples
            n_try = n_try * self.fermion_sampling_factor if not self.is_boson else n_try

            # choose series index k
            if self.is_boson:
                k_idx = self.mix.sample((n_try,)).transpose(0, 1)
                k_val = (k_idx + 1).to(dtype=dtype)
            else:
                k_val = torch.ones(batchsize, n_try, device=device, dtype=dtype)
            arg = k_val * mass_T

            # sample zeta from envelope
            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
            use_32 = torch.rand(batchsize, n_try, device=device) < sigma
            zeta = torch.where(
                use_32,
                gamma_32.sample((batchsize, n_try)),
                gamma_2.sample((batchsize, n_try)),
            )

            # rejection steps: envelope for both; extra pauli step for fermions
            zeta, arg = zeta.clamp(min=self.eps), arg.clamp(min=self.eps)
            A = (zeta + 2 * arg).sqrt() / (zeta.sqrt() + (2 * arg).sqrt())
            accept = torch.rand_like(A) < A
            if not self.is_boson:
                pauli = torch.sigmoid(zeta + mass_T - mu_T)
                accept = accept & (torch.rand_like(pauli) < pauli)

            # convert zeta to y
            kin_T = zeta / k_val
            y = temperature * (kin_T * (kin_T + 2 * mass_T)).sqrt()
            return y, accept

        samples = _rejection_sample(nsamples, propose)
        samples = samples.detach()
        log_probs = self.get_log_prob(samples)
        return samples, log_probs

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
            # use f_bare=exp(-arg) for fermions
            f = torch.sigmoid(-arg)
        return f
