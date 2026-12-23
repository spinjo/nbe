"""N_eff freeze-out: learned neutrinos marched in logx, coupled to the marched EM temperature."""

import math
import time

import torch
from hydra.utils import instantiate
from omegaconf import open_dict

from experiments.base_experiment import apply_species_spec
from experiments.eval_utils import (
    collision_breakdown_features,
    learned_vals,
    process_labels,
    record_feature,
    validation_grid,
    xdependence_point,
)
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment, log_walk
from experiments.neff.analytic import (
    em_asymptote,
    em_temperature_entropy,
    make_electron,
    neff_from_densities,
    neff_from_heating,
)
from experiments.neff.export import save_march_npz
from experiments.neff.particle import PhotonParticle
from experiments.neff.plots import PROC_LABELS, eval_plotter, train_plotter
from nbe.condition import ConditionPrior


def _fd_modules(cfg):
    return [m._target_ == "nbe.particle.EquilibriumParticle" for m in cfg.particles.modules]


def neutrino_fd(cfg):
    """The neutrinos are eq_muT species, a trainable (T, mu) Fermi-Dirac."""
    return all(_fd_modules(cfg))


class NeffNoMixingExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    SPECIES_LABELS = ("nu_e", "nu_x")  # self.particles order; names the paper npz's rho_nu columns
    SPECIES_SPECS = ("neutrino", "neutrino_x")  # model.<name> spec per particle module
    RELIC_METER = False  # the neutrino number is no freeze-out relic

    def init_physics_pre(self):
        m = self.cfg.model
        self.condition_prior = ConditionPrior()
        mods = self.cfg.particles.modules
        assert len(mods) == len(self.SPECIES_SPECS), f"one module per spec {self.SPECIES_SPECS}"
        assert len(set(_fd_modules(self.cfg))) == 1, "eq_muT on every neutrino or none"
        for mod, name in zip(mods, self.SPECIES_SPECS, strict=True):
            apply_species_spec(mod, getattr(m, name))

        e = apply_species_spec(self.cfg.electron_particle, m.electron)
        with open_dict(e):
            # EMParticle's own: the e+- pair (Fermi, 4 dofs) at a learned T_EM
            for key in ("statistics", "dofs", "learn_temperature"):
                # pop, not `in`: `in` is False on a ??? value; a re-read config.yaml lacks them
                e.pop(key, None)
            e._target_ = "experiments.neff.particle.EMParticle"
            e.photon_dofs = m.photon.dofs
            e.qed_order = m.background.qed_order
            e.qed_num_quad_2d = m.background.qed_num_quad_2d
            e.thermal_mass = m.background.thermal_mass

    def init_physics_post(self):
        m = self.cfg.model
        self.em_only = m.processes == "none"
        self.electron = instantiate(
            self.cfg.electron_particle, condition_prior=self.condition_prior
        ).to(self.device, dtype=self.dtype)
        ph = m.photon
        self.photon = PhotonParticle(
            self.electron,
            mass=ph.mass,
            temperature=ph.temperature,
            dofs=ph.dofs,
            mass0=ph.mass0,
            n_dist=self.cfg.electron_particle.n_dist,
            num_quad=self.cfg.electron_particle.num_quad,
        ).to(self.device, dtype=self.dtype)

        # photon last keeps the collision indices electron=0, neutrinos 1..
        nu = [] if self.em_only else list(self.particles)
        self.neutrino_ips = [1 + i for i in range(len(nu))]
        self.bath = self._make_bath(torch.nn.ModuleList([self.electron, *nu, self.photon]))
        self._init_march()
        bg = m.background
        LOGGER.info(
            f"neff: {'EM sector only' if self.em_only else f'processes {m.processes}'}, "
            f"QED order {bg.qed_order}, thermal mass {'on' if bg.thermal_mass else 'off'}, "
            f"photon dofs {m.photon.dofs}"
        )

        self.march_T_EM_ratio = []
        self.march_T_ref = []  # the entropy-reference T_EM per step, on an em_only march
        self.march_neff = []
        self.march_e_species = []  # per-step per-species energy densities (flavour-split heating)
        self._ref_electron = make_electron(
            m.me,
            m.electron.mass0,
            num_quad=self.cfg.electron_particle.num_quad,
            quadrature=self.electron.quadrature,
        )
        # the entropy reference stays on the march's EoS; None when QED is off
        self._ref_qed = self.electron.qed_eos_reference()
        self._ref_extra = None  # extra equilibrium EM species (NeffThermalScalarExperiment sets it)
        self.T_EM_asymptote = self._asymptote()

    def _asymptote(self):
        """T_EM/T0 at x -> infinity on the run's own x0 and EoS, finite-x0 offset included."""
        m = self.cfg.model
        return em_asymptote(
            self._ref_electron,
            logx0=self.logx0,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            qed=self._ref_qed,
            extra=self._ref_extra,
        )

    def _marched(self):
        if self.em_only:
            return [self.electron]
        return [*self.particles, self.electron]

    def _marched_ips(self):
        if self.em_only:
            return [self.bath.em_ip]
        return [*self.neutrino_ips, self.bath.em_ip]

    def _trajectory_modules(self):
        # the electron carries log(T_EM/T0), which rollback, eval restore and the checkpoint need
        return [*self.particles, self.electron]

    def _trajectory_particles(self):
        return [*self._trajectory_modules(), self.photon]

    def _step_meters(self):
        return (self.bath.attempt_stats,)

    def npz_meta_extra(self):
        """Provenance every neff run carries; subclasses add their own inputs on top."""
        return dict(neutrino_fd=neutrino_fd(self.cfg))

    def npz_arrays_extra(self):
        """Hook: extra npz arrays that are not per-committed-step."""
        return {}

    def _initial_state(self):
        if not self.em_only:
            super()._initial_state()
            return
        # no neutrino, pretrain or natgrad: just march the EM temperature
        for p in (self.electron, self.photon):
            p.set_logx(self.logx0)
            p.prepare(self.condition0)

    def _prepare_all(self, condition):
        for p in (self.electron, self.photon, *self.particles):
            p.prepare(condition)

    def _T_EM(self):
        return float(self.electron.get_temperature().reshape(-1)[0])

    def _rho_em_readout(self, rho_gamma):
        """Photons plus rho_QED, the N_eff denominator of EJLS eq. 5.2."""
        return rho_gamma + float(self.electron.qed_energy_density.mean())

    def _record_em_step(self, logx, T_EM):
        self.march_T_EM_ratio.append(T_EM / self.electron.temperature)
        if self.em_only:  # entropy is conserved only without the neutrino coupling
            self.march_T_ref.append(self._T_ref(logx))

    def _T_ref(self, logx):
        """The exact entropy-reference T_EM at logx."""
        m = self.cfg.model
        return em_temperature_entropy(
            self._ref_electron,
            logx,
            logx0=self.logx0,
            dofs_g=m.photon.dofs,
            T0=float(self.electron.temperature),
            qed=self._ref_qed,
            extra=self._ref_extra,
        )

    def _march_moments(self, logx):
        """The parent's summed neutrino moments plus the EM sector's, off the trained states."""
        state = super()._march_moments(logx)
        state["T_EM"] = self._T_EM()
        state["rho_gamma"] = float(self.photon.get_energy_density().mean())
        state["n_eff"] = neff_from_densities(state["e"], self._rho_em_readout(state["rho_gamma"]))
        return state

    def _append_march_curves(self, logx, dlogx, state):
        self._record_em_step(logx, state["T_EM"])
        self.march_neff.append(state["n_eff"])
        self.march_e_species.append(state["e_species"])

    def _record_start(self):
        # the start's boundary point, so a figure's normalisation is a recorded state
        self.march_logx.append(self.logx_start)
        if self.em_only:
            self._record_em_step(self.logx_start, self._T_EM())
            return
        self._append_march_curves(self.logx_start, None, self._march_moments(self.logx_start))

    def _record_step(self, logx, dlogx, held):
        if self.em_only:  # no neutrino to read, and no n/e anchors to divide by
            for p in (self.electron, self.photon):
                p.set_logx(logx)
                p.prepare(self.condition0)
            if not held:
                self.march_logx.append(logx)
                self._record_em_step(logx, self._T_EM())
            return
        # trace meters: the parent sums over self.particles, so flavour conversion is not a leak
        super()._record_step(logx, dlogx, held)

    def _report_march(self, committed, held, floor_commits):
        super()._report_march(committed, held, floor_commits)
        if self.em_only:
            self._report_em_only()
        else:
            self._report_endpoint()
        save_march_npz(self)

    def _report_em_only(self):
        # the asymptote ratio mixes the finite-x0 IC with any residual electron tail at logx_max
        r_asym = self.march_T_EM_ratio[-1]
        asym = self.T_EM_asymptote
        neff = neff_from_heating(r_asym)
        T0 = self.electron.temperature
        T_EM = [r * T0 for r in self.march_T_EM_ratio]
        dev = max(abs(t - r) for t, r in zip(T_EM, self.march_T_ref, strict=True))
        final_ref = self.march_T_ref[-1]
        dT_fin = T_EM[-1] - final_ref
        LOGGER.info(
            f"EM-only march done ({len(self.march_logx)} steps): "
            f"T_EM/T0={r_asym:.8f} (expected {asym:.8f}) -> "
            f"dN_eff_asym={-4.0 * neff * (r_asym - asym) / asym:+.2e}; "
            f"max|T_EM-T_ref|={dev:.2e}; final(T_EM-T_ref)={dT_fin:+.2e} -> "
            f"dN_eff={-4.0 * neff * dT_fin / final_ref:+.2e}"
        )

    def _report_endpoint(self):
        LOGGER.info(
            f"Final: N_eff={self.march_neff[-1]:.9f} "
            f"T_EM/T0={self.march_T_EM_ratio[-1]:.9f} (expected {self.T_EM_asymptote:.7f})"
        )
        # each species against its own x0 density, so nu_e (dofs=2) and nu_x (dofs=4) compare
        species = zip(
            self.SPECIES_LABELS,
            self.particles,
            self.march_e_species[-1],
            self.e_start_species,
            strict=True,
        )
        LOGGER.info(
            "Per-species heating e/e0: "
            + ", ".join(f"{name}(dofs={int(nu.dofs)})={e / e0:.5f}" for name, nu, e, e0 in species)
        )

    def _evaluate(self):
        # walk x: xdependence curves, EM/N_eff observables, and the MC collision breakdown
        if self.em_only:  # self.particles holds untrained neutrinos; every observable below is void
            LOGGER.info("em_only run: skipping the neutrino evaluation walk")
            return
        neutrino = self.particles[0]  # nu_e: drives the detailed xdependence/distribution curves
        nu_ip = self.neutrino_ips[0]  # nu_e's bath index for the collision breakdown
        batchsize, c = self.cfg.training.batchsize, self.cfg.collision
        proc_labels = process_labels(self.bath, PROC_LABELS)

        self.eval_x, feats = [], {}
        t0 = time.time()
        logxs = self._eval_logxs()
        for logx in logxs:
            self.trajectory.restore_nearest(logx)  # set_logx + prepare for every particle
            x = math.exp(logx)
            point = xdependence_point(
                # particles[0]'s own anchors: a summed one would fix the ratio at 1/n_species
                neutrino,
                self.val_grids[0],
                n_start=self.n_start_species[0],
                e_start=self.e_start_species[0],
            )
            point.pop("m_over_T")  # massless neutrino: identically 0
            T_EM = self._T_EM()
            rho_gamma = float(self.photon.get_energy_density().mean())
            # N_eff uses total neutrino energy: every species, as restore_nearest left them at B=1
            e_tot = sum(nu.get_energy_density().mean().item() for nu in self.particles)
            n_eff = neff_from_densities(e_tot, self._rho_em_readout(rho_gamma))
            point.update(
                {
                    "n_eff": n_eff,
                    "T_EM_ratio": T_EM / self.electron.temperature,
                    "T_EM": T_EM,  # absolute; overlays the fitted T_nu page (decoupling picture)
                    "rho_gamma": rho_gamma,
                }
            )
            # re-prepare one row per test momentum: all species, since cross-flavour samples the
            # partner as a free leg
            for nu in self.particles:
                nu.prepare(self.condition0.expand(batchsize, -1))
            self.electron.prepare(self.condition0.expand(batchsize, -1))
            y_s = neutrino.sample(1)[0].reshape(-1)
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            bd, per = self.bath.get_collision_breakdown(
                y_s, c.nsamples, ip=nu_ip, accumulate=c.accumulate_nsamples
            )
            collision_breakdown_features(
                feats,
                bd,
                self.bath.get_hubble().mean().item(),
                per,
                labels=proc_labels,
            )
        self.xdependence = [feats]
        log_walk(len(logxs), time.time() - t0)

    @torch.no_grad()
    def _eval_setpoints(self):
        return {} if self.em_only else super()._eval_setpoints()  # em_only marches no neutrino

    @torch.no_grad()
    def _endpoint_spectra(self):
        if not self.trajectory.logxs or self.em_only:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        self.trajectory.restore_nearest(self.logx_max)
        out = {"z": z.cpu().numpy()}
        for i, nu in enumerate(self.particles):
            vals = learned_vals(nu, z * nu.temperature)
            out[f"f_learned_{i}"] = vals["f_learned"].numpy()
        self.trajectory.restore_nearest(self.logx0)
        return out

    def _training_plot_extra(self):
        return dict(
            endpoint_spectra=self._endpoint_spectra(),
            march_T_EM_ratio=self.march_T_EM_ratio,
            march_T_ref=self.march_T_ref,
            march_neff=self.march_neff,
            T0=self.electron.temperature,
            T_EM_asymptote=self.T_EM_asymptote,
        )


class NeffATAOExperiment(NeffNoMixingExperiment):
    """Three-flavour ATAO-(V,0) QKEs; species are H_eff eigenstates by ascending eigenvalue."""

    SPECIES_LABELS = ("nu_1", "nu_2", "nu_3")
    SPECIES_SPECS = ("neutrino",) * 3  # one spec (dofs=2), three modules

    def npz_meta_extra(self):
        # the physics inputs a scan varies, without which two runs of one config match
        mix = self.cfg.model.mixing
        return dict(
            **super().npz_meta_extra(),
            sin2_th12=float(mix.sin2_th12),
            sin2_th13=float(mix.sin2_th13),
            sin2_th23=float(mix.sin2_th23),
            inverted_ordering=bool(mix.inverted_ordering),
            dm2_21=float(mix.dm2_21),
            dm2_31=float(self.bath.osc.dm2_31),
            self_potential=bool(mix.self_potential),
        )
