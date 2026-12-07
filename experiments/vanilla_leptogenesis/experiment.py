"""Vanilla N1 leptogenesis (2605.16540 Fig. 5): f_N(z, y) and N_B-L(z) marched together in ln z.
model.variant fbe learns f_N, nbe a chemical potential at the bath T. N_B-L is a LearnedScalar
with dN_B-L/dz = eps S - N_B-L W from the learned f_N; an optional condition axis puts K on rows."""

import json
import math

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict

from beans.condition import ConditionPrior, LogAxis
from beans.generator import pad_like
from beans.scalar import ScalarRate
from experiments.base_experiment import apply_species_spec
from experiments.freeze_in import FreezeInIC
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz

from . import amplitudes as amp
from .bath import make_partners
from .plots import eval_plotter, train_plotter

SEED_Y = (-2.5, 2.0, 19)  # log10 y nodes of the seed's kappa table
VARIANTS = ("fbe", "nbe")  # model.variant
Y_READ = np.geomspace(0.03, 40.0, 25)  # f_N readout grid y = p/T per commit


class LeptoExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)

    def init_physics_pre(self):
        variant = self.cfg.model.variant
        assert variant in VARIANTS, f"model.variant must be one of {VARIANTS}"
        if variant == "nbe":  # N1 = the nbe block with particle0's species keys
            with open_dict(self.cfg):
                self.cfg.particle0 = apply_species_spec(self.cfg.nbe, self.cfg.particle0)
        decades = self.cfg.condition.K_decades
        prior = ConditionPrior(K=None if decades is None else LogAxis(decades))
        self.condition_prior = prior
        self.cfg.particle0.condition_dim = prior.dim
        self.cfg.asymmetry.scalar.condition_dim = prior.dim

    def _condition_counts(self):
        ev = self.cfg.evaluation
        return {"K": int(ev.num_K)}, ev.gate_points

    def _row_couplings(self):
        """The bath's K per condition row on a K axis."""
        prior = self.condition_prior
        if "K" not in prior:
            return {}
        k0 = float(self.cfg.bath.K)
        return {"K": lambda c: k0 * prior.value("K", c)}

    def init_physics_post(self):
        a = self.cfg.asymmetry
        self.partners = [p.to(self.device, dtype=self.dtype) for p in make_partners()]
        u, w = np.polynomial.legendre.leggauss(int(a.nodes))
        y_max = float(a.y_max)
        kw = dict(device=self.device, dtype=self.dtype)
        self.kernel_y = torch.tensor(y_max / 2 * (u + 1), **kw).unsqueeze(-1)  # (nodes, 1)
        self.kernel_w = torch.tensor(y_max / 2 * w, **kw)
        self.bath = self._make_bath(
            torch.nn.ModuleList([*self.particles, *self.partners]),
            mP=amp.M_PL / amp.M1_GEV,
            **self._row_couplings(),
        )
        self.n_bl = instantiate(a.scalar).to(**kw)
        self.n_bl.rate = self._bl_rate
        self._init_march()
        self.seed = None  # FreezeInIC at x0 and condition0, built before the pretrain
        self.y_read = torch.tensor(Y_READ, device=self.device, dtype=self.dtype).unsqueeze(0)
        rows = ("N_BL_rows",) if self.condition_prior.dim else ()
        self.curves = {k: [] for k in ("z", "N_BL", "f_N", *rows)}
        m = self.cfg.model
        LOGGER.info(
            f"vanilla_leptogenesis: {m.variant}, K {float(self.cfg.bath.K):g}, "
            f"epsilon {float(m.epsilon):g}, {'thermal' if m.thermal_ic else 'zero'} f_N start"
        )

    def _marched(self):
        return [*self.particles, self.n_bl]

    def _marched_ips(self):
        return [0, None]  # N_B-L steps outside the bath

    def _trajectory_particles(self):
        return [*self._trajectory_modules(), *self.partners]

    def _prepare_all(self, condition):
        for p in self.bath.particles:
            p.prepare(condition)

    def _bl_unit(self, condition):
        """(rows,) N_B-L's unit per row, eps (K/K0)^asymmetry.unit_power: keeps every row O(1)."""
        p = float(self.cfg.asymmetry.unit_power)
        return float(self.cfg.model.epsilon) * self._k_scale(condition) ** p

    def _n_bl(self, condition):
        """(rows,) N_B-L = u s at the prepared rows (condition)."""
        return self._bl_unit(condition) * self.n_bl.value.reshape(-1)

    @torch.no_grad()
    def _bl_rate(self, condition):
        """ScalarRate of s = N_B-L/u per row: z (eps S/u - s W), its pin response, MC std and
        kappa z W; the kernels run on every condition row, then the species return to condition."""
        a, eps = self.cfg.asymmetry, float(self.cfg.model.epsilon)
        z = math.exp(self.particles[0].logx)
        u = self._bl_unit(condition)
        b = self.n_bl.value  # N_B-L/u; species and scalar prepared at condition
        rows = condition if self.condition_prior.dim else self.condition0
        n_rows, nodes = rows.shape[0], self.kernel_y.shape[0]
        self._prepare_all(rows.repeat_interleave(nodes, 0))
        S, W, var_s, var_w, dSW = self.bath.asymmetry_kernels(
            self.kernel_y.repeat(n_rows, 1), self.kernel_w.repeat(n_rows), int(a.nsamples), n_rows
        )
        self._prepare_all(condition)
        src = eps / u
        rate = z * (src * S - b * W)
        std = z * (src.square() * var_s + b.square() * var_w).sqrt()
        response = {
            q: z * (src.unsqueeze(-1) * dS - b.unsqueeze(-1) * dW) for q, (dS, dW) in dSW.items()
        }
        return ScalarRate(rate, response, std=std, kappa=(z * W).expand_as(b))

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        if not self.cfg.model.thermal_ic:
            self._build_seed()

    @torch.no_grad()
    def _build_seed(self):
        """The freeze-in seed kappa(y) = sum_t C_prod,t/(r_t H f_eq) at z0 and condition0, from each
        process's gain at f_N = 0; rates are linear in K, so a row's seed scales by K/K0."""
        for p in self.bath.particles:
            p.set_logx(self.logx0)
        n1 = self.particles[0]
        y = torch.logspace(*SEED_Y, device=self.device, dtype=self.dtype)
        self._prepare_all(self.condition0)
        hubble = float(self.bath.get_hubble().reshape(-1)[0])
        kappa = sum(
            FreezeInIC.from_terms(n1, [t], y, hubble, r=t.reaction.seed_power).log_kappa.exp()
            for t in self.bath.process_list
        )
        self.seed = FreezeInIC(y, kappa, n1._equilibrium_f)
        k = self.seed.kappa(y.new_tensor([0.1, 1.0, 10.0])).tolist()
        log_n = float(self.seed.log_number(y.new_ones(1))[0])
        LOGGER.info(
            f"f_N seed at z0 = {math.exp(self.logx0):.3e}: kappa(y = 0.1, 1, 10) = "
            f"{k[0]:.3e}, {k[1]:.3e}, {k[2]:.3e}; ln(n/n_eq) = {log_n:.4f}"
        )

    def _k_scale(self, condition):
        """(rows,) K/K0 on a K axis, else 1."""
        prior = self.condition_prior
        if "K" in prior:
            return prior.value("K", condition).reshape(-1)
        return condition.new_ones(condition.shape[0])

    def _boundary_seed(self, particle, condition):
        if particle is not self.particles[0] or self.seed is None:
            return None  # model.thermal_ic: f_N(z0) = f_eq
        k = self._k_scale(condition)
        log_n = self.seed.log_number(k)
        if self.cfg.model.variant == "fbe":
            return (lambda y: self.seed.occupancy(y, pad_like(k, y))), log_n
        z0 = math.exp(self.logx0)
        mu = seed_mu(self.seed, z0, log_n)
        return (lambda y: fd_ratio(y, z0, pad_like(mu, y))), log_n

    @torch.no_grad()
    def _record_curves(self, logx):
        n1, c = self.particles[0], self.curves
        for p in (n1, self.n_bl):
            p.set_logx(logx)
            p.prepare(self.condition0)
        c["z"].append(math.exp(logx))
        c["N_BL"].append(float(self._n_bl(self.condition0)[0]))
        c["f_N"].append(n1.get_f(self.y_read).reshape(-1).tolist())
        if self.condition_prior.dim:
            self.n_bl.prepare(self.eval_conditions)
            c["N_BL_rows"].append(self._n_bl(self.eval_conditions).tolist())
            self.n_bl.prepare(self.condition0)

    def _record_start(self):
        self._record_curves(self.logx_start)

    def _append_march_curves(self, logx, dlogx, state):
        self._record_curves(logx)

    def train(self):
        super().train()
        self._save_curves()

    def _save_curves(self):
        cfg, b = self.cfg, self.cfg.bath
        if not cfg.save or len(self.curves["z"]) < 2:
            return
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            K=float(b.K),
            epsilon=float(cfg.model.epsilon),
            variant=str(cfg.model.variant),
            thermal_ic=bool(cfg.model.thermal_ic),
            a_h=float(b.a_h),
        )
        arrays = dict({k: np.asarray(v) for k, v in self.curves.items()}, y_read=Y_READ)
        if self.condition_prior.dim:
            k = self._row_couplings()["K"](self.eval_conditions)
            arrays["K_rows"] = k.reshape(-1).cpu().numpy()
            meta["condition"] = OmegaConf.to_container(cfg.condition)
        LOGGER.info(f"N_BL(z = {arrays['z'][-1]:.4g}) = {arrays['N_BL'][-1]:.6e}")
        path = save_npz(cfg.run_dir, "curves", dict(arrays, meta=json.dumps(meta)))
        LOGGER.info(f"Wrote curves npz {path}")


def fd_ratio(y, z, mu):
    """f/f_eq of N1 at the bath T with chemical potential mu: (1 + e^E)/(1 + e^(E - mu))."""
    e = (y.square() + z * z).sqrt()
    zero = torch.zeros_like(e)
    return (torch.logaddexp(zero, e) - torch.logaddexp(zero, e - mu)).exp()


@torch.no_grad()
def seed_mu(seed, z, log_n, iters=80):
    """(rows,) mu at z of the FD shape with n/n_eq = exp(log_n), on the seed's own quadrature."""
    yq, w = seed.quad
    lo, hi = torch.full_like(log_n, -100.0), torch.zeros_like(log_n)  # n <= n_eq: mu <= 0
    for _ in range(iters):  # bisection: n(mu)/n_eq rises with mu
        mid = (lo + hi) / 2
        low = (w * fd_ratio(yq, z, mid.unsqueeze(-1))).sum(-1).log() < log_n
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    return (lo + hi) / 2
