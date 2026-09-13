"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx."""

import json

import torch

from experiments.base_experiment import apply_species_spec
from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import eval_plotter, train_plotter
from experiments.provenance import git_sha


def f_components(particle, y):
    """Additive terms of particle.get_f, (..., n_dist): exact, since f_bare is linear in the
    mixture and the fermion Pauli factor is one shared scalar per y."""
    gen_params, mass_T, eta_bare = particle._state_inputs(y)
    generator, mixture = particle.generator, particle.generator.mixture
    kin_T, log_jac = generator._kin_from_y(y.clamp(min=particle.eps), mass_T)
    comp = mixture._log_prob_comp(gen_params, kin_T)
    # lift the whole set so log_prob's floor is reproduced additively, not by clipping a term
    total = torch.logsumexp(comp, dim=-1, keepdim=True)
    log_prob = comp + (total.clamp(min=mixture._log_tiny) - total) + log_jac.unsqueeze(-1)
    f_comp = particle._f_bare_params(log_prob, y.unsqueeze(-1), mass_T, eta_bare.unsqueeze(-1))
    if not particle.is_boson:
        return f_comp / (1 + f_comp.sum(dim=-1, keepdim=True))
    return f_comp


@torch.no_grad()
def export_mixture(particle, y, meta):
    """The learned mixture on the grid y as np.savez-ready arrays (B=1); meta adds provenance."""
    assert particle.condition.shape[0] == 1, (
        f"export_mixture expects B=1, got B={particle.condition.shape[0]}"
    )
    yb = y.reshape(1, -1)
    g_weight = particle.g_weight(y)
    g_learned = g_weight * particle.get_f(yb).squeeze(0)
    g_components = g_weight.unsqueeze(-1) * f_components(particle, yb).squeeze(0)
    weights, conc, rate = particle.mixture_params()
    weights = weights.squeeze(0)
    _, idx = torch.sort(-weights)  # descending weight
    mass = particle.get_mass().mean().item()
    info = {
        "is_boson": bool(particle.is_boson),
        "mass": mass,
        "m_over_T": mass / particle.temperature,
        "temperature": particle.temperature,
        "dofs": particle.dofs,
        "n_dist": int(weights.shape[-1]),
        "g_measure": particle.g_measure,
        "g_power": int(particle.g_power),
        **meta,
    }
    return {
        "y": y.detach().cpu().numpy(),
        "z": (y / particle.temperature).detach().cpu().numpy(),
        "g_learned": g_learned.detach().cpu().numpy(),
        "g_true": particle.equilibrium_g(y).detach().cpu().numpy(),
        "g_components": g_components[:, idx].T.detach().cpu().numpy(),  # (n_dist, len(y))
        "weights": weights[idx].detach().cpu().numpy(),
        "conc": conc.squeeze(0)[idx].detach().cpu().numpy(),
        "rate": rate.squeeze(0)[idx].detach().cpu().numpy(),
        "eta_density": particle.eta_density.detach().cpu().numpy(),
        "meta": json.dumps(info),
    }


class Phi4SingleExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    PRETRAIN_SELF_ENERGY = True

    def init_physics_pre(self):
        apply_species_spec(self.cfg.particles.modules[0], self.cfg.model)

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles)
        self._init_march()

    def post_pretrain(self):
        # the mixture.npz fit, taken before the march touches it; an EquilibriumParticle has none
        particle = self.particles[0]
        meta = {
            "exp_name": self.cfg.exp_name,
            "run_name": self.cfg.run_name,
            "logx": self.logx0,
            "seed": self.cfg.seed,
            "beans_git_sha": git_sha(),  # every npz names its source tree
        }
        self.boundary = (
            export_mixture(particle, self.val_grids[0], meta)
            if particle.generator is not None
            else None
        )
        super().post_pretrain()

    def _training_plot_extra(self):
        return dict(boundary=self.boundary)
