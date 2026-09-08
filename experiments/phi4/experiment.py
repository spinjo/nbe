"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx."""

from experiments.base_experiment import apply_species_spec
from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import eval_plotter, train_plotter
from experiments.provenance import git_sha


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
            particle.export_mixture(self.val_grids[0], meta=meta)
            if hasattr(particle, "export_mixture")
            else None
        )
        super().post_pretrain()

    def _training_plot_extra(self):
        return dict(boundary=self.boundary)
