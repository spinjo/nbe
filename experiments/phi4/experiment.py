"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx via ODEStepper."""

from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import eval_plotter, train_plotter
from experiments.provenance import apply_species_spec, git_sha


class Phi4SingleExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    PRETRAIN_SELF_ENERGY = True

    def init_physics_pre(self):
        apply_species_spec(self.cfg.particles.modules[0], self.cfg.model)

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles)
        self._init_march()
        self.boundary = None  # mixture.npz export, filled by post_pretrain()

    def post_pretrain(self):
        self._export_boundary()
        super().post_pretrain()

    def _export_boundary(self):
        # the fit, before the march touches it; EquilibriumParticle has no mixture to export
        particle = self.particles[0]
        if not hasattr(particle, "export_mixture"):
            return
        self.boundary = particle.export_mixture(
            self.val_grids[0],
            meta={
                "exp_name": self.cfg.exp_name,
                "run_name": self.cfg.run_name,
                "logx": self.logx0,
                "seed": self.cfg.seed,
                "beans_git_sha": git_sha(),  # paper/README.md: every npz names its source tree
            },
        )

    def _training_plot_extra(self):
        return dict(boundary=self.boundary)
