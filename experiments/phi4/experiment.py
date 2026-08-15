"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx via ODEStepper."""

from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import plotter
from experiments.utils import apply_species_spec, git_sha


class Phi4SingleExperiment(MarchingExperiment):
    _plotter = staticmethod(plotter)
    PRETRAIN_SELF_ENERGY = True

    def init_physics_pre(self):
        apply_species_spec(self.cfg.particles.modules[0], self.cfg.model)

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles)
        self._init_march()
        self.boundary = None  # post-pretrain export (mixture.npz), filled by post_pretrain()

    def post_pretrain(self):
        self._export_boundary()
        super().post_pretrain()

    def _export_boundary(self):
        # the fit, before the march touches it; a species with no gamma mixture (EquilibriumParticle)
        # has nothing to export and the plotter gates on `boundary`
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
                # paper/equilibrium.pdf is built from this npz, and paper/README.md's rule is that
                # every beans-produced npz names the tree it came from
                "beans_git_sha": git_sha(),
            },
        )

    def _training_plot_extra(self):
        return dict(boundary=self.boundary)
