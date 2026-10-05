"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx."""

from experiments.base_experiment import apply_species_spec
from experiments.march_experiment import MarchingExperiment
from experiments.phi4.export import export_mixture
from experiments.phi4.plots import eval_plotter, train_plotter
from experiments.provenance import git_sha


class Phi4March(MarchingExperiment):
    """Fits the boundary at the self-consistent equilibrium mass, then marches in-medium."""

    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles)
        self._init_march()

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        self.bath.self_energy_from_partner = True

    def post_pretrain(self):
        # before the anchors, else n/n0 does not start at 1
        self.bath.self_energy_from_partner = False
        super().post_pretrain()


class Phi4SingleExperiment(Phi4March):
    def init_physics_pre(self):
        apply_species_spec(self.cfg.particles.modules[0], self.cfg.model)

    def post_pretrain(self):
        # the mixture.npz fit, taken before the march touches it; an EquilibriumParticle has none
        particle = self.particles[0]
        meta = {
            "exp_name": self.cfg.exp_name,
            "run_name": self.cfg.run_name,
            "logx": self.logx0,
            "seed": self.cfg.seed,
            "beans_git_sha": git_sha(),
        }
        self.boundary = (
            export_mixture(particle, self.val_grids[0], meta)
            if particle.generator is not None
            else None
        )
        super().post_pretrain()

    def _training_plot_extra(self):
        return dict(boundary=self.boundary)
