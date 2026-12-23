import logging
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict
from tqdm.auto import tqdm

from experiments.logger import LOGGER, add_file_handler
from experiments.provenance import git_sha, madspace_hash, source_hash, write_source_zip
from nbe.condition import ConditionPrior
from nbe.natgrad import GramEighSolver, NaiveEighSolver, NaturalGradientOptimizer
from nbe.particle import (
    AbstractParticle,
    EquilibriumParticle,
    LearnedParticle,
)
from nbe.pretrain import pretrain_batches

# the compiled particle kernels recompile per input shape; past the limit they silently run eager
torch._dynamo.config.recompile_limit = 32

SPECIES_KEYS = ("statistics", "mass", "mass0", "dofs", "temperature")


def apply_species_spec(module_cfg, spec, **overrides):
    """Copy the species keys spec declares onto a particle module node; overrides win."""
    values = {key: spec[key] for key in SPECIES_KEYS if key in spec}
    values.update(overrides)
    for key, value in values.items():
        module_cfg[key] = value
    return module_cfg


def species_desc(particle, j):
    """'p0 learned fermi dofs 2, 2434 params': what is solved for, and its size."""
    if isinstance(particle, LearnedParticle):
        kind = "learned"
    elif isinstance(particle, EquilibriumParticle):
        mu, T = particle.learn_chemical_potential, particle.learn_temperature
        kind = "eq_muT" if mu and T else "eq_mu" if mu else "eq_T" if T else "eq"
    else:
        kind = type(particle).__name__
    out = f"p{j} {kind}"
    if isinstance(particle, AbstractParticle):
        out += f" {particle.statistics} dofs {particle.dofs:g}"
    out += f", {sum(p.numel() for p in particle.parameters() if p.requires_grad)} params"
    return out


class BaseExperiment:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cpu")  # _init_backend resolves device and dtype from cfg
        self.dtype = torch.get_default_dtype()
        self.condition_prior = ConditionPrior()  # unconditional unless init_physics_pre widens it
        self.condition0 = None
        self.bath = None
        self.telemetry = None

    def __call__(self):
        try:
            run_name = self._init()
            LOGGER.info(
                f"### Starting experiment {self.cfg.exp_name}/{run_name} "
                f"(git_hash={git_sha()}, source={source_hash()}, "
                f"madspace={madspace_hash()}, jobid={self.cfg.jobid}, seed={self.cfg.seed}) ###"
            )
            cuda = self.device.type == "cuda"
            gpu = f" ({torch.cuda.get_device_name(self.device)})" if cuda else ""
            LOGGER.info(f"Backend: {self.device}{gpu}, {str(self.dtype).removeprefix('torch.')}")
            if not self.cfg.save:
                LOGGER.info("save=False: no outputs are written")
            self.full_run()
        except Exception:
            LOGGER.exception("Exiting with error")
            raise

    def full_run(self):
        t0 = time.time()

        self._init_physics()
        self._save_config()

        self._init_train_curves()  # empty until a pretrain fills it
        if self.cfg.train:
            self._init_optimizer()
            self._init_scheduler()
            self.train()
            self._attach_pretrain_curves()
            self._save_state()

        if self.cfg.train and self.cfg.save and self.telemetry is not None:
            self.telemetry.save_npz(os.path.join(self._plot_dir(), "telemetry.npz"))
        if self.cfg.train and self.cfg.plot and self.cfg.save:
            self.plot_training()  # before evaluate() can OOM and lose them

        if self.cfg.evaluate:
            self.evaluate()

        if self.cfg.plot and self.cfg.save:
            self.plot()

        peaks = []
        if self.device.type == "cuda":
            peaks.append(f"GPU {torch.cuda.max_memory_allocated() / 1024**3:.3g} GB")
        peaks.append(f"CPU {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.3g} GB")
        dt = time.time() - t0
        LOGGER.info(
            f"Finished experiment {self.cfg.exp_name}/{self.cfg.run_name} after {dt / 60:.2f}min "
            f"(peak {', '.join(peaks)})"
        )

    @classmethod
    def from_run(cls, run_dir, overrides=None):
        """A finished run rebuilt on the CPU for readouts; overrides: dotted cfg key -> value."""
        cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
        with open_dict(cfg):
            cfg.run_dir, cfg.gpus, cfg.save = run_dir, 0, False
            for key, value in (overrides or {}).items():
                OmegaConf.update(cfg, key, value)
        exp = cls(cfg)
        exp._init_backend()
        exp._init_physics()
        exp._load_state(run_dir)
        return exp

    def _init_physics(self):
        self.init_physics_pre()
        self.init_particles()
        self.condition0 = self.condition_prior.zeros(device=self.device, dtype=self.dtype)
        self.init_physics_post()

    def init_particles(self):
        self.particles = instantiate(self.cfg.particles)
        LOGGER.info(
            "Species: " + "; ".join(species_desc(p, j) for j, p in enumerate(self.particles))
        )
        self.particles.to(self.device, dtype=self.dtype)

    def _init(self):
        run_name = self._init_experiment()
        self._init_directory()

        self._init_logger()
        self._init_backend()

        return run_name

    def _init_experiment(self):
        run_name = self.cfg.run_name
        if run_name is None:
            # drawn before _init_backend seeds: a seed-derived name would collide with an old run's
            run_name = f"{self.cfg.exp_type}_{np.random.randint(low=0, high=9999):04}"
        with open_dict(self.cfg):
            self.cfg.run_name = run_name
            self.cfg.run_dir = os.path.join(self.cfg.base_dir, "runs", self.cfg.exp_name, run_name)
        return run_name

    def _init_directory(self):
        if not self.cfg.save:
            return
        run_dir = Path(self.cfg.run_dir).resolve()
        if run_dir.exists():
            raise ValueError(
                f"Experiment in directory {self.cfg.run_dir} already exists. Aborting."
            )
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "states"), exist_ok=True)

        if self.cfg.save_source:
            write_source_zip(run_dir)

    def _init_logger(self):
        # silence third-party loggers; PlaceHolder entries have no level, hence getLogger
        for name in list(logging.root.manager.loggerDict):
            if "main" not in name and not name.startswith("nbe"):
                logging.getLogger(name).setLevel(logging.WARNING)

        # a second run in the same process keeps logging into the first run's file
        if any(isinstance(handler, logging.FileHandler) for handler in LOGGER.handlers):
            return
        if self.cfg.save:
            add_file_handler(Path(self.cfg.run_dir) / "out_0.log")

    def _init_backend(self):
        self.device = (
            torch.device("cuda", 0)
            if torch.cuda.is_available() and self.cfg.gpus != 0
            else torch.device("cpu")
        )
        torch.set_default_device(self.device)
        self.dtype = torch.float64
        torch.set_default_dtype(self.dtype)
        if self.cfg.seed is not None:
            torch.random.manual_seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)

    _OPTIM_CLASSES = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
    _SOLVER_CLASSES = {"gram": GramEighSolver, "naive": NaiveEighSolver}

    def _state_modules(self):
        """The modules a saved state carries; experiments marching Python-built species extend it."""
        return self.particles

    def _init_optimizer(self):
        mode = self.cfg.training.mode
        if mode == "gd":
            self.optimizer = self._OPTIM_CLASSES[self.cfg.training.optimizer](
                [p for part in self.particles for p in part.parameters() if p.requires_grad],
                lr=self.cfg.training.lr,
                betas=tuple(self.cfg.training.betas),
                eps=self.cfg.training.eps,
                weight_decay=self.cfg.training.weight_decay,
                fused=True,  # see nbe.madnis: no host read of a device-resident step
            )
        elif mode == "natgrad":
            natgrad_cfg = self.cfg.training.natgrad
            solver_cfg = natgrad_cfg.solver
            solver = self._SOLVER_CLASSES[solver_cfg.name](diag_shift=solver_cfg.diag_shift)
            self.optimizer = NaturalGradientOptimizer(
                self.particles,
                solver=solver,
                lr=self.cfg.training.lr,
                chunk_size=natgrad_cfg.chunk_size,
            )
        else:
            raise ValueError(f"training.mode {mode!r} not implemented; expected 'gd' or 'natgrad'")

    def _init_scheduler(self, reset=False):
        """reset=True is the gate retry: restore the initial lr."""
        name = self.cfg.training.scheduler
        if reset:
            # a fresh CosineAnnealingLR starts from the group's current, annealed lr
            for group in self.optimizer.param_groups:
                group["lr"] = group.get("initial_lr", self.cfg.training.lr)
        if name is None:
            self.scheduler = None  # constant lr
        elif name == "CosineAnnealingLR":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.cfg.training.iterations
            )
        else:
            raise ValueError(
                f"training.scheduler {name!r} not implemented; expected null or 'CosineAnnealingLR'"
            )

    def _init_train_curves(self):
        """Empty pretrain history; runs that skip the fit (neff's em_only) need it too."""
        self.train_lr = []
        self.train_loss = []
        self.val_loss = []
        self.val_mae = []
        self.val_step = []  # the training iteration of each validation point
        # natgrad's solver diagnostics; gd leaves them empty
        keys = (*NaturalGradientOptimizer.STEP_KEYS, *NaturalGradientOptimizer.DIAGNOSTIC_KEYS)
        self.train_metrics = {k: [] for k in keys}

    def train(self):
        self._init_train_curves()

        # progress needs a relative gain above es_min_delta; both exits restore the best state
        smallest_val_loss = float("inf")
        best_state = None
        best_step = None
        patience = 0
        es_min_delta = float(self.cfg.training.es_min_delta)
        stop = ""
        start_time = time.time()

        if self.cfg.training.iterations > 0:
            self.validate()  # the untrained anchor, outside the early-stopping bookkeeping

        for step in (pbar := tqdm(range(self.cfg.training.iterations), dynamic_ncols=True)):
            loss = self._step()
            pbar.set_description(f"Loss = {loss:>10.2e}")

            if step == 0 or (step + 1) % self.cfg.training.validate_interval == 0:
                val_loss = self.validate()
                improved = val_loss < smallest_val_loss * (1.0 - es_min_delta)
                if val_loss < smallest_val_loss:
                    smallest_val_loss = val_loss
                    best_state = {
                        k: v.detach().clone() for k, v in self.particles.state_dict().items()
                    }
                    best_step = step
                if improved:
                    patience = 0
                else:
                    patience += 1
                    if patience > self.cfg.training.es_patience:
                        stop = f", early stop after {patience} val checks without gain"
                        break

        if best_state is not None:
            self.particles.load_state_dict(best_state)

        best = (
            f", best val {smallest_val_loss:.3g} at iteration {best_step + 1}"
            if best_step is not None
            else ""
        )
        LOGGER.info(
            f"Pretrain: {len(self.train_loss)}/{self.cfg.training.iterations} iterations{stop}"
            f"{best}, {time.time() - start_time:.0f} s"
        )

    def _attach_pretrain_curves(self):
        """Copy the validation history into the run's Telemetry, so telemetry.npz carries it."""
        tel = self.telemetry
        if tel is None:
            return
        tel.set_aux("pretrain_val_loss", self.val_loss)
        tel.set_aux("pretrain_val_mae", self.val_mae)
        tel.set_aux("pretrain_val_step", self.val_step)

    def make_batch(self):
        return pretrain_batches(
            self.particles, self.condition0, self.cfg.training.batchsize, self.condition_prior
        )

    def _step(self):
        batch = self.make_batch()
        if self.cfg.training.mode == "natgrad":
            info = self.optimizer.step_batch(batch)
        else:
            self.optimizer.zero_grad()
            losses = []
            for (condition, y, target, weights), particle in zip(
                batch, self.particles, strict=True
            ):
                r = particle.fit_quantity(condition, y) - target
                wr = r if weights is None else weights * r
                losses.append(0.5 * (wr * r).sum())
            sum(losses).backward()
            self.optimizer.step()
            info = {"loss": torch.stack(losses).detach().tolist()}
        if self.scheduler is not None:
            self.scheduler.step()
        return self._record(info)

    def _record(self, info):
        loss = float(sum(info["loss"]))
        self.train_loss.append(loss)
        self.train_lr.append(float(self.optimizer.param_groups[0]["lr"]))
        for key in self.train_metrics.keys() & info.keys():
            value = info[key][0]  # None (a step not tried, no gain ratio) keeps its slot
            self.train_metrics[key].append(np.nan if value is None else float(value))
        return loss

    @staticmethod
    def _residual_metrics(*residuals, weights=None):
        """Pooled (0.5 sum w r^2, unweighted mean |r|); weights: a mean-1 tensor per residual."""
        n = sum(r.numel() for r in residuals)
        ws = [None] * len(residuals) if weights is None else weights
        loss = abs_sum = 0.0
        for r, w in zip(residuals, ws, strict=True):
            wr = r if w is None else w.reshape(r.shape) * r
            loss += 0.5 * float((wr * r).sum())
            abs_sum += float(r.abs().sum())
        return loss, abs_sum / max(n, 1)

    def _record_validation(self, val_loss, val_mae):
        """Commit one validation point and return its loss for early stopping."""
        self.val_loss.append(val_loss)
        self.val_mae.append(val_mae)
        self.val_step.append(len(self.train_loss))
        return val_loss

    def _save_config(self):
        if not self.cfg.save:
            return

        with open(Path(self.cfg.run_dir) / "config.yaml", "w", encoding="utf-8") as file:
            file.write(OmegaConf.to_yaml(self.cfg))

    @staticmethod
    def _state_path(run_dir):
        return os.path.join(run_dir, "states", "state_run0.pt")

    def _state(self):
        """What a finished run saves; _load_state reads it back."""
        return {"particles": self._state_modules().state_dict()}

    def _save_state(self):
        if self.cfg.save:
            torch.save(self._state(), self._state_path(self.cfg.run_dir))

    def _load_state(self, run_dir):
        """Put a finished run's saved state into this experiment; returns the state."""
        path = self._state_path(run_dir)
        LOGGER.info(f"Loading state from {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        self._state_modules().load_state_dict(state["particles"])
        return state

    def init_physics_pre(self):
        pass

    def init_physics_post(self):
        pass

    def _plot_dir(self):
        plot_path = os.path.join(self.cfg.run_dir, "plots_0")
        os.makedirs(plot_path, exist_ok=True)
        return plot_path
