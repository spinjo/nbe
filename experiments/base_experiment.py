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

from beans.bath import Bath
from beans.conditioning import ConditionPrior
from beans.natgrad import (
    AssembledSVDSolver,
    GramEighSolver,
    NaiveEighSolver,
    NaturalGradientOptimizer,
)
from beans.particle import G_MEASURE_POWERS
from beans.pretrain import pretrain_batches
from experiments.logger import FORMATTER, LOGGER, MEMORY_HANDLER
from experiments.provenance import env_stamp, git_sha, source_hash, write_source_zip

# the compiled particle kernels recompile per input shape; past the limit they silently run eager
torch._dynamo.config.recompile_limit = 32

SPECIES_KEYS = ("is_boson", "mass", "mass0", "dofs", "temperature")


def apply_species_spec(module_cfg, spec, **overrides):
    """Copy the species keys `spec` declares onto a particle module node; `overrides` win."""
    values = {key: spec[key] for key in SPECIES_KEYS if key in spec}
    values.update(overrides)
    for key, value in values.items():
        module_cfg[key] = value
    return module_cfg


class BaseExperiment:
    _MARCH_REF_ATTRS = ()  # march-derived scalars evaluate() reads; saved with the trajectory

    def __init__(self, cfg):
        self.cfg = cfg
        self._warm_state_cache = None
        self.device = torch.device("cpu")  # _init_backend resolves device and dtype from cfg
        self.dtype = torch.get_default_dtype()
        self.condition_prior = ConditionPrior()  # unconditional unless init_physics_pre widens it
        self.condition0 = None
        self.bath = None
        self.trajectory = None
        self.telemetry = None
        self.val_grids = []  # deterministic validation grid per species

    def __call__(self):
        try:
            run_name = self._init()
            env = env_stamp()
            LOGGER.info(
                f"### Starting experiment {self.cfg.exp_name}/{run_name} (git_hash={git_sha()}, "
                f"source={source_hash()}, madspace={env['madspace']}, cores={env['cores']}, "
                f"cpus={env['cpus']}, jobid={self.cfg.jobid}) ###"
            )
            self.full_run()
        except Exception:
            LOGGER.exception("Exiting with error")
            raise
        finally:
            # flush buffered logger messages if init never got far enough to install a handler
            if MEMORY_HANDLER in LOGGER.handlers:
                stream_handler = logging.StreamHandler()
                stream_handler.setLevel(logging.DEBUG)
                stream_handler.setFormatter(FORMATTER)
                MEMORY_HANDLER.setTarget(stream_handler)
                MEMORY_HANDLER.close()

    def full_run(self):
        t0 = time.time()

        self.init_physics_pre()
        self.init_particles()
        self.condition0 = self.condition_prior.zeros(device=self.device, dtype=self.dtype)
        self.init_physics_post()
        self._load_warm_state()  # needs the species / trajectory / bath from init_physics_post

        if not self.warm_start:  # don't overwrite run 0's config.yaml
            self._save_config("config.yaml")
        self._save_config(f"config_{self.cfg.run_idx}.yaml")

        if self.cfg.train:
            self._init_optimizer()
            self._init_scheduler()
            self.train()
            self._attach_pretrain_curves()
            self._save_state()

        if self.cfg.train and self.cfg.plot and self.cfg.save:
            self.plot_training()  # before evaluate() can OOM and lose them

        if self.cfg.evaluate:
            self.evaluate()

        if self.cfg.plot and self.cfg.save:
            self.plot()

        if self.device.type == "cuda":
            max_gpuram_used = torch.cuda.max_memory_allocated() / 1024**3
            LOGGER.info(f"GPU_RAM_max_used = {max_gpuram_used:.3} GB")
        max_cpuram_used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        LOGGER.info(f"CPU_RAM_max_used = {max_cpuram_used:.3} GB")
        dt = time.time() - t0
        LOGGER.info(
            f"Finished experiment {self.cfg.exp_name}/{self.cfg.run_name} after {dt / 60:.2f}min = {dt / 60**2:.2f}h"
        )

    def init_particles(self):
        self.particles = instantiate(self.cfg.particles)

        self.stamp_g_measure(self.particles)

        num_parameters = sum(p.numel() for p in self.particles.parameters() if p.requires_grad)
        LOGGER.info(f"Instantiated particle list with {num_parameters} learnable parameters")

        self.particles.to(self.device, dtype=self.dtype)

    def stamp_g_measure(self, particles):
        """Give every marched species the run's g_measure, even ones hydra injection misses."""
        g_measure = self.cfg.training.g_measure
        assert g_measure in G_MEASURE_POWERS, (
            f"training.g_measure must be one of {tuple(G_MEASURE_POWERS)}, got {g_measure!r}"
        )
        for particle in particles:
            particle.g_measure = g_measure
        return particles

    def _init(self):
        run_name = self._init_experiment()
        self._init_directory()

        self._init_logger()
        self._init_backend()

        return run_name

    def _init_experiment(self):
        self.warm_start = self.cfg.warm_start_idx is not None

        if not self.warm_start:
            if self.cfg.run_name is None:
                # drawn before seeding: a seed-derived name would collide with the existing run dir
                run_name = f"{self.cfg.exp_type}_{np.random.randint(low=0, high=9999):04}"
            else:
                run_name = self.cfg.run_name

            run_dir = os.path.join(self.cfg.base_dir, "runs", self.cfg.exp_name, run_name)
            run_idx = 0
            LOGGER.info(f"Creating new experiment {self.cfg.exp_name}/{run_name}")

        else:
            run_name = self.cfg.run_name
            run_idx = self.cfg.run_idx + 1
            LOGGER.info(
                f"Warm-starting from existing experiment {self.cfg.exp_name}/{run_name} for run {run_idx}"
            )

        with open_dict(self.cfg):
            self.cfg.run_idx = run_idx
            if not self.warm_start:
                self.cfg.warm_start_idx = 0
                self.cfg.run_name = run_name
                self.cfg.run_dir = run_dir

        if self.cfg.seed is not None:
            LOGGER.info(f"Using seed {self.cfg.seed}")
            torch.random.manual_seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)

        return run_name

    def _init_directory(self):
        if not self.cfg.save:
            LOGGER.info("Running with save=False, i.e. no outputs will be saved")
            return
        run_dir = Path(self.cfg.run_dir).resolve()
        if run_dir.exists() and not self.warm_start:
            raise ValueError(
                f"Experiment in directory {self.cfg.run_dir} already exists. Aborting."
            )
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "states"), exist_ok=True)

        if self.cfg.save_source and not self.warm_start:
            LOGGER.debug(f"Saving source to {run_dir}/source.zip ({source_hash()})")
            write_source_zip(run_dir)

    def _init_logger(self):
        # silence third-party loggers; PlaceHolder entries have no level, hence getLogger
        for name in list(logging.root.manager.loggerDict):
            if "main" not in name and not name.startswith("beans"):
                logging.getLogger(name).setLevel(logging.WARNING)

        # a second run in the same process keeps logging into the first run's file
        if MEMORY_HANDLER not in LOGGER.handlers:
            LOGGER.info("Logger already initialized")
            return

        if self.cfg.save:
            file_handler = logging.FileHandler(
                Path(self.cfg.run_dir) / f"out_{self.cfg.run_idx}.log"
            )
            file_handler.setFormatter(FORMATTER)
            file_handler.setLevel(logging.DEBUG)
            LOGGER.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(LOGGER.level)
        stream_handler.setFormatter(FORMATTER)
        LOGGER.addHandler(stream_handler)

        LOGGER.propagate = False  # avoid duplicate log outputs
        # the beans package logs under its module names; same handlers, same run log
        library = logging.getLogger("beans")
        library.setLevel(LOGGER.level)
        for handler in LOGGER.handlers:
            if handler is not MEMORY_HANDLER:
                library.addHandler(handler)
        library.propagate = False
        LOGGER.removeHandler(MEMORY_HANDLER)
        for record in MEMORY_HANDLER.buffer:  # pre-init logs: run identity, seed
            LOGGER.handle(record)
        MEMORY_HANDLER.close()

        LOGGER.debug("Logger initialized")

    def _init_backend(self):
        self.device = (
            torch.device("cuda", 0)
            if torch.cuda.is_available() and self.cfg.gpus != 0
            else torch.device("cpu")
        )
        torch.set_default_device(self.device)
        LOGGER.info(f"Using device {self.device}")
        if self.device.type == "cuda":
            LOGGER.info(f"GPU: {torch.cuda.get_device_name(self.device)}")

        self.dtype = torch.float64 if self.cfg.use_float64 else torch.float32
        torch.set_default_dtype(self.dtype)
        LOGGER.debug(f"Using dtype {self.dtype}")

    _OPTIM_CLASSES = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
    _SOLVER_CLASSES = {
        "gram": GramEighSolver,
        "assembled": AssembledSVDSolver,
        "naive": NaiveEighSolver,
    }

    def _state_modules(self):
        """The modules a checkpoint carries; experiments marching Python-built species extend it."""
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
            )
        elif mode == "natgrad":
            natgrad_cfg = self.cfg.training.natgrad
            solver_cfg = natgrad_cfg.solver
            if solver_cfg.name not in self._SOLVER_CLASSES:
                raise ValueError(
                    f"training.natgrad.solver.name {solver_cfg.name!r} not implemented; expected "
                    f"one of {sorted(self._SOLVER_CLASSES)}"
                )
            solver = self._SOLVER_CLASSES[solver_cfg.name](
                rcond=solver_cfg.rcond, diag_shift=solver_cfg.diag_shift
            )
            self.optimizer = NaturalGradientOptimizer(
                self.particles,
                solver=solver,
                lr=self.cfg.training.lr,
                chunk_size=natgrad_cfg.chunk_size,
            )
        else:
            raise ValueError(f"training.mode {mode!r} not implemented; expected 'gd' or 'natgrad'")
        LOGGER.debug(f"Using {mode} optimizer with lr={self.cfg.training.lr}")

        if self.warm_start:
            saved = self._warm_state().get("optimizer")
            # natgrad's state is param_groups only, and neff rebuilds it over other parameters
            if saved is not None and mode != "natgrad":
                self.optimizer.load_state_dict(saved)

    def _init_scheduler(self, reset=False):
        """reset=True is the gate retry: restore the initial lr and skip the warm-start reload."""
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
        LOGGER.debug(f"Using learning rate scheduler {name}")

        if self.warm_start and not reset and self.scheduler is not None:
            self.scheduler.load_state_dict(self._warm_state()["scheduler"])

    def _init_train_curves(self):
        """Empty pretrain history; runs that skip the fit (neff's em_only) need it too."""
        (
            self.train_lr,
            self.train_loss,
            self.val_loss,
            self.val_mae,
            self.train_time,  # cumulative training seconds per iteration
        ) = ([], [], [], [], [])
        self.train_metrics = self._init_metrics()
        self.val_metrics = self._init_metrics()
        self.val_metrics["step"] = []

    def train(self):
        self._init_train_curves()

        # progress needs a relative gain above es_min_delta; both exits restore the best state
        smallest_val_loss = float("inf")
        best_state = None
        best_step = None
        patience = 0
        n_done = 0
        es_min_delta = float(self.cfg.training.es_min_delta)

        LOGGER.info(
            f"Starting to train for {self.cfg.training.iterations} iterations "
            f"using early stopping with patience {self.cfg.training.es_patience} "
            f"while validating every {self.cfg.training.validate_interval} iterations"
        )
        start_time = time.time()
        train_time = 0.0

        if self.cfg.training.iterations > 0:
            self.validate()  # the untrained anchor, outside the early-stopping bookkeeping

        for step in (pbar := tqdm(range(self.cfg.training.iterations), dynamic_ncols=True)):
            t0 = time.time()
            loss = self._step()
            pbar.set_description(f"Loss = {loss:>10.2e}")
            train_time += time.time() - t0
            n_done = step + 1
            self.train_time.append(train_time)  # validation is not a production cost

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
                        best = (
                            f", best {smallest_val_loss:.4g} at iteration {best_step + 1}"
                            if best_step is not None
                            else ", no improvement ever recorded"
                        )
                        LOGGER.info(
                            f"Early stopping in iteration {step + 1} after {patience} val checks "
                            f"without > {es_min_delta:.1%} relative improvement "
                            f"(val {val_loss:.4g}{best})"
                        )
                        break

        if best_state is not None:
            self.particles.load_state_dict(best_state)

        full_time = time.time() - start_time
        LOGGER.info(
            f"Finished training for {n_done} iterations after "
            f"{full_time / 60:.2f}min = {full_time / 60**2:.2f}h"
        )

    def _attach_pretrain_curves(self):
        """Copy the pretrain history into the run's Telemetry, so telemetry.npz carries it."""
        tel = self.telemetry
        if tel is None:
            return
        tel.set_aux("pretrain_train_loss", self.train_loss)
        tel.set_aux("pretrain_val_loss", self.val_loss)
        tel.set_aux("pretrain_val_mae", self.val_mae)
        tel.set_aux("pretrain_val_step", self.val_metrics.get("step", []))
        tel.set_aux("pretrain_train_time", self.train_time)
        tel.set_aux("pretrain_lr", self.train_lr)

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
            value = info[key][0]
            if value is not None:
                self.train_metrics[key].append(float(value))
        return loss

    @staticmethod
    def _residual_metrics(*residuals, weights=None):
        """Pooled (0.5 sum w r^2, mean w|r|); `weights`: one mean-1 tensor per residual, or None."""
        n = sum(r.numel() for r in residuals)
        ws = [None] * len(residuals) if weights is None else weights
        loss = abs_sum = 0.0
        for r, w in zip(residuals, ws, strict=True):
            wr = r if w is None else w.reshape(r.shape) * r
            loss += 0.5 * float((wr * r).sum())
            abs_sum += float(wr.abs().sum())
        return loss, abs_sum / max(n, 1)

    def _record_validation(self, val_loss, val_mae):
        """Commit one validation point and return its loss for early stopping."""
        self.val_loss.append(val_loss)
        self.val_mae.append(val_mae)
        self.val_metrics["step"].append(len(self.train_loss))  # the training curves' abscissa
        return val_loss

    def _save_config(self, filename):
        if not self.cfg.save:
            return

        config_filename = Path(self.cfg.run_dir) / filename
        LOGGER.debug(f"Saving config at {config_filename}")
        with open(config_filename, "w", encoding="utf-8") as file:
            file.write(OmegaConf.to_yaml(self.cfg))

    def _warm_state(self):
        """The warm-start checkpoint, read once."""
        if self._warm_state_cache is None:
            state_path = os.path.join(
                self.cfg.run_dir, "states", f"state_run{self.cfg.warm_start_idx}.pt"
            )
            LOGGER.info(f"Loading state from {state_path}")
            self._warm_state_cache = torch.load(state_path, map_location="cpu", weights_only=False)
        return self._warm_state_cache

    def _load_warm_state(self):
        """Restore particles, march refs and flows, and the trajectory only when not re-marching."""
        if not self.warm_start:
            return
        state = self._warm_state()
        modules = self._state_modules()
        # non-strict for checkpoints predating a module set change
        incompatible = modules.load_state_dict(state["particles"], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            LOGGER.warning(
                f"Checkpoint/module mismatch: missing {list(incompatible.missing_keys)}, "
                f"unexpected {list(incompatible.unexpected_keys)}"
            )
        # snapshots are keyed by logx and never cleared, so a re-march could roll back into them
        trajectory, snaps = self.trajectory, state.get("trajectory")
        if trajectory is not None and snaps and not self.cfg.train:
            trajectory.load_state_dict(snaps, device=self.device)
            LOGGER.info(f"Loaded {len(trajectory.logxs)} trajectory snapshots")
        for key, value in (state.get("march_refs") or {}).items():
            setattr(self, key, value)
        # flows are built lazily at the first collision, so the bath applies them then
        bath, flows = self.bath, state.get("madnis_flows")
        if bath is not None and flows:
            bath.madnis.load_state(flows)

    def _save_state(self):
        if not self.cfg.save:
            return

        state_path = os.path.join(self.cfg.run_dir, "states", f"state_run{self.cfg.run_idx}.pt")
        LOGGER.debug(f"Saving state at {state_path}")
        # detbal has no trajectory, and its bath is a bare CollisionTerm
        bath, trajectory = self.bath, self.trajectory
        save_trajectory = trajectory is not None and self.cfg.save_trajectory
        madnis_flows = bath.madnis.state_dict() if isinstance(bath, Bath) else {}
        torch.save(
            {
                "particles": self._state_modules().state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (self.scheduler.state_dict() if self.scheduler is not None else None),
                "madnis_flows": madnis_flows,  # a warm start resumes the proposal
                "trajectory": (trajectory.state_dict() if save_trajectory else None),
                "march_refs": {k: getattr(self, k, None) for k in self._MARCH_REF_ATTRS},
            },
            state_path,
        )

    def init_physics_pre(self):
        pass

    def init_physics_post(self):
        pass

    def _render_plots(self, plotter, plot_dict, msg="Creating plots"):
        """Resolve the run's plot dir and hand `plot_dict` to `plotter`."""
        # val curves are drawn at their training step, not squeezed into 1..L
        plot_dict.setdefault("val_step", list(self.val_metrics.get("step", [])))
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"{msg} in {plot_path}")
        plotter(self.cfg, plot_path, plot_dict)

    _EXTRA_METRIC_KEYS = ()  # experiment-specific curves beyond the optimizer diagnostics

    def _init_metrics(self):
        """Empty per-metric curves in page order; gd records no solver diagnostics."""
        natgrad = self.cfg.training.mode == "natgrad"
        keys = ["step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS] if natgrad else []
        return {k: [] for k in [*keys, *self._EXTRA_METRIC_KEYS]}
