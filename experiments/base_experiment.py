import logging
import os
import resource
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, errors, open_dict
from tqdm.auto import tqdm

import experiments.logger as logger_module
from beans.natgrad import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
    NaturalGradientOptimizer,
    TruncatedSVDSolver,
)
from beans.particle import G_MEASURE_POWERS, LearnedParticle
from experiments.distributed import broadcast_module_
from experiments.logger import FORMATTER, LOGGER, MEMORY_HANDLER, RankFilter

# True to debug autograd issues (slow)
torch.autograd.set_detect_anomaly(False)


def _migrate_legacy_particle_state(state_dict, current_state_dict):
    """Old LearnedParticle direct-params checkpoints carried a leading eta-correction channel later
    folded into corr (see LearnedParticle._split_params / migrate_legacy_generator_params). Patch any
    net.generator_params entry whose loaded length is exactly one more than the freshly-instantiated
    particles expect (the EquilibriumParticle (T[, mu]) buffers are unaffected -- their shape never
    changed, so they never mismatch here) before load_state_dict."""
    for key, tensor in state_dict.items():
        if not key.endswith("generator_params"):
            continue
        cur = current_state_dict.get(key)
        if cur is not None and tensor.shape[-1] == cur.shape[-1] + 1:
            LOGGER.info(f"Migrating legacy generator_params checkpoint entry {key}")
            state_dict[key] = LearnedParticle.migrate_legacy_generator_params(tensor)
    return state_dict


class BaseExperiment:
    def __init__(self, cfg, rank=0, world_size=1, local_rank=0):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.is_master = rank == 0

    def __call__(self):
        try:
            run_name = self._init()
            try:
                git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()[
                    :7
                ]
            except (subprocess.CalledProcessError, FileNotFoundError):
                git_hash = "unknown"
            LOGGER.info(
                f"### Starting experiment {self.cfg.exp_name}/{run_name} (git_hash={git_hash}, jobid={self.cfg.jobid}) ###"
            )
            self.full_run()
        except errors.ConfigAttributeError as e:
            LOGGER.exception("Tried to access key that is not specified in the config files")
            raise e
        except Exception as e:
            LOGGER.exception("Exiting with error")
            raise e

        # flush buffered logger messages if init failed
        if not logger_module.LOGGING_INITIALIZED:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.DEBUG)
            MEMORY_HANDLER.setTarget(stream_handler)
            MEMORY_HANDLER.close()

    def full_run(self):
        t0 = time.time()

        self.init_physics_pre()
        self.init_particles()
        self.init_physics_post()

        self._save_config("config.yaml")
        self._save_config(f"config_{self.cfg.run_idx}.yaml")

        if self.cfg.train:
            self._init_optimizer()
            self._init_scheduler()
            self.train()
            self._attach_pretrain_curves()
            self._save_state()

        if self.cfg.train and self.cfg.plot and self.cfg.save and self.is_master:
            self.plot_training()  # write train-derived plots now, before evaluate() can OOM and lose them

        if self.cfg.evaluate:
            self.evaluate()  # collective when it touches the collision; workers join, master records

        if self.cfg.plot and self.cfg.save and self.is_master:
            self.plot()

        if self.device.type == "cuda":
            max_gpuram_used = torch.cuda.max_memory_allocated() / 1024**3
            max_gpuram_total = torch.cuda.mem_get_info()[1] / 1024**3
            LOGGER.info(f"GPU_RAM_max_used = {max_gpuram_used:.3} GB")
            LOGGER.info(f"GPU_RAM_max_total = {max_gpuram_total:.3} GB")
        max_cpuram_used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        LOGGER.info(f"CPU_RAM_max_used = {max_cpuram_used:.3} GB")
        dt = time.time() - t0
        LOGGER.info(
            f"Finished experiment {self.cfg.exp_name}/{self.cfg.run_name} after {dt / 60:.2f}min = {dt / 60**2:.2f}h"
        )

    def init_particles(self):
        self.particles = instantiate(self.cfg.particles)

        # g_measure (which moment g_p = y^2*E^(p-1)*f is fitted & sampled) is a training-metric choice,
        # not a species property -- physics is p-invariant. Stamp the one training value onto every
        # particle at construction so all species share one metric. Fixed for the run: it feeds the
        # ctor-time defaults elsewhere only via these two attrs, and is never mutated afterwards.
        g_measure = self.cfg.training.g_measure
        assert g_measure in G_MEASURE_POWERS, (
            f"training.g_measure must be one of {tuple(G_MEASURE_POWERS)}, got {g_measure!r}"
        )
        for particle in self.particles:
            particle.g_measure = g_measure
            particle.g_power = G_MEASURE_POWERS[g_measure]

        num_parameters = sum(p.numel() for p in self.particles.parameters() if p.requires_grad)
        LOGGER.info(f"Instantiated particle list with {num_parameters} learnable parameters")

        if self.warm_start:
            state_path = os.path.join(
                self.cfg.run_dir, "states", f"state_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                state_dict = torch.load(state_path, map_location="cpu", weights_only=False)[
                    "particles"
                ]
                LOGGER.info(f"Loading particles from {state_path}")
                state_dict = _migrate_legacy_particle_state(state_dict, self.particles.state_dict())
                self.particles.load_state_dict(state_dict)
            except FileNotFoundError as err:
                raise ValueError(f"Cannot load particles from {state_path}") from err

        self.particles.to(self.device, dtype=self.dtype)
        # No DistributedDataParallel wrap: the natural-gradient optimizer never calls .backward(), so
        # DDP's hook-based all-reduce is dead weight; multi-GPU syncs params via broadcast instead.

    def _init(self):
        run_name = self._init_experiment()
        self._init_directory()

        self._init_logger()
        self._init_backend()

        return run_name

    def _init_experiment(self):
        self.warm_start = False if self.cfg.warm_start_idx is None else True

        if not self.warm_start:
            if self.cfg.run_name is None:
                expname = self.cfg.exp_type
                rnd_number = np.random.randint(low=0, high=9999)
                run_name = f"{expname}_{rnd_number:04}"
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
            LOGGER.info(f"Using seed {self.cfg.seed} (+rank for the data-parallel inner-MC split)")
            # rank-offset so each rank draws independent inner collision samples; model init and
            # outer momenta diverge too but are re-synced by broadcast (see init_particles / stepper)
            torch.random.manual_seed(self.cfg.seed + self.rank)
            np.random.seed(self.cfg.seed + self.rank)

        return run_name

    def _init_directory(self):
        if not self.cfg.save:
            LOGGER.info("Running with save=False, i.e. no outputs will be saved")
            return
        if not self.is_master:  # only the master writes run dirs / source.zip
            return

        run_dir = Path(self.cfg.run_dir).resolve()
        if run_dir.exists() and not self.warm_start:
            raise ValueError(
                f"Experiment in directory {self.cfg.run_dir} already exists. Aborting."
            )
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "states"), exist_ok=True)

        if self.cfg.save_source:
            zip_name = os.path.join(self.cfg.run_dir, "source.zip")
            LOGGER.debug(f"Saving source to {zip_name}")
            zipf = zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED)
            path_code = os.path.join(self.cfg.base_dir, "beans")
            path_experiment = os.path.join(self.cfg.base_dir, "experiments")
            for path in [path_code, path_experiment]:
                for root, _, files in os.walk(path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        zipf.write(file_path, os.path.relpath(file_path, path))
            zipf.close()

    def _init_logger(self):
        # silence third-party loggers (hydra, torch, matplotlib, fontTools, ...)
        for name, other_logger in logging.root.manager.loggerDict.items():
            if "main" not in name:
                other_logger.level = logging.WARNING

        if logger_module.LOGGING_INITIALIZED:
            LOGGER.info("Logger already initialized")
            return

        if self.cfg.save and self.is_master:  # only the master writes the log file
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

        # flush pre-init buffered logs to the stream handler
        MEMORY_HANDLER.setTarget(stream_handler)
        MEMORY_HANDLER.close()
        LOGGER.removeHandler(MEMORY_HANDLER)

        LOGGER.propagate = False  # avoid duplicate log outputs

        rank_filter = RankFilter(self.is_master)
        LOGGER.addFilter(rank_filter)  # only log from master

        logger_module.LOGGING_INITIALIZED = True
        LOGGER.debug("Logger initialized")

    def _init_backend(self):
        self.device = (
            torch.device("cuda", self.local_rank)  # each rank on its own GPU
            if torch.cuda.is_available() and self.cfg.gpus != 0
            else torch.device("cpu")
        )
        torch.set_default_device(self.device)
        LOGGER.info(f"Using device {self.device}; see {self.world_size} rank(s) in total")
        if self.device.type == "cuda":
            # helps diagnose incompatible-arch crashes from the log
            LOGGER.info(f"GPU: {torch.cuda.get_device_name(self.local_rank)}")

        self.dtype = torch.float64 if self.cfg.use_float64 else torch.float32
        torch.set_default_dtype(self.dtype)
        LOGGER.debug(f"Using dtype {self.dtype}")

        torch.set_float32_matmul_precision(self.cfg.float32_matmul_precision)
        LOGGER.debug(f"Using float32_matmul_precision {self.cfg.float32_matmul_precision}")

    _OPTIM_CLASSES = {
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
        "RAdam": torch.optim.RAdam,
    }
    _SOLVER_CLASSES = {
        "gram": GramEighSolver,
        "assembled": AssembledSVDSolver,
        "naive": NaiveEighSolver,
        "truncated": TruncatedSVDSolver,
        "gradient": GradientSolver,  # plain (unregularized) gradient direction, conditioning probe
    }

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
            retired = {k for k in ("rtol_smooth", "eps1") if k in solver_cfg}
            if retired:
                raise ValueError(
                    f"natgrad.solver {sorted(retired)} removed (rcond+diag_shift are the only "
                    "regularizers); drop these keys from the config"
                )
            if "direction" in natgrad_cfg:
                raise ValueError(
                    "natgrad.direction removed; the update direction is the solver's -- select the "
                    "plain-gradient probe via natgrad.solver.name=gradient"
                )
            solver = self._SOLVER_CLASSES[solver_cfg.name](
                rcond=solver_cfg.rcond,
                diag_shift=solver_cfg.diag_shift,
                k=solver_cfg.k,
                power_iterations=solver_cfg.power_iterations,
            )
            self.optimizer = NaturalGradientOptimizer(
                self.particles,
                solver=solver,
                lr=self.cfg.training.lr,
                chunk_size=natgrad_cfg.chunk_size,
                step_control=natgrad_cfg.step_control,
                norm_constraint_C=natgrad_cfg.norm_constraint_C,
            )
        else:
            raise ValueError(f"training.mode {mode!r} not implemented; expected 'gd' or 'natgrad'")
        LOGGER.debug(f"Using {mode} optimizer with lr={self.cfg.training.lr}")

        if self.warm_start:
            state_path = os.path.join(
                self.cfg.run_dir, "states", f"state_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                state_dict = torch.load(state_path, map_location="cpu", weights_only=False)[
                    "optimizer"
                ]
                LOGGER.info(f"Loading optimizer from {state_path}")
                self.optimizer.load_state_dict(state_dict)
            except FileNotFoundError as err:
                raise ValueError(f"Cannot load optimizer from {state_path}") from err

    def _init_scheduler(self):
        name = self.cfg.training.scheduler
        if name is None:
            self.scheduler = None  # constant lr
        elif name == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.cfg.training.plateau_factor,
                patience=self.cfg.training.plateau_patience,
            )
        elif name == "CosineAnnealingLR":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=int(self.cfg.training.iterations * self.cfg.training.scheduler_scale),
                eta_min=self.cfg.training.cosanneal_eta_min,
            )
        else:
            raise ValueError(
                f"training.scheduler {name!r} not implemented; "
                f"expected null, 'ReduceLROnPlateau', or 'CosineAnnealingLR'"
            )
        LOGGER.debug(f"Using learning rate scheduler {name}")

        if self.warm_start and self.scheduler is not None:
            state_path = os.path.join(
                self.cfg.run_dir, "states", f"state_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                state_dict = torch.load(state_path, map_location="cpu", weights_only=False)[
                    "scheduler"
                ]
                LOGGER.info(f"Loading scheduler from {state_path}")
                self.scheduler.load_state_dict(state_dict)
            except FileNotFoundError as err:
                raise ValueError(f"Cannot load scheduler from {state_path}") from err

    def train(self):
        (
            self.train_lr,
            self.train_loss_grad,
            self.train_loss,
            self.val_loss,
            self.val_mae,  # every validate() records it via _record_validation
            self.train_time,  # cumulative training seconds per iteration
            self.grad_norm_train,
        ) = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        self.train_metrics = self._init_metrics()
        self.val_metrics = self._init_metrics()
        self.val_metrics["step"] = []

        # Pretrain (equilibrium fit) is collision-free, so the master runs it alone; the workers wait
        # at the broadcast below and receive the pretrained params. The subsequent march is collective.
        if not self.is_master:
            broadcast_module_(self.particles)
            return

        # early stopping: progress (resets patience) requires improving the best by > es_min_delta RELATIVE
        smallest_val_loss = 1e10
        patience = 0
        es_min_delta = float(self.cfg.training.es_min_delta)

        LOGGER.info(
            f"Starting to train for {self.cfg.training.iterations} iterations "
            f"using early stopping with patience {self.cfg.training.es_patience} "
            f"while validating every {self.cfg.training.validate_interval} iterations"
        )
        self.training_start_time = time.time()
        self.training_start_time_corrected = time.time()  # reset at first iteration
        train_time, val_time = 0.0, 0.0

        for step in (
            pbar := tqdm(
                range(self.cfg.training.iterations),
                total=self.cfg.training.iterations,
                dynamic_ncols=True,
                leave=True,
                desc="",
            )
        ):
            # training
            self.particles.train()
            t0 = time.time()
            loss = self._step(step)
            pbar.set_description(f"Loss = {loss:>10.2e}")
            train_time += time.time() - t0
            self.train_time.append(train_time)  # training only; validation is not a production cost

            if step == 0 or (step + 1) % self.cfg.training.validate_interval == 0:
                t0 = time.time()
                val_loss = self.validate(step)
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                val_time += time.time() - t0
                improved = val_loss < smallest_val_loss * (1.0 - es_min_delta)
                smallest_val_loss = min(smallest_val_loss, val_loss)  # always track the true best
                if improved:
                    patience = 0
                else:
                    patience += 1
                    if patience > self.cfg.training.es_patience:
                        LOGGER.info(
                            f"Early stopping in iteration {step} after {patience} val checks "
                            f"without > {es_min_delta:.1%} relative improvement"
                        )
                        break

            if step == 0:
                self.training_start_time_corrected = time.time()
            dt = time.time() - self.training_start_time
            if (
                step in [9, 99, 999, 9999, 99999]
                or (step + 1) % self.cfg.training.validate_interval == 0
            ):
                dt_corrected = time.time() - self.training_start_time_corrected
                dt_estimate = dt_corrected * self.cfg.training.iterations / (step + 1)
                LOGGER.info(
                    f"Finished iteration {step + 1} after {dt:.2f}s, "
                    f"training time estimate: {dt_estimate / 60:.2f}min "
                    f"= {dt_estimate / 60**2:.2f}h"
                )

        full_time = time.time() - self.training_start_time
        LOGGER.info(
            f"Finished training for {step} iterations after {full_time / 60:.2f}min = {full_time / 60**2:.2f}h"
        )
        LOGGER.info(
            f"Spend {train_time / full_time * 100:.2f}% training and {val_time / full_time * 100:.2f}% validating"
        )
        broadcast_module_(self.particles)  # hand the pretrained params to the workers for the march

    def _attach_pretrain_curves(self):
        """Hand the pretrain history to the run's Telemetry, so telemetry.npz carries it too."""
        tel = getattr(self, "telemetry", None)
        if tel is None:
            return
        tel.set_aux("pretrain_train_loss", self.train_loss)
        tel.set_aux("pretrain_val_loss", self.val_loss)
        tel.set_aux("pretrain_val_mae", self.val_mae)
        tel.set_aux("pretrain_val_step", self.val_metrics.get("step", []))
        tel.set_aux("pretrain_train_time", self.train_time)
        tel.set_aux("pretrain_lr", self.train_lr)
        grid = getattr(self, "val_grid", None)  # val_loss is a half-sum, so mse = 2*val_loss/size
        if grid is not None:
            tel.set_aux("pretrain_val_grid_size", [len(grid)])

    def _step(self, step):
        closure = self.make_closure()
        if self.cfg.training.mode == "natgrad":
            info = self.optimizer.step(closure)
        else:
            batch = closure()
            self.optimizer.zero_grad()
            losses = []
            for (rho, y, target, weights), particle in zip(batch, self.particles, strict=True):
                r = particle.fit_quantity(rho, y) - target
                wr = r if weights is None else weights * r
                losses.append(0.5 * (wr * r).sum())
            sum(losses).backward()
            params = self.optimizer.param_groups[0]["params"]
            grad_norm = torch.nn.utils.clip_grad_norm_(params, float("inf"))  # measure only
            if self.cfg.training.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, self.cfg.training.clip_grad_norm)
            self.optimizer.step()
            info = {"loss": [loss_i.item() for loss_i in losses], "grad_norm": float(grad_norm)}
        if isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
            self.scheduler.step()
        return self._record(info, step)

    def _record(self, info, step):
        loss = float(sum(info["loss"]))
        self.train_loss.append(loss)
        self.train_loss_grad.append(loss)
        self.train_lr.append(float(self.optimizer.param_groups[0]["lr"]))
        if info.get("grad_norm") is not None:
            self.grad_norm_train.append(torch.as_tensor(info["grad_norm"], device=self.device))
        for key in self.train_metrics:
            if key in info:
                value = info[key]
                value = value[0] if isinstance(value, (list, tuple)) else value
                if value is not None:
                    self.train_metrics[key].append(float(value))
        return loss

    @torch.no_grad()
    def validate(self, step):
        raise NotImplementedError()

    @staticmethod
    def _residual_metrics(*residuals):
        """(0.5*sum r^2, mean|r|) pooled over every residual tensor -- one validation point's pair."""
        n = sum(r.numel() for r in residuals)
        return (
            0.5 * sum(float((r**2).sum()) for r in residuals),
            sum(float(r.abs().sum()) for r in residuals) / max(n, 1),
        )

    def _record_validation(self, step, val_loss, val_mae):
        """Commit one validation point and return the loss (early stopping / the scheduler read it).
        The MAE is stored separately because a sum of squares cannot recover it."""
        self.val_loss.append(val_loss)
        self.val_mae.append(val_mae)
        self.val_metrics["step"].append(step)
        return val_loss

    def _save_config(self, filename):
        if not self.cfg.save or not self.is_master:
            return

        config_filename = Path(self.cfg.run_dir) / filename
        LOGGER.debug(f"Saving config at {config_filename}")
        with open(config_filename, "w", encoding="utf-8") as file:
            file.write(OmegaConf.to_yaml(self.cfg))

    def _save_state(self, filename=None):
        if not self.cfg.save or not self.is_master:
            return

        if filename is None:
            filename = f"state_run{self.cfg.run_idx}.pt"
        state_path = os.path.join(self.cfg.run_dir, "states", filename)
        LOGGER.debug(f"Saving state at {state_path}")
        torch.save(
            {
                "particles": self.particles.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (self.scheduler.state_dict() if self.scheduler is not None else None),
            },
            state_path,
        )

    def init_physics_pre(self):
        pass

    def init_physics_post(self):
        pass

    @torch.no_grad()
    def evaluate(self):
        raise NotImplementedError()

    def _render_plots(self, plot_dict, msg="Creating plots"):
        """Shared plot scaffold: resolve the run's plot dir, log, and hand off to the experiment's
        `_plotter` (each subclass sets `_plotter = staticmethod(<module>.plotter)`)."""
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"{msg} in {plot_path}")
        self._plotter(self.cfg, plot_path, plot_dict)

    def plot_training(self):
        raise NotImplementedError()

    def plot(self):
        raise NotImplementedError()

    def make_closure(self):
        """Zero-arg closure -> per-particle list of (rho, y, target[, weights]) for optimizer.step."""
        raise NotImplementedError()

    def _init_metrics(self):
        raise NotImplementedError()
