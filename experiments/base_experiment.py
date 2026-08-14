import logging
import os
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, errors, open_dict
from tqdm.auto import tqdm

import beans.logger as logger_module
from beans.bath import Bath
from beans.conditioning import ConditionPrior
from beans.distributed import broadcast_module_
from beans.logger import FORMATTER, LOGGER, MEMORY_HANDLER, FanOutHandler, RankFilter
from beans.natgrad import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
    NaturalGradientOptimizer,
    TruncatedSVDSolver,
)
from beans.particle import LearnedParticle

# True to debug autograd issues (slow)
torch.autograd.set_detect_anomaly(False)


def _migrate_legacy_particle_state(state_dict, current_state_dict):
    """Old LearnedParticle direct-params checkpoints carried a leading eta-correction channel later
    folded into corr (see LearnedParticle._params_and_corr / migrate_legacy_generator_params). Patch any
    net.generator_params entry whose loaded length is exactly one more than the freshly-instantiated
    particles expect (the EquilibriumParticle (T[, mu]) buffers are unaffected -- their shape never
    changed, so they never mismatch here) before load_state_dict."""
    for key in [k for k in state_dict if k.endswith(("_em_nodes", "_em_weights"))]:
        # the EM quadrature buffers are non-persistent (they alias a shared module-level cache), so
        # a checkpoint written before that change carries keys no module registers any more
        LOGGER.info(f"Dropping non-persistent quadrature buffer {key} from the checkpoint")
        del state_dict[key]
    for key, tensor in state_dict.items():
        if not key.endswith("generator_params"):
            continue
        cur = current_state_dict.get(key)
        if cur is not None and tensor.shape[-1] == cur.shape[-1] + 1:
            LOGGER.info(f"Migrating legacy generator_params checkpoint entry {key}")
            state_dict[key] = LearnedParticle.migrate_legacy_generator_params(tensor)
    return state_dict


class BaseExperiment:
    _MARCH_REF_ATTRS = ()  # march-derived scalars evaluate() reads; saved with the trajectory

    def __init__(self, cfg, rank=0, world_size=1, local_rank=0):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.is_master = rank == 0
        self._warm_state_cache = None
        # _init_backend resolves these from cfg; declared here so every instance has them
        self.device = torch.device("cpu")
        self.dtype = torch.get_default_dtype()
        # the network's condition input: unconditional unless init_physics_pre widens it. condition0
        # (the reference control point every single-point path prepares at) follows from it.
        self.condition_prior = ConditionPrior()
        self.condition0 = None
        # optional per-experiment state: set by init_physics_post / train where the experiment has it
        self.bath = None
        self.trajectory = None
        self.telemetry = None
        self.val_grid = None
        self.pretrain_gate_rel = None
        self.pretrain_gate_passed = None

    def __call__(self):
        try:
            from experiments.utils import git_sha  # local: experiments.utils imports this module

            run_name = self._init()
            git_hash = git_sha()
            LOGGER.info(
                f"### Starting experiment {self.cfg.exp_name}/{run_name} (git_hash={git_hash}, jobid={self.cfg.jobid}) ###"
            )
            self.full_run()
        except errors.ConfigAttributeError:
            LOGGER.exception("Tried to access key that is not specified in the config files")
            raise
        except Exception:
            LOGGER.exception("Exiting with error")
            raise
        finally:
            # flush buffered logger messages if init never got far enough to install a handler
            if not logger_module.LOGGING_INITIALIZED:
                stream_handler = logging.StreamHandler()
                stream_handler.setLevel(logging.DEBUG)
                MEMORY_HANDLER.setTarget(stream_handler)
                MEMORY_HANDLER.close()

    def full_run(self):
        t0 = time.time()

        self.init_physics_pre()
        self.init_particles()
        self.condition0 = self.condition_prior.zeros(device=self.device, dtype=self.dtype)
        self.init_physics_post()
        self._load_warm_state()  # needs the marched species / trajectory / bath from init_physics_post

        if not self.warm_start:  # don't overwrite run 0's config.yaml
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

        self.stamp_g_measure(self.particles)

        num_parameters = sum(p.numel() for p in self.particles.parameters() if p.requires_grad)
        LOGGER.info(f"Instantiated particle list with {num_parameters} learnable parameters")

        self.particles.to(self.device, dtype=self.dtype)
        # No DistributedDataParallel wrap: the natural-gradient optimizer never calls .backward(), so
        # DDP's hook-based all-reduce is dead weight; multi-GPU syncs params via broadcast instead.

    def stamp_g_measure(self, particles):
        """Give `particles` the run's g_measure (the tilt; see beans/particle.py's header). It is a
        training-metric choice, not a species property, so every MARCHED species must share the one
        value, including species an experiment builds in Python outside self.particles (hydra
        injection would reach only the configured ones)."""
        for particle in particles:
            particle.g_measure = self.cfg.training.g_measure  # setter validates; g_power derives
        return particles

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
                # drawn BEFORE the seeding below, so cfg.seed governs the physics only: a
                # seed-derived name would be one fixed directory per experiment type, and the
                # second such run would abort on the existing-directory guard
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

        if self.cfg.save_source and not self.warm_start:  # keep the source that produced the run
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
        # silence third-party loggers (hydra, torch, matplotlib, fontTools, ...). PlaceHolder
        # entries have no level, so go through getLogger rather than assigning .level directly.
        for name in list(logging.root.manager.loggerDict):
            if "main" not in name:
                logging.getLogger(name).setLevel(logging.WARNING)

        if logger_module.LOGGING_INITIALIZED:
            LOGGER.info("Logger already initialized")
            return

        file_handler = None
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
        # on the HANDLER, not the logger: a logger filter applies at emission time, so it would not
        # see the records MEMORY_HANDLER replays below (which every rank buffered before this point)
        stream_handler.addFilter(RankFilter(self.is_master, self.rank))
        LOGGER.addHandler(stream_handler)

        # flush pre-init buffered logs (run identity, seed) to BOTH handlers
        handlers = [stream_handler] if file_handler is None else [file_handler, stream_handler]
        MEMORY_HANDLER.setTarget(FanOutHandler(handlers))
        MEMORY_HANDLER.close()
        LOGGER.removeHandler(MEMORY_HANDLER)

        LOGGER.propagate = False  # avoid duplicate log outputs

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

    def _state_modules(self):
        """The modules whose parameters a checkpoint must carry. Defaults to the configured species;
        an experiment that marches species built in Python (neff's electron / sector) overrides it,
        so the saved state and the marched optimizer cover the same parameters."""
        return self.particles

    # keys each mode reads out of the training group; `mode` selects them but lives INSIDE the group,
    # so overriding it alone picks a group that does not carry them
    _MODE_KEYS = {"gd": ("optimizer", "betas", "eps", "weight_decay"), "natgrad": ("natgrad",)}

    def _init_optimizer(self):
        mode = self.cfg.training.mode
        self._step_state_hosted = False  # reset with the optimizer (gate retries rebuild it)
        missing = [k for k in self._MODE_KEYS.get(mode, ()) if k not in self.cfg.training]
        if missing:
            raise ValueError(
                f"training.mode={mode!r} needs training.{{{', '.join(missing)}}}, which the selected "
                f"training group does not declare: select the group too, e.g. `training={mode}`"
            )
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
            solver_kwargs = dict(rcond=solver_cfg.rcond, diag_shift=solver_cfg.diag_shift)
            if solver_cfg.name == "truncated":  # the only solver with a rank cap
                solver_kwargs.update(k=solver_cfg.k, power_iterations=solver_cfg.power_iterations)
            if solver_cfg.name not in self._SOLVER_CLASSES:
                raise ValueError(
                    f"training.natgrad.solver.name {solver_cfg.name!r} not implemented; expected "
                    f"one of {sorted(self._SOLVER_CLASSES)}"
                )
            solver = self._SOLVER_CLASSES[solver_cfg.name](**solver_kwargs)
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
            saved = self._warm_state().get("optimizer")
            # natgrad keeps no per-parameter state (no moments), so its state dict is param_groups +
            # lr only -- and it cannot be reloaded when the marched parameter set differs from the
            # setup-time one (neff rebuilds the optimizer over the electron + sector species).
            if saved is not None and mode != "natgrad":
                self.optimizer.load_state_dict(saved)

    def _host_step_state(self):
        """torch hosts Adam's `step` counter on CPU by design (kernel launches are costly); the
        global set_default_device(cuda) overrides that, and Adam then reads it back per parameter
        per step. Adam allocates the state lazily, so re-host it after the first step()."""
        if self._step_state_hosted:
            return
        for st in self.optimizer.state.values():
            if isinstance(st.get("step"), torch.Tensor) and st["step"].is_cuda:
                st["step"] = st["step"].cpu()
        self._step_state_hosted = True

    def _init_scheduler(self, reset=False):
        """Build the configured scheduler. reset=True is the gate-retry path: it restores the lr the
        first attempt annealed away (re-creating a scheduler does NOT -- CosineAnnealingLR's
        last_epoch=0 base case returns the group's CURRENT lr) and skips the warm-start reload."""
        name = self.cfg.training.scheduler
        if reset:
            for group in self.optimizer.param_groups:
                group["lr"] = group.get("initial_lr", self.cfg.training.lr)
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

        if self.warm_start and not reset and self.scheduler is not None:
            self.scheduler.load_state_dict(self._warm_state()["scheduler"])

    def train(self):
        (
            self.train_lr,
            self.train_loss,
            self.val_loss,
            self.val_mae,  # every validate() records it via _record_validation
            self.train_time,  # cumulative training seconds per iteration
            self.grad_norm_train,
        ) = ([], [], [], [], [], [])
        self.train_metrics = self._init_metrics()
        self.val_metrics = self._init_metrics()
        self.val_metrics["step"] = []

        # Pretrain (equilibrium fit) is collision-free, so the master runs it alone; the workers wait
        # at the broadcast below and receive the pretrained params. The subsequent march is collective.
        if not self.is_master:
            broadcast_module_(self.particles)
            return

        # early stopping: progress (resets patience) requires improving the best by > es_min_delta
        # RELATIVE. The best parameters are snapshotted at every improvement and restored after the
        # loop, on BOTH exits -- otherwise the run keeps the state from up to
        # es_patience*validate_interval iterations past the best, and the gate judges that.
        smallest_val_loss = float("inf")  # a diverged or NaN pretrain must still reach the gate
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
            n_done = step + 1
            self.train_time.append(train_time)  # training only; validation is not a production cost

            if step == 0 or (step + 1) % self.cfg.training.validate_interval == 0:
                t0 = time.time()
                val_loss = self.validate(step)
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                val_time += time.time() - t0
                improved = val_loss < smallest_val_loss * (1.0 - es_min_delta)
                if val_loss < smallest_val_loss:  # always track the true best, and keep its state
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

        if best_state is not None:  # both exits, not just the early-stopping break
            self.particles.load_state_dict(best_state)

        for p in self.particles:  # sampling guards deferred off the training loop
            flush = getattr(p, "flush_warnings", None)
            if flush is not None:
                flush()
        full_time = time.time() - self.training_start_time
        LOGGER.info(
            f"Finished training for {n_done} iterations after "
            f"{full_time / 60:.2f}min = {full_time / 60**2:.2f}h"
        )
        if full_time > 0:
            LOGGER.info(
                f"Spend {train_time / full_time * 100:.2f}% training and "
                f"{val_time / full_time * 100:.2f}% validating"
            )
        broadcast_module_(self.particles)  # hand the pretrained params to the workers for the march

    def _attach_pretrain_curves(self):
        """Hand the pretrain history to the run's Telemetry, so telemetry.npz carries it too."""
        tel = self.telemetry
        if tel is None:
            return
        tel.set_aux("pretrain_train_loss", self.train_loss)
        tel.set_aux("pretrain_val_loss", self.val_loss)
        tel.set_aux("pretrain_val_mae", self.val_mae)
        tel.set_aux("pretrain_val_step", self.val_metrics.get("step", []))
        tel.set_aux("pretrain_train_time", self.train_time)
        tel.set_aux("pretrain_lr", self.train_lr)
        grid = self.val_grid  # val_loss is a half-sum, so mse = 2*val_loss/size
        if grid is not None:
            tel.set_aux("pretrain_val_grid_size", [len(grid)])

    def _step(self, step):
        batch = self.make_closure()()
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
            params = self.optimizer.param_groups[0]["params"]
            grad_norm = torch.nn.utils.clip_grad_norm_(params, float("inf"))  # measure only
            if self.cfg.training.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, self.cfg.training.clip_grad_norm)
            self.optimizer.step()
            self._host_step_state()
            # one stacked fetch for the whole diagnostics dict
            vals = torch.stack([*losses, grad_norm]).detach().tolist()
            info = {"loss": vals[:-1], "grad_norm": vals[-1]}
        if isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
            self.scheduler.step()
        return self._record(info, step)

    def _record(self, info, step):
        loss = float(sum(info["loss"]))
        self.train_loss.append(loss)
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
        # 1-based training-iteration count, i.e. the abscissa the training curves are drawn at.
        # Not `step`: detbal's closing validate passes a label, not a number.
        self.val_metrics["step"].append(len(self.train_loss))
        return val_loss

    def _save_config(self, filename):
        if not self.cfg.save or not self.is_master:
            return

        config_filename = Path(self.cfg.run_dir) / filename
        LOGGER.debug(f"Saving config at {config_filename}")
        with open(config_filename, "w", encoding="utf-8") as file:
            file.write(OmegaConf.to_yaml(self.cfg))

    def _warm_state(self):
        """The warm-start checkpoint, read once: particles, optimizer, scheduler, march state."""
        if self._warm_state_cache is None:
            state_path = os.path.join(
                self.cfg.run_dir, "states", f"state_run{self.cfg.warm_start_idx}.pt"
            )
            try:
                self._warm_state_cache = torch.load(
                    state_path, map_location="cpu", weights_only=False
                )
            except FileNotFoundError as err:
                raise ValueError(f"Cannot load state from {state_path}") from err
            LOGGER.info(f"Loading state from {state_path}")
        return self._warm_state_cache

    def _march_refs(self):
        return {key: getattr(self, key, None) for key in self._MARCH_REF_ATTRS}

    def _load_warm_state(self):
        """Restore particles, march reference scalars and MadNIS flows; the trajectory only when
        cfg.train is false, so `train=false` evaluates the recorded march and a re-march starts clean.

        Runs after init_physics_post, not inside init_particles: the modules a checkpoint carries are
        _state_modules(), which for neff includes the electron / sector species built there."""
        if not self.warm_start:
            return
        state = self._warm_state()
        modules = self._state_modules()
        particle_state = _migrate_legacy_particle_state(state["particles"], modules.state_dict())
        # non-strict for checkpoints predating a module set change; say which keys that covers
        incompatible = modules.load_state_dict(particle_state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            LOGGER.warning(
                f"Checkpoint/module mismatch: missing {list(incompatible.missing_keys)}, "
                f"unexpected {list(incompatible.unexpected_keys)}"
            )
        # only when nothing will re-march: `train=true` marches from logx0 again and would interleave
        # the previous run's snapshots with the new ones (_snaps is keyed by logx and never cleared,
        # and restore_nearest has no provenance check), so a rollback could land on another run's state
        trajectory, snaps = self.trajectory, state.get("trajectory")
        if trajectory is not None and snaps and not self.cfg.train:
            trajectory.load_state_dict(snaps, device=self.device)
            LOGGER.info(f"Loaded {len(trajectory.logxs)} trajectory snapshots")
        for key, value in (state.get("march_refs") or {}).items():
            setattr(self, key, value)
        # flows are built lazily at the first collision, so the bath applies them then
        bath, flows = self.bath, state.get("madnis_flows")
        if bath is not None and flows:
            bath.load_madnis_state(flows)
        if isinstance(bath, Bath):
            bath.load_allocation_state(state.get("collision_allocation"))

    def _save_state(self, filename=None):
        if not self.cfg.save or not self.is_master:
            return

        if filename is None:
            filename = f"state_run{self.cfg.run_idx}.pt"
        state_path = os.path.join(self.cfg.run_dir, "states", filename)
        LOGGER.debug(f"Saving state at {state_path}")
        # detbal has no trajectory, and its bath is a single CollisionTerm, not a multi-process Bath
        bath, trajectory = self.bath, self.trajectory
        save_trajectory = trajectory is not None and self.cfg.save_trajectory
        madnis_flows = bath.madnis_state_dict() if isinstance(bath, Bath) else {}
        allocation = bath.allocation_state_dict() if isinstance(bath, Bath) else {}
        torch.save(
            {
                "particles": self._state_modules().state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (self.scheduler.state_dict() if self.scheduler is not None else None),
                # trained flows, so a warm start resumes the proposal instead of re-pretraining
                "madnis_flows": madnis_flows,
                # committed per-process sigma, so a warm start resumes the inner-MC budget split
                "collision_allocation": allocation,
                # converged state per committed step: a reload replays the march
                "trajectory": (trajectory.state_dict() if save_trajectory else None),
                "march_refs": self._march_refs(),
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
        # abscissa of every val curve: without it a curve recorded every validate_interval steps is
        # drawn at 1..L, i.e. compressed into the left edge of the shared axis
        plot_dict.setdefault("val_step", list(self.val_metrics.get("step", [])))
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"{msg} in {plot_path}")
        self._plotter(self.cfg, plot_path, plot_dict)

    def plot_training(self):
        raise NotImplementedError()

    def plot(self):
        raise NotImplementedError()

    def make_closure(self):
        """Zero-arg closure -> per-particle list of (condition, y, target[, weights]) for optimizer.step."""
        raise NotImplementedError()

    # pretraining.pdf page order: descent health, step length, solver conditioning, niche last.
    # Any key not listed falls through to the end.
    _METRIC_ORDER = (
        "step_scale",
        "metric_norm_sq",
        "sigma_max",
        "sigma_min",
        "rank",
        "n_truncated",
        "dof",
        "cap_scale",
        "cap_active",
    )

    def _extra_metric_keys(self):
        """Experiment-specific metric curves beyond the optimizer diagnostics (detbal's val keys)."""
        return ()

    def _init_metrics(self):
        """Empty per-metric curve dict: the natgrad optimizer's diagnostics in report order, plus
        whatever `_extra_metric_keys` adds. gd mode records no solver diagnostics."""
        if self.cfg.training.mode == "natgrad":
            available = {"step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS}
            keys = [k for k in self._METRIC_ORDER if k in available]
            keys += sorted(available - set(self._METRIC_ORDER))
        else:
            keys = []
        return {k: [] for k in [*keys, *self._extra_metric_keys()]}
