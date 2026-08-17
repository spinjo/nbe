"""Load config, set up (optional) data-parallel multi-GPU, and launch the experiment.

Single GPU / CPU:   python run.py --config-name=phi4_1 exp_type=phi4_1 ...
Data-parallel:      torchrun --nproc_per_node=N run.py --config-name=phi4_1 exp_type=phi4_1 ...

torchrun provides RANK/LOCAL_RANK/WORLD_SIZE. The collision integral is split data-parallel over
ranks (inner MC samples), while the natural-gradient solve runs on the master rank only (see
beans/ode/stepper.py). `cfg.gpus` only selects the device type now (0 -> CPU/gloo, else CUDA/nccl);
the number of ranks comes from --nproc_per_node. detbal is not data-parallel -- run it single-process."""

import datetime
import os

import hydra
import torch
import torch.distributed as dist

from beans import madnis
from experiments.best.experiment import BestThermalizationExperiment
from experiments.detbal.experiment import DetailedBalanceExperiment
from experiments.neff.experiment import (
    NeffIIAExperiment,
    NeffMixingExperiment,
    NeffNoMixingExperiment,
)
from experiments.phi4.experiment import Phi4SingleExperiment
from experiments.phi4.experiment_n import Phi4NExperiment

EXPERIMENTS = {
    "detbal": DetailedBalanceExperiment,
    "phi4_1": Phi4SingleExperiment,
    "phi4_n": Phi4NExperiment,
    "neff": NeffNoMixingExperiment,
    "neff_mixing": NeffMixingExperiment,
    "neff_iia": NeffIIAExperiment,
    "best_2to2": BestThermalizationExperiment,
    "best_2to3": BestThermalizationExperiment,
}


@hydra.main(config_path="config", config_name="detbal", version_base=None)
def main(cfg):
    if cfg.exp_type not in EXPERIMENTS:
        raise ValueError(f"exp_type {cfg.exp_type} not implemented")

    if "LOCAL_RANK" in os.environ:  # launched under torchrun
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        rank, local_rank, world_size = 0, 0, 1

    use_cuda = cfg.gpus != 0 and torch.cuda.is_available()
    distributed = world_size > 1

    if distributed:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        dist.init_process_group(
            backend="nccl" if use_cuda else "gloo",
            init_method="env://",
            timeout=datetime.timedelta(minutes=30),
        )

    if use_cuda:
        torch.cuda.set_device(local_rank)

    try:
        exp = EXPERIMENTS[cfg.exp_type](cfg, rank, world_size, local_rank)
        exp()
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    # A CUDA madnis run leaves through beans.madnis's teardown guard (os._exit), which cannot read
    # the status the interpreter was about to use.  Report it here -- re-raising first, so the
    # traceback still prints -- rather than letting a crashed run exit 0.
    # Reporting on every path is what arms it: an entry point that stays silent (pytest, a paper
    # script) keeps the plain exit 134 rather than a hard exit that could mask its own failures.
    try:
        main()
    except SystemExit as exc:  # hydra's sys.exit(1) for a failed job never reaches sys.excepthook
        madnis.set_exit_status(exc.code)
        raise
    except BaseException:
        madnis.set_exit_status(1)
        raise
    else:
        madnis.set_exit_status(0)
