"""The thermalisation_2to3 march, recording the MadNIS flow at every committed step and the plain vs
flow sampling wall at the end, into <run_dir>/states/flows.pt for eval_gpu.py. Takes run.py's
options.
"""

import contextlib
import os
import sys
import time
from unittest import mock

import hydra
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments import march_experiment  # noqa: E402
from experiments.logger import LOGGER  # noqa: E402
from experiments.thermalisation.experiment import ThermalisationExperiment  # noqa: E402

TIMING_REPEATS = 10


def _cpu(flows):
    return {key: {k: v.cpu() for k, v in sd.items()} for key, sd in flows.items()}


@contextlib.contextmanager
def plain_sampling(bath):
    """Every process on the plain path; the flows are restored on exit."""
    flows = [proc.madnis for proc in bath.process_list]
    enabled, bath.madnis.enabled = bath.madnis.enabled, False  # else build() makes fresh flows
    for proc in bath.process_list:
        proc.madnis = None
    try:
        yield
    finally:
        bath.madnis.enabled = enabled
        for proc, flow in zip(bath.process_list, flows, strict=True):
            proc.madnis = flow


class FlowRecordingExperiment(ThermalisationExperiment):
    def _drive_march(self):
        bath = self.bath
        snaps = {float(self.logx0): _cpu(bath.madnis.state_dict())}  # after madnis_pretrain

        run_march = march_experiment.run_march

        def recording(*args, **kwargs):
            for logx_new, dlogx, last in run_march(*args, **kwargs):
                if not last["held"]:
                    snaps[float(logx_new)] = _cpu(bath.madnis.state_dict())
                yield logx_new, dlogx, last

        with mock.patch.object(march_experiment, "run_march", recording):
            super()._drive_march()
        LOGGER.info(f"Recorded {len(snaps)} flow states")
        path = f"{self.cfg.run_dir}/states/flows.pt"
        record = dict(flows=snaps, timing=None)
        torch.save(record, path)
        record["timing"] = self._time_sampling()
        torch.save(record, path)

    @torch.no_grad()
    def _time_sampling(self):
        """Wall per collision_contribution call, plain vs flow, at the march's shapes."""
        stepper, bath = self.stepper, self.bath
        condition = stepper.sample_condition(self.cfg.training.batchsize)
        for p in stepper.all_particles:
            p.set_logx(self.logx_max)
            p.prepare(condition)
        y1 = stepper.draw_test_momenta(0)[0].reshape(-1, 1).detach()
        counts = bath._allocation_counts(0, self.cfg.collision.nsamples, uniform=True)

        def wall(proc, n):
            proc.collision_contribution(n, y1=y1)  # warm-up
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(TIMING_REPEATS):
                proc.collision_contribution(n, y1=y1)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / TIMING_REPEATS

        timing = {"batchsize": int(y1.shape[0]), "device": torch.cuda.get_device_name()}
        for key, proc, n in zip(bath.process_keys(), bath.process_list, counts, strict=True):
            flow_s = wall(proc, n)
            with plain_sampling(bath):
                plain_s = wall(proc, n)
            timing[key] = {"nsamples": int(n), "plain_s": plain_s, "flow_s": flow_s}
            LOGGER.info(
                f"Sampling wall {key}: plain {plain_s * 1e3:.1f} ms, flow {flow_s * 1e3:.1f} ms "
                f"(x{flow_s / plain_s:.2f}) at {y1.shape[0]} x {n}"
            )
        return timing


@hydra.main(config_path="../../config", config_name="thermalisation_2to3", version_base=None)
def main(cfg):
    FlowRecordingExperiment(cfg)()


if __name__ == "__main__":
    main()
