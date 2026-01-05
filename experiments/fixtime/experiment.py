"""Experiment without time evolution."""

import torch

from experiments.base_experiment import BaseExperiment


class FixTimeExperiment(BaseExperiment):
    def batch_loss(self):
        # placeholder
        rnd = torch.zeros(2, device=self.device)
        loss = self.model(rnd).mean()
        return loss, {}

    def evaluate(self):
        pass

    def plot(self):
        pass

    def _init_metrics(self):
        return {}
