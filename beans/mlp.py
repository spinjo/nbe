"""Simple MLP module."""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels,
        hidden_layers,
        activation="gelu",
        dropout_prob=None,
    ):
        super().__init__()

        self._in_channels = in_channels
        self._out_channels = out_channels

        activation_cls = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "leaky_relu": nn.LeakyReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
        }[activation]

        layers: list[nn.Module] = [nn.Linear(in_channels, hidden_channels)]
        if dropout_prob is not None:
            layers.append(nn.Dropout(dropout_prob))
        for _ in range(hidden_layers - 1):
            layers.append(activation_cls())
            layers.append(nn.Linear(hidden_channels, hidden_channels))
            if dropout_prob is not None:
                layers.append(nn.Dropout(dropout_prob))

        layers.append(activation_cls())
        layers.append(nn.Linear(hidden_channels, out_channels))
        self.mlp = nn.Sequential(*layers)

    @property
    def output_layer(self) -> nn.Linear:
        """The final Linear; its bias is the uniform offset on every output channel at every input."""
        return self.mlp[-1]

    def reinit(self, sub_seed: int | None = None):
        """Redraw every layer in place, so a captured optimizer state stays valid.

        nn.Linear.reset_parameters takes no generator, so a seeded redraw forks the global RNG
        rather than reseeding it -- deterministic, and the run's own stream continues unperturbed."""
        if sub_seed is None:
            self._reset_layers()
            return
        devices = [p.device for p in self.parameters() if p.device.type == "cuda"]
        with torch.random.fork_rng(devices=devices):
            torch.random.manual_seed(sub_seed)
            self._reset_layers()

    def _reset_layers(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                m.reset_parameters()

    def forward(self, inputs: torch.Tensor):
        return self.mlp(inputs)
