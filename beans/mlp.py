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

    def forward(self, inputs: torch.Tensor):
        return self.mlp(inputs)
