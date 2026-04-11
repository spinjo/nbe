"""Simple MLP module."""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self, in_channels, out_channels, hidden_channels, hidden_layers, dropout_prob=None
    ):
        super().__init__()

        self._in_channels = in_channels
        self._out_channels = out_channels

        layers: list[nn.Module] = [nn.Linear(in_channels, hidden_channels)]
        if dropout_prob is not None:
            layers.append(nn.Dropout(dropout_prob))
        for _ in range(hidden_layers - 1):
            layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_channels, hidden_channels))
            if dropout_prob is not None:
                layers.append(nn.Dropout(dropout_prob))

        layers.append(nn.GELU())
        layers.append(nn.Linear(hidden_channels, out_channels))
        self.mlp = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor):
        return self.mlp(inputs)
