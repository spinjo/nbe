"""MLP modules."""

import torch
from torch import nn

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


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

        activation_cls = _ACTIVATIONS[activation]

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


class GatedMLP(nn.Module):
    """Modified (gated) MLP from Wang, Teng, Perdikaris 2021,
    "Understanding and mitigating gradient flow pathologies in PINNs".

    Two input encoders U, V are computed once and mixed into every hidden
    layer via a per-layer gate Z, giving multiplicative skip paths from
    the input to every layer. Tends to help when a plain MLP fails to
    capture coordinate dependencies.

        U = φ(W_u x + b_u)
        V = φ(W_v x + b_v)
        H^(1) = φ(W^(1) x + b^(1))
        Z^(k) = φ(W_z^(k) H^(k) + b_z^(k))
        H^(k+1) = (1 - Z^(k)) ⊙ U + Z^(k) ⊙ V
        out = W_out H^(L) + b_out
    """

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

        activation_cls = _ACTIVATIONS[activation]
        self.activation = activation_cls()

        self.encoder_u = nn.Linear(in_channels, hidden_channels)
        self.encoder_v = nn.Linear(in_channels, hidden_channels)
        self.input_layer = nn.Linear(in_channels, hidden_channels)
        self.gate_layers = nn.ModuleList(
            [nn.Linear(hidden_channels, hidden_channels) for _ in range(hidden_layers - 1)]
        )
        self.output_layer = nn.Linear(hidden_channels, out_channels)

        self.dropout = nn.Dropout(dropout_prob) if dropout_prob is not None else nn.Identity()

    def forward(self, inputs: torch.Tensor):
        u = self.activation(self.dropout(self.encoder_u(inputs)))
        v = self.activation(self.dropout(self.encoder_v(inputs)))

        h = self.activation(self.dropout(self.input_layer(inputs)))
        for gate in self.gate_layers:
            z = self.activation(self.dropout(gate(h)))
            h = (1.0 - z) * u + z * v

        return self.output_layer(h)
