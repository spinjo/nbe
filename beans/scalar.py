"""A learned scalar s(c), marched beside the species at an exact rate its owner binds."""

from dataclasses import dataclass

import torch
from torch.nn import Parameter

from beans.bath import CollisionStepTerm, MomentSource
from beans.particle import MarchedUnknown


@dataclass(frozen=True)
class ScalarRate:
    """The rate ds/dlogx per row that the scalar's owner binds. response {unknown: (N, M)}: its
    response to the pin modes of each joint-step unknown it reads (bath.MomentSource); std: its MC
    std; kappa = -d(ds/dlogx)/ds >= 0: its response to s itself."""

    rate: torch.Tensor
    response: dict
    std: torch.Tensor | None = None
    kappa: torch.Tensor | None = None


class LearnedScalar(MarchedUnknown):
    """One number per control point (an MLP on the condition, or one parameter without axes),
    marched outside the bath at the ScalarRate its owner binds to self.rate. The fit lam = 1 + raw
    is its own moment; s = to_value(lam), affine unless a subclass overrides to_value and slope."""

    pin_moments = ("g",)

    def __init__(
        self,
        value0,
        *,
        scale=1.0,
        net=None,
        condition_dim=0,
        solver_diag_shift=None,
    ):
        """net: the MLP partial (in_channels, out_channels) used when condition_dim > 0; its output
        layer starts at zero, so s = value0 on every row. scale: s's unit in the affine map."""
        super().__init__()
        assert scale > 0.0
        self.value0, self.scale = float(value0), float(scale)
        self.condition_dim = int(condition_dim)
        if self.condition_dim:  # raw = lam - 1
            self.net = net(in_channels=self.condition_dim, out_channels=1)
            with torch.no_grad():
                self.net.output_layer.weight.zero_()
                self.net.output_layer.bias.zero_()
        else:
            self.net = None
            self.raw = Parameter(torch.zeros(1))
        self.solver_diag_shift = solver_diag_shift
        self.rate = None  # callable(condition) -> ScalarRate at the prepared state
        self.condition = None  # set by prepare()
        self.lam = self.value = None  # (N,) lam and s at the prepared rows

    def to_value(self, lam):
        """s(lam), the parametrisation; subclasses override it together with slope()."""
        return self.value0 + self.scale * (lam - 1.0)

    def slope(self, lam, s):
        """ds/dlam at lam (s = to_value(lam))."""
        return torch.full_like(lam, self.scale)

    def forward(self, condition: torch.Tensor, y: torch.Tensor):
        """Per-sample lam(c) for vmap, y unused: the natgrad fit surface."""
        raw = self.raw[0] if self.net is None else self.net(condition.unsqueeze(0)).reshape(())
        return 1.0 + raw

    def lams(self, condition: torch.Tensor, params=None):
        """(N,) lam at the rows, at the live parameters or at a frozen snapshot of them."""
        return self.fit_quantity(condition, condition.new_ones(condition.shape[0]), params)

    def values(self, condition: torch.Tensor, params=None):
        """(N,) s at the rows, at the live parameters or at a frozen snapshot of them."""
        return self.to_value(self.lams(condition, params))

    @torch.no_grad()
    def prepare(self, condition: torch.Tensor):
        self.condition = condition
        self.lam = self.lams(condition)
        self.value = self.to_value(self.lam)

    def step_term(self, y1):
        """dlam/dlogx at the prepared rows: the bound rate over ds/dlam."""
        ones = torch.ones_like(y1.reshape(-1))
        r = self.rate(self.condition)
        # kappa carries over to lam units unchanged only under the affine map
        affine = type(self).slope is LearnedScalar.slope
        assert r.kappa is None or affine, "a stiffness needs the affine map"
        slope = self.slope(self.lam, self.value)
        rate = r.rate.reshape(-1) / slope * ones
        std = None if r.std is None else r.std.reshape(-1) / slope * ones
        response = {q: v / slope.unsqueeze(-1) * ones.unsqueeze(-1) for q, v in r.response.items()}
        return CollisionStepTerm(
            step_term=rate,
            std=torch.zeros_like(rate) if std is None else std,
            kappa=None if r.kappa is None else r.kappa.reshape(-1) * ones,
            moments=MomentSource(response, std),
        )

    def sample_outer(self, nsamples: int):
        y = self.condition.new_ones(self.condition.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def outer_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)
