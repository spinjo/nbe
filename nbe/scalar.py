"""A learned scalar s(c), marched beside the species at an exact rate its owner binds."""

from dataclasses import dataclass

import torch
from torch.nn import Parameter

from nbe.bath import CollisionStepTerm, MomentSource
from nbe.particle import MarchedUnknown


@dataclass(frozen=True)
class ScalarRate:
    """The rate ds/dlogx that the scalar's owner binds, (B,) on the prepared rows. response
    {unknown: (B, M)}: its response to the pin modes of each joint-step unknown it reads
    (bath.MomentSource); std: its MC std; stiffness = -d(ds/dlogx)/ds >= 0."""

    rate: torch.Tensor
    response: dict
    std: torch.Tensor | None = None
    stiffness: torch.Tensor | None = None


class LearnedScalar(MarchedUnknown):
    """One number per control point (an MLP on the condition, or one parameter without axes),
    marched outside the bath at the ScalarRate its owner binds to self.rate. The fit lam = 1 + raw
    is its own moment; s = value0 + lam - 1 unless a subclass overrides to_value and slope."""

    pin_moments = ("g",)

    def __init__(self, value0, *, net=None, condition_dim=0, solver_diag_shift=None):
        """net: the MLP partial (in_channels, out_channels) used when condition_dim > 0; its output
        layer starts at zero, so s = value0 on every row."""
        super().__init__()
        self.value0 = float(value0)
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
        self.lam = self.value = None  # (B,) lam and s at the prepared rows

    def to_value(self, lam):
        """s(lam), the parametrisation; subclasses override it together with slope()."""
        return self.value0 + (lam - 1.0)

    def slope(self, lam):
        """ds/dlam at lam."""
        return torch.ones_like(lam)

    def forward(self, condition: torch.Tensor, y: torch.Tensor):
        """Per-sample lam(c) for vmap, y unused: the natgrad fit surface."""
        raw = self.raw[0] if self.net is None else self.net(condition.unsqueeze(0)).reshape(())
        return 1.0 + raw

    def lams(self, condition: torch.Tensor, params=None):
        """(B,) lam at the rows, at the live parameters or at a frozen snapshot of them."""
        return self.fit_quantity(condition, condition.new_ones(condition.shape[0]), params)

    def values(self, condition: torch.Tensor, params=None):
        """(B,) s at the rows, at the live parameters or at a frozen snapshot of them."""
        return self.to_value(self.lams(condition, params))

    @torch.no_grad()
    def prepare(self, condition: torch.Tensor):
        self.condition = condition
        self.lam = self.lams(condition)
        self.value = self.to_value(self.lam)

    def step_term(self, y1):
        """dlam/dlogx at the prepared rows: the bound rate over ds/dlam."""
        r = self.rate(self.condition)
        # stiffness carries over to lam units unchanged only under the affine map
        affine = type(self).slope is LearnedScalar.slope
        assert r.stiffness is None or affine, "a stiffness needs the affine map"
        slope = self.slope(self.lam)
        rate = r.rate / slope
        std = None if r.std is None else r.std / slope
        response = {q: v / slope.unsqueeze(-1) for q, v in r.response.items()}
        return CollisionStepTerm(
            step_term=rate,
            std=torch.zeros_like(rate) if std is None else std,
            stiffness=r.stiffness,
            moments=MomentSource(response, std),
        )

    def sample_skewed(self, nsamples: int):
        y = self.condition.new_ones(self.condition.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def skewed_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)
