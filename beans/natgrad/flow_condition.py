"""Per-outer-row conditioning inputs for a CollisionTerm's MadNIS flow.

The flow is conditioned AUTOMATICALLY on every march variable that is legal; there is no config knob.
Legal means known per outer row BEFORE the flow call and not a function of the flow's own outputs --
which excludes the free-leg momenta / angles / e_cm / final randoms (q(v|cond) would be circular),
the gauge azimuth of bath._FlowLayout (the integrand does not depend on it), and logx with its
monotone relabelings (one model per logx, as for the distribution function).

Adding a variable is one `_PROVIDERS` entry (a width and a (term, y1) -> (Ns, k) column builder,
both in [-1, 1]) plus its name in `automatic_names`.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch


def _observed(term):
    # the observed incoming leg: the particle whose y1 is the outer variable (idxs_in[0] == the ip
    # this term is registered under, see Bath.process_list_by_particle)
    return term.particles[term.idxs_in[0]]


def _one(term):
    return 1


def _y1_kin_over_t(term, y1):
    # the kinematic variable map_to_unit is built on: z = y^2/(E+m)/T (see AbstractParticle).
    # live T, like the map itself: a learned-T species' static config value drifts along the march
    p = _observed(term)
    mass = p.mass.view(-1, *([1] * (y1.ndim - 1)))  # broadcast the per-row mass against y1
    temperature = p.get_temperature().view(-1, *([1] * (y1.ndim - 1)))
    return y1**2 / (p.get_energy(y1) + mass).clamp(min=p.tiny) / temperature


def _y1_columns(term, y1):
    # log-scale, bounded: tanh(log(z)/2) is ~linear in log z over z ~ 0.1-10 and saturates gently.
    # Preferred over the unit-map form below, whose 1-exp(-z) compresses a whole tail decade into the
    # last percent of its range -- a badly conditioned subnet input where the integrand is hardest.
    z = _y1_kin_over_t(term, y1)
    return torch.tanh(0.5 * z.clamp(min=torch.finfo(z.dtype).tiny).log())


def _y1_unit_columns(term, y1):
    # the alternative: the flow's OWN coordinate for a momentum, recentred u in (0,1) -> (-1,1)
    u, _ = _observed(term).map_to_unit(y1)
    return 2.0 * u - 1.0


def _condition_width(term):
    condition = _observed(term).condition
    return 0 if condition is None else int(condition.shape[-1])


def _condition_columns(term, y1):
    c = _observed(term).condition
    # a (1, condition_dim) state broadcasts against an Ns-point grid elsewhere (particle._pad_like)
    return c if c is None or c.shape[0] != 1 else c.expand(y1.shape[0], -1)


@dataclass(frozen=True)
class _Provider:
    width: callable  # term -> number of columns
    columns: callable  # (term, y1 (Ns, 1)) -> (Ns, width) in [-1, 1]


_PROVIDERS = {
    "y1": _Provider(_one, _y1_columns),
    "y1_unit": _Provider(_one, _y1_unit_columns),  # alternative y1 parametrization (see above)
    "condition": _Provider(_condition_width, _condition_columns),
}

_FORCED = None  # measurement/testing override of automatic_names; see forced_conditions


def automatic_names(term):
    """The condition set for `term`: y1 always, condition when the march carries control points.

    Resolved once, at flow-build time (madspace freezes condition_dim there), which is why an
    unprepared particle is an error rather than "no condition columns": that would silently ship a
    y1-only flow into a condition-conditional march."""
    if _FORCED is not None:
        return list(_FORCED)
    if _observed(term).condition is None:
        raise RuntimeError(
            f"madnis flow for {term!r} is being built before the particles were prepared, so the "
            "march's control points are unknown -- prepare() first (see automatic_names)"
        )
    names = ["y1"]
    if _condition_width(term) > 0:
        names.append("condition")
    return names


@contextlib.contextmanager
def forced_conditions(names):
    """Override `automatic_names` (a MEASUREMENT/TESTING lever -- scripts/ A/B arms and unit tests;
    production always conditions on everything). `names=None` restores the automatic set."""
    global _FORCED
    saved = _FORCED
    _FORCED = None if names is None else list(names)
    try:
        yield
    finally:
        _FORCED = saved


class FlowCondition:
    """The ordered condition columns of one CollisionTerm's flow (empty -> unconditional)."""

    def __init__(self, names, term):
        unknown = [n for n in names if n not in _PROVIDERS]
        if unknown:
            raise ValueError(
                f"unknown madnis flow condition(s) {unknown}; known: {sorted(_PROVIDERS)}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate madnis flow condition in {list(names)}")
        self.names = tuple(names)
        self.widths = tuple(_PROVIDERS[n].width(term) for n in self.names)
        self.dim = sum(self.widths)

    def __repr__(self):
        pairs = ",".join(f"{n}:{w}" for n, w in zip(self.names, self.widths, strict=True))
        return f"[{pairs}]" if self.names else "[]"

    def columns(self, term, y1):
        """(Ns, dim) condition rows for this outer batch; None when the flow is unconditional.

        Re-checks every provider's width first (cheap, a shape read): the flow's condition_dim is
        frozen at build time, so a march whose control points appeared later must fail loudly
        instead of silently sampling from a differently-conditioned proposal."""
        live = tuple(_PROVIDERS[n].width(term) for n in self.names)
        if live != self.widths:
            raise RuntimeError(
                f"madnis flow condition width changed since the flow was built ({live} vs "
                f"{self.widths}, {self!r}) -- the flow was built before the march's control points "
                "were known (prepare the particles first)"
            )
        if not self.dim:
            return None
        y1 = y1.reshape(-1, 1)
        cols = [_PROVIDERS[n].columns(term, y1).reshape(y1.shape[0], -1) for n in self.names]
        return torch.cat(cols, dim=-1) if len(cols) > 1 else cols[0]
