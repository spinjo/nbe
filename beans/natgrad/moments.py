"""The pins' moment targets (nbe.pdf App. A.3): one joint Newton move in the pin modes on the
moments of the pinned unknowns' step equations g - h - coef s = 0."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import NamedTuple

import torch

from ..bath import MOMENT_SETS, MomentSource
from ..particle import per_sample_constants


class Kind(NamedTuple):
    moment: str  # the head moment it moves (Particle.pin_moments)
    number: str  # the moment set (bath.MOMENT_SETS) whose changing processes its number part reads
    energy: str  # the same for its energy part (x E)


# number, energy centred on ebar = e/n, total energy; "ec"'s number part reads the energy's
# processes, an exact 0 that centres E on the same samples
KINDS = {"n": Kind("n", "n", "n"), "ec": Kind("e", "ne", "e"), "e": Kind("e", "e", "e")}


def moment_kinds(p):
    """Species p's equations, one per moment it pins; (n, e) pins "n" and "ec"."""
    if p.pin_moments == ("n", "e"):
        return ("n", "ec")
    return tuple(m for m in p.pin_moments if m in ("n", "e"))


def _columns(x, cols):
    """(len(cols), Ns, ...) columns cols of x (Ns, 3, ...); a list index syncs."""
    return torch.stack([x[:, c] for c in cols])


def part_columns(kinds):
    """(number, energy): per equation the MOMENT_SETS column each part reads."""
    return tuple(
        [MOMENT_SETS.index(getattr(KINDS[k], part)) for k in kinds] for part in ("number", "energy")
    )


@dataclass
class MomentEquations:
    """A pinned species' moment equations over its rows, each split into a number and an energy
    part. A part reads its state on the rows when its changing processes are the whole step term,
    so the rows' error cancels against its collision side; else in closed form."""

    kinds: tuple
    modes: tuple  # per equation its moment's Particle.pin_modes column
    y: torch.Tensor  # (Ns,) the rows
    scale: torch.Tensor  # (k, Ns) moment_scale / unit
    row_weight: torch.Tensor  # (Ns,) 1 / the rows' draw density, 0 on an empty row
    coef: torch.Tensor  # (2, k, Ns) per part its coefficient, the energy part's carrying E
    unit: torch.Tensor  # (k, Ns) each row's own moment unit: n_k, e_k - m n_k, or e_k
    ebar: torch.Tensor  # (Ns,) e_k / n_k, the centre of "ec"
    on_rows: torch.Tensor  # (2, k, 1) per part and equation: its state is read on the rows
    changes: torch.Tensor  # (2, k, 1) per part and equation: a process changes its moment set
    any_rows: bool
    any_closed: bool

    @classmethod
    @torch.no_grad()
    def build(cls, p, kinds, y, row_weight, n_k, e_k, changes, dropped):
        """changes, dropped: per moment set whether a process changes it, and whether one
        conserving it is left out (MomentParts)."""
        n_k, e_k = n_k.detach(), e_k.detach()  # units, never differentiated
        E = p.get_energy(y).reshape(-1)
        mass = p.mass.reshape(-1).expand_as(n_k)
        ebar = e_k / n_k
        zero, one = torch.zeros_like(E), torch.ones_like(E)
        per_kind = {  # (unit, number coef, energy coef)
            "n": (n_k, one, zero),
            "ec": (e_k - mass * n_k, -ebar.expand_as(E), E),
            "e": (e_k, zero, E),
        }
        unit, *coef = (torch.stack(t) for t in zip(*(per_kind[k] for k in kinds), strict=True))
        modes = tuple(p.pin_moments.index(KINDS[kind].moment) for kind in kinds)
        scale = p.moment_scale * (1 / unit)
        sets = part_columns(kinds)
        on_rows = [[changes[c] and not dropped[c] for c in cols] for cols in sets]
        flags = any(map(any, on_rows)), not all(map(all, on_rows))  # any_rows, any_closed
        on_rows, changes = (  # non_blocking: a pageable copy is staged, the GPU queue not waited on
            torch.tensor(m, device="cpu").unsqueeze(-1).to(y.device, non_blocking=True)
            for m in (on_rows, [[changes[c] for c in cols] for cols in sets])
        )
        fields = (unit, ebar, on_rows, changes, *flags)
        return cls(tuple(kinds), modes, y, scale, row_weight, torch.stack(coef), *fields)

    def weighted_parts(self, v):
        """(..., 2, k, Ns) the parts of number-units integrands v / density."""
        return self.coef * (self.scale * v)

    def collision_rates(self, p, changing):
        """(2, k, Ns) per part its changing processes' moment (MomentParts.changing), unweighted."""
        number, energy = part_columns(self.kinds)
        v = p.to_number_units(self.y, _columns(changing, number + energy))
        rates = self.weighted_parts(v.reshape(2, len(self.kinds), -1))
        return torch.where(self.changes, rates, 0.0)

    def closed_parts(self, n, e):
        """(2, k, Ns) the parts of per-row closed-form moments (n, e)."""
        zero = torch.zeros_like(n)
        number = {"n": n, "ec": -self.ebar * n, "e": zero}
        energy = {"n": zero, "ec": e, "e": e}
        parts = [torch.stack([part[k] for k in self.kinds]) for part in (number, energy)]
        return torch.stack(parts) / self.unit

    @property
    def moments(self):
        """Per equation the head moment it moves."""
        return tuple(KINDS[k].moment for k in self.kinds)

    @property
    def collisional(self):
        """(k,) bool: a process changes the equation (else it is exact after its pin)."""
        return self.changes.squeeze(-1).any(0)

    def columns(self, p, y):
        """(k, Ns) the functional as weights on p's fit at its rows y."""
        cols = self.scale * self.row_weight * self.coef.sum(0) / self.row_weight.numel()
        return p.to_number_units(y, cols)

    def functional(self, p, condition, params):
        """(k,) the pin state of a parameter dict, differentiable in params."""
        if self.any_rows:
            g = p.fit_quantity(condition, self.y, params).reshape(-1)
            parts = self.weighted_parts(self.row_weight * p.to_number_units(self.y, g))
        if self.any_closed:
            consts = p.natgrad_constants(condition)
            closed = self.closed_parts(*moments_on(p, condition, params, consts))
            parts = torch.where(self.on_rows, parts, closed) if self.any_rows else closed
        return parts.sum(0).mean(-1)

    def target_ratios(self, target):
        """(k,) the moment ratios n*/n_k, (e* - m n*)/(e_k - m n_k) or e*/e_k a target reaches."""
        if self.kinds == ("n", "ec"):  # the kinetic energy is the centred energy plus the number
            return target + torch.stack([torch.zeros_like(target[0]), target[0]])
        return target


@dataclass
class SourceEquations:
    """The equation of an unknown whose fit is its own moment (pin_moments ("g",)): the rows' mean
    fit relative to unit."""

    unit: torch.Tensor  # (1, Ns) the fit at the state the rates were drawn at
    y: torch.Tensor  # (Ns,)
    kinds = ("g",)
    modes = (0,)
    moments = ("g",)

    @property
    def collisional(self):
        """(1,) bool: its source changes it."""
        return torch.ones(1, dtype=torch.bool, device=self.unit.device)

    def columns(self, p, y):
        """(1, Ns) the functional as weights on the fit at its rows."""
        return 1 / (self.unit * self.unit.shape[-1])

    def functional(self, p, condition, params):
        """(1,) the functional of a parameter dict, differentiable in params."""
        return (p.fit_quantity(condition, self.y, params).reshape(1, -1) / self.unit).mean(-1)

    def target_ratios(self, target):
        """(1,) the fit's ratio a target reaches."""
        return target


@dataclass
class MomentTarget:
    """One pinned unknown's equations, their state at the iterate and joint move (moment_targets),
    and the reached state's standard error and change from the scheme's history."""

    equations: MomentEquations | SourceEquations
    state: torch.Tensor  # (k,) equations.functional at the iterate's parameters
    move: torch.Tensor  # (k,)
    std: torch.Tensor  # (k,) MC standard error of the state the move reaches
    change: torch.Tensor  # (k,) that state less the scheme's history, m - m_hist

    @property
    def target(self):
        """(k,) the functionals the pin drives to."""
        return self.state + self.move


def moments_on(p, condition, params, consts, mass=None):
    """p.moments_of on the rows of condition; rows without condition axes share one state."""
    consts = per_sample_constants(consts, condition)
    b = condition.shape[0]
    if condition.shape[-1] or b == 1:
        return p.moments_of(condition, params, consts, mass)
    one = None if mass is None else mass.reshape(-1)[:1]
    first = tuple(c[:1] for c in consts)
    return tuple(m.expand(b) for m in p.moments_of(condition[:1], params, first, one))


@torch.no_grad()
def live_moments(p, condition):
    """(n, e) (B,) closed form at the live parameters, the state prepared at condition."""
    params = dict(p.named_parameters())
    return moments_on(p, condition, params, p.natgrad_constants(condition))


@dataclass
class MomentBlock:
    """One pinned species' step equations per row in relative units: S the state's response to
    its pin modes, response the changing processes' per part."""

    shared_var = 0.0  # its rows are independent draws

    unknown: object  # the pinned MarchedUnknown
    slot: int | None  # its pin modes' slot in the bath's responses (Bath.set_pinned)
    equations: MomentEquations
    state: torch.Tensor  # (k,) the pin state at the iterate
    change: torch.Tensor  # (k,) the state less the scheme's history, in closed form
    residual: torch.Tensor  # (k, Ns)
    S: torch.Tensor  # (k, k, Ns)
    closed_S: torch.Tensor  # (k, k, Ns) S's share of the parts whose state is closed
    response: torch.Tensor  # (2, k, S', M, Ns) number units

    def response_to(self, other):
        """(k, k', Ns) the collision response to block other's pin modes, 0 outside the bath."""
        eq = self.equations
        if other.slot is None:
            return self.S.new_zeros(len(eq.kinds), len(other.equations.kinds), self.S.shape[-1])
        # (k', 2, k, Ns) per pin mode of other
        r = torch.stack([self.response[:, :, other.slot, m] for m in other.equations.modes])
        parts = eq.weighted_parts(eq.row_weight * r)
        return torch.where(eq.changes, parts, 0.0).sum(1).transpose(0, 1)


@dataclass
class SourceBlock:
    """An unknown's step equation where its fit is its own moment: (g - h - coef s)/g per row."""

    unknown: object
    slot: int | None
    equations: SourceEquations
    state: torch.Tensor  # (1,) the functional at the iterate: 1
    change: torch.Tensor  # (1,) the state less the scheme's history
    residual: torch.Tensor  # (1, Ns)
    S: torch.Tensor  # (1, 1, Ns)
    response: dict  # {unknown: (Ns, M)} the step term's response to pin modes, own kappa included
    shared_var: torch.Tensor  # () the source's noise variance that rows copied from one value lack

    @property
    def closed_S(self):
        """(1, 1, Ns) none: the state is the fit on the rows."""
        return torch.zeros_like(self.S)

    def response_to(self, other):
        """(1, k', Ns) the step term's response to block other's pin modes, in row units."""
        r = self.response.get(other.unknown)
        if r is None:
            return self.S.new_zeros(1, len(other.equations.kinds), self.S.shape[-1])
        return (r[:, list(other.equations.modes)].T / self.equations.unit).unsqueeze(0)


@torch.no_grad()
def moment_block(
    slot, p, kinds, condition, y, g_dens, h, row_weight, live, coef, n_k, e_k, history
):
    """Species p's MomentBlock: g_dens = g / density, h the scheme's history, row_weight
    1/density, live the step term at coef, (n_k, e_k) and history their closed-form moments."""
    y = y.reshape(-1)
    parts = live.moments
    equations = MomentEquations.build(
        p, kinds, y, row_weight, n_k, e_k, parts.changes, parts.dropped
    )
    coll = equations.row_weight * equations.collision_rates(p, parts.changing)
    closed = equations.closed_parts(n_k, e_k) - equations.closed_parts(*history)
    h_dens = h.reshape(-1) * row_weight
    state = equations.weighted_parts(p.to_number_units(y, (g_dens - h_dens).reshape(-1)))
    state = torch.where(equations.on_rows, state, closed)
    residual = (state - coef * coll).sum(0)
    g_number = p.to_number_units(y, g_dens.reshape(-1))
    modes = p.pin_modes(y.unsqueeze(-1), p.get_f(y.unsqueeze(-1))).squeeze(1)
    # per pin mode its response's parts (2, k, Ns)
    S = [equations.weighted_parts(v) for v in modes[:, list(equations.modes)].T * g_number]
    return MomentBlock(
        unknown=p,
        slot=slot,
        equations=equations,
        state=equations.functional(p, condition, dict(p.named_parameters())),
        change=closed.sum(0).mean(-1),
        residual=residual,
        S=torch.stack([parts.sum(0) for parts in S], 1),
        closed_S=torch.stack([torch.where(equations.on_rows, 0.0, parts).sum(0) for parts in S], 1),
        response=torch.stack(
            [
                p.to_number_units(y, _columns(parts.response, cols).movedim(1, -1))
                for cols in part_columns(kinds)
            ]
        ),
    )


@torch.no_grad()
def source_block(slot, p, y, g, h, live, coef, shared):
    """Unknown p's SourceBlock, its response its MomentSource's plus its own stiffness -kappa g;
    shared: the rows copy one value."""
    assert isinstance(live.moments, MomentSource), f"{type(p).__name__}: no bath.MomentSource"
    g, h = g.reshape(-1), h.reshape(-1)
    response = dict(live.moments.response)
    if live.kappa is not None:
        own = -(live.kappa.reshape(-1) * g).unsqueeze(-1)
        response[p] = response[p] + own if p in response else own
    std = live.moments.std
    shared_var = g.new_zeros(()) if std is None or not shared else (coef * std / g).mean() ** 2
    return SourceBlock(
        unknown=p,
        slot=slot,
        equations=SourceEquations(g.unsqueeze(0), y.reshape(-1)),
        state=g.new_ones(1),
        change=((g - h) / g).mean().reshape(1),
        residual=((g - h - coef * live.step_term.reshape(-1)) / g).unsqueeze(0),
        S=torch.ones_like(g).reshape(1, 1, -1),
        response=response,
        shared_var=shared_var,
    )


def moment_step(R, S, Q, coef):
    """(D,) the state's move S a of the Newton step a = -(S - coef Q)^-1 R, nan where singular."""
    a, info = torch.linalg.solve_ex(S - coef * Q, -R.unsqueeze(-1))
    return torch.where(info.unsqueeze(-1) == 0, (S @ a).squeeze(-1), torch.nan)


def state_std(R, S, Q, closed_S, coef, spans, shared_vars):
    """(D,) standard error of the state moment_step reaches: the scatter of the residual R + J a
    the step leaves on the same rows (J's own scatter cancels) through S J^-1, plus closed_S a for
    a state read in closed form. spans: each unknown's equations, drawn independently;
    shared_vars: per unknown the variance of R its rows share."""
    J = S - coef * Q
    a = torch.linalg.solve(J.mean(-1), -R.mean(-1))
    gain = torch.linalg.solve(J.mean(-1).T, S.mean(-1).T).T  # S J^-1
    left = R + torch.einsum("ijn,j->in", J, a)
    closed = torch.einsum("ijn,j->in", closed_S, a)
    var = torch.zeros_like(a)
    for sl, shared in zip(spans, shared_vars, strict=True):
        err = -(gain[:, sl] @ left[sl])  # (D, Ns) each row's share of the state's error
        err[sl] += closed[sl]
        n = err.shape[-1]
        var = var + err.var(-1, correction=min(1, n - 1)) / n
        var = var + shared * gain[:, sl].square().sum(-1)
    return var.sqrt()


@torch.no_grad()
def moment_targets(blocks, coef):
    """([MomentTarget] in block order, failed): one joint moment_step; failed is "nonfinite",
    "unstable" (S^-1 (S - coef Q) has an eigenvalue with real part <= 0), "unphysical" (a target
    moment <= 0), or None."""
    ends = list(itertools.accumulate(len(b.equations.kinds) for b in blocks))
    spans = [slice(end - len(b.equations.kinds), end) for b, end in zip(blocks, ends, strict=True)]
    S_rows = blocks[0].S.new_zeros(ends[-1], ends[-1], blocks[0].S.shape[-1])
    Q_rows, closed_S = torch.zeros_like(S_rows), torch.zeros_like(S_rows)
    for b, sl in zip(blocks, spans, strict=True):
        S_rows[sl, sl], closed_S[sl, sl] = b.S, b.closed_S
        for b2, sl2 in zip(blocks, spans, strict=True):
            Q_rows[sl, sl2] = b.response_to(b2)
    R_rows = torch.cat([b.residual for b in blocks])
    R, S, Q = R_rows.mean(-1), S_rows.mean(-1), Q_rows.mean(-1)
    move = moment_step(R, S, Q, coef)
    state = torch.cat([b.state for b in blocks])
    ratios = torch.cat(
        [
            b.equations.target_ratios(state[sl] + move[sl])
            for b, sl in zip(blocks, spans, strict=True)
        ]
    )
    growth, info = torch.linalg.solve_ex(S, S - coef * Q)
    finite = torch.isfinite(move).all() & (info == 0) & torch.isfinite(growth).all()
    growth = torch.where(finite, growth, torch.eye(len(R), dtype=R.dtype, device=R.device))
    checks = {  # each reason's pass condition, one fetch
        "nonfinite": finite,
        "unstable": (torch.linalg.eigvals(growth).real > 0).all(),
        "unphysical": (ratios > 0).all(),
    }
    for reason, ok in zip(checks, torch.stack(list(checks.values())).tolist(), strict=True):
        if not ok:
            return [], reason
    shared = [b.shared_var for b in blocks]
    std = state_std(R_rows, S_rows, Q_rows, closed_S, coef, spans, shared)
    return [
        MomentTarget(b.equations, state[sl], move[sl], std[sl], b.change + move[sl])
        for b, sl in zip(blocks, spans, strict=True)
    ], None
