"""The energy-flux coupling: each coupled species' committed energy flux, read off its fit change by
exact quadrature and handed to the bath once per Picard iterate."""

import torch

from beans.bath import MomentSource
from beans.natgrad.moments import moments_on


class EnergyFluxCoupling:
    """Bath mixin: the bath names the coupled species in coupling_source_ips and receives their
    flux in set_coupling_source."""

    _snapshots = {}
    _snap_condition = None
    _iterate_at = None  # (condition, coef, it) of the live iterate

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._live = {}  # each coupled species' CollisionStepTerm of this iterate, with its draw

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, rows=None):
        term = super().get_collision_step_term(y1, nsamples, ip, accumulate, rows)
        if ip in self.coupling_source_ips():
            self._live[ip] = (y1, term)
        return term

    @torch.no_grad()
    def _replay_rungs(self, stepper, condition, frozen, history):
        """{j: [rho(g_minus), *rho(g_prevs)]}: each coupled species' history rungs on `condition`'s
        control points, closed forms at the live mass."""
        coupled = self.coupling_source_ips()
        params_minus, consts_minus = frozen
        olds, _ = history
        rungs = {}
        for j, (p, ip) in enumerate(zip(stepper.particles, stepper.ips, strict=True)):
            if ip in coupled:
                pairs = [(params_minus[j], consts_minus[j]), *(c and c[j] for c in olds)]
                rungs[j] = [
                    None if r is None else moments_on(p, condition, *r, mass=p.mass)[1]
                    for r in pairs
                ]
        return rungs

    @torch.no_grad()
    def _hoist(self, stepper, condition, frozen, history):
        """The rungs on the batch rows, constant over the attempt's Picard iterates."""
        self._snapshots = self._replay_rungs(stepper, condition, frozen, history)
        self._snap_condition = condition

    def _pinned_sources(self):
        """The coupled species in the joint moment step (Bath.set_pinned)."""
        pinned = {ip for ip, _ in self.pinned}
        return [ip for ip in self.coupling_source_ips() if ip in pinned]

    def _flux(self, ip, rhos, weights, coef, it):
        """[rho(fit) - rho(history)]/coef per control point, with species ip at the fit."""
        rho_hist = sum(w * rho for w, rho in zip(weights, rhos, strict=False))
        if it == 0 and ip not in self._pinned_sources():
            # theta is still the warm start, where rho(fit) == rho(g_minus): seed the predictor;
            # a pinned species' flux is exact from the start, its move the joint step's
            return (rho_hist - rhos[0]) / coef
        return (self.particles[ip].get_energy_density().reshape(-1) - rho_hist) / coef

    @torch.no_grad()
    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        super().before_assemble(stepper, condition, dlogx, frozen, history, it)
        # Q = [rho(fit) - rho(history)]/coef per control point, at the live iterate
        if not self.coupling_source_ips():
            return
        # identity, not equality: a conditional march redraws its rows every iterate
        if condition is not self._snap_condition:
            self._hoist(stepper, condition, frozen, history)
        coef, weights = stepper.scheme.history_weights(dlogx, history[1])
        sources = {
            stepper.ips[j]: self._flux(stepper.ips[j], rhos, weights, coef, it)
            for j, rhos in self._snapshots.items()
        }
        self.set_coupling_source(sources)
        self._attempt = (stepper, frozen, history, dlogx, it)
        self._live = {}
        self._iterate_at = (condition, coef, it)

    @torch.no_grad()
    def source_std(self, like):
        """MC std of the summed flux per control point, shaped like `like`: each coupled species'
        target noise coef*std/(1 + coef*kappa) through its energy moment, pooled per condition; zero
        at iterate 0, where the fit is still the committed snapshot."""
        at = self._iterate_at
        if not self.coupling_source_ips() or at is None or at[2] == 0:
            return torch.zeros_like(like)
        condition, coef, _ = at
        n = like.numel()
        group = self._groups(condition, n, like.device)
        var = torch.zeros_like(like)
        for ip in self.coupling_source_ips():
            p, y, live, w = self._source_rows(ip, condition)
            std = coef * live.std.reshape(-1)
            if live.kappa is not None:
                std = std / (1.0 + coef * live.kappa.reshape(-1))
            g = p.fit_quantity(condition, y).reshape(-1)
            num = like.new_zeros(n).index_add_(0, group, (w * p.to_number_units(y, std)).square())
            den = like.new_zeros(n).index_add_(0, group, w * p.to_number_units(y, g))
            rel = num.sqrt() / den.abs().clamp(min=torch.finfo(den.dtype).tiny)
            var = var + (p.get_energy_density().reshape(-1) * rel[group]).square()
        return var.sqrt() / coef

    @staticmethod
    def _groups(condition, n, device):
        """(n,) each row's condition: the IS moments pool the draws of one condition."""
        if condition.shape[-1]:
            return torch.unique(condition, dim=0, return_inverse=True)[1]
        return torch.zeros(n, dtype=torch.long, device=device)

    def _source_rows(self, ip, condition):
        """(particle, y, CollisionStepTerm, E/rho) of coupled species ip on this iterate's draw, rho
        the rows' density (the term's row_weight is 1/rho; None: the outer law p)."""
        assert ip in self._live, "the flux's node must march after the species that feed it"
        p, (y, live) = self.particles[ip], self._live[ip]
        y = y.reshape(-1)
        if live.row_weight is None:
            row_weight = 1.0 / p.outer_log_prob(y).reshape(-1).exp()
        else:
            row_weight = live.row_weight.reshape(-1)
        return p, y, live, p.get_energy(y).reshape(-1) * row_weight

    @torch.no_grad()
    def source_moments(self, like):
        """MomentSource of the node's -flux, rows shaped like `like`: each pinned species' flux
        responds to its pin modes by (d rho/d a)/coef, the IS moment its own moment step moves its
        energy by (pooled per condition), so the joint step conserves the total energy. Empty
        outside an iterate (the MadNIS pretrain's draws), where no flux is live."""
        sources = self._pinned_sources()
        if not sources or self._iterate_at is None:
            return MomentSource({})
        condition, coef, _ = self._iterate_at
        n = like.numel()
        group = self._groups(condition, n, like.device)
        count = like.new_zeros(n).index_add_(0, group, torch.ones_like(like))
        response = {}
        for ip in sources:
            p, y, _, w = self._source_rows(ip, condition)
            wg = w * p.to_number_units(y, p.fit_quantity(condition, y).reshape(-1))
            modes = p.pin_modes(y.unsqueeze(-1), p.get_f(y.unsqueeze(-1))).squeeze(1)
            drho = like.new_zeros(n, modes.shape[-1])
            drho.index_add_(0, group, wg.unsqueeze(-1) * modes)
            response[p] = -p.moment_scale * (drho / count.unsqueeze(-1))[group] / coef
        return MomentSource(response)

    @torch.no_grad()
    def closure_source(self, condition):
        """The last iterate's summed coupled flux per row of `condition` (prepared by the caller):
        closure telemetry, by before_assemble's rule, on rows the batch need not hold."""
        if not self.coupling_source_ips():
            return torch.zeros(condition.shape[0], dtype=condition.dtype, device=condition.device)
        stepper, frozen, history, dlogx, it = self._attempt
        coef, weights = stepper.scheme.history_weights(dlogx, history[1])
        rungs = self._replay_rungs(stepper, condition, frozen, history)
        return sum(
            self._flux(stepper.ips[j], rhos, weights, coef, it).reshape(-1)
            for j, rhos in rungs.items()
        )

    @torch.no_grad()
    def attempt_stats(self, stepper):
        # max|drho|/rho and max|drho - <drho>|/|<drho>| over the control points: the per-row
        # companions to the prior-averaged drift_e
        if not self._snapshots:
            return {"drift_e_max": None, "drift_e_spread": None}
        eps = stepper.eps
        worst, spread = [], []
        for j, (rho_minus, *_) in self._snapshots.items():
            drho = stepper.particles[j].get_energy_density().reshape(-1) - rho_minus
            mean = drho.mean()
            worst.append((drho.abs() / rho_minus.abs().clamp(min=eps)).max())
            spread.append((drho - mean).abs().max() / mean.abs().clamp(min=eps))
        return {
            "drift_e_max": float(torch.stack(worst).max()),
            "drift_e_spread": float(torch.stack(spread).max()),
        }
