"""The energy-flux coupling: each coupled species' committed energy flux, read off its fit change by
exact quadrature and handed to the bath once per Picard iterate."""

import torch


@torch.no_grad()
def replay_moment(particle, condition, params, consts):
    """Per-row energy moment of a frozen theta snapshot, by the species' own exact quadrature,
    read under this node's measure."""
    live = {n: t.detach().clone() for n, t in particle.named_parameters()}
    for name, t in particle.named_parameters():
        t.copy_(params[name])
    particle.prepare(condition)
    now = particle.natgrad_constants(condition)
    assert all(bool((c == c0).all()) for c, c0 in zip(now, consts, strict=True)), (
        "a coupled species' natgrad_constants moved with logx"
    )
    rho = particle.get_energy_density().reshape(-1).clone()
    for name, t in particle.named_parameters():
        t.copy_(live[name])
    particle.prepare(condition)
    return rho


class EnergyFluxCoupling:
    """Bath mixin: the bath names the coupled species in coupling_source_ips and receives their
    flux in set_coupling_source."""

    _snapshots = {}
    _snap_condition = None

    @torch.no_grad()
    def _hoist(self, stepper, condition, frozen, history):
        """Replay each coupled species' history rungs onto `condition`'s control points:
        [rho(g_minus), rho(g_prev), rho(g_prev2)], constant over the attempt's Picard iterates."""
        coupled = self.coupling_source_ips()
        params_minus, consts_minus = frozen
        old, _, old2, _ = history
        self._snapshots = {}
        self._snap_condition = condition
        for j, (p, ip) in enumerate(zip(stepper.particles, stepper.ips, strict=True)):
            if ip in coupled:
                rungs = [(params_minus[j], consts_minus[j]), *(c and c[j] for c in (old, old2))]
                self._snapshots[j] = [
                    None if r is None else replay_moment(p, condition, *r) for r in rungs
                ]

    @torch.no_grad()
    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        # Q = [rho(fit) - rho(history)]/coef per control point, at the live iterate
        if not self.coupling_source_ips():
            return
        # identity, not equality: a conditional march redraws its rows every iterate
        if condition is not self._snap_condition:
            self._hoist(stepper, condition, frozen, history)
        _, dlogx_prev, _, dlogx_prev2 = history
        coef, weights = stepper.scheme.history_weights(dlogx, dlogx_prev, dlogx_prev2)
        sources = {}
        for j, rhos in self._snapshots.items():
            rho_hist = sum(w * rho for w, rho in zip(weights, rhos, strict=False))
            if it == 0:
                # theta is still the warm start, where rho(fit) == rho(g_minus): seed the predictor
                q = (rho_hist - rhos[0]) / coef
            else:
                q = (stepper.particles[j].get_energy_density().reshape(-1) - rho_hist) / coef
            sources[stepper.ips[j]] = q
        self.set_coupling_source(sources)

    @torch.no_grad()
    def attempt_stats(self, stepper):
        # max|drho|/rho and max|drho - <drho>|/|<drho>| over the control points: the per-row
        # companions to the prior-averaged drift_E
        if not self._snapshots:
            return {"drift_E_max": None, "drift_E_spread": None}
        eps = stepper.eps
        worst, spread = [], []
        for j, (rho_minus, _, _) in self._snapshots.items():
            drho = stepper.particles[j].get_energy_density().reshape(-1) - rho_minus
            mean = drho.mean()
            worst.append((drho.abs() / rho_minus.abs().clamp(min=eps)).max())
            spread.append((drho - mean).abs().max() / mean.abs().clamp(min=eps))
        return {
            "drift_E_max": float(torch.stack(worst).max()),
            "drift_E_spread": float(torch.stack(spread).max()),
        }
