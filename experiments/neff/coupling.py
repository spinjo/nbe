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
        "a coupled species' natgrad_constants moved with logx, so its committed flux cannot be "
        "read off the fit change; only a logx-independent species may carry the coupling"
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
    _frozen = None
    _coupled = frozenset()

    def begin_attempt(self, stepper, condition, frozen, history):
        # [rho(g_minus), rho(g_prev), rho(g_prev2)] per coupled species, hoisted for the whole
        # attempt since only the scheme weights that combine them depend on dlogx
        self._frozen = frozen
        self._coupled = frozenset(self.coupling_source_ips())
        self._snapshots, self._snap_condition = {}, None
        # a conditional march's iterate 0 already arrives on rows of its own, so this hoist would
        # be thrown away unread; before_assemble builds it at the rows actually used
        if not stepper.condition_prior.dim:
            self._hoist(stepper, condition, history)

    @torch.no_grad()
    def _hoist(self, stepper, condition, history):
        """Replay each coupled species' history rungs onto `condition`'s control points."""
        coupled = self._coupled
        params_minus, consts_minus = self._frozen
        old, _, old2, _ = history
        self._snapshots = {}
        self._snap_condition = condition
        # cost: two prepare() calls per (coupled species x history rung), 3 x 3 on the ATAO leg,
        # paid every iterate on a conditional march -- +4 % wall on neff_bsm_cond (test1, A30)
        for j, (p, ip) in enumerate(zip(stepper.particles, stepper.ips, strict=True)):
            if ip in coupled:
                rungs = [(params_minus[j], consts_minus[j])]
                rungs += [None if carry is None else carry[j] for carry in (old, old2)]
                self._snapshots[j] = [
                    None if r is None else replay_moment(p, condition, *r) for r in rungs
                ]

    @torch.no_grad()
    def before_assemble(self, stepper, condition, dlogx, history, it):
        # Q = [rho(fit) - rho(history)]/coef per control point, at the live iterate
        if not self._coupled:
            return
        # identity, not equality: both callers pass the tensor they prepared at, and an equal-but-
        # distinct tensor only costs a recompute. It would fail OPEN on an in-place mutation of the
        # condition, which nothing does today.
        if condition is not self._snap_condition:
            # a conditional march: the hoisted rho's sit on the previous iterate's control
            # points, and Q differences them against a live rho on THESE rows. Replay them here or
            # every row of Q would subtract a different (m_phi, r).
            self._hoist(stepper, condition, history)
        _, dlogx_prev, _, dlogx_prev2 = history
        weights = stepper.scheme.history_weights(dlogx, dlogx_prev, dlogx_prev2)
        w_minus, w_prev, w_prev2, coef = weights
        sources = {}
        for j, (rho_minus, rho_prev, rho_prev2) in self._snapshots.items():
            rho_hist = w_minus * rho_minus
            for w, rho in ((w_prev, rho_prev), (w_prev2, rho_prev2)):
                if rho is not None:
                    rho_hist = rho_hist + w * rho
            if it == 0:
                # theta is still the warm start, where rho(fit) == rho(g_minus): seed the predictor
                q = (rho_hist - rho_minus) / coef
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
            "drift_E_max": max(torch.stack(worst).tolist()),
            "drift_E_spread": max(torch.stack(spread).tolist()),
        }
