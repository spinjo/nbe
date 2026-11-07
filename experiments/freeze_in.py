"""Freeze-in seed at the march start x0: f/f_eq = 1 - e^(-kappa(y) s), kappa = C_prod/(r H f_eq),
the solution from f = 0 at T -> inf while C/H ~ a^r and the partners are thermal; s scales the rate
per condition row (1 unconditional)."""

import torch

IC_NSAMPLES = 2**16  # per node and process: ~1 % MC error
IC_QUAD = (-4.0, 2.5, 400)  # log10 y grid of the per-row number ratio


class FreezeInIC:
    """kappa(y) on nodes, log-log linear between them; the end segments extrapolate."""

    def __init__(self, y, kappa, f_eq):
        self.log_y, self.log_kappa = y.log(), kappa.log()
        yq = torch.logspace(*IC_QUAD, device=y.device, dtype=y.dtype)
        w = yq**3 * f_eq(yq)  # y^2 f_eq dy = y^3 f_eq dln y, uniform in ln y
        self.quad = (yq, w / w.sum())

    @classmethod
    @torch.no_grad()
    def from_terms(cls, particle, terms, y, hubble, r=1, nsamples=IC_NSAMPLES, occupancies=None):
        """kappa(y) = C_prod/(r H f_eq) from the MC gain of terms at the prepared state, with
        C_prod = gain/(2E) at the species' own f = 0 (the seed is dilute, the untrained fit is not)
        and the partners at occupancies {bath idx: y -> f}, else their get_f.
        Nodes where no partner reaches threshold are floored at tiny."""
        norm = (2 * r * particle.get_energy(y) * particle._equilibrium_f(y) * hubble).tolist()
        kappa = torch.zeros_like(y)
        for j, yj in enumerate(y.tolist()):
            y1 = y.new_full((1, 1), yj)
            for term in terms:
                occ = (occupancies or {}) | {term.idxs_in[0]: torch.zeros_like}
                gain = term.collision_contribution(nsamples, y1=y1, occupancies=occ)["gain"].mean()
                kappa[j] += float(gain) / norm[j]
        return cls(y, kappa.clamp(min=particle.tiny), particle._equilibrium_f)

    def kappa(self, y):
        ly, lk = self.log_y, self.log_kappa
        i = torch.searchsorted(ly, y.log().contiguous()).clamp(1, ly.numel() - 1)
        t = (y.log() - ly[i - 1]) / (ly[i] - ly[i - 1])
        return (lk[i - 1] + t * (lk[i] - lk[i - 1])).exp()

    def occupancy(self, y, s):
        """f/f_eq at y, per row scale s."""
        return -torch.expm1(-self.kappa(y) * s)

    def log_number(self, s):
        """ln(n/n_eq) per row scale s."""
        yq, w = self.quad
        return (w * self.occupancy(yq, s.unsqueeze(-1))).sum(-1).log()
