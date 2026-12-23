"""Freeze-in seed at the march start: f/f_eq = 1 - e^(-kappa(y) s), the solution from f = 0 at
T -> inf while C/H ~ a^r and the partners are thermal; s scales the rate per condition row."""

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
    def from_terms(cls, particle, terms, y, hubble, r=1):
        """kappa(y) = C_prod/(r H f_eq), C_prod = gain/(2E) of terms at the prepared state."""
        norm = (2 * r * particle.get_energy(y) * particle._equilibrium_f(y) * hubble).tolist()
        kappa = torch.zeros_like(y)
        for j, yj in enumerate(y.tolist()):
            y1 = y.new_full((1, 1), yj)
            for term in terms:
                # the species' own f = 0: the seed is dilute, the untrained fit is not
                occ = {term.idxs_in[0]: torch.zeros_like}
                gain = term.collision_contribution(IC_NSAMPLES, y1=y1, occupancies=occ)["gain"]
                kappa[j] += float(gain.mean()) / norm[j]
        # nodes where no partner reaches threshold have zero gain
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
