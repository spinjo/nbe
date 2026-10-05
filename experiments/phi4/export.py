"""phi4's mixture.npz: the pretrained boundary fit, read by paper/equilibrium.py."""

import json

import torch

from beans.generator import align_row_params, gamma_log_prob


def f_components(particle, y):
    """Additive terms of particle.get_f, (..., n_dist): exact, since f_bare is linear in the
    mixture and the fermion Pauli factor is one shared scalar per y."""
    gen_params, mass_T, eta_bare = particle._state_inputs(y)
    generator, mixture = particle.generator, particle.generator.mixture
    kin_T, log_jac = generator._kin_from_y(y.clamp(min=particle.eps), mass_T)
    log_weights, conc, rate = align_row_params(*mixture._unpack_params(gen_params), kin_T)
    comp = log_weights + gamma_log_prob(kin_T.clamp(min=mixture.z_min).unsqueeze(-1), conc, rate)
    # lift the whole set so log_prob's floor is reproduced additively, not by clipping a term
    total = torch.logsumexp(comp, dim=-1, keepdim=True)
    log_prob = comp + (total.clamp(min=mixture._log_tiny) - total) + log_jac.unsqueeze(-1)
    f_comp = particle._f_bare_params(log_prob, y.unsqueeze(-1), mass_T, eta_bare.unsqueeze(-1))
    if not particle.is_boson:
        return f_comp / (1 + f_comp.sum(dim=-1, keepdim=True))
    return f_comp


@torch.no_grad()
def export_mixture(particle, y, meta):
    """The learned mixture on the grid y as np.savez-ready arrays (B=1); meta adds provenance."""
    assert particle.condition.shape[0] == 1, f"B={particle.condition.shape[0]}, expected 1"
    yb = y.reshape(1, -1)
    g_weight = particle.g_weight(y)
    g_components = g_weight.unsqueeze(-1) * f_components(particle, yb).squeeze(0)
    weights, conc, rate = particle.mixture_params()
    weights = weights.squeeze(0)
    idx = torch.argsort(weights, descending=True)
    mass = particle.get_mass().mean().item()
    info = {
        "is_boson": bool(particle.is_boson),
        "mass": mass,
        "m_over_T": mass / particle.temperature,
        "temperature": particle.temperature,
        "dofs": particle.dofs,
        "n_dist": int(weights.shape[-1]),
        "g_measure": particle.g_measure,
        "g_power": int(particle.g_power),
        **meta,
    }
    arrays = {
        "y": y,
        "g_learned": g_weight * particle.get_f(yb).squeeze(0),
        "g_true": particle.equilibrium_g(y),
        "g_components": g_components[:, idx].T,  # (n_dist, len(y))
        "weights": weights[idx],
        "conc": conc.squeeze(0)[idx],
        "rate": rate.squeeze(0)[idx],
    }
    return {k: v.cpu().numpy() for k, v in arrays.items()} | {"meta": json.dumps(info)}
