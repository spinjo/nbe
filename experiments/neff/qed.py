"""Finite-temperature QED corrections to the EM equation of state at O(e^2) and O(e^3).

Reference: solving_boltzmann_ml-81.pdf section 10 (eqs. 235-282), at mu_e = 0 and dofs = 4.
"""

import math

import torch

from beans.quadrature import get_legendre_nodes_weights

ALPHA_EM = 1 / 137.035999084  # fine-structure constant; e^2 = 4 pi alpha
E_SQ = 4 * math.pi * ALPHA_EM
E_CUBE = E_SQ**1.5

QED_ORDERS = (0, 2, 3)  # 0 = off, 2 = O(e^2), 3 = O(e^2) + O(e^3)

_MOM_PREF = 2 / math.pi**2  # dofs/(2 pi^2) with dofs=4; matches EquilibriumParticle's `common`


def make_qed_nodes(num_2d: int):
    """(z01, uz, t, tw): the static nodes of the 2D log-kernel scheme. z01/uz is Gauss-Legendre on
    [0,1], rescaled by `qed_moments` to the outer range [0, z_max(w)]; t/tw is the same rule for the
    inner variable under the graded map t = 1-(1-s)^3, clustering nodes at the t->1 diagonal where
    the log kernel diverges. `tw` fuses everything w- and T-independent -- GL weight, map Jacobian
    3(1-s)^2 and the log Lambda(t) = ln((1+t)/(1-t)) -- so none of it is re-evaluated in a march."""
    z01, uz = get_legendre_nodes_weights(num_2d, dtype=torch.float64)
    one_minus_s = 1 - z01
    oms3 = one_minus_s**3
    t = 1 - oms3
    # (1+t)/(1-t) as (2-oms3)/oms3: recovering 1-t by subtraction cancels to 0 once oms3 < eps
    tw = uz * 3 * one_minus_s**2 * torch.log((2 - oms3) / oms3)
    return z01, uz, t, tw


def qed_moments(T, mass, zeta, zeta_w, z01, uz, t, tw):
    """The five dimensionless electron moments, with D_(n) = (-T d/dE)^n f_e the ml-81 derivative
    hierarchy and L_e the 2D log-kernel integral: tau = 2 eta_e/T^2, d1 = Delta_(1)[n_e]/T^3,
    d2 = Delta_(2)[rho_e]/T^4, L0 = L_e/T^2, L1 = Delta_(1)[L_e]/T^3.

    `T`/`mass` broadcast to any batch shape S (a scalar under vmap, (n,1) from prepare()); node axes
    are appended internally and summed out. Branch-free and division-free in w -- vmap+grad safe,
    and stable down to w -> 0. `zeta`/`zeta_w` are a beans.quadrature rule in the shifted energy
    zeta = (E-m)/T -- in production EMParticle passes its own EM source nodes, so `num_quad` sets
    this accuracy, not `num_2d`; the rest are `make_qed_nodes` buffers."""
    w = mass / T
    w1 = w.unsqueeze(-1)  # S+(1,)   against the 1D node axis
    w2 = w1.unsqueeze(-1)  # S+(1,1) against the 2D field

    # 1D moments. E/T = zeta + w and p/T = sqrt(zeta (zeta + 2w)). Splitting f = e^{-zeta} e^{-w}
    # sigma, with sigma = sigmoid(E/T), peels off exactly one e^{-zeta} quadrature weight per D_(n)
    # and leaves a bounded polynomial in sigma.
    e_zeta = zeta + w1  # E/T
    p_zeta = (zeta * (zeta + 2 * w1)).sqrt()  # p/T
    sigma = torch.sigmoid(e_zeta)
    pref = _MOM_PREF * torch.exp(-w)
    base = zeta_w * p_zeta * sigma
    tau = base.sum(-1) * pref
    d1 = (base * e_zeta * sigma).sum(-1) * pref
    d2 = (base * e_zeta**2 * sigma * (2 * sigma - 1)).sum(-1) * pref

    # 2D log-kernel moments, on the triangle z~ <= z halved from the symmetric square (hence the 2x).
    # The substitution z~ = z t makes the kernel's log depend on t alone -- the Lambda(t) already
    # folded into `tw` -- so ONE (N_o x N_i) field of f evaluations serves both moments, and the
    # symmetric K(z_i, z_j) matrix, whose diagonal is ln 0, is never formed.
    # The integrand decays as e^{-sqrt(z^2+w^2)}, so z_max must buy ~30 e-folds past the mass shell;
    # a constant 30 gives only ~450/w of them at large w, and the +3w term holds the count.
    z_max = 30.0 + 3.0 * w1
    z = z01 * z_max  # S+(N_o,)
    e_z = (z * z + w1 * w1).sqrt()
    f_z = torch.sigmoid(-e_z)
    phi0 = z / e_z * f_z  # (z/E) f
    psi = z * f_z * (1 - f_z)  # z D_(1)
    Z = z.unsqueeze(-1) * t  # z~ on the inner axis, S+(N_o, N_i)
    e_Z = (Z * Z + w2 * w2).sqrt()
    f_Z = torch.sigmoid(-e_Z)
    phi0_in = (Z / e_Z * f_Z * tw).sum(-1)  # the same two integrands, integrated over z~
    psi_in = (Z * f_Z * (1 - f_Z) * tw).sum(-1)
    outer = uz * z_max * z  # GL weight x the z_max Jacobian x the z of dz~ = z dt
    L0 = 2 * (outer * phi0 * phi0_in).sum(-1)
    # L1 differentiates L0 one factor at a time; the rho = T dP/dT - P test is what pins that pairing
    L1 = 2 * (outer * (psi * phi0_in + phi0 * psi_in)).sum(-1)
    return tau, d1, d2, L0, L1


def qed_correction(T, mass, order: int, zeta, zeta_w, z01, uz, t, tw):
    """(rho_qed, P_qed) at temperature `T` and (comoving) electron mass `mass`.

    Both orders are degree-4 homogeneous in (T, mass), so the result is T^4 times a function of
    w = mass/T -- comoving T and comoving mass go straight in. `order` is a plain Python int fixed at
    construction, never a traced tensor, so the branches below are safe under vmap/grad.
    """
    assert order in QED_ORDERS, f"qed order {order} not in {QED_ORDERS}"
    if not order:
        zero = torch.zeros_like(T)
        return zero, zero
    tau, d1, d2, L0, L1 = qed_moments(T, mass, zeta, zeta_w, z01, uz, t, tw)
    wsq = (mass / T) ** 2
    # eqs. 265/270 and 272. Bennett et al. 1911.04504 eq. 4.7 is the same O(e^2) pair, but its log
    # kernel absorbs the e+- spin dofs (L_Bennett = 4 L0), so the last term reads e^2 w^2/16 pi^4 there.
    log_pref = E_SQ / (4 * math.pi**4) * wsq
    P_hat = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2 + log_pref * L0
    rho_hat = (
        -(E_SQ / 12) * tau
        - (E_SQ / 12) * d1
        + (E_SQ / 8) * tau**2
        - (E_SQ / 4) * tau * d1
        + log_pref * (L1 - L0)
    )
    if order == 3:  # eqs. 278/279, the plasmon T m_D^3/12 pi with m_D^2 = e^2 Delta_(1)[n_e]/T
        # d1 -> 0 past w ~ 745 (w ~ 87 in float32); sqrt(0) is fine but sqrt'(0) is inf, so clamp at
        # the tensor's own dtype -- a float64 literal floor rounds to exactly 0 in float32
        root = d1.clamp(min=torch.finfo(d1.dtype).tiny).sqrt()
        P_hat = P_hat + (E_CUBE / (12 * math.pi)) * d1 * root
        rho_hat = rho_hat + (E_CUBE / (8 * math.pi)) * root * (d2 - d1)
    T4 = T**4
    return rho_hat * T4, P_hat * T4
