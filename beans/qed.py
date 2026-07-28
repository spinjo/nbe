"""Finite-temperature QED corrections to the EM equation of state, O(e^2) + O(e^3).

Reference: NEFF_QED_EOS_PLAN.md (repo root), itself solving_boltzmann_ml-81.pdf section 10
(eqs. 235-282) = Bennett et al. arXiv:1911.04504 eq. 4.7. mu_e = 0 throughout, dofs = 4 (e+- x 2
spins) baked into the 2/pi^2 moment prefactor.

Everything is a function of the single dimensionless w = mass/T (the corrections are jointly
homogeneous of degree 4 in (T, mass), so comoving T and comoving mass go straight in):

    P^(2)   = T^4 [ -(e^2/12) tau - (e^2/8) tau^2 + (e^2 w^2/4 pi^4) L0 ]
    rho^(2) = T^4 [ -(e^2/12) tau - (e^2/12) d1 + (e^2/8) tau^2 - (e^2/4) tau d1
                    + (e^2 w^2/4 pi^4) (L1 - L0) ]
    P^(3)   = T^4 (e^3/12 pi) d1^{3/2}
    rho^(3) = T^4 (e^3/8 pi) sqrt(d1) (d2 - d1)

with the dimensionless electron moments (D_(n) = (-T d/dE)^n f_e is the ml-81 hierarchy)

    tau = T_e/(m^2 T^2) = 2 eta_e/T^2,  d1 = Delta_(1)[n_e]/T^3,  d2 = Delta_(2)[rho_e]/T^4,
    L0 = L_e/T^2,                       L1 = Delta_(1)[L_e]/T^3.

Massless anchors: tau -> 1/6, d1 -> 1/3, d2 -> 1, P^(2) -> -5 e^2/288.
"""

import math

import torch

from beans.quadrature import get_legendre_nodes_weights

ALPHA_EM = 1 / 137.035999084  # fine-structure constant; e^2 = 4 pi alpha
E_SQ = 4 * math.pi * ALPHA_EM
E_CUBE = E_SQ**1.5

QED_ORDERS = (0, 2, 3)  # 0 = off, 2 = O(e^2), 3 = O(e^2) + O(e^3)

_MOM_PREF = 2 / math.pi**2  # dofs/(2 pi^2) with dofs=4; matches EquilibriumParticle's `common`
_SQRT_FLOOR = 1e-300  # d1 underflows past w ~ 700 (late Run A); keeps sqrt and its grad finite


def make_qed_nodes(num_2d: int, dtype=torch.float64, device=None):
    """(z01, uz, t, tw): the static nodes of the 2D log-kernel scheme (plan section 5).

    z01/uz: Gauss-Legendre on [0,1], rescaled per call to the outer range [0, z_max(w)].
    t/tw:   inner nodes on [0,1] under the graded map t = 1-(1-s)^3 (Gauss-Legendre in s), which
            clusters nodes at the t->1 diagonal where the log kernel diverges. `tw` fuses the GL
            weight, the map Jacobian 3(1-s)^2 AND the z/w/T-independent log factor
            Lambda(t) = ln((1+t)/(1-t)) into one buffer -- Lambda never changes, so it is
            precomputed once and never re-evaluated during a march.
    """
    s, sw = get_legendre_nodes_weights(num_2d, dtype=dtype, device=device)
    z01, uz = get_legendre_nodes_weights(num_2d, dtype=dtype, device=device)
    one_minus_s = 1 - s
    t = 1 - one_minus_s**3
    tw = sw * 3 * one_minus_s**2 * torch.log((1 + t) / (1 - t))
    return z01, uz, t, tw


def qed_moments(T, mass, zeta, zeta_w, z01, uz, t, tw):
    """(tau, d1, d2, L0, L1), the dimensionless electron moments above.

    `T`/`mass` broadcast to any batch shape S (a scalar under vmap, (n,1) from prepare()); node axes
    are appended internally and summed out, so the results come back with shape S. Branch-free and
    division-free in w -- vmap+grad safe, and stable down to w -> 0.
    """
    w = mass / T
    w1 = w.unsqueeze(-1)  # S+(1,)   against the 1D node axis
    w2 = w1.unsqueeze(-1)  # S+(1,1) against the 2D field

    # --- 1D moments: sigmoid rewrite (plan section 4) ------------------------------------------
    # zeta = (E-m)/T, so E/T = zeta + w and p/T = sqrt(zeta (zeta + 2w)). With sigma = sigmoid(E/T),
    # f = e^{-zeta} e^{-w} sigma exposes exactly one Gauss-Laguerre weight e^{-zeta} per D_(n) and
    # leaves a bounded sigma-polynomial: D_(0) ~ sigma, D_(1) ~ sigma^2, D_(2) ~ sigma^2 (2 sigma-1).
    a = zeta + w1
    sqrt = (zeta * (zeta + 2 * w1)).sqrt()
    sigma = torch.sigmoid(a)
    pref = _MOM_PREF * torch.exp(-w)
    base = zeta_w * sqrt * sigma
    tau = base.sum(-1) * pref
    d1 = (base * a * sigma).sum(-1) * pref
    d2 = (base * a**2 * sigma * (2 * sigma - 1)).sum(-1) * pref

    # --- 2D log-kernel moments (plan section 5) -------------------------------------------------
    # Both L moments live on the triangle z~ <= z; the substitution z~ = z t turns the kernel's log
    # into Lambda(t) alone (already folded into `tw`), so ONE (N_o x N_i) field of f evaluations
    # serves both. Never form the symmetric K(z_i, z_j) matrix -- its diagonal is ln 0.
    z_max = (
        30.0 + 3.0 * w1
    )  # the integrand is ~e^{-sqrt(z^2+w^2)}, so 30 e-folds past the mass shell
    z = z01 * z_max  # S+(N_o,)
    e_z = (z * z + w1 * w1).sqrt()
    f_z = torch.sigmoid(-e_z)
    phi0 = z / e_z * f_z  # (z/E) f
    psi = z * f_z * (1 - f_z)  # z D_(1)
    Z = z.unsqueeze(-1) * t  # S+(N_o, N_i)
    e_Z = (Z * Z + w2 * w2).sqrt()
    f_Z = torch.sigmoid(-e_Z)
    a0 = (Z / e_Z * f_Z * tw).sum(-1)
    a1 = (Z * f_Z * (1 - f_Z) * tw).sum(-1)
    outer = uz * z_max * z  # GL weight x the z_max Jacobian x the z of dz~ = z dt
    L0 = 2 * (outer * phi0 * a0).sum(-1)
    L1 = 2 * (outer * (psi * a0 + phi0 * a1)).sum(-1)
    return tau, d1, d2, L0, L1


def qed_correction(T, mass, order: int, zeta, zeta_w, z01, uz, t, tw):
    """(rho_qed, P_qed) at temperature `T` and (comoving) electron mass `mass`.

    `order` is a plain Python int fixed at construction, never a traced tensor.
    """
    assert order in QED_ORDERS, f"qed order {order} not in {QED_ORDERS}"
    if not order:
        zero = torch.zeros_like(T)
        return zero, zero
    tau, d1, d2, L0, L1 = qed_moments(T, mass, zeta, zeta_w, z01, uz, t, tw)
    wsq = (mass / T) ** 2
    log_pref = E_SQ / (4 * math.pi**4) * wsq
    P_hat = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2 + log_pref * L0
    rho_hat = (
        -(E_SQ / 12) * tau
        - (E_SQ / 12) * d1
        + (E_SQ / 8) * tau**2
        - (E_SQ / 4) * tau * d1
        + log_pref * (L1 - L0)
    )
    if order == 3:  # the O(e^3) plasmon term, T m_D^3/12 pi with m_D^2 = e^2 Delta_(1)[n_e]/T
        root = d1.clamp(min=_SQRT_FLOOR).sqrt()
        P_hat = P_hat + (E_CUBE / (12 * math.pi)) * d1 * root
        rho_hat = rho_hat + (E_CUBE / (8 * math.pi)) * root * (d2 - d1)
    T4 = T**4
    return rho_hat * T4, P_hat * T4
