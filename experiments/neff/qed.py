"""Finite-temperature QED corrections to the EM equation of state, O(e^2) through O(e^5).

O(e^2)/O(e^3) follow solving_boltzmann_ml-81.pdf section 10 (eqs. 235-282) at mu_e = 0 and dofs = 4;
O(e^4)/O(e^5) follow Escudero-Jackson-Laine-Sandner 2511.04747 App. D 6, eqs. (D.41)-(D.44).
"""

import math

import torch

from beans.quadrature import get_legendre_nodes_weights

ALPHA_EM = 1 / 137.035999084  # e^2 = 4 pi alpha
E_SQ = 4 * math.pi * ALPHA_EM
E_CUBE = E_SQ**1.5
E_FOUR = E_SQ**2
E_FIVE = E_SQ**2.5

# the massless three- and four-loop constants of EJLS eq. 4.1, p = (pi^2 T^4/45)[c_0 + ... +
# e^4 (c~_4 ln(mu_bar/T) + c_4) + e^5 (c~_5 ln(mu_bar/T) + c_5)], at mu_bar = m_e
C4 = -0.00159412  # Arnold-Zhai hep-ph/9410360 eq. (5.1); EJLS (D.41)
C5 = -0.000697166  # Zhai-Kastening hep-ph/9507380 eq. (4.3); EJLS (D.42)
_P2_MASSLESS = -5 * E_SQ / 288  # the non-logarithmic p~^(2) at w -> 0, i.e. K(0) = 1/12 in EJLS


def make_qed_nodes(num_2d: int):
    """(z01, uz, t, tw): Gauss-Legendre on [0,1], rescaled per w by `qed_moments`, plus the same
    rule under the graded map t = 1-(1-s)^3, clustering at the t -> 1 diagonal where the kernel
    diverges; `tw` fuses that map's weight, Jacobian and the log Lambda(t) = ln((1+t)/(1-t))."""
    z01, uz = get_legendre_nodes_weights(num_2d, dtype=torch.float64)
    one_minus_s = 1 - z01
    oms3 = one_minus_s**3
    t = 1 - oms3
    # (1+t)/(1-t) as (2-oms3)/oms3: recovering 1-t by subtraction cancels to 0 once oms3 < eps
    tw = uz * 3 * one_minus_s**2 * torch.log((2 - oms3) / oms3)
    return z01, uz, t, tw


def electron_1d_moments(w, zeta, zeta_w):
    """(tau, d1, d2) of `qed_moments`, without the 2D log field."""
    w1 = w.unsqueeze(-1)  # against the 1D node axis
    # splitting f = e^{-zeta} e^{-w} sigma peels one e^{-zeta} quadrature weight off each D_(n)
    e_zeta = zeta + w1  # E/T
    p_zeta = (zeta * (zeta + 2 * w1)).sqrt()  # p/T
    sigma = torch.sigmoid(e_zeta)
    pref = 2 / math.pi**2 * torch.exp(-w)  # dofs/(2 pi^2) at dofs = 4
    base = zeta_w * p_zeta * sigma
    tau = base.sum(-1) * pref
    d1 = (base * e_zeta * sigma).sum(-1) * pref
    d2 = (base * e_zeta**2 * sigma * (2 * sigma - 1)).sum(-1) * pref
    return tau, d1, d2


def thermal_mass2(T, mass, zeta, zeta_w):
    """The e+- one-loop thermal mass shift dm^2 = e^2 T^2 (1/6 + tau/2), photon + e+- loop, momentum-
    independent part (Bennett 2012.02726 type (a); FortEPiaNO dme2_nolog). Degree-2 homogeneous in
    (T, mass); e^2 T^2/4 at mass -> 0."""
    tau = electron_1d_moments(mass / T, zeta, zeta_w)[0]
    return E_SQ * T**2 * (1 / 6 + tau / 2)


def qed_moments(w, zeta, zeta_w, z01, uz, t, tw):
    """The five dimensionless electron moments at w = mass/T, with D_(n) = (-T d/dE)^n f_e the ml-81
    derivative hierarchy and L_e the 2D log-kernel integral: tau = 2 eta_e/T^2,
    d1 = Delta_(1)[n_e]/T^3, d2 = Delta_(2)[rho_e]/T^4, L0 = L_e/T^2, L1 = Delta_(1)[L_e]/T^3.

    `zeta`/`zeta_w` is a 1D rule in zeta = (E-m)/T. There is no branch and no division by w, so this
    is vmap+grad safe down to w -> 0, and `w` broadcasts to any batch shape."""
    w1 = w.unsqueeze(-1)  # against the 1D node axis
    w2 = w1.unsqueeze(-1)  # against the 2D field
    tau, d1, d2 = electron_1d_moments(w, zeta, zeta_w)

    # the 2D moments live on the halved z~ <= z triangle (hence the 2x); the substitution z~ = z t
    # leaves the kernel's log a function of t alone, already folded into `tw`, so one (N_o x N_i)
    # field of f evaluations serves both moments and the singular diagonal is never formed
    z_max = 30.0 + 3.0 * w1  # the 3w holds the e-fold count past the mass shell at large w
    z = z01 * z_max
    e_z = (z * z + w1 * w1).sqrt()
    f_z = torch.sigmoid(-e_z)
    phi0 = z / e_z * f_z  # (z/E) f
    psi = z * f_z * (1 - f_z)  # z D_(1)
    Z = z.unsqueeze(-1) * t  # z~ on the inner axis
    e_Z = (Z * Z + w2 * w2).sqrt()
    f_Z = torch.sigmoid(-e_Z)
    phi0_in = (Z / e_Z * f_Z * tw).sum(-1)  # the same two integrands, integrated over z~
    psi_in = (Z * f_Z * (1 - f_Z) * tw).sum(-1)
    outer = uz * z_max * z  # weight x the z_max Jacobian x the z of dz~ = z dt
    L0 = 2 * (outer * phi0 * phi0_in).sum(-1)
    L1 = 2 * (outer * (psi * phi0_in + phi0 * psi_in)).sum(-1)
    return tau, d1, d2, L0, L1


def qed_correction(T, mass, order: int, zeta, zeta_w, z01, uz, t, tw, damp_constants: bool = True):
    """(rho_qed, P_qed) at temperature `T` and comoving electron mass `mass`; degree-4 homogeneous
    in (T, mass). `order` is a plain Python int fixed at construction, never a traced tensor, so the
    branches below are safe under vmap/grad."""
    assert order in (0, 2, 3, 4, 5), f"unsupported qed order {order}"
    if not order:
        zero = torch.zeros_like(T * mass)
        return zero, zero
    w = mass / T
    tau, d1, d2, L0, L1 = qed_moments(w, zeta, zeta_w, z01, uz, t, tw)
    # w d/dw on the moment hierarchy: tau -> 2 tau - d1, d1 -> 3 d1 - d2, L0 -> 2 L0 - L1
    p2 = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2  # eqs. 265/270, without the log kernel
    dp2 = (-(E_SQ / 12) - (E_SQ / 4) * tau) * (2 * tau - d1)
    # eq. 272; Bennett 1911.04504 eq. 4.7 reads e^2 w^2/16 pi^4, its kernel absorbing the spin dofs
    log_pref = E_SQ / (4 * math.pi**4) * w**2
    P = p2 + log_pref * L0
    dP = dp2 + log_pref * (4 * L0 - L1)
    if order >= 3:  # eqs. 278/279, the plasmon T m_D^3/12 pi with m_D^2 = e^2 Delta_(1)[n_e]/T
        # sqrt'(0) is inf; clamp at the tensor's dtype -- a float64 literal rounds to 0 in float32
        root = d1.clamp(min=torch.finfo(d1.dtype).tiny).sqrt()
        p3 = (E_CUBE / (12 * math.pi)) * d1 * root
        dp3 = (E_CUBE / (8 * math.pi)) * root * (3 * d1 - d2)
        P, dP = P + p3, dP + dp3
        if order >= 4:
            p_hi, dp_hi = _high_order(order, p2, dp2, p3, dp3, w, damp_constants)
            P, dP = P + p_hi, dP + dp_hi
    T4 = T**4
    return (3 * P - dP) * T4, P * T4


def _high_order(order, p2, dp2, p3, dp3, w, damp_constants):
    """(P, w dP/dw)/T^4 at O(e^4) and, for order 5, O(e^5). EJLS (D.43)/(D.44) at mu_bar = m_e:

        p~^(4) = -e^2 ln(w) p~^(2)_/ln / (6 pi^2) + c_4 e^4 pi^2/45 ,
        p~^(5) = -e^2 ln(w) p~^(3)      / (4 pi^2) + c_5 e^5 pi^2/45 .

    c_4, c_5 are massless values. damp_constants scales them by p~^(2)_/ln(w)/p~^(2)_/ln(0) so they
    vanish with the e+- (EJLS fn. 5); False keeps them constant, as EJLS do. EJLS's K(w) = tau/2
    and J(w) = d1/2.
    """
    log_w = w.clamp(min=torch.finfo(w.dtype).tiny).log()
    if damp_constants:
        damping, d_damping = p2 / _P2_MASSLESS, dp2 / _P2_MASSLESS
    else:
        damping, d_damping = torch.ones_like(p2), torch.zeros_like(p2)

    c4 = (math.pi**2 / 45) * C4 * E_FOUR
    log4 = -E_SQ / (6 * math.pi**2)
    P = log4 * log_w * p2 + c4 * damping
    dP = log4 * (p2 + log_w * dp2) + c4 * d_damping
    if order >= 5:
        c5 = (math.pi**2 / 45) * C5 * E_FIVE
        log5 = -E_SQ / (4 * math.pi**2)
        P = P + log5 * log_w * p3 + c5 * damping
        dP = dP + log5 * (p3 + log_w * dp3) + c5 * d_damping
    return P, dP
