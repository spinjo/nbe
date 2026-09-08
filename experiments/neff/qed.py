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

QED_ORDERS = (0, 2, 3, 4, 5)  # 0 = off, otherwise the highest power of e kept
# how the massless c_4, c_5 reach T < m_e: 0 keeps them constant (EJLS's own treatment, right only
# in the massless limit), 1 and 2 damp them by f^k with f = c_2(w)/c_2(0), the exact two-loop
# suppression, bracketing the one and two electron loops an O(e^4) diagram can carry
QED_PROFILE_POWERS = (0, 1, 2)

_MOM_PREF = 2 / math.pi**2  # dofs/(2 pi^2) at dofs = 4, matching EquilibriumParticle's `common`


def make_qed_nodes(num_2d: int):
    """(z01, uz, t, tw): the static nodes of the 2D log-kernel scheme. z01/uz is Gauss-Legendre on
    [0,1], rescaled per w by `qed_moments`; t/tw is the same rule under the graded map
    t = 1-(1-s)^3, clustering at the t -> 1 diagonal where the kernel diverges. `tw` fuses the
    weight, that map's Jacobian and the log Lambda(t) = ln((1+t)/(1-t))."""
    z01, uz = get_legendre_nodes_weights(num_2d, dtype=torch.float64)
    one_minus_s = 1 - z01
    oms3 = one_minus_s**3
    t = 1 - oms3
    # (1+t)/(1-t) as (2-oms3)/oms3: recovering 1-t by subtraction cancels to 0 once oms3 < eps
    tw = uz * 3 * one_minus_s**2 * torch.log((2 - oms3) / oms3)
    return z01, uz, t, tw


def qed_moments(w, zeta, zeta_w, z01, uz, t, tw):
    """The five dimensionless electron moments at w = mass/T, with D_(n) = (-T d/dE)^n f_e the ml-81
    derivative hierarchy and L_e the 2D log-kernel integral: tau = 2 eta_e/T^2,
    d1 = Delta_(1)[n_e]/T^3, d2 = Delta_(2)[rho_e]/T^4, L0 = L_e/T^2, L1 = Delta_(1)[L_e]/T^3.

    `w` broadcasts to any batch shape, the node axes being appended internally and summed out;
    there is no branch and no division by w, so this is vmap+grad safe down to w -> 0.
    `zeta`/`zeta_w` is a beans.quadrature rule in zeta = (E-m)/T, in production EMParticle's own
    EM source nodes."""
    w1 = w.unsqueeze(-1)  # against the 1D node axis
    w2 = w1.unsqueeze(-1)  # against the 2D field

    # splitting f = e^{-zeta} e^{-w} sigma, with sigma = sigmoid(E/T), peels exactly one e^{-zeta}
    # quadrature weight off each D_(n) and leaves a bounded polynomial in sigma
    e_zeta = zeta + w1  # E/T
    p_zeta = (zeta * (zeta + 2 * w1)).sqrt()  # p/T
    sigma = torch.sigmoid(e_zeta)
    pref = _MOM_PREF * torch.exp(-w)
    base = zeta_w * p_zeta * sigma
    tau = base.sum(-1) * pref
    d1 = (base * e_zeta * sigma).sum(-1) * pref
    d2 = (base * e_zeta**2 * sigma * (2 * sigma - 1)).sum(-1) * pref

    # the 2D moments live on the triangle z~ <= z, halved from the symmetric square (hence the 2x).
    # The substitution z~ = z t leaves the kernel's log a function of t alone, already folded into
    # `tw`, so one (N_o x N_i) field of f evaluations serves both moments and the singular diagonal
    # of K(z_i, z_j) is never formed. The integrand decays as e^{-sqrt(z^2+w^2)}, and the 3w in
    # z_max is what holds the e-fold count past the mass shell at large w.
    z_max = 30.0 + 3.0 * w1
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


def qed_correction(T, mass, order: int, zeta, zeta_w, z01, uz, t, tw, profile_power: int = 1):
    """(rho_qed, P_qed) at temperature `T` and comoving electron mass `mass`.

    Every order is degree-4 homogeneous in (T, mass), so comoving T and mass go straight in. `order`
    is a plain Python int fixed at construction, never a traced tensor, so the branches below are
    safe under vmap/grad. Each order contributes a pressure and its own w dP/dw, from which
    rho = T^4 (3P - w dP/dw); never rho = 3P, which the O(e^4) trace anomaly breaks even at
    T >> m_e.
    """
    assert order in QED_ORDERS, f"qed order {order} not in {QED_ORDERS}"
    assert profile_power in QED_PROFILE_POWERS, f"qed profile power {profile_power} unsupported"
    if not order:
        zero = torch.zeros_like(T)
        return zero, zero
    w = mass / T
    tau, d1, d2, L0, L1 = qed_moments(w, zeta, zeta_w, z01, uz, t, tw)
    # w d/dw on the moment hierarchy: tau -> 2 tau - d1, d1 -> 3 d1 - d2, L0 -> 2 L0 - L1
    p2 = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2  # eqs. 265/270, without the log kernel
    dp2 = (-(E_SQ / 12) - (E_SQ / 4) * tau) * (2 * tau - d1)
    # eq. 272. Bennett et al. 1911.04504 eq. 4.7 is the same pair, but its kernel absorbs the e+-
    # spin dofs (L_Bennett = 4 L0), so the term reads e^2 w^2/16 pi^4 there.
    log_pref = E_SQ / (4 * math.pi**4) * w**2
    P = p2 + log_pref * L0
    dP = dp2 + log_pref * (4 * L0 - L1)
    if order >= 3:  # eqs. 278/279, the plasmon T m_D^3/12 pi with m_D^2 = e^2 Delta_(1)[n_e]/T
        # d1 underflows deep in the tail; sqrt(0) is fine but sqrt'(0) is inf, so clamp at the
        # tensor's own dtype -- a float64 literal floor rounds to exactly 0 in float32
        root = d1.clamp(min=torch.finfo(d1.dtype).tiny).sqrt()
        p3 = (E_CUBE / (12 * math.pi)) * d1 * root
        dp3 = (E_CUBE / (8 * math.pi)) * root * (3 * d1 - d2)
        P, dP = P + p3, dP + dp3
    if order >= 4:
        p_hi, dp_hi = _high_order(order, p2, dp2, p3, dp3, w, profile_power)
        P, dP = P + p_hi, dP + dp_hi
    T4 = T**4
    return (3 * P - dP) * T4, P * T4


_P2_MASSLESS = -5 * E_SQ / 288  # the non-logarithmic p~^(2) at w -> 0, i.e. K(0) = 1/12 in EJLS


def _high_order(order, p2, dp2, p3, dp3, w, profile_power):
    """(P, w dP/dw)/T^4 at O(e^4) and, for order 5, O(e^5). EJLS (D.43)/(D.44) at mu_bar = m_e:

        p~^(4) = -e^2 ln(w) p~^(2)_/ln / (6 pi^2) + c_4 e^4 pi^2/45 ,
        p~^(5) = -e^2 ln(w) p~^(3)      / (4 pi^2) + c_5 e^5 pi^2/45 ,

    a renormalization-group log times the order-two-lower pressure plus a massless constant. The
    logs follow from the running of e^2 and stay exact at finite m_e; the constants are known only
    in the massless limit, hence the profile of QED_PROFILE_POWERS. The O(e^2) piece under the
    O(e^4) log is the non-logarithmic one, as in EJLS, whose special functions are beans' own
    moments: K(w) = tau/2 (their D.27) and J(w) = d1/2 (their D.38), so no new quadrature enters.
    """
    log_w = w.clamp(min=torch.finfo(w.dtype).tiny).log()
    # f and its w d/dw are written out per power rather than as f**k: the O(e^2) moments underflow
    # to exactly 0 at T << m_e, where pow's backward evaluates k f^(k-1) as 0 * inf, on exactly the
    # autograd path the T_EM Newton solve takes
    f, df = p2 / _P2_MASSLESS, dp2 / _P2_MASSLESS
    if profile_power == 1:
        prof, dprof = f, df
    elif profile_power == 2:
        prof, dprof = f * f, 2 * f * df
    else:  # EJLS's own treatment: the constant survives to T << m_e
        prof, dprof = torch.ones_like(p2), torch.zeros_like(p2)

    c4 = (math.pi**2 / 45) * C4 * E_FOUR
    log4 = -E_SQ / (6 * math.pi**2)
    P = log4 * log_w * p2 + c4 * prof
    dP = log4 * (p2 + log_w * dp2) + c4 * dprof
    if order >= 5:
        c5 = (math.pi**2 / 45) * C5 * E_FIVE
        log5 = -E_SQ / (4 * math.pi**2)
        P = P + log5 * log_w * p3 + c5 * prof
        dP = dP + log5 * (p3 + log_w * dp3) + c5 * dprof
    return P, dP
