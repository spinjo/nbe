"""Finite-T QED corrections to the EM equation of state at mu_e = 0: O(e^2), O(e^3) as Bennett
1911.04504; O(e^4), O(e^5) as EJLS 2511.04747 App. D 6, eqs. (D.41)-(D.44)."""

import math

import torch

E_SQ = 4 * math.pi * (1 / 137.035999084)  # e^2 = 4 pi alpha
ELECTRON_DOFS = 4  # e-, e+ x 2 spins: the corrections are those of the e+- plasma

# the massless three- and four-loop constants of EJLS eq. 4.1, p = (pi^2 T^4/45)[c_0 + ... +
# e^4 (c~_4 ln(mu_bar/T) + c_4) + e^5 (c~_5 ln(mu_bar/T) + c_5)], at mu_bar = m_e
C4 = -0.00159412  # Arnold-Zhai hep-ph/9410360 eq. (5.1); EJLS (D.41)
C5 = -0.000697166  # Zhai-Kastening hep-ph/9507380 eq. (4.3); EJLS (D.42)


def electron_moments(w, rule):
    """(tau, p, d1, d2) of the ideal mu=0 e+- pair at w = mass/T: tau = 2 eta_e/T^2, p = P_e/T^4,
    d1 = Delta_(1)[n_e]/T^3, d2 = Delta_(2)[rho_e]/T^4, D_(n) = (-T d/dE)^n f_e; rule the EoS
    (nodes, weights) in zeta = (E-m)/T. rho_e = (3 p + w^2 tau) T^4."""
    zeta, zeta_w = rule
    w1 = w.unsqueeze(-1)  # against the node axis
    # splitting f = e^{-zeta} e^{-w} sigma peels one e^{-zeta} quadrature weight off each moment
    e_zeta = zeta + w1  # E/T
    p_sq = zeta * (zeta + 2 * w1)  # (p/T)^2
    sigma = torch.sigmoid(e_zeta)
    pref = ELECTRON_DOFS / (2 * math.pi**2) * torch.exp(-w)
    base = zeta_w * p_sq.sqrt() * sigma
    tau = base.sum(-1) * pref
    p = (base * p_sq).sum(-1) * pref / 3
    d1 = (base * e_zeta * sigma).sum(-1) * pref
    d2 = (base * e_zeta**2 * sigma * (2 * sigma - 1)).sum(-1) * pref
    return tau, p, d1, d2


def thermal_mass_shift(T, tau):
    """The e+- one-loop thermal mass shift dm^2 = e^2 T^2 (1/6 + tau/2), photon + e+- loop,
    momentum-independent part (Bennett 2012.02726 type (a); FortEPiaNO dme2_nolog)."""
    return E_SQ * T**2 * (1 / 6 + tau / 2)


def log_moments(w, rule_out, rule_in):
    """(L0, L1) at w = mass/T: L0 = L_e/T^2, L1 = Delta_(1)[L_e]/T^3, L_e the 2D log-kernel
    integral. Branch-free: finite as w -> 0.

    L0 = 2 int_{E~<E} dE dE~ f f~ K/T^2, L1 the same with (E sigma + E~ sigma~)/T, K =
    ln((p+p~)/(p-p~)): an inner moment over E~ = m + zeta s T, 1-s = e^{-v}, v on rule_in (the
    hermgauss fold, p~ ~ sqrt(v) at E~ = m; e^{-v} is the dE~ Jacobian), inside the outer EoS moment
    over zeta on rule_out. Converges algebraically as w -> 0, where the log term's w^2 suppresses
    it."""
    zeta, zeta_w = rule_out
    v, v_w = rule_in
    w1 = w.unsqueeze(-1)  # against the outer node axis
    w2 = w1.unsqueeze(-1)  # against the (outer, inner) field
    e = zeta + w1  # E/T
    z = zeta.unsqueeze(-1)
    s = -torch.expm1(-v)
    e_t = z * s + w2  # E~/T
    # p^2 - p~^2 = zeta (1-s)(E+E~) T^2 cancels the ln zeta of (p+p~)^2, so K is exact on the
    # diagonal and at w = 0; root = (p+p~)/(sqrt(zeta) T)
    root = (z + 2 * w2).sqrt() + (s * (e_t + w2)).sqrt()
    kernel = v + torch.log(root * root / (e.unsqueeze(-1) + e_t))
    sigma, sigma_t = torch.sigmoid(e), torch.sigmoid(e_t)
    # inner moments per outer node, f~ = e^{-w} e^{-zeta s} sigma~
    inner = v_w * torch.exp(-z * s) * sigma_t * kernel
    a, b = inner.sum(-1), (inner * e_t * sigma_t).sum(-1)
    # outer moment, f = e^{-w} e^{-zeta} sigma, with the zeta of dE~ and the halved triangle's 2
    outer = 2 * zeta_w * zeta * sigma * torch.exp(-2 * w1)
    L0 = (outer * a).sum(-1)
    L1 = (outer * (e * sigma * a + b)).sum(-1)
    return L0, L1


def qed_correction(T, mass, order: int, moments, rule_out, rule_in):
    """(rho_qed, P_qed) at temperature `T` and comoving electron mass `mass`; degree-4 homogeneous
    in (T, mass). moments: electron_moments at w = mass/T; rule_out/rule_in the Laguerre/hermgauss
    pair of `log_moments`. Order n carries its pair (P_n, w dP_n/dw)/T^4; rho = 3P - w dP/dw."""
    assert order in (0, 2, 3, 4, 5), f"unsupported qed order {order}"
    if not order:
        zero = torch.zeros_like(T * mass)
        return zero, zero
    w = mass / T
    tau, _, d1, d2 = moments
    L0, L1 = log_moments(w, rule_out, rule_in)
    # w d/dw on the moment hierarchy: tau -> 2 tau - d1, d1 -> 3 d1 - d2, L0 -> 2 L0 - L1
    p2 = -(E_SQ / 12) * tau - (E_SQ / 8) * tau**2  # without the log kernel
    dp2 = (-(E_SQ / 12) - (E_SQ / 4) * tau) * (2 * tau - d1)
    # the plasmon T m_D^3/12 pi with m_D^2 = e^2 Delta_(1)[n_e]/T
    root = d1.clamp(min=torch.finfo(d1.dtype).tiny).sqrt()  # sqrt'(0) is inf
    p3 = (E_SQ**1.5 / (12 * math.pi)) * d1 * root
    dp3 = (E_SQ**1.5 / (8 * math.pi)) * root * (3 * d1 - d2)
    # EJLS (D.43)/(D.44) at mu_bar = m_e, K(w) = tau/2, J(w) = d1/2: the ln w terms of order n
    # rescale the n-2 one, -e^2 ln(w) p~^(2)/(6 pi^2) and -e^2 ln(w) p~^(3)/(4 pi^2); c_4, c_5 stay
    # massless at all T as in EJLS, their mass dependence (fn. 5) a theory uncertainty
    log_w = w.clamp(min=torch.finfo(w.dtype).tiny).log()
    log4, log5 = -E_SQ / (6 * math.pi**2), -E_SQ / (4 * math.pi**2)
    # Bennett 1911.04504 eq. 4.7 reads e^2 w^2/16 pi^4, its kernel absorbing the spin dofs
    log_pref = E_SQ / (4 * math.pi**4) * w**2
    terms = (
        (p2 + log_pref * L0, dp2 + log_pref * (4 * L0 - L1)),
        (p3, dp3),
        (log4 * log_w * p2 + (math.pi**2 / 45) * C4 * E_SQ**2, log4 * (p2 + log_w * dp2)),
        (log5 * log_w * p3 + (math.pi**2 / 45) * C5 * E_SQ**2.5, log5 * (p3 + log_w * dp3)),
    )[: order - 1]
    P = sum(t[0] for t in terms)
    dP = sum(t[1] for t in terms)
    T4 = T**4
    return (3 * P - dP) * T4, P * T4
