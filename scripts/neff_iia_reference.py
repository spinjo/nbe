"""Instantaneous-decoupling N_eff reference for the scenario-iia mass scan (arXiv:2603.22391).

Independent of beans -- numpy/scipy only. Under the textbook idealization (neutrinos decouple abruptly
at T_dec; the EM sector's comoving entropy is conserved from there on) N_eff is a closed form in the
entropy degrees of freedom,

    T_gamma/T_nu = [g_*s(T_dec)/2]^(1/3)   =>   N_eff = 3 (11/4)^(4/3) (T_nu/T_gamma)^4
                                                     = 3 [11 / (2 g_*s(T_dec))]^(4/3),

    g_*s(T) = sum_i g_i (45/4 pi^4) int_0^inf du [u^2 E + u^4/(3E)] / (exp(E) -+ 1),  E = sqrt(u^2+w_i^2),

summing photon (g=2), e+- (g=4, w = m_e/T), phi (g=2, w = m_phi/T) and A' (g=3, w = r m_phi/T).

Two uses:
  * a target for the em_only validation runs. Starting the march at x0 = m_e/T_dec makes x0 itself the
    decoupling point, so beans' final T_EM/T0 must equal [g_*s(T_dec)/2]^(1/3) -- both sides are the
    same entropy conservation, so this validates the BSM equation of state, the comoving-mass mapping
    and the marched solve without involving a single neutrino.
  * the overlay curve for the money plot.

The idealization drops the post-decoupling neutrino heating, so it sits ~0.9% below a real march
everywhere (SM: 3.018 here vs beans' 3.0341); that offset is the expected residual, not a discrepancy.

Run: venv/bin/python scripts/neff_iia_reference.py
     venv/bin/python scripts/neff_iia_reference.py --masses 1 5 10 30 --r 2.01 2.7 --tdec 2.0 2.5
"""

import argparse
import json
import math

from scipy.integrate import quad

ME = 0.51099895  # MeV
PHOTON_DOFS, ELECTRON_DOFS = 2.0, 4.0
PHI_DOFS, AP_DOFS = 2.0, 3.0
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)


def g_entropy(w, dofs, boson):
    """Entropy degrees of freedom of one ideal species at mu=0 and mass/T = w."""
    if w > 200.0:  # exp(-200) -- the species is gone, and the integrand underflows
        return 0.0

    def integrand(u):
        E = math.sqrt(u * u + w * w)
        occ = 1.0 / math.expm1(E) if boson else 1.0 / (math.exp(E) + 1.0)
        return (u * u * E + u**4 / (3 * E)) * occ

    val, _ = quad(integrand, 0.0, 60.0 + 8.0 * w, **QUAD)
    return dofs * 45.0 / (4 * math.pi**4) * val


def gstar_s(T_dec, m_phi=None, r=None, me=ME):
    """g_*s of the EM sector at T_dec, with the scenario-iia species when m_phi is given."""
    g = PHOTON_DOFS + g_entropy(me / T_dec, ELECTRON_DOFS, boson=False)
    if m_phi:
        g += g_entropy(m_phi / T_dec, PHI_DOFS, boson=True)
        g += g_entropy(r * m_phi / T_dec, AP_DOFS, boson=True)
    return g


def heating_ratio(T_dec, m_phi=None, r=None, me=ME):
    """T_EM(x -> infinity)/T_EM(T_dec) = [g_*s/2]^(1/3): what an em_only march started at
    x0 = m_e/T_dec must reproduce as its final T_EM/T0."""
    return (gstar_s(T_dec, m_phi, r, me) / PHOTON_DOFS) ** (1.0 / 3.0)


def neff(T_dec, m_phi=None, r=None, me=ME):
    return 3.0 * (11.0 / (2.0 * gstar_s(T_dec, m_phi, r, me))) ** (4.0 / 3.0)


def neff_from_heating(ratio):
    """N_eff from a measured em_only heating ratio T_EM/T0 (the inverse of `heating_ratio`)."""
    return 3.0 * (11.0 / 4.0) ** (4.0 / 3.0) / ratio**4


def _self_check():
    """Run-time checks so this file can be trusted standing alone."""
    assert abs(g_entropy(0.0, 1.0, boson=True) - 1.0) < 1e-10, (
        "massless boson g_s must be 1 per dof"
    )
    assert abs(g_entropy(0.0, 1.0, boson=False) - 0.875) < 1e-10, "massless fermion g_s must be 7/8"
    assert g_entropy(1e3, 2.0, boson=True) == 0.0, "a species at m/T = 1e3 must be gone"
    # SM: e+- relativistic at T_dec -> g_*s = 5.5 exactly -> N_eff = 3 by construction
    assert abs(neff(1e4) - 3.0) < 1e-9, "the SM normalization must give N_eff = 3"
    # m_phi -> 0: g_*s = 5.5 + 2 + 3 = 10.5 -> 3 (11/21)^(4/3)
    lim = 3.0 * (11.0 / 21.0) ** (4.0 / 3.0)
    assert abs(neff(1e4, m_phi=1e-6, r=2.0) - lim) < 1e-6, "the massless-BSM limit must be 1.2667"
    assert abs(neff_from_heating(heating_ratio(1e4)) - 3.0) < 1e-9, "heating <-> N_eff must invert"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--masses", type=float, nargs="+",
                    default=[0.1, 1, 2, 5, 8, 10, 13, 20, 30])  # fmt: skip
    ap.add_argument("--r", type=float, nargs="+", default=[2.01, 2.7])
    ap.add_argument("--tdec", type=float, nargs="+", default=[2.0, 2.5],
                    help="neutrino decoupling temperature(s) in MeV")  # fmt: skip
    ap.add_argument("--json", default=None, help="also write the table here")
    args = ap.parse_args()
    _self_check()

    print("SM reference: N_eff = " + ", ".join(f"{neff(T):.4f} (T_dec={T})" for T in args.tdec))
    print("             (beans marches 3.0341 no-QED / 3.0434 QED; the ~0.9% gap is the "
          "post-decoupling neutrino heating this idealization drops)")  # fmt: skip
    head = "  m_phi  " + "".join(f"|  r={r:<5g} N_eff / T_EM ratio " for r in args.r)
    print("\n" + head + "\n" + "-" * len(head))
    table = {}
    for m in args.masses:
        row, cells = {}, []
        for r in args.r:
            per_T = {T: (neff(T, m, r), heating_ratio(T, m, r)) for T in args.tdec}
            row[r] = {str(T): dict(neff=v[0], heating=v[1]) for T, v in per_T.items()}
            cells.append("| " + " ".join(f"{v[0]:.3f}/{v[1]:.4f}" for v in per_T.values()) + " ")
        table[m] = row
        print(f" {m:6.2f}  " + "".join(cells))
    print(f"\n(one N_eff/T_EM-ratio pair per T_dec = {args.tdec} MeV)")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(tdec=args.tdec, table=table), fh, indent=1)
        print(f"wrote {args.json}")
    return table


if __name__ == "__main__":
    main()
