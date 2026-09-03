"""The ATAO projection (V^H . V)_ii: does it reproduce the validated scalar operator, and is what it
hands the solver still a Patankar rate?

`test_neff_mixing_kernels.py` locks the W-map / kernel level on hand-built Mandelstams. What it
cannot see is the process WIRING -- `_leg_momenta` and its `f_eval_floor`, the multiplicity, the
`det` factor, which bath index each leg reads its f from, and the projection itself. So this file
runs the real `collision_contribution` on ONE FIXED phase-space draw -- no Monte Carlo, no
statistics, machine precision -- for all four families and both a CC-enhanced and an NC-only
eigenstate.

Two exact statements do the work:
  * degenerate occupations make F = f*1 in EVERY frame, and Tr is frame-independent, so the three
    species' rates must SUM to the scalar sector total at any mixing angles;
  * at zero angles V = 1 exactly, so each species must match its scalar twin one by one.
"""

import pytest
import torch

from experiments.neff import mixing as mx
from experiments.neff.atao import (
    ATAONuAnnihilation,
    ATAONuElectron,
    ATAONuPair,
    ATAONuSelf,
    project,
    rotated_diag,
)
from experiments.neff.bath import (
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoSelfInteraction,
)
from tests.experiments.neff_atao_fixtures import GA, GF, GV, ME, NULL_ANGLES
from tests.experiments.neff_atao_fixtures import build as _build
from tests.experiments.neff_atao_fixtures import degenerate as _degenerate

EM_IP = 0  # the electron's bath index
GE1, GE2 = GV + GA, GV**2 + GA**2
C_ALPHA = {1: GE2 + 2.0 * (1.0 + GE1), 2: GE2}  # nu_e is CC-enhanced, nu_mu is NC-only
DELTA = {1: 1.0, 2: 0.0}


@pytest.fixture
def null_bath():
    # zero angles -> V == 1 -> species i IS flavour i; degenerate occupations -> F = f*1, the
    # flavour-blind limit in which the matrix operator must collapse onto the scalar one
    bath, parts, diag, y = _build(processes="all", **NULL_ANGLES)
    _degenerate(diag)
    return bath, parts, y.reshape(-1, 1)


@pytest.fixture
def mixed_bath():
    # the physical angles: V != 1, but degenerate occupations still make F frame-independent
    bath, parts, diag, y = _build(processes="all")
    _degenerate(diag)
    return bath, parts, y.reshape(-1, 1)


def _no_mixing_kwargs(parts):
    return {"particles": parts, "me": ME, "GF": GF, "gV": GV, "gA": GA}


WEAK = mx.WeakCouplings.from_gv_ga(GV, GA)  # the ATAO form of the scalar reference's couplings


def _fixed_draw(proc, y1, nsamples=8, seed=17):
    """One phase-space draw, frozen: both operators then integrate the SAME points."""
    torch.manual_seed(seed)
    p, det = proc.sample_phase_space(nsamples, y1=y1, for_training=False)
    return lambda *a, **kw: (p, det)


def _integrand(proc, y1, draw, key="integrand"):
    proc.sample_phase_space = draw
    proc.collision_contribution(0, y1=y1, breakdown=False, for_training=False, with_kappa=True)
    return proc.results[key]


def _assert_matches(atao_procs, scalar_proc, y1, seed, key="integrand"):
    draw = _fixed_draw(atao_procs[0], y1, seed=seed)
    got = sum(_integrand(proc, y1, draw, key) for proc in atao_procs)
    want = _integrand(scalar_proc, y1, draw, key)
    assert got.shape == want.shape
    assert float(want.abs().max()) > 0.0  # a null comparison would pass vacuously
    # the two sides differ only in summation order (3x3 matrix algebra vs a scalar product), so the
    # gap is pure roundoff; a wrong coupling shows up at O(1) -- the CC/NC swap is 370% off
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max()))


def _atao_procs(bath, parts, nu, cls, **kwargs):
    scalar = _no_mixing_kwargs(parts)
    kw = {"state": bath.state, "species": nu - 1, "weak": WEAK, **kwargs}
    kw.update({k: scalar[k] for k in ("particles", "me", "GF")})
    return cls(**kw)


# --- the wiring: one species at a time, at V = 1 -------------------------------------------------


@pytest.mark.parametrize("nu", [1, 2])
def test_nu_electron_scattering_reproduces_the_scalar_operator(null_bath, nu):
    bath, parts, y1 = null_bath
    _assert_matches(
        [_atao_procs(bath, parts, nu, ATAONuElectron, idxs_in=(nu, EM_IP), idxs_out=(nu, EM_IP))],
        NeutrinoElectronScattering(
            idxs_in=(nu, EM_IP),
            idxs_out=(nu, EM_IP),
            C_alpha=C_ALPHA[nu],
            delta=DELTA[nu],
            **_no_mixing_kwargs(parts),
        ),
        y1,
        seed=41 + nu,
    )


@pytest.mark.parametrize("nu", [1, 2])
def test_nu_annihilation_reproduces_the_scalar_operator(null_bath, nu):
    bath, parts, y1 = null_bath
    _assert_matches(
        [
            _atao_procs(
                bath, parts, nu, ATAONuAnnihilation, idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP)
            )
        ],
        NeutrinoElectronAnnihilation(
            idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), delta=DELTA[nu], **_no_mixing_kwargs(parts)
        ),
        y1,
        seed=51 + nu,
    )


def test_the_nu_nu_sector_reproduces_the_scalar_mode_counting(null_bath):
    # ATAONuSelf (S=1/2, s^2) + ATAONuPair (S=1, u^2) must sum to the no-mixing operator's
    # 8 G^2 (a_s s^2 + a_u u^2) with the per-flavour totals (4, 8) -- i.e. the self + cross +
    # flavour-changing-annihilation bookkeeping of a single merged three-flavour species.
    bath, parts, y1 = null_bath
    nu = 1
    _assert_matches(
        [
            _atao_procs(
                bath, parts, nu, ATAONuSelf, idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5
            ),
            _atao_procs(bath, parts, nu, ATAONuPair, idxs_in=(nu, nu), idxs_out=(nu, nu)),
        ],
        NeutrinoSelfInteraction(
            idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=3, **_no_mixing_kwargs(parts)
        ),
        y1,
        seed=61,
    )


@pytest.mark.parametrize("nu", [1, 2])
def test_the_patankar_rate_reproduces_the_scalar_relaxation_rate(null_bath, nu):
    """`integrand_kappa` is not a diagnostic: it is the rate the solver inverts. Under ATAO it comes
    from ONE rotation of K_G + K_L, a different expression from the no-mixing operator's
    `get_Lambda(with_kappa=True)`, so it is checked separately from the integrand it rides with."""
    bath, parts, y1 = null_bath
    for procs, scalar, seed in (
        (
            [
                _atao_procs(
                    bath, parts, nu, ATAONuElectron, idxs_in=(nu, EM_IP), idxs_out=(nu, EM_IP)
                )
            ],
            NeutrinoElectronScattering(
                idxs_in=(nu, EM_IP),
                idxs_out=(nu, EM_IP),
                C_alpha=C_ALPHA[nu],
                delta=DELTA[nu],
                **_no_mixing_kwargs(parts),
            ),
            81 + nu,
        ),
        (
            [
                _atao_procs(
                    bath, parts, nu, ATAONuAnnihilation, idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP)
                )
            ],
            NeutrinoElectronAnnihilation(
                idxs_in=(nu, nu),
                idxs_out=(EM_IP, EM_IP),
                delta=DELTA[nu],
                **_no_mixing_kwargs(parts),
            ),
            91 + nu,
        ),
        (
            [
                _atao_procs(
                    bath,
                    parts,
                    nu,
                    ATAONuSelf,
                    idxs_in=(nu, nu),
                    idxs_out=(nu, nu),
                    multiplicity=0.5,
                ),
                _atao_procs(bath, parts, nu, ATAONuPair, idxs_in=(nu, nu), idxs_out=(nu, nu)),
            ],
            NeutrinoSelfInteraction(
                idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=3, **_no_mixing_kwargs(parts)
            ),
            101 + nu,
        ),
    ):
        _assert_matches(procs, scalar, y1, seed=seed, key="integrand_kappa")


def test_the_whole_bath_step_term_collapses_onto_the_scalar_operator(null_bath):
    # the same statement one level up: the species' FULL process list (all four families, as the
    # bath wires them) against the matching scalar sum, on one shared draw per family
    bath, parts, y1 = null_bath
    kw = _no_mixing_kwargs(parts)
    nu = 1
    scalars = [
        NeutrinoSelfInteraction(idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=3, **kw),
        NeutrinoElectronScattering(
            idxs_in=(nu, EM_IP),
            idxs_out=(nu, EM_IP),
            C_alpha=C_ALPHA[nu],
            delta=DELTA[nu],
            **kw,
        ),
        NeutrinoElectronAnnihilation(
            idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), delta=DELTA[nu], **kw
        ),
    ]
    # the bath's own list: [self, pair, electron, annihilation]; pair shares self's kinematics, so
    # the draw is keyed by the scalar partner each family maps onto
    procs = bath.process_list_by_particle[nu]
    pairs = [(procs[:2], scalars[0]), ([procs[2]], scalars[1]), ([procs[3]], scalars[2])]
    got = want = 0.0
    for atao_procs, scalar in pairs:
        draw = _fixed_draw(atao_procs[0], y1, seed=71)
        got = got + sum(_integrand(proc, y1, draw) for proc in atao_procs)
        want = want + _integrand(scalar, y1, draw)
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max()))


# --- the projection itself, at physical angles ---------------------------------------------------


def test_the_three_eigenstates_sum_to_the_scalar_sector_total_at_physical_angles(mixed_bath):
    """Tr is frame-independent, so sum_i (V^T C V)_ii = sum_a C_aa: at degenerate occupations the
    three species' rates must add up to (nu_e + 2 nu_x) of the no-mixing operator, whatever V is.
    This is the statement that makes conservation EMERGE rather than be imposed."""
    bath, parts, y1 = mixed_bath
    kw = _no_mixing_kwargs(parts)
    scalars = [
        NeutrinoElectronScattering(
            idxs_in=(1, EM_IP), idxs_out=(1, EM_IP), C_alpha=C_ALPHA[a], delta=DELTA[a], **kw
        )
        for a in (1, 2, 2)
    ]
    # one shared draw for all four operators: the observed leg is species 1's either way
    procs = [
        p for nu in (1, 2, 3) for p in bath.process_list_by_particle[nu] if p.species == nu - 1
    ]
    procs = [p for p in procs if isinstance(p, ATAONuElectron)]
    draw = _fixed_draw(procs[0], y1, seed=131)
    got = sum(_integrand(p, y1, draw) for p in procs)
    want = sum(_integrand(s, y1, draw) for s in scalars)
    assert float(want.abs().max()) > 0.0
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max()))


def _random_frames(batch, seed):
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64))
    return q


def test_the_rotated_trace_is_the_flavour_trace():
    V = _random_frames(6, seed=3)
    m = torch.randn(6, 3, 3, dtype=torch.float64)
    m = m + m.mT
    got = rotated_diag(m, V).sum(dim=-1)
    want = m.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    assert torch.allclose(got, want, rtol=1e-12)


def test_the_rotated_gain_and_loss_rates_are_non_negative_on_any_physical_state():
    """Ghat_i, Lhat_i >= 0 is what makes kappa a Patankar rate. It is rigorous: each W map is a sum
    of congruences with a PSD coefficient matrix, so K_G and K_L are PSD on a PSD state and their
    rotated diagonals are expectation values."""
    gen = torch.Generator().manual_seed(7)
    B = 8
    Fs = []
    for s in (11, 12, 13):
        q = _random_frames(B, seed=s)
        f = torch.rand(B, 3, generator=gen, dtype=torch.float64)
        Fs.append((q @ torch.diag_embed(f) @ q.mT, torch.zeros(B, 3, 3, dtype=torch.float64)))
    pref = torch.rand(B, generator=gen, dtype=torch.float64) + 0.5
    for kernels in (mx.kernels_nu_self, mx.kernels_nu_pair):
        re_g, _, re_l, _ = kernels(*Fs[0], *Fs[1], *Fs[2], pref)
        for V in (torch.eye(3).expand(B, 3, 3).double(), _random_frames(B, seed=21)):
            assert float(rotated_diag(re_g, V).min()) >= -1e-14
            assert float(rotated_diag(re_l, V).min()) >= -1e-14


def test_kappa_is_the_derivative_of_the_rate_it_damps():
    """kappa_i = -d C_i/d f_i EXACTLY, because the projection of the anticommutators is affine in
    f_i once G is diagonal: C_i = (1 - f_i) Ghat_i - f_i Lhat_i. That is the structure the CN /
    Patankar scheme inverts, and it is what makes the eigenbasis march non-stiff."""
    B = 5
    V = _random_frames(B, seed=31)
    gen = torch.Generator().manual_seed(5)
    legs = []
    for s in (41, 42, 43):
        q = _random_frames(B, seed=s)
        f = torch.rand(B, 3, generator=gen, dtype=torch.float64)
        legs += [q @ torch.diag_embed(f) @ q.mT, torch.zeros(B, 3, 3, dtype=torch.float64)]
    pref = torch.rand(B, generator=gen, dtype=torch.float64) + 0.5
    re_g, im_g, re_l, im_l = mx.kernels_nu_self(*legs, pref)
    kappa = rotated_diag(re_g + re_l, V)

    f1 = torch.rand(B, 3, generator=gen, dtype=torch.float64)

    def rate(f):
        R1 = V @ torch.diag_embed(f) @ V.mT
        re, _ = mx.collision_re_im(re_g, im_g, re_l, im_l, R1, torch.zeros_like(R1))
        return rotated_diag(re, V)

    jac = torch.autograd.functional.jacobian(rate, f1)  # (B, 3, B, 3)
    own = torch.stack([torch.stack([jac[b, i, b, i] for i in range(3)]) for b in range(B)])
    assert torch.allclose(-own, kappa, rtol=1e-10)


# --- the two contractions the projection rests on ------------------------------------------------


def test_project_is_the_one_diagonal_entry_the_term_actually_reads():
    """Each term reads exactly its own species' entry of V^H m V, so it contracts on that column
    instead of rotating the whole 3x3 twice."""
    V = _random_frames(6, seed=9)
    m = torch.randn(6, 3, 3, dtype=torch.float64)
    want = rotated_diag(m, V)
    for i in range(3):
        got = project(m, V[..., i])
        assert torch.allclose(got, want[..., i], rtol=1e-12)


def test_project_broadcasts_the_observed_legs_frame_over_the_inner_draw():
    """The observed leg's frame is one row per outer point; the kernels carry the full inner grid.
    The contraction has to broadcast the two, which is what makes the (Ns, 1) frame legal."""
    V = _random_frames(6, seed=10).unsqueeze(1)  # (Ns, 1, 3, 3)
    m = torch.randn(6, 5, 3, 3, dtype=torch.float64)
    got = project(m, V[..., 1])
    want = rotated_diag(m, V.expand(6, 5, 3, 3))[..., 1]
    assert got.shape == (6, 5)
    assert torch.allclose(got, want, rtol=1e-12)


def test_the_observed_leg_momentum_is_exactly_the_outer_draw(mixed_bath):
    """`collision_contribution` evaluates the observed leg's frame at y1 rather than at the inner
    grid's leg-1 momenta. That is only legal because `sample_phase_space` pins p1 to +z and
    broadcasts it: every accepted sample of a row carries that row's y1 exactly."""
    bath, _, y1 = mixed_bath
    for proc in bath.process_list_by_particle[1]:
        torch.manual_seed(23)
        p, det = proc.sample_phase_space(64, y1=y1, for_training=False)
        ys0 = proc._leg_momenta(p)[0]
        live = det.abs() > 0.0
        assert bool(live.any())
        assert float((ys0 - y1)[live].abs().max()) == 0.0
