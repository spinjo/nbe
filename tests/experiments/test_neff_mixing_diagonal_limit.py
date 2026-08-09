"""Every V6 process object, at degenerate flavours, must reproduce the validated no-mixing operator
EXACTLY (NEFF_MIXING_PLAN.md §0.5 T-R1).

`test_neff_mixing_kernels.py` already locks this at the W-map / kernel level, on hand-built
Mandelstams. What it cannot see is the process WIRING: `_leg_momenta` and its `f_eval_floor`, the
multiplicity, the `det` factor, and which bath index each leg reads its `f` from. So this file runs
the real `collision_contribution` of both operators on ONE FIXED phase-space draw -- no Monte Carlo,
no statistics, machine precision -- for all four families and for both a CC-enhanced (nu_e) and an
NC-only (nu_mu) flavour. It is the unit-level closure of the electron-sector gap the V1 null left
open (V1 ran `processes=self`).
"""

import pytest
import torch

from experiments.neff.bath import (
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoSelfInteraction,
)
from experiments.neff.mixing import (
    MixingNuAnnihilation,
    MixingNuElectron,
    MixingNuPair,
    MixingNuSelf,
)
from tests.experiments.neff_mixing_fixtures import GF, ME, SIN2W
from tests.experiments.neff_mixing_fixtures import build as _build
from tests.experiments.neff_mixing_fixtures import degenerate as _degenerate

EM_IP = 0  # the electron's bath index
GV, GA = -0.5 + 2.0 * SIN2W, -0.5
GE1, GE2 = GV + GA, GV**2 + GA**2
C_ALPHA = {1: GE2 + 2.0 * (1.0 + GE1), 2: GE2}  # nu_e is CC-enhanced, nu_mu is NC-only
DELTA = {1: 1.0, 2: 0.0}


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


@pytest.fixture
def bath_and_y():
    # degenerate diagonals = the flavour-blind limit; the closure's off-diagonals are then exactly
    # zero (dF = 0), so the matrix operator has to collapse onto the scalar one component by
    # component. osc_scale stays at its default, so this also exercises that collapse.
    bath, parts, diag, y = _build(processes="all")
    _degenerate(diag)
    return bath, parts, y.reshape(-1, 1)


def _no_mixing_kwargs(parts):
    return {"particles": parts, "me": ME, "GF": GF, "sin2w": SIN2W}


def _fixed_draw(proc, y1, nsamples=8, seed=17):
    """One phase-space draw, frozen: both operators then integrate the SAME points."""
    torch.manual_seed(seed)
    p, det = proc.sample_phase_space(nsamples, y1=y1, for_training=False)
    return lambda *a, **kw: (p, det)


def _integrand(proc, y1, draw, key="integrand", flavour=None):
    proc.sample_phase_space = draw
    proc.collision_contribution(0, y1=y1, breakdown=False, for_training=False, with_kappa=True)
    out = proc.results[key]
    # the mixing twin carries all NINE component dampings, (Ns, 9, N); the scalar operator only has
    # the observed species' own rate. COMPONENTS[a] is the (a, a) diagonal, so index by flavour.
    return out if flavour is None else out[:, flavour, :]


def _assert_matches(mixing_procs, scalar_proc, y1, seed, key="integrand", flavour=None):
    draw = _fixed_draw(mixing_procs[0], y1, seed=seed)
    got = sum(_integrand(proc, y1, draw, key, flavour) for proc in mixing_procs)
    want = _integrand(scalar_proc, y1, draw, key)
    assert got.shape == want.shape
    assert float(want.abs().max()) > 0.0  # a null comparison would pass vacuously
    # the two sides differ only in summation order (3x3 matrix algebra vs a scalar product), so the
    # gap is pure roundoff; a wrong coupling shows up at O(1) -- the CC/NC swap is 370% off
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max()))


@pytest.mark.parametrize("nu", [1, 2])
def test_nu_electron_scattering_reproduces_the_scalar_operator(bath_and_y, nu):
    bath, parts, y1 = bath_and_y
    kw = _no_mixing_kwargs(parts)
    _assert_matches(
        [MixingNuElectron(idxs_in=(nu, EM_IP), idxs_out=(nu, EM_IP), closure=bath.closure, **kw)],
        NeutrinoElectronScattering(
            idxs_in=(nu, EM_IP),
            idxs_out=(nu, EM_IP),
            C_alpha=C_ALPHA[nu],
            delta=DELTA[nu],
            **kw,
        ),
        y1,
        seed=41 + nu,
    )


@pytest.mark.parametrize("nu", [1, 2])
def test_nu_annihilation_reproduces_the_scalar_operator(bath_and_y, nu):
    bath, parts, y1 = bath_and_y
    kw = _no_mixing_kwargs(parts)
    _assert_matches(
        [
            MixingNuAnnihilation(
                idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), closure=bath.closure, **kw
            )
        ],
        NeutrinoElectronAnnihilation(
            idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), delta=DELTA[nu], **kw
        ),
        y1,
        seed=51 + nu,
    )


def test_the_nu_nu_sector_reproduces_the_scalar_mode_counting(bath_and_y):
    # MixingNuSelf (S=1/2, s^2) + MixingNuPair (S=1, u^2) must sum to the no-mixing operator's
    # 8 G^2 (a_s s^2 + a_u u^2) with the per-flavour totals (4, 8) -- i.e. the self + cross +
    # flavour-changing-annihilation bookkeeping of a single merged three-flavour species.
    bath, parts, y1 = bath_and_y
    kw = _no_mixing_kwargs(parts)
    nu = 1
    _assert_matches(
        [
            MixingNuSelf(
                idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5, closure=bath.closure, **kw
            ),
            MixingNuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), closure=bath.closure, **kw),
        ],
        NeutrinoSelfInteraction(idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=3, **kw),
        y1,
        seed=61,
    )


@pytest.mark.parametrize("nu", [1, 2])
def test_the_kappa_twin_reproduces_the_scalar_relaxation_rate(bath_and_y, nu):
    """The `integrand_kappa` twin is NOT a diagnostic: its diagonal is the Patankar rate the solver
    inverts, and its off-diagonals are the D_ab the whole closure rests on. It comes from
    `kappa_components(Re K_G, Re K_L)`, a different expression from the no-mixing operator's
    `get_Lambda(with_kappa=True)` -- so the diagonal limit has to be checked separately from the
    integrand it rides along with."""
    bath, parts, y1 = bath_and_y
    kw = _no_mixing_kwargs(parts)
    a = nu - 1
    for mixing_procs, scalar, seed in (
        (
            [
                MixingNuElectron(
                    idxs_in=(nu, EM_IP), idxs_out=(nu, EM_IP), closure=bath.closure, **kw
                )
            ],
            NeutrinoElectronScattering(
                idxs_in=(nu, EM_IP),
                idxs_out=(nu, EM_IP),
                C_alpha=C_ALPHA[nu],
                delta=DELTA[nu],
                **kw,
            ),
            81 + nu,
        ),
        (
            [
                MixingNuAnnihilation(
                    idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), closure=bath.closure, **kw
                )
            ],
            NeutrinoElectronAnnihilation(
                idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), delta=DELTA[nu], **kw
            ),
            91 + nu,
        ),
        (
            [
                MixingNuSelf(
                    idxs_in=(nu, nu),
                    idxs_out=(nu, nu),
                    multiplicity=0.5,
                    closure=bath.closure,
                    **kw,
                ),
                MixingNuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), closure=bath.closure, **kw),
            ],
            NeutrinoSelfInteraction(idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=3, **kw),
            101 + nu,
        ),
    ):
        _assert_matches(mixing_procs, scalar, y1, seed=seed, key="integrand_kappa", flavour=a)


def test_the_whole_bath_step_term_collapses_onto_the_scalar_operator(bath_and_y):
    # the same statement one level up: the species' FULL process list (all four families, as the
    # bath wires them) against the matching scalar sum, on one shared draw per family
    bath, parts, y1 = bath_and_y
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
    for mixing_procs, scalar in pairs:
        draw = _fixed_draw(mixing_procs[0], y1, seed=71)
        got = got + sum(_integrand(proc, y1, draw) for proc in mixing_procs)
        want = want + _integrand(scalar, y1, draw)
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max()))
