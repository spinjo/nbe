"""NeffATAO: process wiring, frame meters, rho_nu, and the ATAO terms against the scalar ones."""

import pytest
import torch

from experiments.neff import mixing as mx
from experiments.neff.adiabatic_mixing import ATAONuAnnihilation, ATAONuElectron, project
from experiments.neff.bath import (
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
    NeutrinoSelfInteraction,
)
from tests.experiments.conftest import (
    ATAO_NS,
    GF,
    ME,
    NULL_ANGLES,
    build_atao,
    degenerate,
    heat,
    random_frames,
)

EM_IP = 0
# at V = 1 species nu is flavour nu - 1 alone, so these A/Bs are exact at a flavour-dependent vertex
G = {nu: mx.WEAK.bilinears((nu - 1,)) for nu in (1, 2, 3)}


def test_every_eigenstate_gets_own_process_list():
    bath, _, _, _ = build_atao(processes="all")
    for i, ip in enumerate(bath.nu_ips):
        procs = bath.process_list_by_particle[ip]
        assert len(procs) == 4  # self, pair, e-scattering, annihilation
        assert all(p.idxs_in[0] == ip for p in procs)
        assert all(p.species == i for p in procs)
    assert len(bath.process_list) == 4 * mx.N_FLAVOURS


def test_flavour_matrix_frame_independent_only_when_degenerate():
    bath, _, diag, y = build_atao()
    degenerate(diag)
    R = bath.state.density(y)
    f = bath.state.occupancies(y)
    assert torch.allclose(R, torch.diag_embed(f), atol=1e-14)
    heat(diag[0], 0.5)
    R = bath.state.density(y)
    off = R - torch.diag_embed(R.diagonal(dim1=-2, dim2=-1))
    assert float(off.abs().max()) > 0.0


def test_flavour_energy_densities_partition_eigenstates():
    bath, _, diag, y = build_atao()
    ys, order = y.reshape(-1).sort()
    f = bath.state.occupancies(y.reshape(-1))[order]
    total = float(torch.trapezoid(ys**3 * f.sum(dim=-1), ys))
    out = bath.atao_diagnostics(y)
    rho = [out[f"rho_nu_{a}"] for a in mx.FLAVOURS]
    assert sum(rho) == pytest.approx(total, rel=1e-12)
    degenerate(diag)
    out = bath.atao_diagnostics(y)
    assert out["rho_nu_e"] == pytest.approx(out["rho_nu_mu"], rel=1e-12)
    assert out["rho_nu_e"] == pytest.approx(out["rho_nu_tau"], rel=1e-12)


def test_diagnostics_report_both_atao_conditions():
    bath, parts, _, y = build_atao()
    out = bath.atao_diagnostics(y)
    assert set(out) == {
        "gap_over_H",
        "atao_risk",
        "rho_nu_e",
        "rho_nu_mu",
        "rho_nu_tau",
        "transfer_ee",
    }
    assert out["gap_over_H"] > 30.0
    assert out["atao_risk"] >= 0.0
    assert all(v == v for v in out.values())
    # frame_rate_over_gap differences against the previous call, so it appears one step in
    for p in parts:
        p.set_logx(-1.5)
        p.prepare(torch.zeros(ATAO_NS, 0))
    out = bath.atao_diagnostics(y)
    assert 0.0 <= out["frame_rate_over_gap"] < 1e-2


def test_risk_meter_needs_split_occupations():
    """Both dropped terms commute with a degenerate rho."""
    bath, _, diag, y = build_atao(logx=-6.0)  # deep enough that min omega/H is tiny
    degenerate(diag)
    out = bath.atao_diagnostics(y)
    assert out["gap_over_H"] < 30.0 and out["atao_risk"] == 0.0

    heat(diag[0], 0.5)
    assert bath.atao_diagnostics(y)["atao_risk"] < 1e-2

    hubble = bath.get_hubble
    bath.get_hubble = lambda *a, **k: hubble(*a, **k) * 1e12  # no pair adiabatic anywhere
    assert bath.atao_diagnostics(y)["atao_risk"] > 1e-2


def _degenerate_bath(thermal_mass=False, **angles):
    """Degenerate occupations make F = f*1 frame-independent, whatever the angles."""
    bath, parts, diag, y = build_atao(processes="all", thermal_mass=thermal_mass, **angles)
    degenerate(diag)
    return bath, parts, y.reshape(-1, 1)


def _scalar_kwargs(parts):
    return {"particles": parts, "me": ME, "GF": GF}


def _fixed_draw(proc, y1, nsamples=8, seed=17):
    """One frozen phase-space draw, so both operators integrate the same points."""
    torch.manual_seed(seed)
    p, det = proc.sample_phase_space(nsamples, y1=y1)
    return lambda *a, **kw: (p, det)


def _integrand(proc, y1, draw, key="net"):
    proc.sample_phase_space = draw
    return proc.collision_contribution(0, y1=y1)[key]


def _assert_matches(atao_procs, scalar_procs, y1, seed, key="net"):
    draw = _fixed_draw(atao_procs[0], y1, seed=seed)
    got = sum(_integrand(proc, y1, draw, key) for proc in atao_procs)
    want = sum(_integrand(proc, y1, draw, key) for proc in scalar_procs)
    assert got.shape == want.shape
    assert float(want.abs().max()) > 0.0  # a null comparison would pass vacuously
    # the sides differ only in summation order, while a wrong coupling would show up at O(1)
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-14 * float(want.abs().max()))


PROCESSES = {
    "scattering": (ATAONuElectron, NeutrinoElectronScattering, lambda nu: (nu, EM_IP), 41),
    "annihilation": (ATAONuAnnihilation, NeutrinoElectronAnnihilation, lambda nu: (nu, nu), 51),
}


@pytest.mark.parametrize("thermal_mass", [False, True])
@pytest.mark.parametrize("key", ["net", "kappa"])
@pytest.mark.parametrize("nu", [1, 2])
@pytest.mark.parametrize("process", sorted(PROCESSES))
def test_single_process_reproduces_scalar_operator(process, nu, key, thermal_mass):
    """Under B21 type (a) both sides also integrate the same per-row m_kin."""
    bath, parts, y1 = _degenerate_bath(thermal_mass, **NULL_ANGLES)
    if thermal_mass:
        assert (parts[EM_IP].mass > parts[EM_IP].mass_vac).all()
    atao_cls, scalar_cls, idxs_in, seed = PROCESSES[process]
    idxs_out = (nu, EM_IP) if process == "scattering" else (EM_IP, EM_IP)
    kw = dict(idxs_in=idxs_in(nu), idxs_out=idxs_out, **_scalar_kwargs(parts))
    atao = atao_cls(state=bath.state, species=nu - 1, weak=mx.WEAK, **kw)
    _assert_matches([atao], [scalar_cls(g=G[nu], **kw)], y1, seed=seed + nu, key=key)


@pytest.mark.parametrize("key", ["net", "kappa"])
def test_bath_step_term_collapses_onto_scalar_operator(key):
    """Checked per family, so a cross-family cancellation cannot hide a defect."""
    bath, parts, y1 = _degenerate_bath(**NULL_ANGLES)
    kw = _scalar_kwargs(parts)
    nu = 1
    scalars = [
        NeutrinoSelfInteraction(idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=3, **kw),
        NeutrinoElectronScattering(idxs_in=(nu, EM_IP), idxs_out=(nu, EM_IP), g=G[nu], **kw),
        NeutrinoElectronAnnihilation(idxs_in=(nu, nu), idxs_out=(EM_IP, EM_IP), g=G[nu], **kw),
    ]
    # [self, pair, electron, annihilation]: self + pair reproduce the merged three-flavour count
    procs = bath.process_list_by_particle[nu]
    families = [(procs[:2], scalars[0]), ([procs[2]], scalars[1]), ([procs[3]], scalars[2])]
    for atao_procs, scalar in families:
        _assert_matches(atao_procs, [scalar], y1, seed=71, key=key)


def test_eigenstates_sum_to_scalar_total_at_physical_angles():
    """Tr is frame-independent, so sum_i (V^T C V)_ii is the per-flavour no-mixing total."""
    bath, parts, y1 = _degenerate_bath()
    kw = _scalar_kwargs(parts)
    scalars = [
        NeutrinoElectronScattering(idxs_in=(1, EM_IP), idxs_out=(1, EM_IP), g=G[a], **kw)
        for a in (1, 2, 3)
    ]
    procs = [
        p
        for nu in (1, 2, 3)
        for p in bath.process_list_by_particle[nu]
        if p.species == nu - 1 and isinstance(p, ATAONuElectron)
    ]
    _assert_matches(procs, scalars, y1, seed=131)


def _rotated_diag(m, V):
    return (V.mH @ m @ V).diagonal(dim1=-2, dim2=-1)


def _random_states(B, seeds, gen):
    states = []
    for s in seeds:
        q = random_frames(B, seed=s)
        f = torch.rand(B, 3, generator=gen, dtype=torch.float64)
        states.append(q @ torch.diag_embed(f) @ q.mT)
    return states


def test_gain_and_loss_rates_non_negative_on_physical_states():
    """K_G, K_L are PSD on a PSD state, which is what makes kappa a Patankar rate."""
    gen = torch.Generator().manual_seed(7)
    B = 8
    Fs = _random_states(B, (11, 12, 13), gen)
    pref = torch.rand(B, generator=gen, dtype=torch.float64) + 0.5
    for kernels in (mx.kernels_nu_self, mx.kernels_nu_pair):
        k_g, k_l = kernels(*Fs, pref)
        for V in (torch.eye(3).expand(B, 3, 3).double(), random_frames(B, seed=21)):
            for i in range(3):
                assert float(project(k_g, V[..., i]).min()) >= -1e-14
                assert float(project(k_l, V[..., i]).min()) >= -1e-14


def test_kappa_is_derivative_of_damped_rate():
    """C_i = (1 - f_i) Ghat_i - f_i Lhat_i, which is what makes the eigenbasis march non-stiff."""
    B = 5
    V = random_frames(B, seed=31)
    gen = torch.Generator().manual_seed(5)
    legs = _random_states(B, (41, 42, 43), gen)
    pref = torch.rand(B, generator=gen, dtype=torch.float64) + 0.5
    k_g, k_l = mx.kernels_nu_self(*legs, pref)
    kappa = _rotated_diag(k_g + k_l, V)

    f1 = torch.rand(B, 3, generator=gen, dtype=torch.float64)

    def rate(f):
        R1 = V @ torch.diag_embed(f) @ V.mT
        gain, loss = mx.collision_gain_loss(k_g, k_l, R1)
        return _rotated_diag(gain - loss, V)

    jac = torch.autograd.functional.jacobian(rate, f1)  # (B, 3, B, 3)
    own = torch.stack([torch.stack([jac[b, i, b, i] for i in range(3)]) for b in range(B)])
    assert torch.allclose(-own, kappa, rtol=1e-10)


def test_project_is_rotated_diagonal_entry():
    """The second case is the broadcast the terms pass: one frame per row, the full inner grid."""
    cases = [
        (torch.randn(6, 3, 3, dtype=torch.float64), random_frames(6, seed=9)),
        (torch.randn(6, 5, 3, 3, dtype=torch.float64), random_frames(6, seed=10).unsqueeze(1)),
    ]
    for m, V in cases:
        want = _rotated_diag(m, V.expand(m.shape))
        for i in range(3):
            got = project(m, V[..., i])
            assert got.shape == m.shape[:-2]
            assert torch.allclose(got, want[..., i], rtol=1e-12)


def test_observed_leg_momentum_is_outer_draw():
    """The observed leg's frame is read at y1, legal only because p1 is pinned and broadcast."""
    bath, _, y1 = _degenerate_bath()
    for proc in bath.process_list_by_particle[1]:
        torch.manual_seed(23)
        p, det = proc.sample_phase_space(64, y1=y1)
        ys0 = proc._leg_momenta(p)[0]
        live = det.abs() > 0.0
        assert bool(live.any())
        assert float((ys0 - y1)[live].abs().max()) == 0.0
