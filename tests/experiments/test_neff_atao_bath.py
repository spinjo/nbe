"""NeffATAO: rho_nu and the ATAO terms against the scalar ones."""

import pytest
import torch

from experiments.neff import mixing as mx
from experiments.neff.adiabatic_mixing import ATAONuAnnihilation, ATAONuElectron, project
from experiments.neff.bath import (
    NeutrinoElectronAnnihilation,
    NeutrinoElectronScattering,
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


@pytest.mark.parametrize("key", ["net", "kappa"])
@pytest.mark.parametrize("process", sorted(PROCESSES))
def test_single_process_reproduces_scalar_operator(process, key):
    """Under B21 type (a) both sides also integrate the same per-row m_kin."""
    nu = 1
    bath, parts, y1 = _degenerate_bath(thermal_mass=True, **NULL_ANGLES)
    assert (parts[EM_IP].mass > parts[EM_IP].mass_vac).all()
    atao_cls, scalar_cls, idxs_in, seed = PROCESSES[process]
    idxs_out = (nu, EM_IP) if process == "scattering" else (EM_IP, EM_IP)
    kw = dict(idxs_in=idxs_in(nu), idxs_out=idxs_out, **_scalar_kwargs(parts))
    atao = atao_cls(state=bath.state, species=nu - 1, weak=mx.WEAK, **kw)
    _assert_matches([atao], [scalar_cls(g=G[nu], **kw)], y1, seed=seed + nu, key=key)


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


def test_self_potential_matrix_is_the_flavour_energy_density():
    """rho_nu = (1/pi^2) int y^3 V0 diag(f) V0^T on a dense grid, off-diagonals included: the node
    average of the projectors against an independent trapezoid of F itself."""
    bath, _, _, _ = build_atao()
    m = bath.state.energy_matrix()
    assert m.shape == (1, 3, 3)
    y = torch.linspace(0.0, 80.0, 40001, dtype=torch.float64).expand(ATAO_NS, -1)
    _, V0 = bath.frame.frame(y, self_potential=False)
    F = ((V0 * bath.state.occupancies(y).unsqueeze(-2)) @ V0.mT)[0]  # (N, 3, 3)
    dense = torch.trapezoid(y[0, :, None, None] ** 3 * F, y[0], dim=0) / torch.pi**2
    tl = dense - dense.diagonal().mean() * torch.eye(3, dtype=torch.float64)
    assert float(tl.abs().max()) > 1e-3 * float(dense.trace())  # the random states are split
    assert float((m[0] - dense).abs().max()) < 1e-7 * float(dense.trace())


def _traceless_share(bath):
    trace = bath.state.energy_matrix().diagonal(dim1=-2, dim2=-1).sum(-1)
    return float((bath.frame.rho_nu().norm(dim=(-2, -1)) / trace).max())


def test_self_potential_follows_a_re_prepared_state():
    """Re-preparing one eigenstate at the SAME condition tensor, the electron untouched, is a new
    state: the cache must not key on the condition."""
    bath, _, diag, y = build_atao()
    degenerate(diag)
    assert _traceless_share(bath) < 1e-14
    cond = diag[0].condition
    heat(diag[0], 0.4)
    diag[0].prepare(cond)
    assert _traceless_share(bath) > 1e-3
    lam, _ = bath.frame.frame(y)
    lam0, _ = bath.frame.frame(y, self_potential=False)
    assert float((lam - lam0).abs().max()) > 0.0
