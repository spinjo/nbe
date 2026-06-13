"""The EquilibriumParticle as a trainable model: with the y-shape pinned to the equilibrium form,
only (T, mu) are free, so fitting y^2*f to a target recovers its temperature and chemical potential
to ~machine precision -- much easier than the LearnedParticle's shape fit. This checks the
learn_temperature / learn_chemical_potential path end to end (it is not wired as a detbal default)."""

import pytest
import torch

from beans.mlp import MLP
from beans.particle import EquilibriumParticle


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _net(out_channels):
    # bias-only MLP head (in_channels=0): rho-independent, learnable (T, mu) corrections
    return MLP(
        in_channels=0,
        out_channels=out_channels,
        hidden_channels=16,
        hidden_layers=2,
        activation="tanh",
    )


def _fit_T_mu(is_boson, mass, T_true, mu_true, dofs=2, steps=1500, lr=5e-2):
    """Train an EquilibriumParticle's (T, mu) to match a fixed target's y^2*f; return (T, mu, loss)."""
    rho = torch.zeros(1, 0)  # one control point, no rho features
    # target: a frozen equilibrium distribution at the known (T_true, mu_true)
    target = EquilibriumParticle(
        mass=mass, is_boson=is_boson, temperature=T_true, chem_pot=mu_true, dofs=dofs, num_laggauss=16
    )
    target.prepare(rho)
    y = torch.linspace(1e-3, 18.0, 600).unsqueeze(0)  # (1, G)
    with torch.no_grad():
        y2f_target = y**2 * target.get_f(y)

    # model: base T=1, mu=0, with learnable (T, mu) corrections from the net
    torch.manual_seed(0)
    model = EquilibriumParticle(
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        chem_pot=0.0,
        dofs=dofs,
        learn_chemical_potential=True,
        net=_net,
        num_laggauss=16,
    )
    opt = torch.optim.Adam(model.net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        model.prepare(rho)  # rebuilds (T, mu) from the live net params, on the graph
        loss = ((y**2 * model.get_f(y) - y2f_target) ** 2).mean()
        loss.backward()
        opt.step()
    model.prepare(rho)
    return model.get_temperature().item(), model.get_chemical_potential().item(), loss.item()


@pytest.mark.parametrize(
    "is_boson,mass,T_true,mu_true",
    [
        (False, 1.0, 1.4, -0.3),  # massive fermion
        (False, 0.0, 1.2, 0.5),  # massless fermion (mu>0 allowed)
        (True, 2.0, 0.9, -0.4),  # massive boson (mu<=0: no condensate, convergent series)
    ],
)
def test_equilibrium_particle_recovers_T_and_mu(is_boson, mass, T_true, mu_true):
    T_hat, mu_hat, loss = _fit_T_mu(is_boson, mass, T_true, mu_true)
    assert loss < 1e-8  # the equilibrium target is exactly representable -> loss collapses
    assert T_hat == pytest.approx(T_true, abs=1e-3)
    assert mu_hat == pytest.approx(mu_true, abs=1e-3)


def test_boson_chem_pot_above_zero_is_rejected():
    """mu>0 makes the Bose moment series diverge; the EquilibriumParticle guards against it."""
    with pytest.raises(AssertionError):
        EquilibriumParticle(mass=1.0, is_boson=True, temperature=1.0, chem_pot=0.5, dofs=1)
