"""FunctionModule.jacobian() -- the direct-runtime-VJP full per-event Jacobian helper added as a
local patch to the installed madspace package (madspace/torch.py). Reference/validation only:
the production flow trainer uses the stock runtime.call_with_grad/call_backward directly, not this
helper, so these tests skip cleanly if the venv is rebuilt without the patch.
"""

import pytest
import torch
from madspace import Flow, default_context
from madspace.torch import FunctionModule

pytestmark = pytest.mark.skipif(
    not hasattr(FunctionModule, "jacobian"),
    reason="madspace/torch.py jacobian() local patch not present (venv rebuilt without it)",
)


def _flow(prefix, D=5, perturb=False):
    ctx = default_context()
    flow = Flow(
        input_dim=D,
        condition_dim=0,
        prefix=prefix,
        bin_count=10,
        subnet_hidden_dim=16,
        subnet_layers=2,
        invert_spline=False,
    )
    flow.initialize_globals(ctx)
    fwd = FunctionModule(flow.forward_function(), context=ctx)
    if perturb:
        with torch.no_grad():
            for p in fwd.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return fwd


def test_identity_flow_jacobian_is_identity():
    torch.manual_seed(0)
    D, B = 5, 8
    fwd = _flow("jac_id_")
    u = torch.rand(B, D, dtype=torch.float64)
    (x, det), jac = fwd.jacobian(u)
    assert torch.allclose(jac, torch.eye(D, dtype=torch.float64).expand(B, D, D), atol=1e-12)
    assert torch.allclose(det, torch.ones(B, dtype=torch.float64), atol=1e-12)


def test_perturbed_flow_matches_tiled_autograd_reference():
    torch.manual_seed(1)
    D, B = 5, 6
    fwd = _flow("jac_pert_", perturb=True)
    u = torch.rand(B, D, dtype=torch.float64)

    u_rep = u.repeat_interleave(D, 0).clone().requires_grad_(True)
    x_rep, _ = fwd(u_rep)
    J_ref = torch.zeros(B, D, D, dtype=torch.float64)
    for j in range(D):
        (g,) = torch.autograd.grad(x_rep[:, j].sum(), u_rep, retain_graph=True)
        J_ref[:, j, :] = g.view(B, D, D)[:, j, :]

    (x, det), jac = fwd.jacobian(u)
    assert torch.allclose(jac, J_ref, atol=1e-10)
    # logdet-consistency: the reported det output equals det(jac), also on a perturbed flow
    assert torch.allclose(jac.det(), det, atol=1e-10)


def test_chunk_size_agrees_with_unchunked():
    torch.manual_seed(2)
    D, B = 5, 4
    fwd = _flow("jac_chunk_", perturb=True)
    u = torch.rand(B, D, dtype=torch.float64)
    _, jac_full = fwd.jacobian(u, chunk_size=None)
    for k in (1, 3, D):  # 3 exercises the ragged last chunk (D=5)
        _, jac_k = fwd.jacobian(u, chunk_size=k)
        assert torch.allclose(jac_k, jac_full, atol=1e-12)


def test_output_index_selects_the_det_output():
    torch.manual_seed(3)
    D, B = 5, 5
    fwd = _flow("jac_outidx_", perturb=True)
    u = torch.rand(B, D, dtype=torch.float64).requires_grad_(True)
    x, det = fwd(u)
    (g_det,) = torch.autograd.grad(det.sum(), u, retain_graph=True)

    (x2, det2), jac_det = fwd.jacobian(u.detach(), output_index=1)
    assert jac_det.shape == (B, 1, D)
    assert torch.allclose(jac_det.squeeze(1), g_det, atol=1e-10)
