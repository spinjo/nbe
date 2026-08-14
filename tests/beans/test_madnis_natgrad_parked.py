"""Rot guard for parked/madnis_natgrad.py's FlowMirror -- the plain-torch mirror of a madspace
Flow's inverse pass. Nothing in the production path imports it; this is what keeps it usable if the
natural-gradient flow trainer is ever brought back.

Two contracts. (1) VALUES must match madspace exactly -- that is what makes the mirror a legitimate
stand-in, and `check_against` enforces it at every flow build. (2) GRADIENTS are pinned against
madspace only at input_dim=2: madspace 0.1.2's multi-threaded CPU backward drops grad contributions
at locals with several consumers (MADNIS_NATGRAD_PLAN.md section 7.3; the CUDA and single-threaded
CPU backwards are correct), which corrupts the D>=3 inverse direction here. D=2 escapes only
because its schedule happens to order the contributions safely, so this pin is a convenient
reference, not a madspace correctness statement; the mirror's gradients are trusted because torch
autograd differentiates the value-exact graph (FD-verified, and the CUDA backward independently
agrees at D=2..14).
"""

import os
import pathlib
import subprocess
import sys

import pytest
import torch
from madspace import Flow, default_context
from madspace.torch import FunctionModule

from parked.madnis_natgrad import FlowMirror

_PREFIX = iter(f"tm{i}_" for i in range(1000))  # a Context rejects two Flows sharing a prefix


def _flow(input_dim, bin_count=10, hidden=16, layers=3, scale=0.3, condition_dim=0):
    torch.set_default_dtype(torch.float64)
    prefix = next(_PREFIX)
    ctx = default_context()
    flow = Flow(
        input_dim=input_dim,
        condition_dim=condition_dim,
        prefix=prefix,
        bin_count=bin_count,
        subnet_hidden_dim=hidden,
        subnet_layers=layers,
        invert_spline=False,
    )
    flow.initialize_globals(ctx)
    module = FunctionModule(flow.inverse_function(), context=ctx)
    with torch.no_grad():  # the last layer inits to zero (identity flow) and would hide any bug
        for t in module.global_params.values():
            t.copy_(torch.randn(t.shape) * scale)
    mirror = FlowMirror(input_dim, bin_count, layers, prefix=prefix, condition_dim=condition_dim)
    return module, mirror


@pytest.mark.parametrize(
    "input_dim,bin_count,layers,condition_dim",
    [
        (2, 3, 2, 0),
        (4, 10, 3, 0),
        (8, 10, 3, 0),
        (11, 6, 2, 0),
        (14, 10, 3, 0),
        (2, 3, 2, 1),  # conditional: one column (the production y1 flow) ...
        (4, 10, 3, 1),  # the production 2->2 dim (gauge-fixed: D=4, 2 coupling blocks)
        (5, 10, 3, 1),
        (7, 10, 3, 1),  # the production 2->3 dim (gauge-fixed: D=7)
        (8, 10, 3, 3),  # ... and several (y1 + a multi-column condition)
    ],
)
def test_mirror_matches_madspace_values(input_dim, bin_count, layers, condition_dim):
    module, mirror = _flow(
        input_dim, bin_count=bin_count, layers=layers, condition_dim=condition_dim
    )
    torch.manual_seed(0)
    v = torch.rand(7, input_dim)
    args = () if not condition_dim else (2 * torch.rand(7, condition_dim) - 1,)
    with torch.no_grad():
        u_ref, det_ref = module(v, *args)
        u, log_det = mirror.inverse(dict(module.global_params), v, *args)
    torch.testing.assert_close(u, u_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(log_det, det_ref.log(), rtol=1e-11, atol=1e-11)


def test_mirror_matches_madspace_outside_the_unit_interval():
    """The spline's identity branch (v < 0 or v > 1) is a separate code path in both graphs, and
    `torch.rand` alone never reaches it -- `check_against` therefore feeds out-of-range rows too."""
    module, mirror = _flow(4, bin_count=5, layers=2)
    v = torch.tensor(
        [
            [-0.5, 0.2, 1.5, 0.9],
            [1.2, -1e-9, 0.5, 1.0],
            [0.0, 1.0, 0.3, -2.0],
        ]
    )
    with torch.no_grad():
        u_ref, det_ref = module(v)
        u, log_det = mirror.inverse(dict(module.global_params), v)
    torch.testing.assert_close(u, u_ref, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(log_det, det_ref.log(), rtol=1e-11, atol=1e-11)
    mirror.check_against(module)  # the build-time guard covers the same branch


@pytest.mark.parametrize("condition_dim", [0, 2])
def test_mirror_gradients_match_madspace_single_block(condition_dim):
    """input_dim=2: the one case where madspace's CPU backward is (schedule-luckily) correct."""
    module, mirror = _flow(2, bin_count=4, hidden=8, layers=2, condition_dim=condition_dim)
    torch.manual_seed(1)
    v = torch.rand(5, 2)
    args = () if not condition_dim else (2 * torch.rand(5, condition_dim) - 1,)
    params = dict(module.global_params)
    names = list(params)

    for p in module.parameters():
        p.grad = None
    u_ref, det_ref = module(v, *args)
    (u_ref.sum() + det_ref.log().sum()).backward()
    u, log_det = mirror.inverse(params, v, *args)
    grads = torch.autograd.grad(u.sum() + log_det.sum(), [params[n] for n in names])
    for n, g in zip(names, grads, strict=True):
        torch.testing.assert_close(g, params[n].grad, rtol=1e-9, atol=1e-9, msg=f"{n} gradient")


def test_mirror_check_against_raises_on_madspace_drift():
    module, mirror = _flow(4, bin_count=5, layers=2)
    mirror.check_against(module)  # the build-time guard passes on a matching mirror

    class _Drifted(FlowMirror):  # stands in for a madspace change the mirror has not tracked
        def _subnet(self, params, name, x):
            return super()._subnet(params, name, x) + 0.1

    drifted = _Drifted(4, mirror.bin_count, mirror.layers, prefix="")
    drifted.prefix = mirror.prefix
    with pytest.raises(RuntimeError, match="disagrees with madspace"):
        drifted.check_against(module)


_CUDA_CHECK_SCRIPT = """
import torch
from madspace import Flow, default_cuda_context
from madspace.torch import FunctionModule
from parked.madnis_natgrad import FlowMirror

torch.set_default_dtype(torch.float64)
torch.set_default_device(torch.device("cuda"))
ctx = default_cuda_context()
flow = Flow(input_dim=4, condition_dim=2, prefix="cudacheck_", bin_count=10,
            subnet_hidden_dim=32, subnet_layers=3, invert_spline=False)
flow.initialize_globals(ctx)
FlowMirror(4, 10, 3, prefix="cudacheck_", condition_dim=2).check_against(
    FunctionModule(flow.inverse_function(), context=ctx)
)
print("CHECK_AGAINST_OK")
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the free/clone race is CUDA-only")
def test_mirror_check_against_survives_on_cuda():
    """The build-time guard must hold its madspace outputs until the copies of them have landed
    (_own_madspace); releasing them first reads freed storage. Out of process on purpose: that
    error is an illegal access, which poisons the CUDA context for the whole process, so in-process
    it would abort the pytest session rather than fail one test."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_LAUNCH_BLOCKING"}
    root = str(pathlib.Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    r = subprocess.run(
        [sys.executable, "-c", _CUDA_CHECK_SCRIPT], capture_output=True, text=True, env=env
    )
    # the marker, NOT returncode: madspace's Context frees its CUDA globals in a static destructor,
    # so every process that built a flow aborts at interpreter shutdown having already succeeded
    assert "CHECK_AGAINST_OK" in r.stdout, r.stderr[-2000:]


def test_mirror_rejects_inverted_spline():
    with pytest.raises(NotImplementedError):
        FlowMirror(4, 10, 3, prefix="x_", invert_spline=True)


def test_mirror_rejects_condition_mismatch():
    """A missing (or unexpected) condition would silently evaluate a DIFFERENT density."""
    _, cond_mirror = _flow(4, bin_count=5, layers=2, condition_dim=2)
    _, plain_mirror = _flow(4, bin_count=5, layers=2)
    v = torch.rand(3, 4)
    with pytest.raises(ValueError, match="condition_dim=2"):
        cond_mirror.inverse({}, v)
    with pytest.raises(ValueError, match="condition_dim=0"):
        plain_mirror.inverse({}, v, torch.rand(3, 2))
