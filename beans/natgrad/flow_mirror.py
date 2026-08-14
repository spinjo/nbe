"""Plain-torch mirror of a madspace `Flow`'s INVERSE pass (u, log|du/dv| from v).

Exists for one reason: per-sample parameter scores. madspace's runtime sums global gradients over
the whole batch, so the only way to isolate row i there is one `call_backward` per row -- O(n^2)
row-equivalent work, the entire natgrad cost. The same graph written in torch composes with
`torch.func.vmap`, giving all n per-sample scores in ONE batched sweep.

Mirrors `Flow::build_transform` (madspace src/phasespace/flow.cpp) for `invert_spline=False` +
inverse direction, which is what `CollisionTerm._init_madnis` builds. `check_against` re-validates
against the live madspace function at build time, so a madspace change fails loudly instead of
silently biasing the natural gradient.
"""

from __future__ import annotations

import math

import torch

MIN_BIN_SIZE = 1e-3  # madspace/include/madspace/constants.hpp
MIN_DERIVATIVE = 1e-3
_SOFTPLUS_SCALE = math.log(2.0) + MIN_DERIVATIVE
_LEAKY_SLOPE = 0.01  # kernel_leaky_relu


def _own_madspace(outputs, device):
    """Torch-owned copies of madspace's pool-backed outputs.

    Releasing the last python reference to a madspace output frees its storage host-side at once,
    with no ordering against copies torch has merely ENQUEUED. Taking `outputs` as an argument is
    what holds them across the drain, so the caller cannot get the order wrong; it may drop them
    once this returns. The clone is unconditional: on CPU the next madspace call still recycles the
    pool out from under the view. bath._madspace_call carries the same rule for the chunked sites.
    """
    owned = [t.clone() for t in outputs]
    if device.type == "cuda":
        # a current-stream sync would cover the clones on their own; device-wide is the
        # conservative match to _madspace_call, and free at the rate this helper is called
        torch.cuda.synchronize(device)
    return owned


def _coupling_blocks(input_dim):
    """(indices1, indices2) per coupling block: block b splits the dims by bit b of their index,
    with block_count = the number of halvings of input_dim-1 (Flow's ctor)."""
    n_blocks, d = 0, input_dim - 1
    while d > 0:
        n_blocks += 1
        d //= 2
    return [
        (
            [i for i in range(input_dim) if (i >> b) & 1],
            [i for i in range(input_dim) if not ((i >> b) & 1)],
        )
        for b in range(n_blocks)
    ]


class FlowMirror:
    """Torch mirror of `Flow(input_dim, bin_count, subnet_layers, prefix, invert_spline=False)`.

    `inverse(params, v, cond)` takes the flow's `global_params` dict (the SAME tensors madspace
    holds, so no sync is needed), v (..., D) and the per-row condition (..., condition_dim), and
    returns (u, log_det) with log_det = log|du/dv|. Leading dims are free: (n, D) batched or (D,)
    under vmap.
    """

    def __init__(
        self, input_dim, bin_count, subnet_layers, prefix, invert_spline=False, condition_dim=0
    ):
        if invert_spline:
            raise NotImplementedError("FlowMirror covers invert_spline=False flows only")
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.bin_count = bin_count
        self.layers = subnet_layers
        # madspace names its globals "<prefix>.subnet1a.layer1.weight"; FunctionModule keys replace "." with ":"
        self.prefix = f"{prefix.replace('.', ':')}:" if prefix else ""
        self.blocks = _coupling_blocks(input_dim)

    def _subnet(self, params, name, x):
        # MLP: leaky_relu on every layer but the last; weights are stored with a leading batch dim of 1
        for i in range(1, self.layers):
            w = params[f"{name}:layer{i}:weight"][0]
            b = params[f"{name}:layer{i}:bias"][0]
            x = torch.nn.functional.leaky_relu(x @ w.T + b, _LEAKY_SLOPE)
        w = params[f"{name}:layer{self.layers}:weight"][0]
        b = params[f"{name}:layer{self.layers}:bias"][0]
        return x @ w.T + b

    def _spline(self, x, subnet_out):
        """Rational-quadratic spline INVERSE on x (..., n) with this half's subnet output.
        Returns (out, log_det) with log_det summed over the n dims."""
        n_bins = self.bin_count
        # rqs_reshape's factor_dim makes the DIM index the fast axis of the subnet output --
        # reshaping as (n_dims, 3*bins+1) instead silently scrambles the bins across dimensions.
        r = subnet_out.reshape(*x.shape[:-1], 3 * n_bins + 1, x.shape[-1]).transpose(-1, -2)
        widths = torch.softmax(r[..., :n_bins], -1)
        heights = torch.softmax(r[..., n_bins : 2 * n_bins], -1)
        derivatives = r[..., 2 * n_bins :]

        bin_factor = 1.0 - MIN_BIN_SIZE * n_bins
        s_in = MIN_BIN_SIZE + bin_factor * heights  # the inverse map reads v in HEIGHT space
        s_out = MIN_BIN_SIZE + bin_factor * widths
        cum_in = s_in.cumsum(-1) - s_in  # exclusive cumulative bin edges
        cum_out = s_out.cumsum(-1) - s_out
        x01 = x.clamp(0.0, 1.0)
        # last bin whose left edge is <= x01 (kernel_rqs_find_bin's loop); n_bins is ~10, so the
        # count form is cheaper than a searchsorted and stays vmap/CUDA-safe
        idx = (x01.unsqueeze(-1) >= cum_in).sum(-1, keepdim=True).clamp(min=1) - 1

        def pick(t, i=idx):
            return t.gather(-1, i).squeeze(-1)

        height, width = pick(s_in), pick(s_out)
        cumheight, cumwidth = pick(cum_in), pick(cum_out)
        der_lo, der_hi = pick(derivatives), pick(derivatives, idx + 1)
        # F.softplus (same log1p(exp) below threshold 20, linear above) keeps backward finite for
        # blown logits: a where(z>20, z, log1p(z.exp())) form has a 0*inf NaN grad past z~709
        d_lo = (torch.nn.functional.softplus(der_lo) + MIN_DERIVATIVE) / _SOFTPLUS_SCALE
        d_hi = (torch.nn.functional.softplus(der_hi) + MIN_DERIVATIVE) / _SOFTPLUS_SCALE

        tiny = torch.finfo(x.dtype).tiny
        delta = height / width
        two_delta = 2.0 * delta
        diff = x01 - cumheight
        d_sum = d_lo + d_hi - two_delta
        tmp = diff * d_sum
        a = tmp + height * (delta - d_lo)
        b = height * d_lo - tmp
        c = delta * diff
        # b + root is the non-cancelling branch of the quadratic (a can be either sign -- measured
        # negative in ~51% of in-range evaluations -- so |root| < |b| is possible and the b - root
        # branch would cancel). The clamps catch fp underflow: a negative discriminant gives NaN, a
        # zero one a ~1/sqrt(tiny) backward.
        root = (b * b + 4.0 * a * c).clamp_min(tiny).sqrt()
        theta = 2.0 * c / (b + root).clamp_min(tiny)
        one_minus = 1.0 - theta
        theta_omt = theta * one_minus
        denom = delta + d_sum * theta_omt
        der_num = (
            delta
            * delta
            * (d_hi * theta * theta + two_delta * theta_omt + d_lo * one_minus * one_minus)
        )
        clamped = (x < 0.0) | (x > 1.0)  # outside the unit interval the spline is the identity
        out = torch.where(clamped, x, cumwidth + theta * width)
        # denom and der_num are strictly positive for a monotone RQS (delta > 0, d_lo/d_hi >=
        # MIN_DERIVATIVE, theta in [0,1]); the floor only keeps log finite on the clamped rows,
        # whose unused branch would otherwise backward a 0*inf NaN
        log_det = torch.where(
            clamped,
            torch.zeros_like(denom),
            2.0 * denom.clamp_min(tiny).log() - der_num.clamp_min(tiny).log(),
        )
        return out, log_det.sum(-1)

    def inverse(self, params, v, cond=None):
        if (cond is not None) != bool(self.condition_dim):
            raise ValueError(
                f"FlowMirror(condition_dim={self.condition_dim}) called with "
                f"cond={'a tensor' if cond is not None else None}"
            )
        x = v
        positions = list(range(self.input_dim))  # dim -> its column in x (Flow's dim_positions)
        log_det = None

        def subnet_in(half):
            # madspace conditions each subnet on cat({other half, condition}) (flow.cpp build_block)
            return half if cond is None else torch.cat([half, cond], -1)

        for block_index, (idxs1, idxs2) in reversed(list(enumerate(self.blocks))):
            name1 = f"{self.prefix}subnet{block_index + 1}a"
            name2 = f"{self.prefix}subnet{block_index + 1}b"
            half1 = x[..., [positions[i] for i in idxs1]]
            half2 = x[..., [positions[i] for i in idxs2]]
            # inverse order: half1 conditioned on the old half2, then half2 on the NEW half1
            half1, ld1 = self._spline(half1, self._subnet(params, name1, subnet_in(half2)))
            half2, ld2 = self._spline(half2, self._subnet(params, name2, subnet_in(half1)))
            log_det = ld1 + ld2 if log_det is None else log_det + ld1 + ld2
            x = torch.cat([half1, half2], -1)
            for pos, i in enumerate([*idxs1, *idxs2]):
                positions[i] = pos
        return x[..., positions], log_det

    @torch.no_grad()
    def check_against(self, module, n=8, tol=1e-8):
        """Validate the mirror against the live madspace function (build-time guard against a
        madspace change silently biasing the scores). `module` is the inverse FunctionModule.

        Runs on RANDOMIZED parameters: a fresh madspace flow zero-inits its output layers, i.e. is
        an exact identity map, which any drifted mirror reproduces trivially. The shared tensors
        are perturbed for the check and restored after."""
        params = dict(module.global_params)
        ref = next(iter(params.values()))
        # seeded local generator: deterministic check, and the global RNG stream stays untouched
        gen = torch.Generator(device=ref.device).manual_seed(0)
        kw = dict(dtype=ref.dtype, device=ref.device, generator=gen)
        saved = {k: t.clone() for k, t in params.items()}
        try:
            for t in params.values():  # madspace reads these same tensors at call time
                t.copy_(torch.randn(t.shape, **kw) * 0.3)
            u01 = torch.rand(n, self.input_dim, **kw)
            # rows outside [0, 1] too: there the spline is the identity, a branch rand never hits
            v = torch.cat([u01, u01[:2] - 1.0, u01[:2] + 1.0])
            n_rows = v.shape[0]
            args = (
                ()
                if not self.condition_dim
                else (2 * torch.rand(n_rows, self.condition_dim, **kw) - 1,)
            )
            # _own_madspace's device-wide sync doubles as the drain that lets the finally-restore
            # below rewrite the parameter tensors madspace has just read
            u_ref, det_ref = _own_madspace(module(v, *args), ref.device)
            u, log_det = self.inverse(params, v, *args)
        finally:
            for k, t in params.items():
                t.copy_(saved[k])
        du = float((u - u_ref).abs().max())
        dld = float((log_det - det_ref.log()).abs().max())
        if not (du < tol and dld < tol):
            raise RuntimeError(
                f"FlowMirror disagrees with madspace (max |du|={du:.3e}, |dlogdet|={dld:.3e}): the "
                "madspace Flow graph changed -- update beans/natgrad/flow_mirror.py to match"
            )
