import torch
from numpy.polynomial.laguerre import laggauss as _np_laggauss

_CACHE = {}


def get_nodes_weights(num: int, dtype=torch.float64, device=None):
    if num not in _CACHE:
        assert num <= 186, f"num_laggauss={num}>186 not supported"
        nodes, weights = _np_laggauss(num)
        nodes = torch.tensor(nodes)
        weights = torch.tensor(weights)
        if dtype is not None:
            nodes, weights = nodes.to(dtype=dtype), weights.to(dtype=dtype)
        if device is not None:
            nodes, weights = nodes.to(device=device), weights.to(device=device)
        assert torch.isfinite(nodes).all() and torch.isfinite(weights).all(), (
            f"Gauss-Laguerre nodes+weights are non-finite for num_laggauss={num}"
        )
        _CACHE[num] = (nodes, weights)
    nodes, weights = _CACHE[num]
    if device is not None or dtype is not None:
        nodes = nodes.to(dtype=dtype, device=device)
        weights = weights.to(dtype=dtype, device=device)
    return nodes, weights
