import math

import torch
import torch.distributions as D


class Deterministic(D.Distribution):
    arg_constraints = {"value": D.constraints.nonnegative}

    def __init__(self, x0, device):
        self.value = torch.tensor(x0, device=device)
        super().__init__()

    def sample(self, sample_shape):
        return self.value.expand(sample_shape)


class LogNormal(D.TransformedDistribution):
    def __init__(self, x0, s, device):
        """
        Parameters
        ----------
        x0: float
            Mode of the distribution, must be positive.
            Note: Mean and median are different for log-normal distribution, mode is the most likely value.
        s: float
            Width of the distribution in 10-folds. s=0 means deterministic, s=1 means that 67% of the probability mass is within [x0/10, x0*10].
        device: torch.device
            Device to store the parameters on.
        """
        x0 = torch.tensor(x0, device=device)
        s = torch.tensor(s, device=device)
        base = D.Normal(x0.log(), s * math.log(10))
        transform = torch.distributions.transforms.ExpTransform()
        super().__init__(base, transform)
