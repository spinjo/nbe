import torch
import torch.distributions as D


class Deterministic(D.Distribution):
    def __init__(self, x0, device):
        super().__init__()
        self.value = torch.tensor(x0, device=device)

    def sample(self, sample_shape):
        return self.value.expand(sample_shape)


class LogNormal(D.LogNormal):
    def __init__(self, x0, s, device, n_sigma=3):
        """
        Parameters
        ----------
        x0: float
            Mode of the distribution, must be positive.
            Note: Mean and median are different for log-normal distribution, mode is the most likely value.
        s: float
            Width of the distribution, must be non-negative. s=0 means deterministic.
        device: torch.device
            Device to store the parameters on.
        n_sigma: float
            Number of standard deviations to consider for the width. Defaults to 3.
        """
        x0 = torch.tensor(x0, device=device)
        s = torch.tensor(s, device=device)
        std = torch.log(1 + s / n_sigma)
        mean = torch.log(x0) + std**2
        super().__init__(mean, std)
