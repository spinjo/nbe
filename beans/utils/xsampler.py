import torch
import torch.distributions as D


class Deterministic(D.Distribution):
    def __init__(self, x0, device):
        super().__init__()
        self.value = torch.tensor(x0, device=device)

    def sample(self, sample_shape):
        return self.value.expand(sample_shape)


class LogNormal(D.LogNormal):
    def __init__(self, x0, s, device):
        x0 = torch.tensor(x0, device=device)
        s = torch.tensor(s, device=device)
        std = torch.log(1 + s)
        mean = torch.log(x0) + std**2
        super().__init__(mean, std)
