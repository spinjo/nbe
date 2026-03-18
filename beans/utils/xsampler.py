import torch.distributions as D
import torch.distributions.transforms as T


class LogNormal(D.LogNormal):
    def __init__(self, sigma=1, exact_mean=False):
        super().__init__(-(sigma**2) / 2, sigma) if exact_mean else super().__init__(0, sigma)


class Gamma(D.Gamma):
    def __init__(self, k=4, exact_mean=True):
        lam = k if exact_mean else k - 1
        super().__init__(k, lam)


class Weibull(D.Weibull):
    def __init__(self, d=2.2589):
        c = d + 1
        lam = (c / (c - 1)) ** (1 / c)
        super().__init__(lam, c)


class BetaPrime(D.TransformedDistribution):
    def __init__(self, a=2):
        base = D.Beta(a, a)
        transforms = [T.SigmoidTransform().inv, T.ExpTransform()]
        super().__init__(base, transforms)


class LogLaplace(D.TransformedDistribution):
    def __init__(self, b=1):
        base = D.Laplace(loc=0, scale=b)
        transforms = [T.ExpTransform()]
        super().__init__(base, transforms)


class LogCauchy(D.TransformedDistribution):
    def __init__(self, s=1):
        base = D.Cauchy(0, s)
        transforms = [T.ExpTransform()]
        super().__init__(base, transforms)


class LogStudentT(D.TransformedDistribution):
    def __init__(self, nu=3, s=0.5):
        base = D.StudentT(df=nu, loc=0, scale=s)
        transforms = [T.ExpTransform()]
        super().__init__(base, transforms)
