"""Deep-coupling shape-freeze (fit_equilibrium): hold the shape, move only (T, mu), and drop the
now-detailed-balance flux from the EM sink -- all gated on the STABLE stiffness h*kappa. Guards the
activation criterion (fires only at high h*kappa, never below threshold / when off) and the two effects
it drives: the GN shape-hold and the EM-sink flux drop."""

import pytest
import torch

from beans.natgrad import NaturalGradientOptimizer
from beans.ode import ImplicitEuler, ODEStepper

from .conftest import ConstParticle, MockBath, Step


def _stepper(particles, bath, **over):
    if not isinstance(particles, (list, tuple)):
        particles = [particles]
    opt = NaturalGradientOptimizer(particles, step_control="line_search")
    kw = dict(
        rho0=torch.zeros(1, 0),
        batchsize=8,
        nsamples=4,
        max_iters=50,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
    )
    kw.update(over)
    return ODEStepper(particles, bath, opt, ImplicitEuler(), **kw)


def _prep(particles, Ns=8):
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))


def test_shape_freeze_bit_threshold():
    """_shape_freeze_bit fires iff median(dlogx*kappa) > shape_freeze_hk; off for kappa None / no
    threshold. The bit is a pure function of the step's own kappa and the step size."""
    torch.set_default_dtype(torch.float64)
    st = _stepper(ConstParticle(1.0), MockBath(const=0.0), shape_freeze_hk=100.0)
    stiff = Step(
        step_term=None, std=None, c_over_h=None, kappa=torch.full((5,), 5.0e3)
    )  # h*kappa=500>100
    soft = Step(
        step_term=None, std=None, c_over_h=None, kappa=torch.full((5,), 5.0e2)
    )  # h*kappa=50 <100
    assert st._shape_freeze_bit(stiff, dlogx=0.1) is True
    assert st._shape_freeze_bit(soft, dlogx=0.1) is False
    assert (
        st._shape_freeze_bit(Step(step_term=None, std=None, c_over_h=None, kappa=None), 0.1)
        is False
    )
    st_off = _stepper(ConstParticle(1.0), MockBath(const=0.0), shape_freeze_hk=None)
    assert st_off._shape_freeze_bit(stiff, dlogx=0.1) is False  # threshold None -> never fires


def test_shape_freeze_holds_shape_at_high_hkappa():
    """A species deep in equilibrium (h*kappa >> threshold) is shape-frozen: its shape params are held
    out of the GN (theta unmoved), yet the step still ACCEPTS (healthy, not stall) -- the un-representable
    shape residual is kept out of the divergence/convergence metrics."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, dlogx = 0.7, 0.1
    toy = ConstParticle(g0)
    # resolvable drift (tiny std so it is NOT a resolution-noop) + stiff kappa (dlogx*kappa = 500 > 100)
    stepper = _stepper([toy], MockBath(const=2.0, std=1e-6, kappa=5.0e3), shape_freeze_hk=100.0)
    _prep([toy])
    res = stepper.run_step(0.0, dlogx)
    assert stepper.tel.current_species("shape_frozen") == [True]  # deep -> shape held
    assert res["frozen"] == [False]  # NOT a resolution freeze (drift is resolvable)
    assert res["converged"] and res["flag"] == "healthy"  # accepts, does not stall/diverge
    assert (
        toy.theta.item() == g0
    )  # shape params untouched by the GN (pins would move (T,mu), not shape)


def test_no_shape_freeze_below_threshold_fits_normally():
    """Below the h*kappa threshold the species is fit normally (shape moves) -- the fit_equilibrium mode
    must not steal shallow-coupling / freeze-out steps. The mock s is own-f-independent, so the Picard
    fixed point is the plain g0 + h*s (Patankar changes the PATH, not the fixed point -- the identity)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, cB, dlogx = 0.7, 2.0, 0.1
    toy = ConstParticle(g0)
    stepper = _stepper([toy], MockBath(const=cB, std=1e-6, kappa=50.0), shape_freeze_hk=100.0)
    _prep([toy])
    stepper.run_step(0.0, dlogx)
    assert stepper.tel.current_species("shape_frozen") == [
        False
    ]  # shallow -> not frozen, shape is fit
    assert toy.theta.item() == pytest.approx(
        g0 + dlogx * cB, abs=1e-3
    )  # converged to the fixed point


def test_shape_freeze_off_is_backward_identical():
    """shape_freeze_hk=None (the ODEStepper direct default) -> no species is ever shape-frozen even
    at huge h*kappa; behavior is the pre-feature plain Patankar fit."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    stepper = _stepper([toy], MockBath(const=2.0, std=1e-6, kappa=1.0e6), shape_freeze_hk=None)
    _prep([toy])
    stepper.run_step(0.0, 0.1)
    assert stepper.tel.current_species("shape_frozen") == [
        False
    ]  # off -> never freezes, shape is fit
    assert toy.theta.item() != 0.7  # moved (normal fit)


class _RecordingEMBath(MockBath):
    """MockBath + the EM-sink set_frozen_neutrinos hook, recording the dropped ip set."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.dropped = None

    def set_frozen_neutrinos(self, ips):
        self.dropped = set(ips)


def test_push_em_frozen_drops_deep_equilibrium_flux():
    """The EM-sink flux drop fires on the h*kappa shape-freeze gate: a species deep in equilibrium
    (h*kappa > threshold) has its raw MC flux dropped from Q -- the committed Patankar flux ~ 0, the
    raw flux is detailed-balance noise that would stall T_EM. A shallow species is kept."""
    torch.set_default_dtype(torch.float64)
    toyA, toyB = ConstParticle(1.0), ConstParticle(1.0)
    bath = _RecordingEMBath(const=[3.0, 3.0])  # resolvable drift -> neither is a resolution-noop
    stepper = _stepper([toyA, toyB], bath, shape_freeze_hk=100.0)
    stepper.ips = [1, 2]  # neutrino bath indices
    ns, dlogx = 8, 0.1
    # species 0 deep (dlogx*kappa = 500 > 100), species 1 shallow (dlogx*kappa = 5)
    deep = Step(
        step_term=3.0 * torch.ones(ns),
        std=1e-6 * torch.ones(ns),
        c_over_h=3.0 * torch.ones(ns),
        kappa=5.0e3 * torch.ones(ns),
    )
    soft = Step(
        step_term=3.0 * torch.ones(ns),
        std=1e-6 * torch.ones(ns),
        c_over_h=3.0 * torch.ones(ns),
        kappa=5.0e1 * torch.ones(ns),
    )
    stepper._push_em_frozen([deep, soft], dlogx)
    assert bath.dropped == {
        1
    }  # only the deep-equilibrium species' flux is dropped from the EM source
