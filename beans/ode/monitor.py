"""Online conservation-invariant telemetry for the x-march (M1-M4).

For elastic 2->2 the collision's number flux int s dy and energy flux int E s dy are EXACTLY zero, so
every per-step IS estimate of them is a mean-zero probe: a persistent one-signed component is a
solver/integrator bias, flagged long before it shows in n/n0. The stepper computes the per-step
records (see ODEStepper._telemetry); this object accumulates them across the march and reports.

Channels tracked per step (all fractional, so directly comparable to log(n/n0)):
  fresh flux  F  = <h s / q> / <h g / q>     (h=1 number, h=E energy) -- the estimator probe (M1)
  applied inj    = <h (t - g_minus)/q> / <h g/q>  -- what the integrator's target actually injects
  old-stage      = <h s_old,interp / q> / <h g/q> -- multistep old node, true value 0 (M4)
  jackknife a*   = mean(a*_half) - a*_full   -- ratio-bias estimate of the eta scale (M2)
  richardson     = <(s_N - s_2N)/q>/<g/q>    -- inner-MC 1/N bias probe (M3, strided)
  shadow flux    = fresh flux on an independent batch/inner draw (M4, strided)

A CUSUM S_k = sum z of the per-step z-scores tests one-sidedness: under unbiased MC S_k is a random
walk (S_k/sqrt(k) ~ N(0,1)); a one-signed bias grows S_k/sqrt(k) like sqrt(k). The accumulated-flux
significance sum(inj)/sqrt(sum inj_se^2) is the direct "is the march leaking" statistic."""

import math


class _Series:
    """Running accumulator for one signed per-step quantity with per-step standard errors."""

    def __init__(self):
        self.n = 0
        self.sum = 0.0  # cumulative value (e.g. total injected fraction)
        self.sum_se2 = 0.0  # cumulative variance (independent per-step SEs add)
        self.cusum_z = 0.0  # cumulative z-score (CUSUM)

    def add(self, val, se):
        self.n += 1
        self.sum += val
        self.sum_se2 += se * se
        self.cusum_z += val / se if se > 0 else 0.0

    @property
    def total_z(self):
        # significance of the accumulated value vs 0 (independent-error propagation)
        return self.sum / math.sqrt(self.sum_se2) if self.sum_se2 > 0 else 0.0

    @property
    def cusum_sig(self):
        # S_k/sqrt(k): ~N(0,1) under unbiased MC, grows like sqrt(k) under a one-signed bias
        return self.cusum_z / math.sqrt(self.n) if self.n else 0.0


class ConservationMonitor:
    """Accumulates per-step _telemetry records and reports invariant-flux drift significance."""

    # per-step record keys -> which accumulator series (value, se) they feed
    _FLUX = {"n": ("Fn", "Fn_se"), "E": ("FE", "FE_se")}
    _INJ = {"n": ("inj_n", "inj_n_se"), "E": ("inj_E", "inj_E_se")}

    def __init__(self, logger, log_stride=1):
        self.logger = logger
        self.log_stride = log_stride  # per-step log cadence (0 -> summary only)
        self.step = 0
        self.flux = {c: _Series() for c in self._FLUX}  # fresh-stage estimator probe
        self.inj = {c: _Series() for c in self._INJ}  # applied integrator increment
        self.old = {c: _Series() for c in ("n", "E")}  # multistep old-stage audit
        self.shadow = {c: _Series() for c in ("n", "E")}  # independent-batch shadow
        self.jack = _Series()  # eta-ratio jackknife bias
        self.rich = _Series()  # inner-MC Richardson bias

    def update(self, rec):
        """Ingest one per-step telemetry dict (None -> skip, e.g. a noop/rejected step)."""
        if rec is None:
            return
        self.step += 1
        for c, (v, s) in self._FLUX.items():
            if rec.get(v) is not None:
                self.flux[c].add(rec[v], rec[s])
        for c, (v, s) in self._INJ.items():
            if rec.get(v) is not None:
                self.inj[c].add(rec[v], rec[s])
        for c in self.old:
            if rec.get(f"old_{c}") is not None:
                self.old[c].add(rec[f"old_{c}"], rec[f"old_{c}_se"])
        for c in self.shadow:
            if rec.get(f"shadow_F{c}") is not None:
                self.shadow[c].add(rec[f"shadow_F{c}"], rec[f"shadow_F{c}_se"])
        if rec.get("jack_a") is not None:
            self.jack.add(rec["jack_a"], rec.get("jack_a_se", 0.0) or 1e-300)
        if rec.get("rich_n") is not None:
            self.rich.add(rec["rich_n"], rec.get("rich_n_se", 0.0) or 1e-300)
        if self.log_stride and self.step % self.log_stride == 0:
            self._log_step(rec)

    def _log_step(self, rec):
        parts = []
        for c in ("n", "E"):
            fz = rec.get(f"F{c}_z")
            if fz is not None:
                parts.append(f"F{c}={rec[f'F{c}']:+.2e}(z={fz:+.1f})")
        for c in ("n", "E"):
            oz = rec.get(f"old_{c}")
            if oz is not None:
                parts.append(f"old_{c}={oz:+.2e}")
        self.logger.info(
            f"  [telem step {self.step}] "
            + " ".join(parts)
            + f"  cusum: n={self.flux['n'].cusum_sig:+.1f} E={self.flux['E'].cusum_sig:+.1f}"
        )

    def summary(self):
        L = self.logger.info
        L(
            "================= CONSERVATION TELEMETRY SUMMARY (%d steps) ================="
            % self.step
        )
        L("fresh-stage flux (estimator probe; true=0): accumulated value / z, CUSUM S_k/sqrt(k)")
        for c in ("n", "E"):
            s = self.flux[c]
            L(f"  {c}: sum={s.sum:+.4e}  total_z={s.total_z:+.1f}  cusum_sig={s.cusum_sig:+.1f}")
        L("applied increment (what the integrator target injects into the invariant):")
        for c in ("n", "E"):
            s = self.inj[c]
            L(f"  {c}: sum={s.sum:+.4e}  total_z={s.total_z:+.1f}  cusum_sig={s.cusum_sig:+.1f}")
        if self.old["n"].n:
            L("old-stage audit (multistep old node under current measure; true=0):")
            for c in ("n", "E"):
                s = self.old[c]
                L(
                    f"  {c}: sum={s.sum:+.4e}  total_z={s.total_z:+.1f}  cusum_sig={s.cusum_sig:+.1f}"
                )
        if self.shadow["n"].n:
            L("fresh-batch shadow (independent draw at the same state; true=0):")
            for c in ("n", "E"):
                s = self.shadow[c]
                L(
                    f"  {c}: sum={s.sum:+.4e}  total_z={s.total_z:+.1f}  cusum_sig={s.cusum_sig:+.1f}"
                )
        if self.jack.n:
            L(
                f"eta-ratio jackknife bias (mean(a*_half)-a*_full): sum={self.jack.sum:+.4e} "
                f"cusum_sig={self.jack.cusum_sig:+.1f}"
            )
        if self.rich.n:
            L(
                f"inner-MC Richardson (<(s_N - s_2N)/q>/<g/q>): sum={self.rich.sum:+.4e} "
                f"cusum_sig={self.rich.cusum_sig:+.1f}"
            )
        L("=========================================================================")
