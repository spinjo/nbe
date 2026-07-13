"""Online conservation-invariant telemetry for the x-march (M1-M4).

For elastic 2->2 the collision's number flux int s dy and energy flux int E s dy are EXACTLY zero, so
every per-step IS estimate of them is a mean-zero probe: a persistent one-signed component is a
solver/integrator bias, flagged long before it shows in n/n0. The stepper computes the per-step
records (see ODEStepper._telemetry / _eta_telemetry); this object accumulates them across the march
and reports.

Channels tracked per step (all fractional, so directly comparable to log(n/n0)):
  fresh flux  F  = <h s / q> / <h g / q>     (h=1 number, h=E energy) -- the estimator probe (M1)
  applied inj    = <h (t - g_minus)/q> / <h g/q>  -- what the integrator's target actually injects
  gn_n/E         = post-GN - pre-GN IS-moment of the fit, summed per step (the solve's own motion;
                   ~0 under exact factor-out deflation)
  pin_n/E        = post-pin - post-GN IS-moment -- what the exact 1-D pins inject
  budget_n/E     = exact-quadrature dn/dE minus accumulated gn+pin fractions -- closure consistency
                   check (should shrink ~sqrt(steps)), not a bias probe
  old-stage      = <h s_old,interp / q> / <h g/q> -- multistep old node, true value 0 (M4)
  jackknife n/E  = mean(a*_half) - a*_full -- ratio-bias estimate of the number/energy reweight scale
                   (M2); SE is a 1-dof scale estimate (Cauchy-like), see empirical_t below
  richardson     = <(s_N - s_2N)/q>/<g/q>    -- inner-MC 1/N bias probe (M3, strided)
  shadow flux    = fresh flux on an independent batch/inner draw (M4, strided)
  joint flux/inj/gn/pin = same, with numerator+denominator (or sums) concatenated across every
                   marched species before the ratio -- true 0 for any process that conserves the
                   invariant ACROSS species. Cross-species transfer (e.g. elastic A+B->A+B moving
                   energy between species) makes the per-species channels nonzero by construction;
                   only the joint channels probe it. For exactly one marched species, joint reduces to
                   a no-op concatenation and is numerically identical to the species-0 channel.
  sel_n/E        = selection-bias accounting: Sigma(rejected attempt - accepted replacement) for every
                   resample/shrink retry and hold; fed only via update_selection() -- stays unpopulated
                   (n=0) until a resample-retry loop exists to supply real deltas.

A CUSUM S_k = sum z of the per-step z-scores tests one-sidedness: under unbiased MC S_k is a random
walk (S_k/sqrt(k) ~ N(0,1)); a one-signed bias grows S_k/sqrt(k) like sqrt(k). The accumulated-flux
significance sum(inj)/sqrt(sum inj_se^2) (`total_z`) is the direct "is the march leaking" statistic.
flux/inj/gn/pin are martingale-difference sequences under H0 (true value 0 at any realized state, not
just a hypothetical true equilibrium), so CUSUM/total_z stay valid despite the warm-started,
history-dependent states they're computed at. Exception: `old_*` reuses the previous step's realized
stage (the FSAL/BDF2 carry) rather than a fresh draw, so its sequence is MA(1), not independent -- read
its total_z/cusum_sig as approximate.

Not every channel has a trustworthy SE: gn/pin/budget are checkpoint-decomposition/exact-quadrature
moments (not ratio estimators), so no per-step SE exists and their total_z/cusum_sig are identically 0.
jack's SE is a 1-dof half-vs-full scale estimate, making its z Cauchy-like (no finite variance for a
CUSUM). `empirical_t` (sum/(sample_std*sqrt(n)) from the retained per-step history, SE-free) is the
primary significance statistic, and the only one available for gn/pin/budget.

The z-score/CUSUM statistics self-normalize by their own accumulated variance, so a numerical blowup
(e.g. heavy-tailed collision MC) can inflate value and error bar together and still read as a small
z -- _Series.blown_up is a raw-magnitude check independent of any z-score."""

import math

# fractional-drift channels (~log(n/n0)) are O(1) at most; beyond this is a numerical blowup
_SANITY_ABS = 1e3


def _stddev(vals, mean, n):
    # sample std, overflow-safe: scale deviations by their max before squaring so a heavy-tailed
    # channel (e.g. a diverged Picard attempt feeding ~1e82 into sel) can't overflow the sum of
    # squares. sd = m*sqrt(sum(((v-mean)/m)^2)/(n-1)); m=0 (all equal) -> sd 0.
    if n < 2:
        return 0.0
    m = max((abs(v - mean) for v in vals), default=0.0)
    if m == 0.0:
        return 0.0
    return m * math.sqrt(sum(((v - mean) / m) ** 2 for v in vals) / (n - 1))


class _Series:
    """Running accumulator for one signed per-step quantity, plus its full (t, val, se) history
    backing the SE-free empirical significance tests (empirical_t, sign_frac)."""

    def __init__(self):
        self.n = 0
        self.sum = 0.0  # cumulative value (e.g. total injected fraction)
        self.sum_se2 = 0.0  # cumulative variance (independent per-step SEs add)
        self.cusum_z = 0.0  # cumulative z-score (CUSUM)
        self.max_abs = 0.0  # largest per-step |val| seen
        self.history = []  # [(t, val, se), ...]; unbounded, but small (~2000 steps x ~20 channels)

    def add(self, val, se, t, raw_abs=None):
        # raw_abs: the pre-winsorization magnitude, fed only to the blowup latch (max_abs). A caller
        # that clips `val` before storing (see update_selection) passes the raw magnitude here so a
        # numerical blowup still trips blown_up even though the stored value is bounded.
        self.n += 1
        se = se or 0.0  # None -> 0.0; se>0 guard below then skips the CUSUM cleanly
        self.sum += val
        self.sum_se2 += se * se
        self.cusum_z += val / se if se > 0 else 0.0
        self.max_abs = max(self.max_abs, abs(val) if raw_abs is None else raw_abs)
        self.history.append((t, val, se))

    @property
    def total_z(self):
        # significance of the accumulated value vs 0 (independent-error propagation)
        return self.sum / math.sqrt(self.sum_se2) if self.sum_se2 > 0 else 0.0

    @property
    def cusum_sig(self):
        # S_k/sqrt(k): ~N(0,1) under unbiased MC, grows like sqrt(k) under a one-signed bias
        return self.cusum_z / math.sqrt(self.n) if self.n else 0.0

    @property
    def blown_up(self):
        # raw-magnitude sanity check independent of total_z/cusum_sig (see module docstring)
        return self.max_abs > _SANITY_ABS

    @property
    def empirical_t(self):
        # SE-free significance: sum/(sample_std*sqrt(n)); primary stat for jack (Cauchy SE) and
        # gn/pin/budget (no SE at all).
        if self.n < 2:
            return 0.0
        vals = [v for _, v, _ in self.history]
        mean = self.sum / self.n
        sd = _stddev(vals, mean, self.n)
        return self.sum / (sd * math.sqrt(self.n)) if sd > 0 else 0.0

    @property
    def sign_frac(self):
        # distribution-free sign test: fraction of nonzero steps agreeing with sum's sign -- ~0.5
        # under an unbiased symmetric process, -> 1 under a one-signed drift.
        nz = [v for _, v, _ in self.history if v != 0.0]
        if not nz:
            return 0.0
        frac_pos = sum(1 for v in nz if v >= 0) / len(nz)
        return frac_pos if self.sum >= 0 else 1.0 - frac_pos


def _classify_severity(z_now, z_prev):
    """'watch' at |z|>=3; 'alarm' at |z|>=4, or |z|>=3 on two consecutive looks with |z| increasing."""
    az = abs(z_now)
    if az >= 4:
        return "alarm"
    if az >= 3:
        if z_prev is not None and abs(z_prev) >= 3 and az > abs(z_prev):
            return "alarm"
        return "watch"
    return "ok"


def _lag1_autocorr(xs):
    n = len(xs)
    mean = sum(xs) / n
    c0 = sum((x - mean) ** 2 for x in xs)
    if c0 == 0:
        return 0.0
    c1 = sum((xs[i] - mean) * (xs[i + 1] - mean) for i in range(n - 1))
    return c1 / c0


class ConservationMonitor:
    """Accumulates per-step result-dict records and reports invariant-flux drift significance."""

    _FLUX = {"n": ("flux_n", "flux_n_se"), "E": ("flux_E", "flux_E_se")}
    _INJ = {"n": ("inj_n", "inj_n_se"), "E": ("inj_E", "inj_E_se")}
    _JOINT_FLUX = {
        "n": ("joint_flux_n", "joint_flux_n_se"),
        "E": ("joint_flux_E", "joint_flux_E_se"),
    }
    _JOINT_INJ = {"n": ("joint_inj_n", "joint_inj_n_se"), "E": ("joint_inj_E", "joint_inj_E_se")}
    # (group, joint-group) pairs, in audit_line's print order
    _AUDIT_GROUPS = (
        ("flux", "joint_flux"),
        ("inj", "joint_inj"),
        ("gn", "joint_gn"),
        ("pin", "joint_pin"),
    )
    # channels the verdict rule scans; old (MA(1) FSAL carry) and budget/rich (closure checks, not
    # bias hypotheses) are excluded, though still shown in the summary table. shadow IS scanned
    # (fresh independent-batch probe catches drift the in-batch flux channel can miss). Strided,
    # so n==0 -> silently skipped when telemetry_stride is off.
    _VERDICT_CHANNELS = ("flux", "inj", "gn", "pin", "jack", "sel", "shadow", "committed")
    # number channels whose H0 (zero true flux) is void when the process changes number -- exempted
    # from the one-sidedness alarm under number_changing (still reported in the table). committed_n is
    # the actual per-step number drift, one-signed by construction when the process destroys number.
    _SECULAR_EXEMPT = ("flux_n", "inj_n", "shadow_n", "committed_n")

    def __init__(self, logger, log_stride=1, number_changing=False):
        self.logger = logger
        self.log_stride = log_stride  # per-step audit cadence, read by the caller
        # number_changing: the marched processes change total particle number (e.g. 2->3), so the
        # number flux/injection have a NONZERO true value (secular n destruction). Their
        # one-sidedness is then physics, not a bias -- excluded from the verdict alarm (still tabled).
        self._number_changing = bool(number_changing)
        self._sel_clamped = 0  # count of sel ingests winsorized at _SANITY_ABS (diverged attempts)
        self.step = 0
        self.flux = {c: _Series() for c in self._FLUX}  # fresh-stage estimator probe (species-0)
        self.inj = {c: _Series() for c in self._INJ}  # applied integrator increment (species-0)
        self.gn = {c: _Series() for c in ("n", "E")}  # GN-motion (the solve meter), species-0
        self.pin = {c: _Series() for c in ("n", "E")}  # pin-motion, species-0
        self.budget = {c: _Series() for c in ("n", "E")}  # closure residual, species-0 only
        self.old = {c: _Series() for c in ("n", "E")}  # multistep old-stage audit
        self.shadow = {c: _Series() for c in ("n", "E")}  # independent-batch shadow
        self.jack = {c: _Series() for c in ("n", "E")}  # number/energy ratio jackknife bias
        # committed: the actual per-step exact-quadrature drift (n_new/n_old-1, e_new/e_old-1) the
        # trajectory accumulates. The flux/inj probes read the collision integral; this reads what was
        # COMMITTED, so it catches a slow solver-driven walk the flux probe misses (e.g. a one-signed
        # energy drift under a 2->2 process, whose true flux is exactly 0). SE-free -> empirical_t.
        self.committed = {c: _Series() for c in ("n", "E")}
        self.rich = _Series()  # inner-MC Richardson bias (n-only)
        # joint (cross-species) variants: probe inter-species transfer the species-0 series miss
        self.joint_flux = {c: _Series() for c in self._JOINT_FLUX}
        self.joint_inj = {c: _Series() for c in self._JOINT_INJ}
        self.joint_gn = {c: _Series() for c in ("n", "E")}
        self.joint_pin = {c: _Series() for c in ("n", "E")}
        self.sel = {
            c: _Series() for c in ("n", "E")
        }  # selection-bias accounting; see update_selection
        self.dn_hist, self.dE_hist = (
            [],
            [],
        )  # exact-quadrature per-step deltas, for the lag-1 report only
        self._blown_reported = set()  # one-shot latch: each channel's blowup event fires once
        self._audit_log = []  # list of {channel: total_z} snapshots, one per audit_line() call

    def update(self, rec, t):
        """Ingest one committed step's result dict (as returned by ODEStepper.run_step /
        run_step_explicit, the same dict run_march yields as `last`) at march-time `t`.

        Skips without advancing the step counter if rec is None or rec["rolled_back"] is truthy --
        a held/rolled-back step's telemetry reflects a diverged, never-applied attempt and would
        contaminate the drift series. Rejected-attempt moments belong in sel_n/sel_E via
        update_selection() instead."""
        if rec is None or rec.get("rolled_back"):
            return
        self.step += 1
        tel = rec.get("telemetry") or {}
        for c, (v, s) in self._FLUX.items():
            if tel.get(v) is not None:
                self.flux[c].add(tel[v], tel[s], t)
        for c, (v, s) in self._INJ.items():
            if tel.get(v) is not None:
                self.inj[c].add(tel[v], tel[s], t)
        for c, (v, s) in self._JOINT_FLUX.items():
            if tel.get(v) is not None:
                self.joint_flux[c].add(tel[v], tel[s], t)
        for c, (v, s) in self._JOINT_INJ.items():
            if tel.get(v) is not None:
                self.joint_inj[c].add(tel[v], tel[s], t)
        for c in self.old:
            if tel.get(f"old_{c}") is not None:
                self.old[c].add(tel[f"old_{c}"], tel[f"old_{c}_se"], t)
        for c in self.shadow:
            if tel.get(f"shadow_{c}") is not None:
                self.shadow[c].add(tel[f"shadow_{c}"], tel[f"shadow_{c}_se"], t)
        for c in self.jack:
            if tel.get(f"jack_{c}") is not None:
                self.jack[c].add(tel[f"jack_{c}"], tel.get(f"jack_{c}_se", 0.0), t)
        if tel.get("rich_n") is not None:
            self.rich.add(tel["rich_n"], tel.get("rich_n_se", 0.0), t)

        eta = rec.get("eta_diag")
        if eta is not None and eta.get("gn_n") is not None:
            # gn_n/gn_E/pin_n/pin_E are per-species lists; index 0 = species-0. No SE (not ratio
            # estimators) -- empirical_t is the only significance stat.
            self.gn["n"].add(eta["gn_n"][0], 0.0, t)
            self.gn["E"].add(eta["gn_E"][0], 0.0, t)
            self.pin["n"].add(eta["pin_n"][0], 0.0, t)
            self.pin["E"].add(eta["pin_E"][0], 0.0, t)
            self.joint_gn["n"].add(eta["gn_n_joint"], 0.0, t)
            self.joint_gn["E"].add(eta["gn_E_joint"], 0.0, t)
            self.joint_pin["n"].add(eta["pin_n_joint"], 0.0, t)
            self.joint_pin["E"].add(eta["pin_E_joint"], 0.0, t)

        if rec.get("budget_n") is not None:  # top-level key, NOT inside eta_diag; no joint variant
            self.budget["n"].add(rec["budget_n"][0], 0.0, t)
            self.budget["E"].add(rec["budget_E"][0], 0.0, t)

        if (
            rec.get("dn") is not None
        ):  # exact-quadrature committed drift: lag-1 report + committed channel
            self.dn_hist.append(rec["dn"][0])
            self.dE_hist.append(rec["dE"][0])
            self.committed["n"].add(
                rec["dn"][0], 0.0, t
            )  # SE-free; empirical_t is the significance
            self.committed["E"].add(rec["dE"][0], 0.0, t)

        self._check_blowup()

    def update_selection(self, n_delta, n_se, E_delta, E_se, t):
        """Ingest one rejected attempt's selection-bias contribution: the (rejected -
        accepted-replacement) moment delta, computed by the caller's resample-retry loop.

        A rejected attempt can be a diverged Picard iterate with an O(1e80) moment; winsorize the
        stored value at _SANITY_ABS so downstream sd/z arithmetic can't overflow, but hand the raw
        magnitude to the blowup latch so the [event] blowup warning still fires."""
        for c, (delta, se) in (("n", (n_delta, n_se)), ("E", (E_delta, E_se))):
            raw = abs(delta)
            clipped = max(-_SANITY_ABS, min(_SANITY_ABS, delta)) if math.isfinite(delta) else 0.0
            if raw != abs(clipped):
                self._sel_clamped += 1
            self.sel[c].add(clipped, se, t, raw_abs=(raw if math.isfinite(raw) else math.inf))

    def _check_blowup(self):
        # warn once per channel the first time it blows up; _Series stays logger-agnostic, so
        # the latch lives here instead.
        for group, series in self._series_groups():
            for c, s in series.items():
                name = f"{group}_{c}"
                if s.blown_up and name not in self._blown_reported:
                    self._blown_reported.add(name)
                    self.logger.warning(
                        f"[event] blowup channel={name} val={s.max_abs:.2e} (numerical, not drift)"
                    )
        if self.rich.blown_up and "rich_n" not in self._blown_reported:
            self._blown_reported.add("rich_n")
            self.logger.warning(
                f"[event] blowup channel=rich_n val={self.rich.max_abs:.2e} (numerical, not drift)"
            )

    def audit_line(self, t, n_ratio, e_ratio, counters):
        """Format one periodic audit line. `counters` is a caller-owned, fixed-order dict, formatted
        but not interpreted here. Uses joint_* series unconditionally: for exactly one marched
        species, joint_* is a no-op concatenation identical to the species-0 channel, so this is
        correct for both N=1 and N>1 with no branching."""
        parts = []
        snapshot = {}
        for name, joint_attr in self._AUDIT_GROUPS:
            s = getattr(self, joint_attr)
            parts.append(f"{name} {s['n'].total_z:+.1f}/{s['E'].total_z:+.1f}")
            snapshot[f"{name}_n"], snapshot[f"{name}_E"] = s["n"].total_z, s["E"].total_z
        parts.append(f"jack {self.jack['n'].total_z:+.1f}/{self.jack['E'].total_z:+.1f}")
        snapshot["jack_n"], snapshot["jack_E"] = self.jack["n"].total_z, self.jack["E"].total_z
        # committed is SE-free -> its verdict significance is empirical_t (not total_z, which is 0)
        snapshot["committed_n"] = self.committed["n"].empirical_t
        snapshot["committed_E"] = self.committed["E"].empirical_t
        # sel/shadow also feed the verdict escalation (need their z in the snapshot, not just printed)
        snapshot["sel_n"], snapshot["sel_E"] = self.sel["n"].total_z, self.sel["E"].total_z
        snapshot["shadow_n"], snapshot["shadow_E"] = (
            self.shadow["n"].total_z,
            self.shadow["E"].total_z,
        )
        if self.rich.n:
            parts.append(f"rich {self.rich.total_z:+.1f}")
        if self.shadow["n"].n:
            parts.append(f"shadow {self.shadow['n'].total_z:+.1f}/{self.shadow['E'].total_z:+.1f}")
        self._audit_log.append(snapshot)
        counters_s = " ".join(f"{v} {k}" for k, v in counters.items())
        return (
            f"[audit t={t:.3e} step {self.step}] n/n0={n_ratio:.5f} e/e0={e_ratio:.5f} | "
            f"z: {' '.join(parts)} | {counters_s}"
        )

    def _verdict_series(self):
        return (
            ("flux_n", self.joint_flux["n"]),
            ("flux_E", self.joint_flux["E"]),
            ("inj_n", self.joint_inj["n"]),
            ("inj_E", self.joint_inj["E"]),
            ("gn_n", self.joint_gn["n"]),
            ("gn_E", self.joint_gn["E"]),
            ("pin_n", self.joint_pin["n"]),
            ("pin_E", self.joint_pin["E"]),
            ("jack_n", self.jack["n"]),
            ("jack_E", self.jack["E"]),
            ("sel_n", self.sel["n"]),
            ("sel_E", self.sel["E"]),
            ("shadow_n", self.shadow["n"]),
            ("shadow_E", self.shadow["E"]),
            ("committed_n", self.committed["n"]),
            ("committed_E", self.committed["E"]),
        )

    def _sigma_step(self, c):
        # per-step scatter of joint flux -- the detectable-bias-floor scale for the clean-verdict message
        vals = [v for _, v, _ in self.joint_flux[c].history]
        if len(vals) < 2:
            return 0.0
        mean = sum(vals) / len(vals)
        return _stddev(vals, mean, len(vals))

    def _verdict(self):
        series = dict(self._verdict_series())
        if len(self._audit_log) >= 2:
            z_prev_map, z_now_map = self._audit_log[-2], self._audit_log[-1]

            def z_now(name):
                return z_now_map.get(name, 0.0)

            def z_prev(name):
                return z_prev_map.get(name)
        else:
            # fewer than 2 audits: fall back to a single static look at empirical_t (no
            # escalation), so summary() works standalone.
            def z_now(name):
                return series[name].empirical_t

            def z_prev(name):
                return None

        worst = None
        rank = {"ok": 0, "watch": 1, "alarm": 2}
        for name in self._VERDICT_CHANNELS:
            for suffix in ("n", "E"):
                key = f"{name}_{suffix}"
                s = series[key]
                if s.n == 0:
                    continue
                if self._number_changing and key in self._SECULAR_EXEMPT:
                    continue  # nonzero true flux (2->3 destroys number) -> one-sidedness is physics
                sev = _classify_severity(z_now(key), z_prev(key))
                if worst is None or rank[sev] > rank[worst[1]]:
                    worst = (key, sev, z_now(key))
        if worst is not None and worst[1] != "ok":
            key, sev, z = worst
            return f"VERDICT: {sev} on {key}, |z|={abs(z):.1f}"
        floor_n = 3 * self._sigma_step("n") / math.sqrt(max(self.step, 1))
        floor_e = 3 * self._sigma_step("E") / math.sqrt(max(self.step, 1))
        return (
            "VERDICT: no significant one-signed drift; detectable-bias floor "
            f"~ 3*sigma_step/sqrt(N) ~ n:{floor_n:.2e} E:{floor_e:.2e}"
        )

    def _series_groups(self):
        return (
            ("flux", self.flux),
            ("inj", self.inj),
            ("gn", self.gn),
            ("pin", self.pin),
            ("budget", self.budget),
            ("old", self.old),
            ("shadow", self.shadow),
            ("jack", self.jack),
            ("joint_flux", self.joint_flux),
            ("joint_inj", self.joint_inj),
            ("joint_gn", self.joint_gn),
            ("joint_pin", self.joint_pin),
            ("sel", self.sel),
            ("committed", self.committed),
        )

    @staticmethod
    def _series_dict(s):
        return {
            "sum": s.sum,
            "total_z": s.total_z,
            "cusum_sig": s.cusum_sig,
            "empirical_t": s.empirical_t,
            "sign_frac": s.sign_frac,
            "n": s.n,
            "blown_up": s.blown_up,
        }

    def summary_dict(self):
        """Machine-readable twin of summary(): the accumulated (sum, total_z, cusum_sig,
        empirical_t, sign_frac, n, blown_up) figures as a flat dict."""
        out = {"steps": self.step}
        for group, series in self._series_groups():
            for c, s in series.items():
                out[f"{group}_{c}"] = self._series_dict(s)
        out["rich_n"] = self._series_dict(self.rich)
        return out

    def history(self):
        """Per-channel raw (t, val, se) history, for plotting (cumulative sums, running CUSUM);
        the monitor stays presentation-agnostic. Only channels with n>0 are included."""
        out = {}
        for group, series in self._series_groups():
            for c, s in series.items():
                if s.n:
                    out[f"{group}_{c}"] = list(s.history)
        if self.rich.n:
            out["rich_n"] = list(self.rich.history)
        return out

    def summary(self):
        L = self.logger.info
        L(f"================= CONSERVATION TELEMETRY SUMMARY ({self.step} steps) =================")
        L(
            f"{'channel':<16}{'sum':>12}{'total_z':>9}{'emp-t':>9}{'sign-frac':>11}{'cusum':>9}{'blown_up':>10}"
        )
        for group, series in self._series_groups():
            for c, s in series.items():
                if s.n == 0:
                    continue
                L(
                    f"{group + '_' + c:<16}{s.sum:>12.3e}{s.total_z:>9.1f}{s.empirical_t:>9.1f}"
                    f"{s.sign_frac:>11.2f}{s.cusum_sig:>9.1f}{str(s.blown_up):>10}"
                )
        if self.rich.n:
            L(
                f"{'rich_n':<16}{self.rich.sum:>12.3e}{self.rich.total_z:>9.1f}"
                f"{self.rich.empirical_t:>9.1f}{self.rich.sign_frac:>11.2f}"
                f"{self.rich.cusum_sig:>9.1f}{str(self.rich.blown_up):>10}"
            )
        blown = [
            f"{g}_{c}" for g, s in self._series_groups() for c, ser in s.items() if ser.blown_up
        ]
        if self.rich.blown_up:
            blown.append("rich_n")
        if blown:
            L(
                f"*** SANITY WARNING: raw |value| exceeded {_SANITY_ABS:.0e} on {blown} -- "
                "numerical blowup, not real drift (z-scores self-normalize and can mask this)."
            )
        if self._sel_clamped:
            L(
                f"sel: winsorized {self._sel_clamped} ingest(s) at |{_SANITY_ABS:.0e}| "
                "(diverged rejected attempts; blowup latch preserved)"
            )
        if self._number_changing:
            L(
                f"number-changing process: {list(self._SECULAR_EXEMPT)} exempt from the verdict alarm "
                "(nonzero true number flux)"
            )
        if len(self.dn_hist) >= 3:
            L(
                f"lag-1 autocorr: dn={_lag1_autocorr(self.dn_hist):+.2f} "
                f"dE={_lag1_autocorr(self.dE_hist):+.2f}"
            )
        L(self._verdict())
        L("=========================================================================")
