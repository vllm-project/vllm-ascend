# SPDX-License-Identifier: Apache-2.0
"""Deterministic coordinator policy. No dependency on torch, clocks or collective APIs."""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from math import isfinite
from statistics import fmean


def _positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


@dataclass(frozen=True)
class Calibration:
    """One measured workload. Costs are microseconds, noise is a fraction.

    trial_us is the extra coordination cost of one triple not already visible
    in device times. switch_us covers the final commitment only.
    """

    bucket: str
    kv_mean: float
    route_skew: float
    baseline_us: dict[int, float]
    wall20_us: float
    noise_p95: float
    horizon: int
    control_us: float
    switch_us: float
    trial_us: float
    # Absent on v1 captures. Paired P95 must describe the exact two-triple
    # statistic and the same (discard, effective, completion lag) geometry.
    paired_noise: dict[int, float] | None = None
    paired_window: tuple[int, int, int] = (2, 8, 5)

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return None
        values = dict(data)
        fixed = values.get("baseline_us")
        if not isinstance(fixed, dict) or set(map(str, fixed)) != {"20", "24", "28"} or len(fixed) != 3:
            raise ValueError("need 20/24/28 measurements for the same workload")
        values["baseline_us"] = {int(k): v for k, v in fixed.items()}
        paired = values.get("paired_noise")
        if paired is not None:
            if not isinstance(paired, dict) or len(paired) != 3 or set(map(str, paired)) != {"20", "24", "28"}:
                raise ValueError("paired calibration needs all three tiers")
            values["paired_noise"] = {int(k): v for k, v in paired.items()}
        if "paired_window" in values:
            values["paired_window"] = tuple(values["paired_window"])
        return cls(**values)

    def __post_init__(self):
        if not isinstance(self.bucket, str) or not self.bucket:
            raise ValueError("a workload identity is required")
        if (
            set(self.baseline_us) != {20, 24, 28}
            or not all(
                _positive(x) for x in (self.kv_mean, self.wall20_us, self.route_skew, *self.baseline_us.values())
            )
            or self.route_skew < 1
        ):
            raise ValueError("invalid fixed baseline or workload")
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("need a positive calibrated horizon")
        costs = self.noise_p95, self.control_us, self.switch_us, self.trial_us
        if self.paired_noise is not None:
            if (
                set(self.paired_noise) != {20, 24, 28}
                or len(self.paired_window) != 3
                or any(type(x) is not int or x <= 0 for x in self.paired_window)
            ):
                raise ValueError("invalid paired noise calibration")
            costs += tuple(self.paired_noise.values())
        if any(type(x) not in (float, int) or not isfinite(x) or x < 0 for x in costs):
            raise ValueError("invalid noise or cost")


@dataclass(frozen=True)
class Sample:
    """One completed, eligible EP step after aggregation across all ranks.

    bucket includes topology, deployment, shape/descriptor and mapping epoch,
    but excludes the selected core count. Only the last sample in a completion
    burst carries the coordinator's monotonic watermark time.
    """

    step_id: int
    cores: int
    device_step_us: float
    kv_mean: float
    route_skew: float
    bucket: str
    completed_us: float | None = None


def _kv_band(length):
    return bisect_left((16384, 65536, 131072), length)


def _matches(sample, cal):
    return (
        sample.bucket == cal.bucket
        and _kv_band(sample.kv_mean) == _kv_band(cal.kv_mean)
        and abs(sample.kv_mean / cal.kv_mean - 1) <= 0.05
        and abs(sample.route_skew / cal.route_skew - 1) <= 0.10
    )


def _arm(samples):
    start, end = samples[0], samples[-1]
    times = sorted(s.device_step_us for s in samples)
    return dict(
        begin=start.step_id,
        end=end.step_id,
        cores=start.cores,
        mean_us=fmean(times),
        p90_us=times[(9 * len(times) - 1) // 10],
        kv_mean=fmean(s.kv_mean for s in samples),
        route_skew=fmean(s.route_skew for s in samples),
    )


def _threshold(cfg, cal, a, b):
    if cal.paired_noise is None:
        return max(cfg.min_relative_gain, cal.noise_p95)
    if cfg.confirmations != 2 or cal.paired_window != (cfg.transition_steps, cfg.fast_window_steps, cfg.lag):
        raise ValueError("paired noise does not match the confirmation geometry")
    return max(cfg.min_relative_gain, cal.paired_noise[a], cal.paired_noise[b])


def score_aba(samples, cfg, cal):
    """Score three complete, contiguous arms, including transitions in cost."""
    length = cfg.transition_steps + cfg.fast_window_steps
    if len(samples) != length * 3:
        raise ValueError("expected exactly three full arms")
    if any(
        s.step_id != samples[0].step_id + i or not _matches(s, cal) or not _positive(s.device_step_us)
        for i, s in enumerate(samples)
    ):
        raise ValueError("incomparable or missing samples")
    a, b = samples[0].cores, samples[length].cores
    if a == b or any(s.cores != (b if length <= i < 2 * length else a) for i, s in enumerate(samples)):
        raise ValueError("actual dispatch did not follow A/B/A")
    groups = [samples[i + cfg.transition_steps : i + length] for i in range(0, 3 * length, length)]
    arms = [_arm(group) for group in groups]
    # With coalesced watermarks the only observed midpoints may be logical
    # rather than timed; never manufacture individual completion timestamps.
    weight = 0.5
    if all(g[0].completed_us is not None and g[-1].completed_us is not None for g in groups):
        left, mid, right = ((g[0].completed_us + g[-1].completed_us) / 2 for g in groups)
        if not left < mid < right:
            raise ValueError("invalid completion time order")
        weight = (mid - left) / (right - left)
    a1, candidate, a2 = (arm["mean_us"] for arm in arms)
    ref = a1 + weight * (a2 - a1)
    drift, gain = abs(a1 - a2) / ref, (ref - candidate) / ref
    floor = _threshold(cfg, cal, a, b)
    # The paired noise floor applies to the mean of two independent gains.
    # Each constituent trial must independently cover its own costs.
    gain_ok = gain >= floor if cal.paired_noise is None else gain > 0
    # Charge only excess over continuing A. Normal A1/A2 drift is already
    # accounted for in the interpolated baseline; it is not a switching cost.
    trial_us = cal.trial_us + cfg.fast_window_steps * max(0, candidate - ref)
    for index, baseline in enumerate((a1, ref, a2)):
        start = index * length
        transition = samples[start : start + cfg.transition_steps]
        trial_us += max(0, sum(s.device_step_us for s in transition) - len(transition) * baseline)
    net_us = cal.horizon * (ref - candidate - cal.control_us) - trial_us - cal.switch_us
    kv = [arm["kv_mean"] for arm in arms]
    skew = [arm["route_skew"] for arm in arms]
    comparable = max(kv) <= min(kv) * 1.05 and max(skew) <= min(skew) * 1.10
    return dict(
        arms=arms,
        candidate=b,
        ref_us=ref,
        gain=gain,
        drift=drift,
        noise_p95=cal.noise_p95,
        threshold=floor,
        horizon=cal.horizon,
        trial_us=trial_us,
        switch_us=cal.switch_us,
        control_us=cal.control_us,
        net_us=net_us,
        comparable=comparable,
        passed=comparable and drift <= cfg.max_aba_drift and gain_ok and net_us > 0,
    )


class Controller:
    """Call propose before the vote, dispatched after selection, observe on completion.

    reset cancels any outstanding arm or promotion. The caller must also
    cancel queued consensus proposals when the group becomes ineligible.
    """

    def __init__(self, config, calibration=None):
        self.cfg = config
        self.cal = calibration
        self.committed = config.fixed_cores if config.mode == "fixed" else config.initial_cores
        self.arm = config.transition_steps + config.fast_window_steps
        self._ordinal = self._cool_until = self._committed_at = 0
        self._spent = deque()
        self._sent = {}
        self._tried = set()
        self._attempts = {}
        self.safety_requested = False
        if calibration is not None:
            _threshold(config, calibration, 20, 24)
        self._last_sent = self._discard_through = -1
        self.reset("init")

    def reset(self, reason):
        """Invalidate in-flight samples but never refund spent probe steps."""
        self._discard_through = self._last_sent
        self._sent.clear()
        self._trial_start = self._pending = self._candidate = None
        self._wins = self._stable = self._bad = self._slow_bad = 0
        self._fast, self._samples = [], []
        self._anchor = self._last_watermark = self._recent = None
        self._recommend = self.committed
        self.decision = dict(action="reset", reason=reason, cores=self.committed)

    def retire_to_safe(self):
        """Stop probing until restart. Consensus still schedules the future replay."""
        self.cal = None
        self.committed = self.cfg.safe_cores
        self.reset("current_unavailable")

    @property
    def trial_steps(self):
        return len(self._spent)

    @property
    def recovery_target(self):
        return self.cfg.safe_cores if self.safety_requested else self.committed

    @property
    def proposal(self):
        if self.safety_requested:
            return self.cfg.safe_cores
        if self._pending is not None:
            return self._pending
        if self._trial_start is not None:
            offset = self._last_sent + 1 + self.cfg.commit_lead_steps - self._trial_start
            return self._candidate if self.arm <= offset < 2 * self.arm else self.committed
        return self._recommend if self.cfg.mode == "shadow" else self.committed

    def propose(self):
        return self.proposal if self.cfg.mode == "adaptive" else self.committed

    def dispatched(self, step_id, cores):
        """Only count actual eligible launches, independent of telemetry lag."""
        if step_id <= self._last_sent or cores not in self.cfg.candidates:
            raise ValueError("unexpected dispatch order or core count")
        if self._sent and len(self._sent) >= self.cfg.event_ring_size:
            self.reset("telemetry_overflow")
        if self._last_sent > self._discard_through and step_id != self._last_sent + 1:
            self.reset("dispatch_gap")
        self._ordinal += 1
        while self._spent and self._spent[0] <= self._ordinal - self.cfg.trial_budget_period_steps:
            self._spent.popleft()
        self._last_sent = step_id
        self._sent[step_id] = cores
        # The vote precedes observation. An old B dispatch, a cancelled ACK
        # or a telemetry reset must never consume a safety request.
        if self.safety_requested:
            if cores == self.cfg.safe_cores:
                self.safety_requested = False
                self._pending = cores
            else:
                return
        if cores == self._pending:
            self._committed_at = self._ordinal
            self.committed = self._recommend = cores
            self._pending = self._recent = None
            self._stable = self._bad = 0
            self._fast.clear()
            self.decision = dict(action="applied", cores=cores, step_id=step_id)
        if self._trial_start is not None:
            offset = step_id - self._trial_start
            if offset < 3 * self.arm:
                self._spent.append(self._ordinal)
                expected = self._candidate if self.arm <= offset < 2 * self.arm else self.committed
                if cores != expected:
                    self.reset("arm_missed")
                return
        if cores != self.committed:
            self.reset("unplanned_dispatch")

    def _wall(self, sample):
        now = sample.completed_us
        if now is None:
            return True
        if not _positive(now) or (self._last_watermark is not None and now <= self._last_watermark):
            self.reset("watermark_order")
            return False
        self._last_watermark = now
        if self._anchor is None:
            self._anchor = sample.step_id, now
            return True
        step, start = self._anchor
        span = sample.step_id - step
        if span >= self.cfg.slow_window_steps:
            wall = (now - start) / span
            self._anchor = sample.step_id, now
            self._slow_bad = self._slow_bad + 1 if wall > 1.02 * self.cal.wall20_us else 0
            if self._slow_bad >= 2:
                self.reset("wall_regression")
                self._cool_until = self._ordinal + self.cfg.slow_window_steps
                self.safety_requested = self.cfg.mode == "adaptive"
                self.decision.update(wall_us_per_step=wall, span=span, requested=self.cfg.safe_cores)
                return False
        return True

    def _begin_trial(self, candidate):
        if not self._wins:
            self._total_trial_us = 0
            self._min_saving = float("inf")
            self._gains = []
        self._candidate = candidate
        self._trial_start = self._last_sent + 1
        self._samples = []

    def forecast(self, choice):
        """Expose the offline gate even when an entire run has no probes."""
        cfg, cal = self.cfg, self.cal
        floor = _threshold(cfg, cal, self.committed, choice)
        saving = cal.baseline_us[self.committed] - cal.baseline_us[choice]
        gain = saving / cal.baseline_us[self.committed]
        net = cal.horizon * (saving - cal.control_us) - cfg.confirmations * cal.trial_us - cal.switch_us
        return dict(threshold=floor, offline_gain=gain, predicted_net_us=net)

    def _finish_trial(self):
        result = score_aba(self._samples, self.cfg, self.cal)
        # A formal switch must pay for *all* confirmations. Charge control
        # and final switch only once over the conservative post-switch horizon.
        self._total_trial_us += result["trial_us"]
        self._min_saving = min(self._min_saving, result["ref_us"] - result["arms"][1]["mean_us"])
        net = self.cal.horizon * (self._min_saving - self.cal.control_us) - self._total_trial_us - self.cal.switch_us
        result.update(total_trial_us=self._total_trial_us, cumulative_net_us=net, passed=result["passed"] and net > 0)
        self._gains.append(result["gain"])
        if self.cal.paired_noise is not None:
            result.update(
                mean_gain=fmean(self._gains),
                paired_noise=max(self.cal.paired_noise[n] for n in (self.committed, self._candidate)),
            )
            if len(self._gains) == self.cfg.confirmations:
                result["passed"] &= result["mean_gain"] >= result["threshold"]
        self._samples, self._trial_start = [], None
        self._wins = self._wins + 1 if result["passed"] else 0
        self.decision = dict(action="score", confirmations=self._wins, **result)
        if self._wins and self._wins < self.cfg.confirmations:
            self._begin_trial(self._candidate)
            return
        if self._wins:
            self._pending = self._candidate
            self.decision["action"] = "commit_requested"
        self._wins = self._bad = 0
        self._candidate = None

    def _evaluate(self):
        cfg, cal = self.cfg, self.cal
        mean = fmean(self._fast)
        self._fast.clear()
        # Relaxation of promotion criteria must not change degradation sensitivity.
        floor = max(0.02 if cal.paired_noise is not None else 0.0, cfg.min_relative_gain, cal.noise_p95)
        if self._recent is None:
            self._recent = mean
        self._bad = self._bad + 1 if mean > self._recent * (1 + floor) else 0
        if not self._bad:
            self._recent = (3 * self._recent + mean) / 4
        if (
            self._stable < cfg.min_residence_steps
            or self._ordinal < self._cool_until
            or self._ordinal - self._committed_at < cfg.min_residence_steps
            or self._last_watermark is None
            or cfg.commit_lead_steps >= self.arm
        ):
            return
        available = [n for n in cfg.candidates if n != self.committed]
        if not available:
            return
        if self.committed == 20 and 24 in available:
            choice = 24
        else:
            choice = min(available, key=cal.baseline_us.get)
        key = self.committed, choice
        evidence = self.forecast(choice)
        offline = evidence["offline_gain"] >= evidence["threshold"]
        if cal.paired_noise is None:
            baseline, degraded = offline and key not in self._tried, self._bad == 2
        else:
            count, retry_at = self._attempts.get(key, (0, 0))
            if self._ordinal < retry_at or self._slow_bad:
                return
            baseline = offline and evidence["predicted_net_us"] > 0 and count < 3
            degraded = self._bad >= 2
            # A transient slowdown cannot justify a known slower higher tier.
            if (
                degraded
                and choice > self.committed
                and not baseline
                and not (
                    self.committed == cfg.safe_cores
                    and evidence["offline_gain"] >= 0
                    and mean > cal.baseline_us[choice] * (1 + evidence["threshold"]) + cal.control_us
                )
            ):
                lower = [n for n in available if n < self.committed]
                if not lower:
                    return
                choice = min(lower, key=cal.baseline_us.get)
                key = self.committed, choice
                count, retry_at = self._attempts.get(key, (0, 0))
                if self._ordinal < retry_at:
                    return
                evidence = self.forecast(choice)
        if not (baseline or degraded):
            return
        if len(self._spent) + 3 * self.arm * cfg.confirmations > cfg.trial_budget_steps:
            return
        self._tried.add(key)
        if cal.paired_noise is not None:
            self._attempts[key] = count + 1, self._ordinal + cfg.trial_budget_period_steps
        self.decision = dict(
            action="probe" if cfg.mode == "adaptive" else "shadow",
            candidate=choice,
            trigger="degradation" if degraded else "baseline",
            mean_us=mean,
            **evidence,
        )
        if cfg.mode == "adaptive":
            self._begin_trial(choice)
        else:
            self._recommend = choice

    def observe(self, sample):
        """Consume aligned samples in order. Late arrivals from a reset are ignored."""
        step = sample.step_id
        if step <= self._discard_through:
            return
        if step > self._last_sent:
            self.dispatched(step, sample.cores)
        if not self._sent or step != next(iter(self._sent)) or self._sent.pop(step) != sample.cores:
            self.reset("sample_order")
            return
        if self.cfg.mode not in ("shadow", "adaptive") or self.cal is None:
            return
        if (
            not all(_positive(x) for x in (sample.device_step_us, sample.kv_mean, sample.route_skew))
            or sample.route_skew < 1
            or not _matches(sample, self.cal)
        ):
            self.reset("incomparable")
            return
        if self.safety_requested or not self._wall(sample) or self._pending is not None:
            return
        if self._trial_start is not None:
            if step >= self._trial_start:
                self._samples.append(sample)
                if len(self._samples) == 3 * self.arm:
                    self._finish_trial()
            return
        if sample.cores == self.committed:
            self._stable += 1
            self._fast.append(sample.device_step_us)
            if len(self._fast) == self.cfg.fast_window_steps:
                self._evaluate()
