"""Static KV load/recompute threshold calibration (v2).

Turns measured per-arm samples into the dual-threshold window used by
``PrefixWindowScheduler`` (``additional_config.prefix_recompute_window``).

Workflow (v2 = "calibrate once, run static"):

1. Measure both arms on the SAME H levels (a probe run against a test
   deployment; LOAD = measured load time, RECOMPUTE = measured recompute time),
   writing one JSON object per sample:
       {"H": 8192, "cost_ms": 271.3, "arm": "load" | "recompute"}
2. ``python -m vllm_ascend.core.kv_load_calibration fit \\
       --load load.jsonl --recompute recompute.jsonl --out tau.json``
3. Deploy with the emitted thresholds:
       --additional-config '{"prefix_recompute_window":
           {"enabled": true, "tau1": <tau1>, "tau2": <tau2>}}'

The calibration reports all quality gates; when no legal '-' -> '+' -> '-'
window can be observed it returns ``ok=false`` with a directional verdict and
the caller must keep the current static thresholds (no fabricated window).

Pure stdlib; unit-testable without a model or NPU.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics

VERSION = "kv_load_calibration_v1"
TAU2_MIN, TAU2_MAX = 4096, 65536
TAU1_MIN = 128
MONO_DROP_LIMIT = 0.15   # adjacent RECOMPUTE drop > 15% => contaminated run


def _polyfit(xs, ys, deg):
    """Least squares coefficients (deg=1 or 2), returns (coeffs, r2)."""
    n = len(xs)
    if n < deg + 1:
        return None, 0.0
    sx = sum(xs)
    sxx = sum(x * x for x in xs)
    sy = sum(ys)
    sxy = sum(x * y for x, y in zip(xs, ys))
    ybar = sy / n
    ss_tot = sum((y - ybar) ** 2 for y in ys)
    if deg == 1:
        denom = n * sxx - sx * sx
        if abs(denom) < 1e-12:
            return None, 0.0
        b = (n * sxy - sx * sy) / denom
        a = (sy - b * sx) / n
        ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
        return (a, b), (1 - ss_res / ss_tot if ss_tot else 0.0)
    sxxx = sum(x ** 3 for x in xs)
    sxxxx = sum(x ** 4 for x in xs)
    sxxy = sum(x * x * y for x, y in zip(xs, ys))
    M = [[n, sx, sxx], [sx, sxx, sxxx], [sxx, sxxx, sxxxx]]
    v = [sy, sxy, sxxy]
    for i in range(3):
        piv = max(range(i, 3), key=lambda k: abs(M[k][i]))
        M[i], M[piv] = M[piv], M[i]
        v[i], v[piv] = v[piv], v[i]
        if abs(M[i][i]) < 1e-12:
            return None, 0.0
        for k in range(i + 1, 3):
            f = M[k][i] / M[i][i]
            for j in range(i, 3):
                M[k][j] -= f * M[i][j]
            v[k] -= f * v[i]
    c = [0.0] * 3
    for i in range(2, -1, -1):
        c[i] = (v[i] - sum(M[i][j] * c[j] for j in range(i + 1, 3))) / M[i][i]
    ss_res = sum((y - (c[0] + c[1] * x + c[2] * x * x)) ** 2
                 for x, y in zip(xs, ys))
    return tuple(c), (1 - ss_res / ss_tot if ss_tot else 0.0)


def _aicc(xs, ys, deg, r2):
    n = len(ys)
    if n <= deg + 1:
        return float("inf")
    ss_tot = sum((y - statistics.mean(ys)) ** 2 for y in ys)
    if ss_tot == 0:
        return float("inf")
    sse = max(ss_tot * (1 - r2), 1e-12)
    lnL = -n / 2 * (math.log(2 * math.pi * sse / n) + 1)
    k = deg + 1
    return 2 * k - 2 * lnL + 2 * k * (k + 1) / max(n - k - 1, 1)


def _medians(rows, arm):
    by = {}
    for r in rows:
        if r.get("arm") != arm or r.get("cost_ms") is None:
            continue
        by.setdefault(int(r["H"]), []).append(float(r["cost_ms"]))
    return {h: statistics.median(v) for h, v in by.items()}


def _align(h):
    return int(round(h / 128.0) * 128)


def calibrate(load_rows, rec_rows, *, min_repeats: int = 3, allow_clamp: bool = False):
    """Fit both arms and return the gate verdict + thresholds (if legal).

    Gates: enough levels, per-level repeat samples (>= min_repeats, noise
    guard), RECOMPUTE monotonic, observed crossings, legal '-'->'+'->'-'
    window, and clamp honouring (unless allow_clamp). Thresholds come from
    bracket linear interpolation of the observed medians; never extrapolated
    from a fitted curve (fail-closed by design).
    """
    from collections import Counter

    def _counts(rows, arm):
        c = Counter()
        for r in rows:
            if r.get("arm") == arm and r.get("cost_ms") is not None:
                c[int(r["H"])] += 1
        return c

    load_cnt = _counts(load_rows, "load")
    rec_cnt = _counts(rec_rows, "recompute")
    load = _medians(load_rows, "load")
    rec = _medians(rec_rows, "recompute")
    common = sorted(set(load) & set(rec))

    audit = {}
    for name, tbl in (("load", load), ("recompute", rec)):
        xs = sorted(tbl)
        ys = [tbl[x] for x in xs]
        best = None
        for deg in (1, 2):
            coef, r2 = _polyfit(xs, ys, deg)
            if coef is None or r2 < 0.5:
                continue
            aic = _aicc(xs, ys, deg, r2)
            if best is None or aic < best[3]:
                best = (deg, coef, r2, aic)
        audit[name] = ({"deg": best[0], "coef": [round(c, 6) for c in best[1]],
                        "r2": round(best[2], 4)} if best else None)

    gates = {}
    res = {"version": VERSION, "ok": False, "gates": gates, "fits_audit": audit,
           "levels": {"H": common,
                      "load_median_ms": [round(load[h], 3) for h in common],
                      "recompute_median_ms": [round(rec[h], 3) for h in common]}}

    if len(common) < 3:
        gates["enough_levels"] = False
        res["reason"] = f"only {len(common)} common levels (need >=3)"
        return res
    gates["enough_levels"] = True

    low_repeat = [h for h in common
                  if min(load_cnt.get(h, 0), rec_cnt.get(h, 0)) < min_repeats]
    gates["repeat_samples"] = (not low_repeat)
    if low_repeat:
        gates["min_repeats"] = min_repeats
        gates["low_repeat_levels"] = low_repeat
        res["reason"] = ("insufficient repeats (need >=%d) at levels: %s"
                         % (min_repeats, low_repeat))
        return res

    drops = []
    for h0, h1 in zip(common, common[1:]):
        if rec[h1] < rec[h0] * (1.0 - MONO_DROP_LIMIT):
            drops.append({"from": h0, "to": h1,
                          "pct": round((rec[h1] / rec[h0] - 1.0) * 100, 2)})
    gates["recompute_monotonic"] = not drops
    if drops:
        res["reason"] = f"RECOMPUTE non-monotonic drops >15%: {drops}"
        res["monotonicity_violations"] = drops
        return res

    signs = [(h, 1 if (load[h] - rec[h]) > 1e-9 else
              (-1 if (load[h] - rec[h]) < -1e-9 else 0)) for h in common]
    changes = []
    for (h0, s0), (h1, s1) in zip(signs, signs[1:]):
        if s0 * s1 < 0:
            d0, d1 = load[h0] - rec[h0], load[h1] - rec[h1]
            root = h0 + (h1 - h0) * (d0 / (d0 - d1))
            changes.append({"left_H": h0, "right_H": h1,
                            "left_sign": s0, "right_sign": s1,
                            "root": root,
                            "kind": "low_to_high" if s0 < 0 < s1 else "high_to_low"})
    res["observed_sign_changes"] = changes

    low2high = [c for c in changes if c["kind"] == "low_to_high"]
    high2low = [c for c in changes if c["kind"] == "high_to_low"]
    legal_window = (len(changes) == 2
                    and len(low2high) == 1 and len(high2low) == 1
                    and low2high[0]["root"] < high2low[0]["root"])
    gates["observed_crossings"] = len(changes) > 0
    gates["window_shape"] = legal_window

    if legal_window:
        tau1 = _align(low2high[0]["root"])
        tau2 = _align(high2low[0]["root"])
        clamped = False
        if tau2 < TAU2_MIN:
            tau2, clamped = TAU2_MIN, True
        if tau2 > TAU2_MAX:
            tau2, clamped = TAU2_MAX, True
        tau1 = max(TAU1_MIN, min(tau1, tau2 - 128))
        gates["clamp_applied"] = clamped
        gates["tau1_below_tau2"] = tau1 < tau2
        if not (tau1 < tau2):
            res["reason"] = "tau1 >= tau2 after clamp"
            return res
        if clamped and not allow_clamp:
            gates["clamp_accepted"] = False
            res.update({"ok": False, "pattern": "window_clamped",
                        "tau1": None, "tau2": None,
                        "reason": ("observed tau2=%.0f was clamped to %d; "
                                   "re-run with --allow-clamp to deploy it"
                                   % (high2low[0]["root"], tau2))})
            return res
        gates["clamp_accepted"] = not clamped or allow_clamp
        res.update({"ok": True, "pattern": "window", "tau1": tau1, "tau2": tau2})
    elif not changes:
        direction = ("load_all" if all(s < 0 for _, s in signs) else
                     ("recompute_all" if all(s > 0 for _, s in signs) else "unstable"))
        gates["directional"] = direction
        res.update({"ok": False, "pattern": f"no_crossing:{direction}",
                    "tau1": None, "tau2": None,
                    "reason": f"no observed crossing in measured domain ({direction})"})
    else:
        res.update({"ok": False, "pattern": "invalid_shape",
                    "tau1": None, "tau2": None,
                    "reason": "observed sign changes do not form the legal "
                              "'-' -> '+' -> '-' window shape"})
    return res


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vllm_ascend.core.kv_load_calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit both arms and emit tau1/tau2")
    f.add_argument("--load", required=True, help="JSONL: {H, cost_ms, arm:'load'}")
    f.add_argument("--recompute", required=True,
                   help="JSONL: {H, cost_ms, arm:'recompute'}")
    f.add_argument("--out", default="tau.json")
    f.add_argument("--min-repeats", type=int, default=3,
                   help="require >=N samples per measured level (noise gate)")
    f.add_argument("--allow-clamp", action="store_true",
                   help="deploy thresholds even when the clamp moved tau2 "
                        "materially (otherwise fail-closed)")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        res = calibrate(_load_jsonl(a.load), _load_jsonl(a.recompute),
                        min_repeats=a.min_repeats, allow_clamp=a.allow_clamp)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(json.dumps({"ok": res["ok"], "pattern": res.get("pattern"),
                          "tau1": res.get("tau1"), "tau2": res.get("tau2"),
                          "clamp_applied": res["gates"].get("clamp_applied", False)}))
        return 0 if res["ok"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
