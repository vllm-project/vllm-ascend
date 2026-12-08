# SPDX-License-Identifier: Apache-2.0
"""Unit tests for vllm_ascend.core.kv_load_calibration (v2 static calibration).

Run with: python tests/ut/core/test_kv_load_calibration.py  (standalone runner)
or:       python -m pytest tests/ut/core/test_kv_load_calibration.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from vllm_ascend.core.kv_load_calibration import calibrate, main  # noqa: E402

LEVELS = [512, 2048, 8192, 16384, 24576, 30720]
REPEATS = 3


def _rows(arm, fn):
    return [{"H": h, "cost_ms": fn(h) + (i * 0.01 if i else 0.0), "arm": arm}
            for h in LEVELS for i in range(REPEATS)]


def test_legal_window_is_emitted():
    # LOAD-REC = -40 + 0.03H - 1.5e-6H^2 -> roots ~1.4k / ~18k
    load = _rows("load", lambda h: 100.0 + 0.03 * h)
    rec = _rows("recompute", lambda h: 140.0 + 1.5e-6 * h * h)
    res = calibrate(load, rec)
    assert res["ok"] is True, res
    assert res["pattern"] == "window"
    assert res["gates"]["window_shape"] is True
    # tau1/tau2 come from bracket linear interpolation of the observed medians,
    # NOT from the fitted-curve root (fail-closed: no extrapolation)
    assert abs(res["tau1"] - 1408) <= 128
    assert abs(res["tau2"] - 17920) <= 128
    assert res["tau1"] < res["tau2"]


def test_no_crossing_is_directional_not_window():
    load = _rows("load", lambda h: 100.0 + 0.03 * h)
    rec = _rows("recompute", lambda h: 140.0 + 0.05 * h)
    res = calibrate(load, rec)
    assert res["ok"] is False
    assert res["pattern"].startswith("no_crossing:")
    assert res["tau1"] is None and res["tau2"] is None


def test_invalid_shape_rejected():
    # only one sign change (no legal window)
    load = _rows("load", lambda h: 100.0 + 0.03 * h)
    rec = _rows("recompute", lambda h: 60.0 + 0.01 * h + 1.5e-6 * h * h)
    res = calibrate(load, rec)
    assert res["ok"] is False
    assert res["pattern"] == "invalid_shape"


def test_too_few_levels():
    load = [{"H": 512, "cost_ms": 100.0, "arm": "load"},
            {"H": 8192, "cost_ms": 300.0, "arm": "load"}]
    rec = [{"H": 512, "cost_ms": 140.0, "arm": "recompute"},
           {"H": 8192, "cost_ms": 200.0, "arm": "recompute"}]
    res = calibrate(load, rec)
    assert res["ok"] is False
    assert res["gates"]["enough_levels"] is False


def test_min_repeats_gate_blocks_noise_levels():
    # a level with a single sample -> the noise gate rejects rather than forge
    load = [{"H": h, "cost_ms": 100.0 + 0.03 * h, "arm": "load"} for h in LEVELS]
    rec = [{"H": h, "cost_ms": 140.0 + 1.5e-6 * h * h, "arm": "recompute"}
           for h in LEVELS]
    res = calibrate(load, rec)
    assert res["ok"] is False
    assert res["gates"]["repeat_samples"] is False
    assert 8192 in res["gates"]["low_repeat_levels"]


def test_clamp_is_fail_closed_unless_allow_clamp():
    # window whose high crossing (~3.5k) is below TAU2_MIN=4096
    load = _rows("load", lambda h: 100.0 + 0.08 * h)
    rec = _rows("recompute", lambda h: 150.0 + 1.8e-5 * h * h)
    res = calibrate(load, rec)
    assert res["ok"] is False
    assert res["pattern"] == "window_clamped"
    res2 = calibrate(load, rec, allow_clamp=True)
    assert res2["ok"] is True
    assert res2["gates"]["clamp_applied"] is True
    assert res2["tau2"] == 4096


def test_cli_fit_roundtrip(tmp_path=None):
    d = os.path.join(os.getcwd(), ".kc_cli_tmp") if tmp_path is None else str(tmp_path)
    os.makedirs(d, exist_ok=True)
    lp = os.path.join(d, "load.jsonl")
    rp = os.path.join(d, "rec.jsonl")
    op = os.path.join(d, "tau.json")
    with open(lp, "w", encoding="utf-8") as f:
        for row in _rows("load", lambda h: 100.0 + 0.03 * h):
            f.write(json.dumps(row) + "\n")
    with open(rp, "w", encoding="utf-8") as f:
        for row in _rows("recompute", lambda h: 140.0 + 1.5e-6 * h * h):
            f.write(json.dumps(row) + "\n")
    assert main(["fit", "--load", lp, "--recompute", rp, "--out", op]) == 0
    with open(op, encoding="utf-8") as f:
        res = json.load(f)
    assert res["ok"] is True and res["pattern"] == "window"
    assert res["gates"]["clamp_applied"] is False  # clamp marker present in gates


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("PASS", _name)
    print("ALL CALIBRATION TESTS PASSED")
