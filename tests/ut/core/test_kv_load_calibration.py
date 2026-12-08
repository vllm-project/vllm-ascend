# SPDX-License-Identifier: Apache-2.0
"""Unit tests for vllm_ascend.core.kv_load_calibration (v2 static calibration)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from vllm_ascend.core.kv_load_calibration import calibrate  # noqa: E402

LEVELS = [512, 2048, 8192, 16384, 24576, 30720]


def _rows(arm, fn):
    return [{"H": h, "cost_ms": fn(h), "arm": arm} for h in LEVELS]


def test_legal_window_is_emitted():
    # LOAD-REC = -40 + 0.03H - 1.5e-6H^2  ->  roots ~1.4k and ~18.6k
    load = _rows("load", lambda h: 100.0 + 0.03 * h)
    rec = _rows("recompute", lambda h: 140.0 + 1.5e-6 * h * h)
    res = calibrate(load, rec)
    assert res["ok"] is True, res
    assert res["pattern"] == "window"
    assert res["gates"]["observed_crossings"] is True
    assert res["gates"]["window_shape"] is True
    # roots aligned to 128
    assert abs(res["tau1"] - 1408) <= 128
    assert abs(res["tau2"] - 18560) <= 384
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
    assert res["pattern"] in ("invalid_shape",) or res["pattern"].startswith("no_crossing")


def test_too_few_levels():
    load = [{"H": 512, "cost_ms": 100.0, "arm": "load"},
            {"H": 8192, "cost_ms": 300.0, "arm": "load"}]
    rec = [{"H": 512, "cost_ms": 140.0, "arm": "recompute"},
           {"H": 8192, "cost_ms": 200.0, "arm": "recompute"}]
    res = calibrate(load, rec)
    assert res["ok"] is False
    assert res["gates"]["enough_levels"] is False


def test_cli_fit_roundtrip(tmp_path=None):
    import tempfile

    d = tmp_path or tempfile.mkdtemp()
    lp = os.path.join(str(d), "load.jsonl")
    rp = os.path.join(str(d), "rec.jsonl")
    op = os.path.join(str(d), "tau.json")
    with open(lp, "w", encoding="utf-8") as f:
        for row in _rows("load", lambda h: 100.0 + 0.03 * h):
            f.write(json.dumps(row) + "\n")
    with open(rp, "w", encoding="utf-8") as f:
        for row in _rows("recompute", lambda h: 140.0 + 1.5e-6 * h * h):
            f.write(json.dumps(row) + "\n")
    from vllm_ascend.core.kv_load_calibration import main
    rc = main(["fit", "--load", lp, "--recompute", rp, "--out", op])
    assert rc == 0
    with open(op, encoding="utf-8") as f:
        res = json.load(f)
    assert res["ok"] is True and res["pattern"] == "window"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("ALL CALIBRATION TESTS PASSED")
