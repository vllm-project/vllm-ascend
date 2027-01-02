#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# mypy: ignore-errors
"""Generate the rare_chars golden alert baseline (review T7).

Run on a machine with the vllm_ascend dev environment (vllm + torch +
rare_feed_native built):

    cd <repo root>
    python -m tests.ut.runtime_guard.gen_rare_chars_golden

Writes ``tests/ut/runtime_guard/golden/rare_chars_v1.json``. The result
MUST be committed together with the change that altered detection output,
and the PR description must explain the diff. Never regenerate casually.
"""

from __future__ import annotations

import json
import sys
import types as _types
from pathlib import Path
from types import SimpleNamespace

# Break import cycle: rare_chars → runtime_config.__init__ → catalog → rare_chars.
# Only needed when this module is the first rare_chars importer (python -m).
# CPU hosts: vllm_ascend's import chain pulls torch_npu whose C extension
# needs the Ascend HAL runtime; stub it so the generator runs anywhere.
try:
    import torch_npu  # noqa: F401
except Exception:
    import importlib.machinery

    _tn = _types.ModuleType("torch_npu")
    _tn.__spec__ = importlib.machinery.ModuleSpec(name="torch_npu", loader=None)
    sys.modules["torch_npu"] = _tn

_CATALOG = "vllm_ascend.observability.runtime_config.detector_catalog"
if _CATALOG not in sys.modules:
    try:  # noqa: SIM105
        import vllm_ascend.observability.runtime_config.detector_catalog  # noqa: F401
    except ImportError:
        _stub = _types.ModuleType(_CATALOG)
        _stub.DETECTOR_SECTIONS = ()
        _stub.REGISTERED_DETECTOR_TYPES = ()
        _stub.DETECTOR_SCHEMAS = ()
        _stub.build_detector_defaults = lambda: {}
        _stub.detector_param_keys = lambda: {}
        _stub.validate_registered_detectors = lambda *_a, **_k: None
        sys.modules[_CATALOG] = _stub

GOLDEN_PATH = Path(__file__).parent / "golden" / "rare_chars_v1.json"

# Fixed synthetic vocabulary: id → token bytes.
#   0: "a"   1: b"\x80" (lone continuation byte)  2: "hi"
#   3: " " (leading whitespace)   4: "中" (CJK)   5: "é"
TABLE_TOKENS = [b"a", b"\x80", b"hi", b" ", "中".encode(), "é".encode()]

# Fixed logprobs (natural log) so GB scoring is deterministic.
TOP1_LP = -0.5
CHOSEN_LP = -1.0

# name → (token stream, action after the stream)
#   None   → nothing (detector state inspected only via incidents)
#   "gap"  → note_stream_gap(req) between the seeded partial and the rest
#   "finish" → finish_request(req) to flush look-ahead
CASES: dict[str, tuple[list[int], str | None]] = {
    "normal_en": ([0, 2, 0, 3, 2], None),
    "normal_cjk": ([4, 4, 3, 0, 4], None),
    "bad_utf8": ([1, 1], None),
    "bad_utf8_late": ([0, 0, 0, 1, 0], None),
    "gap_resets_decoder": ([1], "gap"),
    "oob_skipped": ([99], None),
    "finish_flush": ([1], "finish"),
}


def _incident_snapshot(alert) -> dict:
    detail = getattr(alert, "detail", {}) or {}
    return {
        "tier": detail.get("tier"),
        "reason": detail.get("reason"),
        "fired_at": detail.get("fired_at"),
    }


def run_corpus() -> dict[str, list[dict]]:
    """Run every case on a fresh detector; returns name → incident snapshots."""

    from vllm_ascend.observability.runtime_guard.detector.rare import (
        build_from_token_bytes,
        register_rare_table,
    )
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import RareCharsDetector
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    results: dict[str, list[dict]] = {}
    RequestGuardStore.reset_for_tests()
    try:
        for name, (tokens, action) in CASES.items():
            RequestGuardStore.reset_for_tests()
            key = register_rare_table(f"ut_golden_{name}", build_from_token_bytes(TABLE_TOKENS))
            det = RareCharsDetector(
                runtime_config=_golden_config(),
                runner=SimpleNamespace(tp_rank=0, input_batch=None),
            )
            det._corpus_key = key
            det._think_end_cfg = "none"
            det._think_end_id = None
            det._alert_monitor = True  # surface monitor-tier results too
            det._session.corpus_key = key
            det._session.mark_ready()
            det._ensure_engine_locked()
            req = f"g_{name}"
            RequestGuardStore.get().get_or_create(req)

            fired: list[dict] = []
            if action == "gap":
                # Seed a pending partial sequence, reset, then feed clean text.
                fired += [
                    _incident_snapshot(a)
                    for a in det.feed_precomputed(
                        req_ids=[req],
                        token_ids=[tokens[0]],
                        top1_logprobs=[TOP1_LP],
                        chosen_logprobs=[CHOSEN_LP],
                    )
                ]
                det.note_stream_gap([req])
                rest = [0, 2, 0]
            elif action == "finish":
                rest = tokens
            else:
                rest = tokens

            n = len(rest)
            if n:
                # Parallel arrays: one req_ids entry per token (duplicates are
                # the MTP contract). The previous single-id form silently
                # truncated to the first token via feed_precomputed's old
                # n = min(...) shaping, freezing a false-negative baseline
                # (review Critical 1): only finish_flush ever fired online.
                fired += [
                    _incident_snapshot(a)
                    for a in det.feed_precomputed(
                        req_ids=[req] * n,
                        token_ids=rest,
                        top1_logprobs=[TOP1_LP] * n,
                        chosen_logprobs=[CHOSEN_LP] * n,
                    )
                ]
            if action == "finish":
                alert = det.finish_request(req)
                if alert is not None:
                    fired.append(_incident_snapshot(alert))
            results[name] = fired
    finally:
        RequestGuardStore.reset_for_tests()
    # Deterministic ordering for stable diffs.
    return {
        name: sorted(results[name], key=lambda s: (s["fired_at"] or -1, s["reason"] or "")) for name in sorted(results)
    }


def _golden_config():
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    cfg = RuntimeConfig(
        config_path=Path("/tmp/rg-golden.json"),
        report_dir=Path("/tmp/rg-golden-r"),
        ensure_file=False,
        hot_reload=False,
    )
    cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
    cfg._invalidate_hot_path_gates()
    return cfg


if __name__ == "__main__":
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = run_corpus()
    GOLDEN_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {GOLDEN_PATH} ({len(data)} cases)")
