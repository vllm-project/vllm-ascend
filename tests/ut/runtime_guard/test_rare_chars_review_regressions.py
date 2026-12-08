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
"""Regressions for rare_chars review findings 1–17."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

# Break import cycle: rare_chars → runtime_config.__init__ → catalog → rare_chars.
# Only needed when this module is the first rare_chars importer (e.g. --noconftest).
_CATALOG = "vllm_ascend.observability.runtime_config.detector_catalog"
if _CATALOG not in sys.modules:
    _stub = types.ModuleType(_CATALOG)
    _stub.DETECTOR_SECTIONS = ()
    _stub.REGISTERED_DETECTOR_TYPES = ()
    _stub.DETECTOR_SCHEMAS = ()
    _stub.build_detector_defaults = lambda: {}
    _stub.detector_param_keys = lambda: {}
    _stub.validate_registered_detectors = lambda *_a, **_k: None
    sys.modules[_CATALOG] = _stub

from vllm_ascend.observability.runtime_guard.detector.rare import (  # noqa: E402
    CONFIG_RARE,
    RareDetector,
    build_from_token_bytes,
    rare_native,
    rare_vocab,
    register_rare_table,
)
from vllm_ascend.observability.runtime_guard.detector.rare.rare_vocab import CI  # noqa: E402
from vllm_ascend.observability.runtime_guard.detector.rare_chars import RareCharsDetector  # noqa: E402
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor  # noqa: E402
from vllm_ascend.observability.runtime_guard.state import RequestGuardStore  # noqa: E402


def _require_native() -> None:
    rare_native._NATIVE_EXT = None
    rare_native._NATIVE_EXT_TRIED = False
    rare_native._MOD = None
    rare_native._MOD_TRIED = False
    if rare_native._load_native_ext() is None:
        pytest.skip("rare_feed_native not built")


def test_piece_to_bytes_sentencepiece_not_gpt2_alphabet():
    """#1: SP/Unigram pieces are UTF-8; ▁ is whitespace — not GPT-2 byte map."""
    b = rare_vocab._piece_to_bytes("\u2581m\u00e9lange", byte_level=False, bd={})
    assert b == " m\u00e9lange".encode()
    table = build_from_token_bytes([b], special_ids=set())
    assert bool(table["lead"][0]) is True
    assert bool(table["u8"][0]) is False


def test_build_from_tokenizer_captures_special_before_backend_swap():
    """#11: HF wrapper specials must survive backend_tokenizer swap."""

    class _Backend:
        def get_vocab_size(self):
            return 3

        def id_to_token(self, i):
            return ["a", "b", "<s>"][i]

    class _HF:
        all_special_ids = [2]
        added_tokens_decoder = {2: SimpleNamespace(special=True)}
        backend_tokenizer = _Backend()

    table = rare_vocab.build_from_tokenizer(_HF())
    assert int(table["rcls"][2]) == CI["special"]


def test_json_byte_level_detection():
    """#1: tokenizer.json ByteLevel pretokenizer opts into GPT-2 map."""
    meta = {"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False}}
    assert rare_vocab._is_byte_level_bpe(tokenizer_json_meta=meta) is True
    assert rare_vocab._is_byte_level_bpe(tokenizer_json_meta={"pre_tokenizer": {"type": "Metaspace"}}) is False


def test_mask_chunked_prefill_mismatch_masks_all():
    """G2: shape mismatch must fail closed (all -1) with a warning, not pass rows."""
    import logging

    from ._helpers import capture_logger_text

    ids = torch.tensor([[7, 8], [9, 10]], dtype=torch.int64)
    ns = torch.tensor([2], dtype=torch.int32)  # 1 row vs 2 sampled rows
    with capture_logger_text("vllm_ascend.observability.runtime_guard.processor_rare", logging.WARNING) as buf:
        out = RuntimeGuardProcessor._mask_chunked_prefill_tokens(ids, ns)
    assert out.tolist() == [[-1, -1], [-1, -1]]
    assert "fail-closed" in buf.getvalue()


def test_a2a_symbols_missing_warns(monkeypatch):
    """G10: a future vLLM rename must not silently kill batch-sharded coverage."""
    import logging

    import vllm_ascend.observability.runtime_guard.hooks_rare as hooks_rare_mod

    from ._helpers import capture_logger_text

    ns: dict = {}
    exec("def sample(*a, **k):\n    return None\n", ns)  # globals without a2a symbols
    monkeypatch.setattr(hooks_rare_mod, "GPUModelRunner", SimpleNamespace(sample=ns["sample"]))
    runner = SimpleNamespace(
        model=SimpleNamespace(compute_logits=lambda *a, **k: None),
        runtime_guard=None,
    )
    with (
        capture_logger_text("vllm_ascend.observability.runtime_guard.hooks_rare", logging.WARNING) as buf,
        hooks_rare_mod.wrap_compute_logits_for_pre_sample(runner, None),
    ):
        pass
    assert "batch-sharded sampling will NOT be covered" in buf.getvalue()


def test_mask_chunked_prefill_zeros_num_sampled():
    """#8: num_sampled==0 rows become -1 so phantoms never enter rare_chars."""
    ids = torch.tensor([[7, 8], [9, 10]], dtype=torch.int64)
    ns = torch.tensor([2, 0], dtype=torch.int32)
    out = RuntimeGuardProcessor._mask_chunked_prefill_tokens(ids, ns)
    assert out.tolist() == [[7, 8], [-1, -1]]


def test_rare_cu_num_logits_prefers_device_when_np_stale():
    """#4: adaptive verification leaves cu_num_logits_np pre-compacted."""
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace(input_batch=None)
    p._last_input_batch = SimpleNamespace(
        cu_num_logits_np=np.asarray([0, 10], dtype=np.int64),  # stale total
        cu_num_logits=np.asarray([0, 3], dtype=np.int64),  # true device layout
    )
    got = p._rare_cu_num_logits(num_logit_rows=3)
    assert list(got) == [0, 3]


def test_accept_rare_feed_rejects_reaped_and_force_cleared():
    """#6: late feed must not resurrect after reap / force-clear."""
    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("live")
        assert store.accept_rare_feed("live") is True
        # S2: unknown ids are rejected — every legal feed pins first, so a
        # stateless id is a late job for an already-cleared request.
        assert store.accept_rare_feed("never-seen") is False

        store.get_or_create("cleared")
        store.mark_finished(["cleared"], wave=1)
        store.add_rare_feed_jobs(["cleared"])
        store.max_deferred_waves = 1
        assert store.list_reapable(current_wave=100) == ["cleared"]
        assert store.accept_rare_feed("cleared") is False

        store.clear("cleared")
        assert store.accept_rare_feed("cleared") is False  # reaped
    finally:
        RequestGuardStore.reset_for_tests()


def test_ring_eviction_still_rejects_force_cleared_late_feed():
    """S2: ring eviction must not re-open the resurrection window."""
    RequestGuardStore.reset_for_tests()
    try:
        from vllm_ascend.observability.runtime_guard.state import REAPED_RING_MAX

        store = RequestGuardStore.get()
        store.get_or_create("victim")
        store.mark_finished(["victim"], wave=1)
        store.add_rare_feed_jobs(["victim"])  # pin → defer path
        store.max_deferred_waves = 1
        assert store.list_reapable(current_wave=2) == ["victim"]  # force-clear fires
        store.clear("victim")
        # Evict the victim from the bounded ring with noise reaps.
        for i in range(REAPED_RING_MAX + 8):
            rid = f"noise{i}"
            store.get_or_create(rid)
            store.mark_finished([rid], wave=2)
            store.clear(rid)
        assert "victim" not in store._reaped_set  # evicted from the ring
        assert store.accept_rare_feed("victim") is False  # force_cleared still guards
        assert store.add_rare_feed_jobs(["victim"]) is None  # late pin creates nothing
        assert store.get_state("victim") is None  # no orphan state
    finally:
        RequestGuardStore.reset_for_tests()


def test_zombie_revival_keeps_ring_and_set_in_sync():
    """G9: zombie revival then re-reap must not duplicate ring entries."""
    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.get_or_create("z")
        store.mark_finished(["z"], wave=1)
        store.clear("z")
        assert store._reaped_ring.count("z") == 1

        store.append_output_ids("z", [9])  # zombie revival (late async append)
        assert "z" not in store._reaped_set  # revived: reaped mark dropped
        store.clear("z")  # re-reap
        assert store._reaped_ring.count("z") == 1  # exactly one entry, not two
        assert "z" in store._reaped_set
        # Invariant after arbitrary churn: set and ring stay 1:1.
        assert len(store._reaped_set) == len(set(store._reaped_ring))
    finally:
        RequestGuardStore.reset_for_tests()


def test_dropped_step_batch_notes_stream_gap(monkeypatch):
    """G1: dropping a leaked step batch must reset the decoder (stream hole)."""
    import torch

    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda *a, **k: SimpleNamespace(record=lambda *a, **k: None, synchronize=lambda: None),
    )
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace(main_stream=None)
    p._step_rare_batch = SimpleNamespace(
        ready_event=SimpleNamespace(synchronize=lambda: None),
        device_logprobs=None,
        device_token_ids=None,
        slots_per_req=1,
        cu_num_logits=None,
    )
    noted: list = []
    p._note_rare_stream_gap = lambda ids=None: noted.append(ids)

    p._stash_rare_batch(object())

    assert noted == [None]  # leak branch fired a stream-gap note


def test_collect_failure_notes_stream_gap(monkeypatch):
    """G1: an exception after align must reset the decoder too."""
    import torch

    import vllm_ascend.observability.runtime_guard.hooks as hooks_mod

    monkeypatch.setattr(hooks_mod, "is_async_output_rank", lambda: True)
    noted: list = []
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace()
    p._note_rare_stream_gap = lambda ids=None: noted.append(ids)

    def _boom(*a, **k):
        raise RuntimeError("mask boom")

    monkeypatch.setattr(RuntimeGuardProcessor, "_mask_chunked_prefill_tokens", staticmethod(_boom))

    p._schedule_rare_collect(torch.zeros(2, 4), torch.zeros(2, dtype=torch.int64))

    assert noted == [None]


def test_note_stream_gap_clears_decoder_hold():
    """#3: skipped feed resets UTF-8 decoder + look-ahead hold."""
    _require_native()
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    try:
        cfg = RuntimeConfig(
            config_path=Path("/tmp/rg-rare-gap.json"),
            report_dir=Path("/tmp/rg-rare-gap-r"),
            ensure_file=False,
            hot_reload=False,
        )
        cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
        cfg._invalidate_hot_path_gates()
        key = register_rare_table("ut_gap", build_from_token_bytes([b"a", b"\x80", b"hi"]))
        det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
        det._corpus_key = key
        det._think_end_cfg = "none"
        det._think_end_id = None
        det._alert_monitor = False
        det._session.corpus_key = key
        det._session.mark_ready()
        det._ensure_engine_locked()
        # S2 contract: every legal feed pins the request in the Store first.
        store = RequestGuardStore.get()
        store.get_or_create("r0")
        # Seed a row with non-zero decoder / hold state.
        alerts = det.feed_precomputed(
            req_ids=["r0"],
            token_ids=[1],
            top1_logprobs=[0.0],
            chosen_logprobs=[0.0],
        )
        assert isinstance(alerts, list)
        row = det._row_by_req["r0"]
        batch = det._row_batch
        batch._dec_n[row] = 2
        batch._has_hold[row] = True
        batch._hold_id[row] = 7
        det.note_stream_gap(["r0"])
        assert int(batch._dec_n[row]) == 0
        assert bool(batch._has_hold[row]) is False
        assert int(batch._hold_id[row]) == -1
    finally:
        RequestGuardStore.reset_for_tests()


def test_mtp_duplicate_req_allocates_one_row():
    """#10: one feed with the same missing req_id twice → one native row."""
    _require_native()
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    try:
        cfg = RuntimeConfig(
            config_path=Path("/tmp/rg-rare-mtp.json"),
            report_dir=Path("/tmp/rg-rare-mtp-r"),
            ensure_file=False,
            hot_reload=False,
        )
        cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
        cfg._invalidate_hot_path_gates()
        key = register_rare_table("ut_mtp", build_from_token_bytes([b"a", b"b", b"c"]))
        det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0, input_batch=None))
        det._corpus_key = key
        det._think_end_cfg = "none"
        det._think_end_id = None
        det._alert_monitor = False
        det._session.corpus_key = key
        det._session.mark_ready()
        det._ensure_engine_locked()
        store = RequestGuardStore.get()
        store.get_or_create("r")
        det.feed_precomputed(
            req_ids=["r", "r"],
            token_ids=[0, 1],
            top1_logprobs=[0.0, 0.0],
            chosen_logprobs=[0.0, 0.0],
        )
        assert list(det._row_by_req.keys()) == ["r"]
        assert len(det._states) == 1
    finally:
        RequestGuardStore.reset_for_tests()


def test_feed_precomputed_rejects_mismatched_parallel_arrays():
    """Review Critical 1: mismatched parallel arrays must fail loudly.

    The old n = min(...) shaping silently truncated a single-req-id feed to
    its first token, which froze a false-negative golden baseline (only
    finish_flush fired online). The raise happens before any state change, so
    the detector stays consistent for later feeds; production callers wrap
    feed_precomputed in try/except (fail closed, logged).
    """
    _require_native()
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    try:
        cfg = RuntimeConfig(
            config_path=Path("/tmp/rg-rare-guard.json"),
            report_dir=Path("/tmp/rg-rare-guard-r"),
            ensure_file=False,
            hot_reload=False,
        )
        cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
        cfg._invalidate_hot_path_gates()
        key = register_rare_table("ut_guard", build_from_token_bytes([b"a", b"\x80", b"b"]))
        det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0, input_batch=None))
        det._corpus_key = key
        det._think_end_cfg = "none"
        det._think_end_id = None
        det._alert_monitor = False
        det._session.corpus_key = key
        det._session.mark_ready()
        det._ensure_engine_locked()
        store = RequestGuardStore.get()
        store.get_or_create("r")

        # The historical generator shape: one req id, two tokens.
        with pytest.raises(ValueError, match="parallel arrays"):
            det.feed_precomputed(
                req_ids=["r"],
                token_ids=[0, 1],
                top1_logprobs=[0.0, 0.0],
                chosen_logprobs=[0.0, 0.0],
            )
        for bad in (
            {"req_ids": ["r"]},
            {"top1_logprobs": [0.0]},
            {"chosen_logprobs": [0.0]},
        ):
            kw = {
                "req_ids": ["r", "r"],
                "token_ids": [0, 1],
                "top1_logprobs": [0.0, 0.0],
                "chosen_logprobs": [0.0, 0.0],
            }
            kw.update(bad)
            with pytest.raises(ValueError, match="parallel arrays"):
                det.feed_precomputed(**kw)

        # The raise fired before any row allocation: no partial state.
        assert det._row_by_req == {}
        assert det._states == {}

        # A well-formed feed still works afterwards (detector not corrupted).
        det.feed_precomputed(
            req_ids=["r", "r"],
            token_ids=[0, 1],
            top1_logprobs=[0.0, 0.0],
            chosen_logprobs=[0.0, 0.0],
        )
        assert list(det._row_by_req.keys()) == ["r"]
    finally:
        RequestGuardStore.reset_for_tests()


def test_incident_tier_from_result_not_reason_substring():
    """#9: monitor tier comes from which Result fired, not 'gb>' in reason text."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.detector.rare.result import Result

    cfg = RuntimeConfig(
        config_path=Path("/tmp/rg-rare-tier.json"),
        report_dir=Path("/tmp/rg-rare-tier-r"),
        ensure_file=False,
        hot_reload=False,
    )
    cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
    det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det._alert_monitor = True
    det._corpus_key = "ut"
    req_state = SimpleNamespace(alerted=False, last_reason="", tokens_seen=3, recent=[])
    strict = Result(is_ill=False)
    monitor = Result(is_ill=True, reason="rule5", fired_at=1)
    alert = det._incident_from_row(
        req_state,
        strict_result=strict,
        monitor_result=monitor,
        req_id="r",
        req_idx=0,
        token_id=1,
        top1=0.0,
        chosen=0.0,
        log_leader=False,
        source="ut",
    )
    assert alert is not None
    assert alert.detail["tier"] == "monitor"


def test_hot_enable_warmup_runs_outside_feed_lock(tmp_path: Path):
    """#12: first feed after hot-enable must not call _warmup_locked under lock."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    cfg = RuntimeConfig(
        config_path=tmp_path / "c.json",
        report_dir=tmp_path / "r",
        ensure_file=True,
        hot_reload=False,
    )
    cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
    cfg._invalidate_hot_path_gates()
    det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    held: dict[str, bool] = {}

    def _warmup(tokenizer=None):
        # feed_precomputed must call warmup() before taking self._lock.
        held["called"] = True
        det._session.mark_failed()  # fail closed for this UT (no tokenizer)
        raise RuntimeError("no tokenizer in ut")

    det.warmup = _warmup  # type: ignore[method-assign]
    out = det.feed_precomputed(req_ids=["r"], token_ids=[1], top1_logprobs=[0.0], chosen_logprobs=[0.0])
    assert out == []
    assert held.get("called") is True


def test_native_feed_rejects_non_fs_gate():
    """#14: NativeFeed must not silently diverge from gate='full'."""
    _require_native()
    key = register_rare_table("ut_gate", build_from_token_bytes([b"a", b"b"]))
    det = RareDetector(key, CONFIG_RARE, think_end=None)
    det.gate = "full"
    with pytest.raises(RuntimeError, match="gate='fs'"):
        rare_native.NativeFeed(det)


def test_feed_queue_start_sets_started_after_thread_start(monkeypatch):
    """#5: _started stays false if Thread.start raises."""
    from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
        RareLogprobFeedQueue,
        shutdown_rare_logprob_feed_queue,
    )

    shutdown_rare_logprob_feed_queue()
    q = RareLogprobFeedQueue()

    class BoomThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("no threads")

    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.rare_logprob_feed.threading.Thread",
        BoomThread,
    )
    with pytest.raises(RuntimeError, match="no threads"):
        q.start()
    assert q._started is False


def test_compute_top1_has_triton_fail_closed(monkeypatch):
    """#17: without Triton, raise once — do not spam every step."""
    import importlib.util
    from pathlib import Path as _Path

    # Load the module by path to avoid heavy ops/device_config import chains.
    path = _Path("vllm_ascend/observability/runtime_guard/detector/rare/narrow_collect.py").resolve()
    # Minimal stubs so the module body can import.
    monkeypatch.setitem(
        sys.modules,
        "vllm.logger",
        SimpleNamespace(logger=SimpleNamespace(warning=lambda *a, **k: None)),
    )
    name = "ut_rare_narrow_collect_isolated"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    lp = importlib.util.module_from_spec(spec)
    # @triton.jit must be a no-op decorator when triton is stubbed.
    sys.modules[name] = lp

    def _jit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def deco(fn):
            return fn

        return deco

    triton_stub = SimpleNamespace(
        jit=_jit,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (max(int(n) - 1, 0).bit_length()),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.triton_utils",
        SimpleNamespace(HAS_TRITON=False, tl=SimpleNamespace(), triton=triton_stub),
    )
    spec.loader.exec_module(lp)
    monkeypatch.setattr(lp, "HAS_TRITON", False)
    monkeypatch.setattr(lp, "_NARROW_COLLECT_UNAVAILABLE_LOGGED", False)
    with pytest.raises(RuntimeError, match="requires Triton"):
        lp.compute_top1_and_chosen_logprobs(torch.zeros(1, 4), torch.zeros(1, dtype=torch.int64))
    assert lp._NARROW_COLLECT_UNAVAILABLE_LOGGED is True
    with pytest.raises(RuntimeError, match="requires Triton"):
        lp.compute_top1_and_chosen_logprobs(torch.zeros(1, 4), torch.zeros(1, dtype=torch.int64))


def test_feed_submit_failure_unpins_and_notes_gap():
    """#5/#3: exception after pin must unpin and note stream gap."""
    RequestGuardStore.reset_for_tests()
    try:
        from vllm_ascend.observability.runtime_guard.rare_logprob_feed import RareLogprobBatch

        p = object.__new__(RuntimeGuardProcessor)
        p.runner = SimpleNamespace()
        p.detectors = MagicMock()
        noted: list[list[str]] = []
        p.detectors.get.return_value = SimpleNamespace(note_stream_gap=lambda ids: noted.append(list(ids)))
        p._reap_finished_requests = lambda: None  # type: ignore[method-assign]
        store = RequestGuardStore.get()
        store.get_or_create("a")

        ready_event = MagicMock()
        batch = RareLogprobBatch(device_logprobs=object(), ready_event=ready_event)
        output = SimpleNamespace(req_ids=["a"], sampled_token_ids=None)

        # Force the queue path to raise after pins are taken.
        import vllm_ascend.observability.runtime_guard.rare_logprob_feed as feed_mod

        real_get = feed_mod.get_rare_logprob_feed_queue

        class BoomQ:
            def submit(self, job):
                raise RuntimeError("submit boom")

        feed_mod.get_rare_logprob_feed_queue = lambda: BoomQ()  # type: ignore
        try:
            p.feed_rare_logprobs(output, batch=batch)
        finally:
            feed_mod.get_rare_logprob_feed_queue = real_get  # type: ignore

        assert store.get_state("a").rare_feed_jobs == 0
        assert noted and noted[0] == ["a"]
        ready_event.synchronize.assert_called()
    finally:
        RequestGuardStore.reset_for_tests()


def test_rebind_rows_clears_states():
    """G4: a stale ``alerted=True`` must not swallow alerts after a rebind."""
    _require_native()
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsReqState,
        RareCharsSession,
    )

    key = register_rare_table("ut_rebind", build_from_token_bytes([b"a", b"b"]))
    det = RareDetector(key, CONFIG_RARE, think_end=None)
    sess = RareCharsSession()
    sess.states["r"] = RareCharsReqState(alerted=True)

    sess.rebind_rows(det, (key, "fp", None))

    assert sess.states == {}


def test_engine_key_includes_corpus_and_think_end():
    """G3 (revised): corpus and think_end are the rebind triggers.

    The old rare.json content fingerprint was removed from the key: it was
    cached once per session and never recomputed, so it could not observe a
    runtime edit (rare.json ships with the package and is not hot-reloadable).
    An engine rebuild always re-reads rare.json via _load_rare_algo_config(),
    which is where algorithm edits take effect.
    """
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import RareCharsSession

    det = object.__new__(RareCharsDetector)
    det._session = RareCharsSession()
    det._session.corpus_key = "served:A"
    det._think_end_id = None

    k1 = det._engine_key_locked()
    assert k1 == ("served:A", None)

    det._session.corpus_key = "served:B"
    assert det._engine_key_locked() != k1  # table change rebinds

    det._session.corpus_key = "served:A"
    det._think_end_id = 12345
    k3 = det._engine_key_locked()
    assert k3 == ("served:A", 12345)  # think_end change rebinds
    assert k3 != k1

    # The key never consults rare.json content: no fingerprint attribute.
    assert not hasattr(det._session, "algo_fp")


def test_feed_interval_comes_from_packaged_rare_json():
    """Review Major 3 (option B): the knob ships in rare.json, read at bind."""
    _require_native()
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    try:
        cfg = RuntimeConfig(
            config_path=Path("/tmp/rg-rare-fi.json"),
            report_dir=Path("/tmp/rg-rare-fi-r"),
            ensure_file=False,
            hot_reload=False,
        )
        cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
        cfg._invalidate_hot_path_gates()
        key = register_rare_table("ut_fi", build_from_token_bytes([b"a"]))
        det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0, input_batch=None))
        det._corpus_key = key
        det._think_end_cfg = "none"
        det._think_end_id = None
        det._alert_monitor = False
        det._session.corpus_key = key
        det._session.mark_ready()
        det._ensure_engine_locked()
        # The engine bind read the packaged rare.json: default 1 (per-step).
        assert det.feed_interval == 1

        det._session.feed_interval = 5
        assert det.feed_interval == 5  # engine-bind snapshot
        det._session.feed_interval = 0
        assert det.feed_interval == 1  # clamped
        det._session.feed_interval = "junk"
        assert det.feed_interval == 1  # unparseable → default
    finally:
        RequestGuardStore.reset_for_tests()


def test_warmup_builds_table_outside_feed_lock():
    """G6: the slow table build must not run under ``_lock``."""
    import contextlib

    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    try:
        cfg = RuntimeConfig(
            config_path=Path("/tmp/rg-g6.json"),
            report_dir=Path("/tmp/rg-g6-r"),
            ensure_file=False,
            hot_reload=False,
        )
        cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
        cfg._invalidate_hot_path_gates()
        det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
        locked_during_build: list[bool] = []

        def _probe_locked() -> bool:
            acquired = det._lock.acquire(blocking=False)
            if acquired:
                det._lock.release()
                return False
            return True

        def _fake_build(tokenizer=None):
            locked_during_build.append(_probe_locked())
            raise RuntimeError("stop after recording")

        det._build_table_unlocked = _fake_build  # type: ignore[method-assign]
        with contextlib.suppress(Exception):
            det.warmup(None)

        assert locked_during_build == [False]
        assert det.warmup_failed is True  # failure still latches (fail closed)
    finally:
        RequestGuardStore.reset_for_tests()


def test_finish_incident_req_idx_matches_batch_position():
    """G5: finish incidents must attribute the request's real batch slot."""
    import threading

    from vllm_ascend.observability.runtime_guard.detector.rare.result import Result
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsReqState,
        RareCharsSession,
    )

    det = object.__new__(RareCharsDetector)
    det._lock = threading.RLock()
    det._session = RareCharsSession()
    det._runner = SimpleNamespace(
        tp_rank=0,
        input_batch=SimpleNamespace(req_ids=["a", "b", "c"]),
        runtime_guard=None,
    )
    det._copy_recent = lambda *a: None  # type: ignore[method-assign]
    sess = det._session
    sess.states["b"] = RareCharsReqState()
    sess.row_by_req["b"] = 0
    sess.row_batch = MagicMock()
    sess.row_batch.finish_row.return_value = Result(is_ill=True, reason="bad_utf8", fired_at=1)
    sess.row_batch.monitor_at.return_value = Result()

    alert = det.finish_request("b")

    assert alert is not None
    assert alert.req_idx == 1  # "b" sits at index 1, not 0


def test_persistent_feed_failure_latches_off():
    """G7: 32 consecutive runtime feed failures must fail closed."""
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsSession,
    )

    det = object.__new__(RareCharsDetector)
    det._feed_fail = 0
    det._session = RareCharsSession()

    det._note_feed_failure(RuntimeError("boom"))
    assert det._feed_fail == 1
    assert det._session.warmup_failed is False  # single failure only warns

    for _ in range(31):
        det._note_feed_failure(RuntimeError("boom"))
    assert det._session.warmup_failed is True  # 32 consecutive → latched

    det._feed_fail = 0  # a later success resets the streak
    det._note_feed_failure(RuntimeError("boom"))
    assert det._session.warmup_failed is True  # latch sticks until off/on


def test_idle_engine_finish_feed_flushes_reap():
    """F7/finding 7: the feed worker's finally must trigger reap on idle engines."""
    import vllm_ascend.observability.runtime_guard.rare_logprob_feed as feed_mod
    from vllm_ascend.observability.runtime_guard.rare_logprob_feed import RareLogprobBatch

    RequestGuardStore.reset_for_tests()
    try:
        p = object.__new__(RuntimeGuardProcessor)
        p.runner = SimpleNamespace()
        p.detectors = MagicMock()
        reap_calls: list[int] = []
        p._reap_finished_requests = lambda: reap_calls.append(1)  # type: ignore[method-assign]
        p._copy_rare_batch_to_host = lambda batch: None  # copied=None skips pack/feed
        store = RequestGuardStore.get()
        store.get_or_create("a")
        store.mark_finished(["a"], wave=1)

        class SyncQ:
            def submit(self, job):
                job()
                return True

        real_get = feed_mod.get_rare_logprob_feed_queue
        feed_mod.get_rare_logprob_feed_queue = lambda: SyncQ()  # type: ignore
        try:
            batch = RareLogprobBatch(device_logprobs=object(), ready_event=MagicMock())
            out = SimpleNamespace(req_ids=["a"], sampled_token_ids=None)
            p.feed_rare_logprobs(out, batch=batch)
        finally:
            feed_mod.get_rare_logprob_feed_queue = real_get  # type: ignore

        assert reap_calls, "finish-feed finally must schedule reap after the last pin drops"
        assert store.get_state("a").rare_feed_jobs == 0  # pin drained before reap
    finally:
        RequestGuardStore.reset_for_tests()


def test_native_oob_skip_notes_stream_gap():
    """F3: OOB token ids skipped by native apply_token must reset the decoder."""
    _require_native()
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    try:
        cfg = RuntimeConfig(
            config_path=Path("/tmp/rg-rare-oob.json"),
            report_dir=Path("/tmp/rg-rare-oob-r"),
            ensure_file=False,
            hot_reload=False,
        )
        cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
        cfg._invalidate_hot_path_gates()
        key = register_rare_table("ut_oob", build_from_token_bytes([b"a", b"\x80", b"hi"]))
        det = RareCharsDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0, input_batch=None))
        det._corpus_key = key
        det._think_end_cfg = "none"
        det._think_end_id = None
        det._alert_monitor = False
        det._session.corpus_key = key
        det._session.mark_ready()
        det._ensure_engine_locked()
        store = RequestGuardStore.get()
        store.get_or_create("r0")

        # Allocate the row with a legal token first (a lone  decodes to an
        # immediate U+FFFD, so it does not seed a pending sequence by itself).
        det.feed_precomputed(req_ids=["r0"], token_ids=[0], top1_logprobs=[0.0], chosen_logprobs=[0.0])
        row = det._row_by_req["r0"]
        det._row_batch._dec_n[row] = 2  # manual pending partial sequence

        # An OOB id (V=3 here, 99 is outside) is skipped by native apply_token.
        det.feed_precomputed(req_ids=["r0"], token_ids=[99], top1_logprobs=[0.0], chosen_logprobs=[0.0])
        assert int(det._row_batch._dec_n[row]) == 0  # F3: skipped feed resets decoder
    finally:
        RequestGuardStore.reset_for_tests()


def test_submit_rare_feed_sync_takes_batch_and_feeds_immediately():
    """G8: the sync-path hook takes the stashed batch and feeds it once."""
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace(runtime_guard=p)
    feeds: list = []
    p.feed_rare_logprobs = lambda output, batch=None: feeds.append((output, batch))  # type: ignore[method-assign]
    batch = SimpleNamespace(ready_event=SimpleNamespace(synchronize=lambda: None))
    p._step_rare_batch = batch
    result = SimpleNamespace(model_runner_output=SimpleNamespace(req_ids=["a"]))

    p.submit_rare_feed_sync(result)
    assert feeds and feeds[0][1] is batch

    p.submit_rare_feed_sync(result)  # idempotent: second take returns None
    assert len(feeds) == 1


def test_submit_rare_feed_sync_without_output_drops_with_gap():
    """G8: no output object → synchronize the event and note the stream gap."""
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace(runtime_guard=p)
    synced: list = []
    gaps: list = []
    p._note_rare_stream_gap = lambda ids=None: gaps.append(ids)  # type: ignore[method-assign]
    batch = SimpleNamespace(ready_event=SimpleNamespace(synchronize=lambda: synced.append(1)))
    p._step_rare_batch = batch

    p.submit_rare_feed_sync(SimpleNamespace(model_runner_output=None))

    assert synced == [1]
    assert gaps == [None]


def test_stash_pool_reuses_same_shape_buffers():
    """P1-B: the stash pool reuses buffers by (shape, dtype, device), bounded."""
    import torch

    from vllm_ascend.observability.runtime_guard import hooks_rare as hr

    hr.release_rare_stash_pool()
    a = torch.zeros(2, 8)
    b1 = hr._pool_stash_buffer_like(a)
    b1.fill_(1.0)
    b2 = hr._pool_stash_buffer_like(a)  # same shape/dtype/device → reuse
    assert b2 is b1

    other = hr._pool_stash_buffer_like(torch.zeros(3, 8))  # new shape → new buffer
    assert other is not b1
    other2 = hr._pool_stash_buffer_like(torch.zeros(3, 8))
    assert other2 is other

    # Pool bound: 5 distinct shapes evict the oldest (2, 8) entry.
    for rows in (4, 5, 6, 7, 8):
        hr._pool_stash_buffer_like(torch.zeros(rows, 8))
    assert len(hr._STASH_POOL) == hr._STASH_POOL_MAX
    assert all(buf.shape[0] != 2 for buf in hr._STASH_POOL)

    hr.release_rare_stash_pool()
    assert hr._STASH_POOL == []


def test_stash_pre_sample_logits_uses_pooled_buffer():
    """P1-B: stash copies into a pooled buffer instead of fresh clone()."""
    import torch

    from vllm_ascend.observability.runtime_guard import hooks_rare as hr

    hr.release_rare_stash_pool()
    runner = SimpleNamespace()
    logits = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    hr.stash_pre_sample_logits(runner, logits)
    stashed = hr.take_pre_sample_logits(runner)
    assert stashed is not logits  # copied, not aliased
    assert torch.equal(stashed, logits)
    # Grammar-mask the original in place: the stash must stay pristine.
    logits[:] = float("-inf")
    assert float(stashed.max()) == 7.0
    hr.release_rare_stash_pool()


def test_run_sample_phase_submits_sync_feed_before_mark_finished():
    """G8: hook 2c (sync rare feed submit) must run before mark_finished/reap."""
    order: list[str] = []
    p = object.__new__(RuntimeGuardProcessor)
    p._drain_merged_bus_before_sample_tp_gloo = lambda: order.append("drain")  # type: ignore[method-assign]
    p.needs_sample_phase_hooks = lambda: True  # type: ignore[method-assign]
    p._last_input_batch = None
    p.check_rare_chars_from_stash = lambda **kw: order.append("2b")  # type: ignore[method-assign]
    p.submit_rare_feed_sync = lambda result: order.append("2c")  # type: ignore[method-assign]
    p.mark_finished = lambda ids: order.append("3")  # type: ignore[method-assign]
    p.should_check_after_spec = lambda: False  # type: ignore[method-assign]
    p._should_record_sample_waves = lambda use_async: False  # type: ignore[method-assign]
    p.check_after_sample = lambda **kw: order.append("6")  # type: ignore[method-assign]
    p.end_of_wave = lambda **kw: order.append("7")  # type: ignore[method-assign]

    result = SimpleNamespace(
        model_runner_output=SimpleNamespace(req_ids=[]),  # non-AsyncOutput → sync path
        finished_req_ids=["r1"],
        sampler_output=SimpleNamespace(sampled_token_ids=None),
        input_batch=None,
        req_ids_output_copy=[],
        valid_sampled_token_ids=None,
        num_sampled=None,
    )
    p.run_sample_phase(sample_fn=lambda: result, speculative_config=None, use_async=False)

    assert order == ["drain", "2b", "2c", "3", "6", "7"]


def test_mask_chunked_prefill_1d_input():
    """P3c: the device-side mask also handles 1-D sampled ids."""
    ids = torch.tensor([5, 6, 7], dtype=torch.int64)
    ns = torch.tensor([2, 0, 1], dtype=torch.int32)
    out = RuntimeGuardProcessor._mask_chunked_prefill_tokens(ids, ns)
    assert out.tolist() == [5, -1, 7]


def _p8_detector(tmp_path: Path, batch_req_ids: list[str] | None):
    """P8 tests: detector with a fake native layer (no C extension needed)."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c.json",
        report_dir=tmp_path / "r",
        ensure_file=False,
        hot_reload=False,
    )
    cfg._data.setdefault("detector", {})["rare_chars"] = {"enabled": True}
    cfg._invalidate_hot_path_gates()
    runner = SimpleNamespace(tp_rank=0, input_batch=None)
    if batch_req_ids is not None:
        runner.input_batch = SimpleNamespace(req_ids=batch_req_ids)
    det = RareCharsDetector(runtime_config=cfg, runner=runner)
    det._think_end_cfg = "none"
    det._think_end_id = None
    det._alert_monitor = False
    det._session.mark_ready()
    return det


def test_feed_precomputed_filter_and_mapping_contract(tmp_path: Path, monkeypatch):
    """P8: moving array work out of the feed lock keeps behavior identical.

    Row filtering (empty req_id / negative token) and batch-position mapping
    (missing req_id -> -1) must survive the lock-window refactor.
    """
    det = _p8_detector(tmp_path, batch_req_ids=["b0", "b1", "b2"])
    captured: dict = {}

    def _fake_native(**kw):
        captured.update(kw)
        return []

    monkeypatch.setattr(det, "_ensure_engine_locked", lambda *a, **k: None)
    monkeypatch.setattr(det, "_feed_native_locked", _fake_native)
    alerts = det.feed_precomputed(
        req_ids=["", "b1", "b2", "zzz"],
        token_ids=[5, -1, 7, 9],
        top1_logprobs=[0.1, 0.2, 0.3, 0.4],
        chosen_logprobs=[0.5, 0.6, 0.7, 0.8],
    )
    assert alerts == []
    assert captured["req_ids"] == ["b2", "zzz"]
    assert list(captured["token_ids"]) == [7, 9]
    assert list(captured["top1"]) == [pytest.approx(0.3), pytest.approx(0.4)]
    assert list(captured["chosen"]) == [pytest.approx(0.7), pytest.approx(0.8)]
    assert captured["req_idxs"] == [2, -1]
    assert captured["log_leader"] is True
    RequestGuardStore.reset_for_tests()


def test_feed_precomputed_materializes_arrays_outside_feed_lock(tmp_path: Path, monkeypatch):
    """P8: np.asarray must not run while the feed lock is held.

    Under TP the ~14ms lock window (array work inside the lock) delayed the
    config-bus worker's Gloo due-broadcast and cost +11% wall on the
    non-output rank. The lock must only cover the native critical section.
    """
    det = _p8_detector(tmp_path, batch_req_ids=["b0", "b1"])
    store = RequestGuardStore.get()
    store.get_or_create("b1")

    orig_asarray = np.asarray
    in_lock = {"held": False}

    class _TracingLock:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.acquire()
            in_lock["held"] = True

        def __exit__(self, *exc):
            in_lock["held"] = False
            self._inner.release()
            return False

        def acquire(self, blocking=True, timeout=-1):
            return self._inner.acquire(blocking=blocking, timeout=timeout)

        def release(self):
            self._inner.release()

    det._lock = _TracingLock(det._lock)  # type: ignore[assignment]

    def _guarded_asarray(*a, **k):
        assert not in_lock["held"], "np.asarray called under the feed lock (P8 regression)"
        return orig_asarray(*a, **k)

    monkeypatch.setattr(np, "asarray", _guarded_asarray)
    monkeypatch.setattr(det, "_ensure_engine_locked", lambda *a, **k: None)
    monkeypatch.setattr(det, "_feed_native_locked", lambda **kw: [])
    det.feed_precomputed(
        req_ids=["b0", "b1"],
        token_ids=[3, 4],
        top1_logprobs=[0.1, 0.2],
        chosen_logprobs=[0.3, 0.4],
    )
    assert in_lock["held"] is False
    RequestGuardStore.reset_for_tests()


# ---- P9: batched finish (one lock + one native crossing per reap) --------


class _P9FakeBatch:
    """RareRowBatch stand-in: records finish_rows calls, decides rows in Python."""

    def __init__(self, n: int = 6):
        self._done = [False] * n
        self._result: list = [None] * n
        self._monitor: list = [None] * n
        self._recent_len = [0] * n
        self._tokens_seen = [0] * n
        self._recent_tok = np.zeros((n, 16), np.int64)
        self._recent_lp1 = np.zeros((n, 16), np.float64)
        self._recent_lpc = np.zeros((n, 16), np.float64)
        self.finish_rows_calls: list[list[int]] = []

    def finish_rows(self, rows) -> None:
        self.finish_rows_calls.append([int(r) for r in rows])
        for r in rows:
            if 0 <= r < len(self._done):
                self._done[r] = True

    def strict_at(self, row: int):
        return self._result[row]

    def monitor_at(self, row: int):
        from vllm_ascend.observability.runtime_guard.detector.rare.result import Result

        mon = self._monitor[row]
        return mon if mon is not None else Result()


def _p9_detector(batch_req_ids: list[str]):
    """Detector with a fake row batch (no C extension needed) and a lock spy."""
    import threading

    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsSession,
    )

    det = object.__new__(RareCharsDetector)
    inner = threading.RLock()
    lock_enters: list[bool] = []

    class _CountingLock:
        def __enter__(self):
            lock_enters.append(True)
            inner.acquire()

        def __exit__(self, *exc):
            inner.release()
            return False

        def acquire(self, blocking=True, timeout=-1):
            return inner.acquire(blocking=blocking, timeout=timeout)

        def release(self):
            inner.release()

    det._lock = _CountingLock()
    det._session = RareCharsSession()
    det._runner = SimpleNamespace(
        tp_rank=0,
        input_batch=SimpleNamespace(req_ids=batch_req_ids),
        runtime_guard=None,
    )
    det._alert_monitor = False
    det._think_end_cfg = "none"
    det._think_end_id = None
    det._copy_recent_calls: list[int] = []
    return det, lock_enters


def test_finish_requests_one_lock_one_native_call():
    """P9: N finishable requests must take the lock once and cross into native once."""
    from vllm_ascend.observability.runtime_guard.detector.rare.result import Result
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsReqState,
    )

    det, lock_enters = _p9_detector(["b0", "b1", "b2", "b3"])
    batch = _P9FakeBatch()
    det._session.row_batch = batch
    det._session.states.update({f"b{i}": RareCharsReqState() for i in range(4)})
    det._session.row_by_req.update({"b0": 0, "b1": 1, "b2": 2, "b3": 3})
    # b1 fires strict; b0/b2/b3 stay clean (monitor tier is off here).
    batch._result[1] = Result(is_ill=True, reason="bad_utf8", fired_at=1)
    det._copy_recent = (  # type: ignore[method-assign]
        lambda st, b, row: det._copy_recent_calls.append(row)
    )

    alerts = det.finish_requests(["b0", "b1", "b2", "b3", "b1", "", "missing"])

    assert len(batch.finish_rows_calls) == 1  # one native crossing
    assert batch.finish_rows_calls[0] == [0, 1, 2, 3]  # dedup'd, in order
    assert len(lock_enters) == 1  # one lock acquisition
    assert [a.req_id for a in alerts] == ["b1"]
    assert alerts[0].req_idx == 1  # G5: real batch position
    assert det._copy_recent_calls == [1]  # only the alerting row copies recent


def test_finish_requests_monitor_tier_and_alerted_skip():
    """P9: monitor-tier alerts still fire; already-alerted requests are skipped."""
    from vllm_ascend.observability.runtime_guard.detector.rare.result import Result
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsReqState,
    )

    det, _ = _p9_detector(["b0", "b1", "b2"])
    batch = _P9FakeBatch()
    det._session.row_batch = batch
    det._session.states.update({f"b{i}": RareCharsReqState() for i in range(3)})
    det._session.row_by_req.update({"b0": 0, "b1": 1, "b2": 2})
    det._alert_monitor = True
    batch._monitor[2] = Result(is_ill=True, reason="low_freq", fired_at=2)
    det._session.states["b1"].alerted = True  # alerted before finish
    det._copy_recent = lambda st, b, row: None  # type: ignore[method-assign]

    alerts = det.finish_requests(["b0", "b1", "b2"])

    assert [a.req_id for a in alerts] == ["b2"]
    assert alerts[0].detail["tier"] == "monitor"
    # b1 was alerted already: not finished natively either.
    assert batch.finish_rows_calls == [[0, 2]]


def test_finish_requests_native_failure_returns_empty():
    """P9: a native batch failure must stay contained (reap path contract)."""

    det, _ = _p9_detector(["b0"])
    batch = _P9FakeBatch()

    def _boom(rows):
        raise RuntimeError("native finish failed")

    batch.finish_rows = _boom  # type: ignore[method-assign]
    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        RareCharsReqState,
    )

    det._session.row_batch = batch
    det._session.states["b0"] = RareCharsReqState()
    det._session.row_by_req["b0"] = 0

    assert det.finish_requests(["b0"]) == []


def test_manager_finish_rare_chars_uses_batched_path():
    """P9: the manager must call the batched detector API, not a per-request loop."""
    from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager

    mgr = object.__new__(DetectorManager)
    mgr._rare_chars_det = MagicMock()
    mgr._rare_chars_det.finish_requests.return_value = []
    mgr.rare_chars_enabled = lambda: True  # type: ignore[method-assign]

    mgr.finish_rare_chars(["a", "", "b", "a"])

    mgr._rare_chars_det.finish_requests.assert_called_once_with(["a", "b"])
    mgr._rare_chars_det.finish_request.assert_not_called()


def test_adaptive_device_scatter_matches_host_loop():
    """Review Major 5: the device-arithmetic scatter mirrors the host loop.

    The device path exists so the after-sample hook never has to read
    ``cu_num_logits`` on the host (a stream-wide sync). This test pins its
    arithmetic to the reference host-loop scatter on CPU tensors (the NPU
    behavior of the ops themselves is covered by E2E).
    """
    import torch

    from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
        _align_adaptive_on_device,
        align_sampled_token_ids_to_logits,
    )

    rng = torch.Generator().manual_seed(7)
    checked = 0
    for _ in range(50):
        num_reqs = int(torch.randint(1, 9, (1,), generator=rng))
        slots = int(torch.randint(1, 6, (1,), generator=rng))
        spans = torch.randint(0, slots + 2, (num_reqs,), generator=rng)
        cu = torch.zeros(num_reqs + 1, dtype=torch.int64)
        cu[1:] = torch.cumsum(spans, 0)
        total = int(cu[-1])
        if total == 0:
            continue
        ids = torch.randint(0, 100, (num_reqs, slots), dtype=torch.int64, generator=rng)
        # Reference: the host-loop branch of the public align. Random spans
        # can coincide with the fixed-slot / per-request layouts (e.g. total
        # == num_reqs); those iterations exercise other branches — skip them.
        got_ref = align_sampled_token_ids_to_logits(ids, total, cu_num_logits=cu.tolist())
        assert got_ref is not None
        flat_ref, slots_ref, cu_ref = got_ref
        if slots_ref != 0:
            continue
        assert list(cu_ref) == cu.tolist()
        # New: the device-arithmetic scatter (same tensor inputs).
        flat_dev = _align_adaptive_on_device(ids, num_reqs, slots, total, cu)
        assert flat_dev is not None
        assert torch.equal(flat_dev, flat_ref)
        checked += 1
    assert checked >= 20
