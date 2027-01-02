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
"""P0 UT: token_repeat pure logic + kv dump_kv empty-block safety."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.observability.runtime_guard.action.actions import ActionContext
from vllm_ascend.observability.runtime_guard.detector.draft_logits_finite import DraftLogitsFiniteDetector
from vllm_ascend.observability.runtime_guard.detector.manager import AfterSampleCpuSnapshot, DetectorManager
from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector
from vllm_ascend.observability.runtime_guard.detector.token_repeat import (
    TokenRepeatDetector,
    TokenRepeatState,
    push_token_repeat,
)
from vllm_ascend.observability.runtime_guard.dump import KvCacheReader, _slice_blocks
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.state import Incident, RequestGuardStore


def _dump_rc(tmp_path: Path, **extra) -> SimpleNamespace:
    base = dict(
        dump_root=lambda: str(tmp_path),
        report_save_sensitive_info=lambda: False,
        report_decode_token_ids=lambda: False,
        report_max_prompt_token_ids=lambda: 1000,
        report_max_output_token_ids=lambda: 1000,
    )
    base.update(extra)
    return SimpleNamespace(**base)


def _dump_ctx(
    *,
    tmp_path: Path,
    incident: Incident,
    quota: MagicMock | None = None,
    kv_reader: MagicMock | KvCacheReader | None = None,
    runner: SimpleNamespace | None = None,
    detail: dict | None = None,
    action_overrides: dict | None = None,
    rank_tag: str = "tp0",
    rc: SimpleNamespace | None = None,
) -> ActionContext:
    if quota is None:
        quota = MagicMock()
        quota.try_consume.return_value = True
        quota.try_consume_reason.return_value = (True, None)
    if runner is None:
        guard = MagicMock()
        guard.queue_kv_dump.side_effect = lambda job: True
        runner = SimpleNamespace(
            tp_rank=0,
            dp_rank=0,
            dcp_rank=0,
            dcp_size=1,
            runtime_guard=guard,
        )
    if kv_reader is None:
        kv_reader = MagicMock()
        kv_reader.estimate_dump_bytes.return_value = 0
    return ActionContext(
        incident=incident,
        runner=runner,
        runtime_config=rc or _dump_rc(tmp_path),  # type: ignore[arg-type]
        report_writer=MagicMock(),
        kv_reader=kv_reader,
        quota=quota,
        rank_tag=rank_tag,
        detail=detail or {},
        action_overrides=action_overrides or {},
    )


def test_push_token_repeat_scores_and_ignore():
    st = TokenRepeatState()
    ignore: set[int] = set()
    for tid in (1, 2, 3, 4):
        assert push_token_repeat(st, tid, window=8, ignore=ignore) == 0
    assert push_token_repeat(st, 1, window=8, ignore=ignore) == 1
    assert st.repeat_sum >= 1

    ignored = TokenRepeatState()
    assert push_token_repeat(ignored, 0, window=8, ignore={0}) == 0
    assert len(ignored.content) == 0


def test_token_repeat_detector_hit_and_miss(tmp_path: Path):
    """S4: synthetic repeats alert; unique ids miss; disabled stays quiet."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c.json",
        report_dir=tmp_path / "r",
        ensure_file=True,
        hot_reload=False,
    )
    tr = cfg._data["detector"]["token_repeat"]
    tr["enabled"] = True
    tr["window"] = 8
    tr["repeat_sum_threshold"] = 4
    tr["min_tokens"] = 3
    tr["consecutive_hits"] = 1

    det = TokenRepeatDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()

    miss: list = []
    for tid in range(10, 20):
        miss = det.check_all([[tid]], req_ids=["uniq"])
    assert miss == []

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    det.clear_finished("uniq")
    # Same token repeatedly → high repeat_sum after warmup.
    hit: list = []
    for _ in range(12):
        alerts = det.check_all([[7]], req_ids=["rep"])
        if alerts:
            hit = alerts
            break
    assert len(hit) == 1
    assert hit[0].incident_type == "token_repeat"
    assert hit[0].req_id == "rep"
    assert hit[0].is_ill is True

    # Already alerted: further repeats do not re-emit.
    assert det.check_all([[7]], req_ids=["rep"]) == []

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    tr["enabled"] = False
    cfg._version = float(cfg.config_version) + 1e-6
    det.refresh_from_config()
    for _ in range(20):
        assert det.check_all([[7]], req_ids=["off"]) == []


def test_token_repeat_consecutive_hits_counts_steps_not_tokens(tmp_path: Path):
    """``consecutive_hits>1`` counts over-threshold STEPS, not tokens.

    One step delivering a multi-token burst (spec decode accepts several
    drafts in one step) must not satisfy ``consecutive_hits=2`` by itself;
    the verdict is taken once per chunk at its end state. A second
    over-threshold step fires, and an under-threshold step resets the
    counter.
    """
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c_steps.json",
        report_dir=tmp_path / "r_steps",
        ensure_file=True,
        hot_reload=False,
    )
    tr = cfg._data["detector"]["token_repeat"]
    tr["enabled"] = True
    tr["window"] = 8
    tr["repeat_sum_threshold"] = 4
    tr["min_tokens"] = 3
    tr["consecutive_hits"] = 2

    det = TokenRepeatDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()

    # Warmup: one row of three unique tokens crosses min_tokens.
    assert det.check_all([[10, 11, 12]], req_ids=["rep"]) == []

    # Step 1: one burst row of six repeats — repeat_sum ends far over
    # threshold. Under per-token counting this step alone would reach
    # consecutive_hits >= 2 and fire; per-step counting keeps it at 1.
    assert det.check_all([[7, 7, 7, 7, 7, 7]], req_ids=["rep"]) == []
    state = det._states["rep"]
    assert state.repeat_sum > 4
    assert state.consecutive_hits == 1

    # Step 2: still over at step end → second consecutive step → alert.
    alerts = det.check_all([[7]], req_ids=["rep"])
    assert len(alerts) == 1
    assert alerts[0].incident_type == "token_repeat"
    assert alerts[0].detail["consecutive_hits"] == 2

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()

    # Empty chunk is a no-op: no incident, and the live streak must be
    # neither incremented (phantom step) nor reset.
    assert det.check_all([[10, 11, 12]], req_ids=["emp"]) == []
    assert det.check_all([[7, 7, 7, 7, 7, 7]], req_ids=["emp"]) == []
    assert det._states["emp"].consecutive_hits == 1
    assert det.check_one(0, "emp", []) is None
    assert det.check_one(0, "emp", ()) is None
    assert det._states["emp"].consecutive_hits == 1

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()

    # Reset semantics: under-threshold steps in between clear the counter.
    assert det.check_all([[10, 11, 12]], req_ids=["rst"]) == []
    # Burst ends over → hits = 1, no alert yet.
    assert det.check_all([[7, 7, 7, 7, 7, 7]], req_ids=["rst"]) == []
    # Flush the repeats out of the window with unique tokens → under → hits = 0.
    assert det.check_all([[21, 22, 23, 24, 25, 26, 27, 28]], req_ids=["rst"]) == []
    assert det._states["rst"].consecutive_hits == 0
    # Burst again → hits = 1, still no alert.
    assert det.check_all([[7, 7, 7, 7, 7, 7]], req_ids=["rst"]) == []
    # Second consecutive over step → alert.
    alerts = det.check_all([[7]], req_ids=["rst"])
    assert len(alerts) == 1
    assert alerts[0].req_id == "rst"

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_w1_1_r04_second_append_is_kept_and_seen_follows_store(tmp_path: Path):
    """A second append of the same row is another token.

    MR v2 writes each step once. Folding follows Store, so
    ``content_tokens_seen`` stays equal to ``output_token_count``.
    """
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c.json",
        report_dir=tmp_path / "r",
        ensure_file=True,
        hot_reload=False,
    )
    tr = cfg._data["detector"]["token_repeat"]
    tr["enabled"] = True
    tr["window"] = 32
    tr["repeat_sum_threshold"] = 9999
    tr["min_tokens"] = 1

    det = TokenRepeatDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()
    io = RequestIoSnapshotManager.get()
    rid = "r1"

    def one_step(tok: int, *, double: bool) -> None:
        row = [[tok]]
        io.append_batch([rid], row)
        det.check_all(None, req_ids=[rid])
        if double:
            io.append_batch([rid], row)
            det.check_all(None, req_ids=[rid])

    for i in range(5):
        one_step(100 + i, double=False)
    for i in range(5):
        one_step(200 + i, double=True)

    st = RequestGuardStore.get().get_state(rid)
    assert st is not None
    oc = len(st.output_token_ids)
    seen = det._states[rid].content_tokens_seen
    snap = io.snapshot(None, rid, None, include_token_ids=False, use_cache=False)
    assert oc == 15
    assert seen == oc
    assert snap.output_token_count == oc


def test_w1_1_run_after_sample_cpu_folds_store_only(tmp_path: Path):
    """DetectorManager CPU path must not re-fold frozen sampled rows past Store."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c.json",
        report_dir=tmp_path / "r",
        ensure_file=True,
        hot_reload=False,
    )
    cfg._data["detector"]["token_repeat"]["enabled"] = True
    cfg._data["detector"]["token_repeat"]["repeat_sum_threshold"] = 9999
    cfg._data["detector"]["token_repeat"]["min_tokens"] = 1

    runner = SimpleNamespace(tp_rank=0, input_batch=None)
    mgr = DetectorManager(runtime_config=cfg, runner=runner)
    mgr.apply_runtime_config()
    io = RequestIoSnapshotManager.get()
    rid = "poem"

    io.append_batch([rid], [[7]])
    snap = AfterSampleCpuSnapshot(
        req_ids=[rid],
        output_ends={rid: 1},
        skip_req_ids=None,
    )
    mgr.run_after_sample_cpu(snap)
    # A second append is kept. The CPU path folds Store only, so seen matches.
    io.append_batch([rid], [[7]])
    snap.output_ends = {rid: 2}
    mgr.run_after_sample_cpu(snap)

    st = RequestGuardStore.get().get_state(rid)
    assert st is not None
    assert len(st.output_token_ids) == 2
    assert mgr.get("token_repeat")._states[rid].content_tokens_seen == 2  # type: ignore[attr-defined]


def test_delayed_repeat_job_only_scores_tokens_through_its_sample(tmp_path):
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    RequestGuardStore.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c.json",
        report_dir=tmp_path / "r",
        ensure_file=True,
        hot_reload=False,
        startup_overlay={"detector": {"token_repeat": {"enabled": True}}},
    )
    runner = SimpleNamespace(tp_rank=0, requests={"A": SimpleNamespace(prompt_token_ids=[2], block_ids=([3],))})
    mgr = DetectorManager(runtime_config=cfg, runner=runner)
    mgr.apply_runtime_config()
    samples = []
    for token in [41] * 32 + [99]:
        _, snap = mgr.after_sample_hot_path([[token]], ["A"])
        assert snap is not None
        samples.append(snap)
    for snap in samples[:31]:
        assert mgr.run_after_sample_cpu(snap) == []
    (alert,) = mgr.run_after_sample_cpu(samples[31])
    assert alert.req_id == "A" and alert.detail["content_tokens_seen"] == 32
    proc = object.__new__(RuntimeGuardProcessor)
    proc.runner = runner
    proc.runtime_config = _dump_rc(tmp_path, report_save_sensitive_info=lambda: True)
    proc._last_input_batch = None
    proc._scheduler_output_for_step = None
    proc.action_executor = MagicMock()
    proc.wave_tracker = SimpleNamespace(current_wave=lambda: 33)
    proc._handle_alert(alert, arm_wave=32)
    detail = proc.action_executor.handle.call_args.kwargs["detail"]
    assert detail["output_token_ids"] == [41] * 32
    assert detail["output_token_count"] == 32


def test_slice_blocks_selects_requested_and_empty():
    t = torch.arange(0, 4 * 8).reshape(4, 8).float()
    assert _slice_blocks(t, []) is None
    sliced = _slice_blocks(t, [1, 3])
    assert sliced is not None
    out, used = sliced
    assert used == [1, 3]
    assert out.shape == (2, 8)  # keep [n_blocks, block_size, ...]
    assert out.device.type == "cpu"
    assert torch.equal(out[0], t[1])
    assert torch.equal(out[1], t[3])


def test_slice_blocks_preserves_request_order():
    # Caller order must be kept (not sorted / densified by advanced indexing).
    t = torch.arange(0, 4 * 8).reshape(4, 8).float()
    sliced = _slice_blocks(t, [3, 1, 3])
    assert sliced is not None
    out, used = sliced
    assert used == [3, 1, 3]
    assert torch.equal(out[0], t[3])
    assert torch.equal(out[1], t[1])
    assert torch.equal(out[2], t[3])


def test_slice_blocks_partial_out_of_range_reports_used_ids():
    # Payload metadata must reflect the blocks actually dumped.
    t = torch.arange(0, 4 * 8).reshape(4, 8).float()
    sliced = _slice_blocks(t, [1, 9])  # 9 out of range
    assert sliced is not None
    out, used = sliced
    assert used == [1]
    assert out.shape == (1, 8)
    assert torch.equal(out[0], t[1])


def test_multi_group_dump_uses_per_group_block_ids(tmp_path: Path):
    """Hybrid: group0 and group1 must not share group0's page list."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    g0 = torch.arange(0, 4 * 4, dtype=torch.float32).reshape(4, 4)
    g1 = torch.arange(100, 100 + 4 * 4, dtype=torch.float32).reshape(4, 4)
    # Fill distinctive rows: g0 block1 → 4..7; g1 block2 → 108..111
    requests = {
        "r1": SimpleNamespace(block_ids=([1], [2])),
    }
    groups = [
        SimpleNamespace(layer_names=["L0"]),
        SimpleNamespace(layer_names=["L1"]),
    ]
    runner = SimpleNamespace(
        requests=requests,
        kv_caches={"L0": g0, "L1": g1},
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        block_tables=SimpleNamespace(blocks_per_kv_block=[1, 1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(
        req_id="r1",
        block_ids=[1],  # arm-time group0 hint
        out_dir=tmp_path / "kv",
    )
    by_layer = {s.payload["layer"]: s.payload for s in snaps}
    assert set(by_layer) == {"L0", "L1"}
    assert by_layer["L0"]["block_ids"] == [1]
    assert by_layer["L1"]["block_ids"] == [2]
    assert torch.equal(by_layer["L0"]["tensor"][0], g0[1])
    assert torch.equal(by_layer["L1"]["tensor"][0], g1[2])


def test_dump_uses_armed_rows_for_estimate_and_delayed_copy(tmp_path):
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    pages = torch.arange(8, dtype=torch.float32).view(-1, 1)
    state = SimpleNamespace(block_ids=([1], [2, 3, 4, 5], []))
    guard = MagicMock()
    runner = SimpleNamespace(
        kv_caches={"A": pages, "B": pages + 100, "C": pages + 200},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=[name]) for name in ("A", "B", "C")]
        ),
        block_tables=SimpleNamespace(blocks_per_kv_block=1),
        requests={"r1": state},
        runtime_guard=guard,
    )
    reader = KvCacheReader(runner)
    ctx = _dump_ctx(
        tmp_path=tmp_path,
        incident=Incident(incident_type="token_repeat", req_id="r1", block_ids=[1], wave=7),
        runner=runner,
        kv_reader=reader,
    )
    DumpKvAction().run(ctx)
    job = guard.queue_kv_dump.call_args.args[0]
    rows = job["manager_block_ids_by_group"]
    assert rows == [[1], [2, 3, 4, 5], []]
    estimate = reader.estimate_dump_bytes(manager_block_ids_by_group=rows)
    state.block_ids[0].append(6)
    state.block_ids[1].append(7)
    state.block_ids[2].append(7)
    proc = SimpleNamespace(
        runner=runner,
        runtime_config=ctx.runtime_config,
        quota=ctx.quota,
        action_executor=SimpleNamespace(_kv_reader=reader, submit_heavy=None),
        wave_tracker=SimpleNamespace(current_wave=lambda: 8),
    )
    RuntimeGuardProcessor._run_kv_dumps(proc, [job])
    shards = [torch.load(path, weights_only=True) for path in tmp_path.rglob("*.pt")]
    assert {p["layer"]: p["block_ids"] for p in shards} == {"A": [1], "B": [2, 3, 4, 5]}
    assert all((p["dump_arm_wave"], p["dump_copy_wave"]) == (7, 8) for p in shards)
    assert estimate == sum(p["tensor"].nbytes for p in shards) == 20
    values = {p["layer"]: p["tensor"].flatten().tolist() for p in shards}
    assert values == {"A": [1], "B": [102, 103, 104, 105]}
    info = json.loads(next(tmp_path.rglob("request_info.json")).read_text(encoding="utf-8"))
    assert info["manager_block_ids_by_group"] == rows

    # A flat group-0 record cannot establish which other groups were armed.
    flat_job = {**job, "wave": 8, "block_ids": [1]}
    del flat_job["manager_block_ids_by_group"]
    RuntimeGuardProcessor._run_kv_dumps(proc, [flat_job])
    shard_dir = tmp_path / "token_repeat" / "r1" / "wave_8"
    assert not list(shard_dir.rglob("*.pt"))
    skipped = json.loads(next(shard_dir.rglob("dump_skipped.json")).read_text(encoding="utf-8"))
    assert skipped["reason"] == "empty_block_ids"


@pytest.mark.parametrize("cross_wave", [False, True])
def test_delayed_dump_records_when_each_block_table_was_read(tmp_path, monkeypatch, cross_wave):
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.dump import request_manager_blocks
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
    from vllm_ascend.observability.runtime_guard.state import WaveTracker

    tracker = WaveTracker()
    for _ in range(32):
        tracker.advance()
    state = SimpleNamespace(block_ids=([1], [3]))
    runner = SimpleNamespace(
        requests={"A": state},
        runtime_guard=MagicMock(),
        block_tables=SimpleNamespace(blocks_per_kv_block=1),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=[n]) for n in ("target", "draft")]
        ),
        kv_caches={"target": torch.tensor([[0], [111], [222]]), "draft": torch.arange(5).reshape(5, 1)},
    )
    reader = KvCacheReader(runner)
    alert = Incident(incident_type="token_repeat", req_id="A", wave=tracker.current_wave(), block_ids=[1])
    tracker.advance()
    state.block_ids = ([2], [4])
    if cross_wave:

        def read_across_wave(*args, **kwargs):
            rows = request_manager_blocks(*args, **kwargs)
            tracker.advance()
            return rows

        monkeypatch.setattr(
            "vllm_ascend.observability.runtime_guard.action.actions.request_manager_blocks", read_across_wave
        )
    ctx = _dump_ctx(tmp_path=tmp_path, incident=alert, runner=runner, kv_reader=reader)
    ctx.wave_tracker = tracker
    DumpKvAction().run(ctx)
    job = runner.runtime_guard.queue_kv_dump.call_args.args[0]
    tracker.advance()
    proc = SimpleNamespace(
        runner=runner,
        runtime_config=ctx.runtime_config,
        quota=ctx.quota,
        wave_tracker=tracker,
        action_executor=SimpleNamespace(_kv_reader=reader, submit_heavy=None),
    )
    RuntimeGuardProcessor._run_kv_dumps(proc, [job])
    directory = tmp_path / "token_repeat" / "A" / "wave_32"
    info = json.loads((directory / "request_info.json").read_text(encoding="utf-8"))
    assert (info["dump_arm_wave"], info["dump_block_table_wave"], info["manager_block_ids_by_group"]) == (
        32,
        33,
        [[2], [4]],
    )
    assert info["detail"]["block_ids"] == info["block_ids"] == [2]
    assert info.get("dump_block_table_end_wave") == (34 if cross_wave else None)
    shards = [torch.load(path, weights_only=True) for path in directory.rglob("*.pt")]
    assert {s["layer"]: (s["block_ids"], s["tensor"].item()) for s in shards} == {
        "target": ([2], 222),
        "draft": ([4], 4),
    }
    for shard in shards:
        assert (shard["dump_arm_wave"], shard["dump_block_table_wave"]) == (32, 33)
        assert shard.get("dump_block_table_end_wave") == info.get("dump_block_table_end_wave")
        assert shard["dump_copy_wave"] == (35 if cross_wave else 34)


def test_repeat_dump_keeps_request_tokens_and_kv_together_after_batch_reorders(tmp_path):
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    pages = torch.arange(6).reshape(6, 1)
    batch = SimpleNamespace(req_ids=["B", "A"], idx_mapping_np=[0, 1])
    states = SimpleNamespace(
        req_id_to_index={"B": 0, "A": 1},
        prompt_len=SimpleNamespace(np=[1, 1]),
        total_len=SimpleNamespace(gpu=torch.tensor([33, 33])),
        all_token_ids=SimpleNamespace(gpu=torch.tensor([[201] + [77] * 32, [101] + [41] * 32])),
    )
    runner = SimpleNamespace(
        req_states=states,
        block_tables=SimpleNamespace(
            blocks_per_kv_block=1,
            num_blocks=SimpleNamespace(np=torch.ones((1, 2), dtype=torch.int32)),
            block_tables=[SimpleNamespace(np=torch.tensor([[4], [2]]))],
        ),
        kv_caches={"L0": pages},
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["L0"])]),
        runtime_guard=MagicMock(),
    )
    # A was batch row 0 when it triggered. The next batch already has B there.
    alert = TokenRepeatDetector().check_one(0, "A", [41] * 32)
    assert alert is not None
    proc = object.__new__(RuntimeGuardProcessor)
    proc.runner = runner
    proc._last_input_batch = batch
    proc._scheduler_output_for_step = None
    proc.runtime_config = _dump_rc(tmp_path, report_save_sensitive_info=lambda: True)
    proc.wave_tracker = SimpleNamespace(current_wave=lambda: 8)
    reader = KvCacheReader(runner)
    proc.action_executor = MagicMock()
    proc.action_executor._kv_reader = reader
    proc.action_executor.submit_heavy = None
    proc.quota = MagicMock()
    # try_consume_reason returns (consumed, reject_reason) — a bare MagicMock
    # iterates empty and fails the 2-tuple unpack in DumpKvAction.
    proc.quota.try_consume_reason.return_value = (True, None)
    proc._handle_alert(alert, arm_wave=7)
    detail = proc.action_executor.handle.call_args.kwargs["detail"]
    DumpKvAction().run(
        _dump_ctx(
            tmp_path=tmp_path,
            runner=runner,
            incident=alert,
            kv_reader=reader,
            detail=detail,
            rc=proc.runtime_config,
            quota=proc.quota,
        )
    )
    queued = runner.runtime_guard.queue_kv_dump.call_args.args[0]
    proc._run_kv_dumps([queued, {**queued, "wave": 8}])
    arm_dir = tmp_path / "token_repeat" / "A" / "wave_7"
    info = json.loads((arm_dir / "request_info.json").read_text(encoding="utf-8"))
    shard = torch.load(next(arm_dir.rglob("*.pt")), weights_only=True)
    assert len(list((arm_dir.parent / "wave_8").rglob("*.pt"))) == 1
    assert (info["req_id"], shard["req_id"]) == ("A", "A")
    assert (
        info["detail"]["prompt_token_ids"],
        info["detail"]["output_token_ids"],
        shard["block_ids"],
        shard["tensor"].flatten().tolist(),
    ) == ([101], [41] * 32, [2], [2])
    assert info["detail"]["recent_token_ids"] == [41] * 32
    assert info["manager_block_ids_by_group"] == [[2]]
    assert (shard["dump_arm_wave"], shard["dump_copy_wave"]) == (7, 8)

    # Between arm and D2H, A can keep its request id but lose these pages
    # after preemption, or finish and have its persistent slot reused.
    runner.block_tables.block_tables[0].np[1, 0] = 3
    pages[2] = 99
    proc._run_kv_dumps([{**queued, "wave": 9}])
    del states.req_id_to_index["A"]
    proc._run_kv_dumps([{**queued, "wave": 10}])
    for wave in (9, 10):
        directory = tmp_path / "token_repeat" / "A" / f"wave_{wave}"
        assert not list(directory.rglob("*.pt"))
        skipped = json.loads(next(directory.rglob("dump_skipped.json")).read_text(encoding="utf-8"))
        assert skipped["reason"] == "request_blocks_unverified"


def test_released_request_cannot_dump_a_reused_state_slot():
    from vllm_ascend.observability.runtime_guard.dump import block_ids_for_request
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager

    runner = SimpleNamespace(
        req_states=SimpleNamespace(
            req_id_to_index={"live": 0},
            prompt_len=SimpleNamespace(np=[1]),
            all_token_ids=SimpleNamespace(gpu=torch.tensor([[73, 74]])),
            total_len=SimpleNamespace(gpu=torch.tensor([2])),
        ),
        block_tables=SimpleNamespace(
            num_blocks=SimpleNamespace(np=torch.tensor([[1]])),
            block_tables=[SimpleNamespace(np=torch.tensor([[4]]))],
        ),
    )
    retired = SimpleNamespace(req_ids=["retired"], idx_mapping_np=[0])
    assert block_ids_for_request(runner, "retired", 0, input_batch=retired) == []
    snap = RequestIoSnapshotManager.get().snapshot(runner, "retired", 0, include_token_ids=True, use_cache=False)
    assert (snap.prompt_token_count, snap.output_token_count) == (0, 0)


def test_draft_layer_in_non_zero_group_uses_that_group(tmp_path: Path):
    """Spec draft resident in group1 must use group1 block_ids (not group0)."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    target = torch.zeros(4, 4)
    draft = torch.arange(0, 4 * 4, dtype=torch.float32).reshape(4, 4)
    requests = {"r1": SimpleNamespace(block_ids=([0], [3]))}
    groups = [
        SimpleNamespace(layer_names=["target.attn"]),
        SimpleNamespace(layer_names=["draft.attn"]),
    ]
    runner = SimpleNamespace(
        requests=requests,
        kv_caches={"target.attn": target, "draft.attn": draft},
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        block_tables=SimpleNamespace(blocks_per_kv_block=[1, 1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(req_id="r1", block_ids=[0], out_dir=tmp_path / "kv")
    draft_snap = next(s for s in snaps if s.payload["layer"] == "draft.attn")
    assert draft_snap.payload["block_ids"] == [3]
    assert draft_snap.payload["kv_cache_group"] == 1
    assert torch.equal(draft_snap.payload["tensor"][0], draft[3])


def test_dump_skips_when_kv_cache_groups_missing(tmp_path: Path):
    """Empty layer→group map must not silently dump with group-0 pages."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache = torch.arange(0, 4 * 4, dtype=torch.float32).reshape(4, 4)
    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1],))},
        kv_caches={"L0": cache},
        kv_cache_config=None,
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(
        req_id="r1",
        block_ids=[1],
        out_dir=tmp_path / "kv",
    )
    assert snaps == []


def test_dump_skips_layer_missing_from_group_map(tmp_path: Path):
    """Layer not registered in kv_cache_groups is skipped; mapped layers still dump."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    g0 = torch.arange(0, 4 * 4, dtype=torch.float32).reshape(4, 4)
    orphan = torch.arange(100, 100 + 4 * 4, dtype=torch.float32).reshape(4, 4)
    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1], [2]))},
        kv_caches={"L0": g0, "orphan.attn": orphan},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"])],
        ),
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(
        req_id="r1",
        block_ids=[1],
        out_dir=tmp_path / "kv",
    )
    assert [s.payload["layer"] for s in snaps] == ["L0"]
    assert snaps[0].payload["kv_cache_group"] == 0
    assert snaps[0].payload["block_ids"] == [1]
    assert torch.equal(snaps[0].payload["tensor"][0], g0[1])


def test_group_for_layer_matches_attn_suffix_and_multimodal_prefix():
    """forward_context ``…self_attn.attn`` must resolve config ``…self_attn``."""
    from vllm_ascend.observability.runtime_guard.dump import _group_for_layer

    layer_to_group = {
        "language_model.model.layers.0.self_attn": 0,
        "mtp.0.self_attn": 1,
    }
    assert (
        _group_for_layer(
            "language_model.model.layers.0.self_attn.attn",
            layer_to_group,
        )
        == 0
    )
    assert _group_for_layer("mtp.0.self_attn.attn", layer_to_group) == 1
    assert _group_for_layer("vision.blocks.0.attn", layer_to_group) is None


def test_group_for_layer_rejects_suffix_only_draft_layer_names():
    """Draft layer names that are strict suffixes of target keys stay unresolved.

    Free-form suffix matching would map a speculator layer
    ``model.layers.0.self_attn`` onto the target key
    ``language_model.model.layers.0.self_attn`` and silently expand the wrong
    group's page list (cross-model mismatch; wrong dump data that looks OK).
    """
    from vllm_ascend.observability.runtime_guard.dump import _group_for_layer, _names_compatible

    layer_to_group = {
        "language_model.model.layers.0.self_attn": 0,
        "mtp.0.self_attn": 1,
    }
    assert (
        _names_compatible(
            "model.layers.0.self_attn",
            "language_model.model.layers.0.self_attn",
        )
        is False
    )
    assert _group_for_layer("model.layers.0.self_attn", layer_to_group) is None
    # Wrapper alias equivalence remains the only fuzzy matching path.
    assert _group_for_layer("language_model.model.layers.0.self_attn.attn", layer_to_group) == 0


def test_layer_name_to_kv_cache_group_warns_on_duplicate_layer_names(monkeypatch):
    """Duplicate layer names across groups: last group wins + one warning."""
    from vllm_ascend.observability.runtime_guard import dump as dump_mod

    warned: list[tuple] = []
    monkeypatch.setattr(dump_mod, "logger", SimpleNamespace(warning_once=lambda *a, **k: warned.append(a)))
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["a.self_attn", "shared.self_attn"]),
                SimpleNamespace(layer_names=["shared.self_attn"]),
            ]
        )
    )
    m = dump_mod._layer_name_to_kv_cache_group(runner)
    assert m == {"a.self_attn": 0, "shared.self_attn": 1}
    assert len(warned) == 1
    assert "shared.self_attn" in warned[0][1]

    # No duplicates: no warning.
    warned.clear()
    runner2 = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["a.self_attn"]),
                SimpleNamespace(layer_names=["mtp.0.self_attn"]),
            ]
        )
    )
    assert dump_mod._layer_name_to_kv_cache_group(runner2) == {
        "a.self_attn": 0,
        "mtp.0.self_attn": 1,
    }
    assert warned == []


def test_derive_ratio_uses_get_num_kernel_states_when_logical_kernel_too_large():
    """storage=64 with logical kernel=128: physical kernel rows unlock R."""
    from vllm_ascend.observability.runtime_guard.dump import _blocks_per_kv_block_for_group

    spec = SimpleNamespace(
        block_size=128,
        num_states=64,
        indexes_kv_by_block_stride=False,
        get_num_kernel_states=lambda kbs: 64 if int(kbs) == 128 else int(kbs),
    )
    runner = SimpleNamespace(
        block_tables=SimpleNamespace(),
        kernel_block_sizes=[128],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
        attn_groups=None,
    )
    assert _blocks_per_kv_block_for_group(runner, 0) == (1, False)


def test_derive_ratio_applies_kernel_state_mapping_at_most_once():
    """stride=True: kbs is already physical rows; never re-apply the mapping.

    get_num_kernel_states is not guaranteed idempotent (128→64→32 layouts);
    a second application would shrink R twice (96//32=3 instead of the
    correct underivable fallback R=1).
    """
    from vllm_ascend.observability.runtime_guard.dump import _blocks_per_kv_block_for_group

    calls: list[int] = []

    def kernel_states(raw: int) -> int:
        calls.append(int(raw))
        return 64 if int(raw) == 128 else 32

    spec = SimpleNamespace(
        block_size=128,
        num_states=96,  # not divisible by the already-physical 64 rows
        indexes_kv_by_block_stride=True,
        get_num_kernel_states=kernel_states,
    )
    runner = SimpleNamespace(
        block_tables=SimpleNamespace(),
        kernel_block_sizes=[128],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
        attn_groups=None,
    )
    assert _blocks_per_kv_block_for_group(runner, 0) == (1, True)
    assert calls == [128]


def test_explicit_group0_layer_still_dumps(tmp_path: Path):
    """True group-0 membership (name in map → 0) must still produce a dump."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    cache = torch.arange(0, 4 * 4, dtype=torch.float32).reshape(4, 4)
    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([2],))},
        kv_caches={"L0": cache},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"])],
        ),
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(
        req_id="r1",
        block_ids=[2],
        out_dir=tmp_path / "kv",
    )
    assert len(snaps) == 1
    assert snaps[0].payload["kv_cache_group"] == 0
    assert snaps[0].payload["block_ids"] == [2]
    assert torch.equal(snaps[0].payload["tensor"][0], cache[2])


def test_expand_manager_block_ids_kernel_ratio():
    from vllm_ascend.observability.runtime_guard.dump import expand_manager_block_ids

    assert expand_manager_block_ids([1, 3], 1) == [1, 3]
    assert expand_manager_block_ids([1], 2) == [2, 3]
    assert expand_manager_block_ids([0, 1], 2) == [0, 1, 2, 3]


def test_manager_block_ids_expanded_when_blocks_per_kv_gt_1():
    from vllm_ascend.observability.runtime_guard.dump import block_ids_for_request

    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[2]),
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        kv_cache_config=None,
    )
    assert block_ids_for_request(runner, "r1", kv_cache_group=0) == [2, 3]


def test_capture_expanded_cpu_rows_preserves_repeated_manager_blocks():
    import numpy as np

    from vllm_ascend.observability.runtime_guard.dump import request_manager_blocks

    runner = SimpleNamespace(
        req_states=SimpleNamespace(req_id_to_index={"r": 0}),
        block_tables=SimpleNamespace(
            blocks_per_kv_block=[2, 3],
            block_tables_cpu=[np.array([[2, 3, 2, 3, 6, 7]]), np.array([[9, 10, 11]])],
            num_blocks_np=np.array([[6], [3]]),
        ),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[None, None]),
    )
    assert request_manager_blocks(runner, "r") == [[1, 1, 3], [3]]
    runner.block_tables.num_blocks_np[0, 0] = 0
    assert request_manager_blocks(runner, "r") == [[], [3]]


def test_scalar_blocks_per_kv_block_expands_not_silent_r1():
    """Gemini: scalar ratio must expand (not TypeError→R=1)."""
    from vllm_ascend.observability.runtime_guard.dump import (
        _blocks_per_kv_block_for_group,
        block_ids_for_request,
    )

    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=2),  # scalar, not [2]
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        kv_cache_config=None,
    )
    assert _blocks_per_kv_block_for_group(runner, 0) == (2, False)
    assert _blocks_per_kv_block_for_group(runner, 1) == (2, False)
    assert block_ids_for_request(runner, "r1", kv_cache_group=0) == [2, 3]


def test_numpy_scalar_blocks_per_kv_block_shared_across_groups():
    """Nit #4: numpy scalar uses the same 'shared R' contract as Python int."""
    import numpy as np

    from vllm_ascend.observability.runtime_guard.dump import _blocks_per_kv_block_for_group

    runner = SimpleNamespace(
        block_tables=SimpleNamespace(blocks_per_kv_block=np.int64(2)),
        kv_cache_config=None,
    )
    assert _blocks_per_kv_block_for_group(runner, 0) == (2, False)
    assert _blocks_per_kv_block_for_group(runner, 1) == (2, False)


def test_blocks_per_kv_index_error_warns_and_marks_unknown(monkeypatch):
    """Nit #4 / Minor #1: short per-group sequence must not silent-R=1."""
    from vllm_ascend.observability.runtime_guard import dump as dump_mod
    from vllm_ascend.observability.runtime_guard.dump import _blocks_per_kv_block_for_group

    calls: list[tuple] = []
    monkeypatch.setattr(dump_mod.logger, "warning_once", lambda *a, **_k: calls.append(a))
    runner = SimpleNamespace(
        block_tables=SimpleNamespace(blocks_per_kv_block=[2]),  # only group 0
        kv_cache_config=None,
    )
    assert _blocks_per_kv_block_for_group(runner, 1) == (1, True)
    assert calls and any("index out of range" in str(a) for a in calls[0])


def test_derive_ratio_uses_physical_states_not_logical_tokens():
    """Alex #3: dump tensor dim0 uses storage R, not logical block_size//kernel."""
    import numpy as np

    from vllm_ascend.observability.runtime_guard.dump import (
        _blocks_per_kv_block_for_group,
        block_ids_for_request,
    )

    # logical would be 128/32=4; storage layout is 64/32=2
    spec = SimpleNamespace(block_size=128, num_states=64)
    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1],))},
        block_tables=SimpleNamespace(),  # no blocks_per_kv_block (main path)
        kernel_block_sizes=[32],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
        attn_groups=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    assert _blocks_per_kv_block_for_group(runner, 0) == (2, False)
    assert block_ids_for_request(runner, "r1", kv_cache_group=0) == [2, 3]

    # Manager-granularity public tables must expand too when attr is absent.
    entry = SimpleNamespace(np=np.array([[5, 6]], dtype=np.int32), gpu=None)
    runner_bt = SimpleNamespace(
        requests=None,
        block_tables=SimpleNamespace(
            num_blocks=SimpleNamespace(np=np.array([[2]], dtype=np.int32)),
            block_tables=[entry],
        ),
        kernel_block_sizes=[32],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
        attn_groups=None,
        input_batch=None,
        execute_model_state=None,
        req_states=SimpleNamespace(req_id_to_index={"r1": 0}),
    )
    assert block_ids_for_request(runner_bt, "r1", kv_cache_group=0) == [10, 11, 12, 13]


def test_underivable_compressed_ratio_warns_and_payload_marks_unknown(tmp_path: Path, monkeypatch):
    """Minor #1: compressed spec without kernel size → warn + expansion=unknown."""
    from vllm_ascend.observability.runtime_guard import dump as dump_mod
    from vllm_ascend.observability.runtime_guard.dump import (
        KvCacheReader,
        _blocks_per_kv_block_for_group,
    )

    calls: list[tuple] = []
    monkeypatch.setattr(dump_mod.logger, "warning_once", lambda *a, **_k: calls.append(a))

    # storage != block_size ⇒ compressed; no kernel_block_sizes ⇒ underivable
    spec = SimpleNamespace(block_size=128, num_states=64)
    cache = torch.arange(0, 4 * 8, dtype=torch.float32).reshape(4, 8)
    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1],))},
        block_tables=SimpleNamespace(),
        kernel_block_sizes=None,
        attn_groups=None,
        kv_caches={"L0": cache},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"], kv_cache_spec=spec)],
        ),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
        tp_rank=0,
        dp_rank=0,
        dcp_rank=0,
        dcp_size=1,
    )
    assert _blocks_per_kv_block_for_group(runner, 0) == (1, True)
    assert calls and "underivable" in calls[0][0]

    snaps = KvCacheReader(runner).snapshot_request_blocks(
        req_id="r1",
        block_ids=[1],
        out_dir=tmp_path / "kv",
    )
    assert len(snaps) == 1
    assert snaps[0].payload.get("expansion") == "unknown"


def test_kv_source_logs_coverage_when_counts_differ(monkeypatch):
    """Alex #4: surface layer-count mismatch between forward_context and flat list."""
    from vllm_ascend.observability.runtime_guard import dump as dump_mod
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    calls: list[tuple] = []
    monkeypatch.setattr(dump_mod.logger, "warning_once", lambda *a, **_k: calls.append(a))

    k = torch.arange(0, 2 * 4, dtype=torch.float32).reshape(2, 4)
    v = torch.arange(50, 50 + 2 * 4, dtype=torch.float32).reshape(2, 4)
    layer = SimpleNamespace(kv_cache=(k, v))
    runner = SimpleNamespace(
        kv_caches=[k, v, k],  # 3 flat entries vs 1 forward_context layer
        compilation_config=SimpleNamespace(static_forward_context={"L0": layer}),
    )
    src = KvCacheReader(runner)._kv_sources()
    assert src[0][0] == "static_forward_context"
    assert calls and "static_forward_context has" in calls[0][0]


def test_kv_source_prefers_forward_context_tuple_parts(tmp_path: Path):
    """C8-style tuple on static_forward_context keeps part names (not flat list)."""
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    k = torch.arange(0, 2 * 4, dtype=torch.float32).reshape(2, 4)
    v = torch.arange(50, 50 + 2 * 4, dtype=torch.float32).reshape(2, 4)
    scale = torch.arange(90, 90 + 2 * 2, dtype=torch.float32).reshape(2, 2)
    layer = SimpleNamespace(kv_cache=(k, v, scale))
    runner = SimpleNamespace(
        requests={"r1": SimpleNamespace(block_ids=([1],))},
        kv_caches=[k, v, scale],  # flattened Ascend bind — must NOT be preferred
        compilation_config=SimpleNamespace(static_forward_context={"L0": layer}),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["L0"])]),
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    snaps = KvCacheReader(runner).snapshot_request_blocks(req_id="r1", block_ids=[1], out_dir=tmp_path / "kv")
    layers = [s.payload["layer"] for s in snaps]
    assert layers == ["L0[0]", "L0[1]", "L0[2]"]
    assert snaps[0].payload["source"] == "static_forward_context"
    assert torch.equal(snaps[0].payload["tensor"][0], k[1])


def test_partial_forward_context_dumps_draft_from_named_cache(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.dump import KvCacheReader

    target = torch.arange(16).reshape(4, 4)
    draft_k, draft_v = target + 100, target + 200
    runner = SimpleNamespace(
        requests={"A": SimpleNamespace(block_ids=([0], [3]))},
        compilation_config=SimpleNamespace(static_forward_context={"target.attn": SimpleNamespace(kv_cache=target)}),
        kv_caches_by_layer={"target.attn": target, "draft.attn": (draft_k, draft_v)},
        kv_caches=[target, draft_k, draft_v],
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["target.attn"]), SimpleNamespace(layer_names=["draft.attn"])]
        ),
        block_tables=SimpleNamespace(blocks_per_kv_block=[1, 1]),
    )
    reader = KvCacheReader(runner)
    snapshots = reader.snapshot_request_blocks(req_id="A", block_ids=[0], out_dir=tmp_path)
    expected = {
        "target.attn": ("static_forward_context", 0, 0, target),
        "draft.attn[0]": ("kv_caches_by_layer", 1, 3, draft_k),
        "draft.attn[1]": ("kv_caches_by_layer", 1, 3, draft_v),
    }
    assert len(snapshots) == len(expected)
    assert {snap.payload["layer"] for snap in snapshots} == expected.keys()
    for snap in snapshots:
        data = snap.payload
        source, group, block, tensor = expected[data["layer"]]
        assert (data["req_id"], data["source"]) == ("A", source)
        assert (data["kv_cache_group"], data["block_ids"]) == (group, [block])
        assert torch.equal(data["tensor"], tensor[block : block + 1])


def test_snapshot_skips_empty_block_ids(tmp_path: Path):
    runner = SimpleNamespace(
        kv_caches={"layers.0": torch.randn(8, 16, 4)},
    )
    reader = KvCacheReader(runner)
    snaps = reader.snapshot_request_blocks(
        req_id="r1",
        block_ids=[],
        out_dir=tmp_path / "kv",
    )
    assert snaps == []


def test_snapshot_request_blocks_writes_req_slice(tmp_path: Path):
    cache = torch.randn(4, 8, 2)
    runner = SimpleNamespace(
        kv_caches={"L0": cache},
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["L0"])],
        ),
        requests={"r1": SimpleNamespace(block_ids=([0, 2],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        compilation_config=None,
        input_batch=None,
        execute_model_state=None,
        req_states=None,
    )
    reader = KvCacheReader(runner)
    snaps = reader.snapshot_request_blocks(
        req_id="r1",
        block_ids=[0, 2],
        out_dir=tmp_path / "kv",
    )
    assert len(snaps) == 1
    assert snaps[0].payload["tensor"].shape == (2, 8, 2)
    written = KvCacheReader.write_snapshots(snaps)
    assert len(written) == 1
    assert Path(written[0]).is_file()


def test_write_snapshots_torch_save_failure_writes_dump_skipped(tmp_path: Path, monkeypatch):
    from vllm_ascend.observability.runtime_guard.dump import KvDumpSnapshot

    dump_root = tmp_path / "dump"
    snap = KvDumpSnapshot(
        path=tmp_path / "out" / "r1_L0_req.pt",
        payload={
            "req_id": "r1",
            "incident_type": "token_repeat",
            "dump_root": str(dump_root),
            "dump_arm_wave": 3,
            "rank_tag": "dp0_tp0_pp0_pcp0_dcp0",
            "layer": "L0",
            "tensor": torch.zeros(1),
        },
    )

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.dump.torch.save",
        _boom,
    )
    assert KvCacheReader.write_snapshots([snap]) == []
    marker = dump_root / "token_repeat" / "r1" / "wave_3" / "dp0_tp0_pp0_pcp0_dcp0" / "dump_skipped.json"
    assert marker.is_file()
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["reason"] == "torch_save_failed"
    assert data["stage"] == "drain"
    assert "OSError" in data["detail"]["error"]


def test_free_bytes_at_walks_to_existing_ancestor(tmp_path: Path):
    from vllm_ascend.observability.runtime_guard.dump import free_bytes_at

    nested = tmp_path / "a" / "b" / "c" / "missing_file"
    free = free_bytes_at(nested)
    assert free is not None
    assert free >= 0


def test_free_bytes_at_returns_none_on_statvfs_error(tmp_path: Path, monkeypatch):
    from vllm_ascend.observability.runtime_guard import dump as dump_mod

    def _boom(_path):
        raise OSError("no statvfs")

    monkeypatch.setattr(dump_mod.os, "statvfs", _boom)
    assert dump_mod.free_bytes_at(tmp_path) is None


def test_estimate_dump_bytes_scales_with_blocks():
    cache = torch.zeros(4, 8, 2)
    reader = KvCacheReader(
        SimpleNamespace(
            kv_caches={"L0": cache},
            kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["L0"])]),
            block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        )
    )
    empty = reader.estimate_dump_bytes(manager_block_ids_by_group=[[]])
    two = reader.estimate_dump_bytes(manager_block_ids_by_group=[[0, 1]])
    assert empty == 0
    assert two == int(cache.nbytes) // 2


def test_dump_kv_skips_when_free_below_payload_plus_headroom(tmp_path, monkeypatch):
    from vllm_ascend.observability.runtime_config._defaults import DUMP_FREE_HEADROOM_BYTES
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction

    cache = torch.zeros(4, 8, 2)
    reader = KvCacheReader(
        SimpleNamespace(
            kv_caches={"L0": cache},
            kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["L0"])]),
            block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        )
    )
    estimated = reader.estimate_dump_bytes(manager_block_ids_by_group=[[0]])
    tp_size = 4
    headroom = DUMP_FREE_HEADROOM_BYTES
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.action.actions.free_bytes_at",
        lambda _path: estimated + headroom - 1,
    )
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.action.actions.runner_tp_world_size",
        lambda _runner: tp_size,
    )
    quota = MagicMock()
    rc = SimpleNamespace(
        dump_root=lambda: str(tmp_path),
    )
    ctx = _dump_ctx(
        tmp_path=tmp_path,
        incident=Incident(incident_type="token_repeat", req_id="r1", block_ids=[0]),
        quota=quota,
        kv_reader=reader,
        runner=SimpleNamespace(tp_size=tp_size),
        rc=rc,
        rank_tag="tp0",
    )
    DumpKvAction().run(ctx)
    quota.try_consume.assert_not_called()
    assert not (tmp_path / "token_repeat" / "r1").exists()
    assert ctx.detail.get("dump_skip_reason") == "insufficient_free_space"


def test_dump_kv_quota_block_does_not_create_dump_tree(tmp_path, monkeypatch):
    """Pre-arm quota/cooldown skip must not mkdir chatcmpl trees."""
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction

    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.action.actions.request_manager_blocks",
        lambda *_a, **_k: [[0]],
    )
    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.action.actions.runner_tp_world_size",
        lambda _runner: 1,
    )
    quota = MagicMock()
    quota.try_consume_reason.return_value = (False, "quota_exceeded")
    ctx = _dump_ctx(
        tmp_path=tmp_path,
        incident=Incident(incident_type="token_repeat", req_id="chatcmpl-x", block_ids=[0], wave=7),
        quota=quota,
        rank_tag="dp0_tp0_pp0_pcp0_dcp0",
    )
    DumpKvAction().run(ctx)
    assert ctx.detail.get("dump_skip_reason") == "quota_exceeded"
    assert not (tmp_path / "token_repeat").exists()
    assert list(tmp_path.rglob("dump_skipped.json")) == []


def test_dump_kv_arms_when_request_finished_stamps_flag(tmp_path):
    """Finished-but-not-reaped may still arm; request_finished_at_dump is set."""
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.mark_finished(["r1"], wave=0)

        def _queue(job):
            store.add_dump_jobs([job["req_id"]])
            return True

        guard = MagicMock()
        guard.queue_kv_dump.side_effect = _queue
        runner = SimpleNamespace(
            tp_rank=0,
            dp_rank=0,
            dcp_rank=0,
            dcp_size=1,
            runtime_guard=guard,
        )
        ctx = _dump_ctx(
            tmp_path=tmp_path,
            incident=Incident(
                incident_type="token_repeat",
                req_id="r1",
                block_ids=[0],
                wave=3,
                block_ids_read_waves=(4, 4),
            ),
            runner=runner,
            rank_tag="dp0_tp0_pp0_pcp0_dcp0",
            rc=_dump_rc(tmp_path),
        )
        DumpKvAction().run(ctx)
        guard.queue_kv_dump.assert_called_once()
        job = guard.queue_kv_dump.call_args.args[0]
        assert job["request_finished_at_dump"] is True
        assert job["dump_block_table_wave"] == 4
        assert job["manager_block_ids_by_group"] == [[0]]
        info = tmp_path / "token_repeat" / "r1" / "wave_3" / "request_info.json"
        assert info.is_file()
        data = json.loads(info.read_text(encoding="utf-8"))
        assert data["request_finished_at_dump"] is True
        assert store.get_state("r1") is not None
        assert store.get_state("r1").dump_jobs >= 1
    finally:
        RequestGuardStore.reset_for_tests()


def test_dump_kv_skips_when_request_reaped(tmp_path):
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.mark_finished(["r1"], wave=0)
        store.clear("r1")
        assert store.kv_dump_allowed("r1") is False
        quota = MagicMock()
        ctx = _dump_ctx(
            tmp_path=tmp_path,
            incident=Incident(incident_type="token_repeat", req_id="r1", block_ids=[0]),
            quota=quota,
            rank_tag="dp0_tp0_pp0_pcp0_dcp0",
            rc=_dump_rc(tmp_path),
        )
        DumpKvAction().run(ctx)
        quota.try_consume.assert_not_called()
        # Arm-time skip (#24116): no directory tree, no dump_skipped.json
        # marker; the warning log line and report detail carry the evidence.
        markers = list(tmp_path.glob("**/dump_skipped.json"))
        assert markers == []
        assert ctx.detail["dump_skip_reason"] == "reaped"
    finally:
        RequestGuardStore.reset_for_tests()


def test_dump_kv_writes_request_info_json(tmp_path):
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        ctx = _dump_ctx(
            tmp_path=tmp_path,
            incident=Incident(
                incident_type="token_repeat",
                req_id="r1",
                block_ids=[0, 1],
                wave=7,
                detail={"repeat_sum": 99},
            ),
            detail={
                "repeat_sum": 99,
                "prompt_token_count": 3,
                "output_token_count": 5,
                "block_ids": [0, 1],
            },
            rank_tag="dp0_tp0_pp0_pcp0_dcp0",
        )
        DumpKvAction().run(ctx)
        guard = ctx.runner.runtime_guard
        guard.queue_kv_dump.assert_called_once()
        info = tmp_path / "token_repeat" / "r1" / "wave_7" / "request_info.json"
        assert info.is_file()
        data = json.loads(info.read_text(encoding="utf-8"))
        assert data["req_id"] == "r1"
        assert data["incident_type"] == "token_repeat"
        assert data["dump_arm_wave"] == 7
        assert data["block_ids"] == [0, 1]
        assert data["request_finished_at_dump"] is False
        assert data["detail"]["repeat_sum"] == 99
        assert data["detail"]["prompt_token_count"] == 3
        assert "prompt_token_ids" not in data["detail"]
    finally:
        RequestGuardStore.reset_for_tests()


def test_write_kv_dump_skipped_marker(tmp_path):
    from vllm_ascend.observability.runtime_guard.dump import write_kv_dump_skipped

    path = write_kv_dump_skipped(
        tmp_path,
        req_id="r2",
        incident_type="logits_finite",
        reason="reaped",
        stage="drain",
        rank_tag="dp0_tp0_pp1_pcp0_dcp0",
        wave=3,
    )
    assert path is not None and path.is_file()
    assert path.name == "dump_skipped.json"
    assert "wave_3" in str(path)
    assert "dp0_tp0_pp1_pcp0_dcp0" in str(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["stage"] == "drain"
    assert data["reason"] == "reaped"
    assert data["incident_type"] == "logits_finite"


def test_write_kv_dump_skipped_arm_reasons(tmp_path):
    from vllm_ascend.observability.runtime_guard.dump import write_kv_dump_skipped

    path = write_kv_dump_skipped(
        tmp_path,
        req_id="__manual_trigger__",
        incident_type="manual_trigger",
        reason="no_dump_targets",
        stage="arm",
        rank_tag="dp0_tp0_pp0_pcp0_dcp0",
        wave=4,
        detail={"scope": "all_requests"},
    )
    assert path is not None and path.is_file()
    assert path.name == "dump_skipped.json"
    assert "wave_4" in str(path)
    assert "dp0_tp0_pp0_pcp0_dcp0" in str(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["reason"] == "no_dump_targets"
    assert data["dump_arm_wave"] == 4
    assert data["detail"]["scope"] == "all_requests"


def test_dump_kv_no_targets_skips_without_marker(tmp_path, monkeypatch):
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_TYPE, RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        monkeypatch.setattr(
            "vllm_ascend.observability.runtime_guard.state.iter_local_request_rows",
            lambda _runner: [],
        )
        ctx = _dump_ctx(
            tmp_path=tmp_path,
            incident=Incident(
                incident_type=MANUAL_TRIGGER_TYPE,
                req_id="__manual_trigger__",
                consume_quota=False,
                wave=9,
            ),
            action_overrides={"dump_kv": {"scope": "all_requests"}},
        )
        DumpKvAction().run(ctx)
        # Arm-time skip (#24116): no directory tree, no dump_skipped.json
        # marker; the warning log line and report detail carry the evidence.
        markers = list(tmp_path.glob("**/dump_skipped.json"))
        assert markers == []
        assert ctx.detail["dump_skip_reason"] == "no_dump_targets"
    finally:
        RequestGuardStore.reset_for_tests()


def test_dump_kv_all_requests_enumerates_local_batch(tmp_path):
    """Each target's JSON and tensor shards must describe the same request."""
    from vllm_ascend.observability.runtime_guard.action.actions import DumpKvAction
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    try:
        guard = MagicMock()
        guard.queue_kv_dump.side_effect = lambda job: True
        runner = SimpleNamespace(
            tp_rank=0,
            dp_rank=0,
            dcp_rank=0,
            dcp_size=1,
            runtime_guard=guard,
            input_batch=SimpleNamespace(req_ids=["r1", "r2"]),
            requests={
                "r1": SimpleNamespace(prompt_token_ids=[101], output_token_ids=[11], block_ids=([1],)),
                "r2": SimpleNamespace(prompt_token_ids=[202], output_token_ids=[22, 23], block_ids=([2],)),
            },
            kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["L0"])]),
            kv_caches={"L0": torch.tensor([[0], [11], [22]])},
            block_tables=SimpleNamespace(blocks_per_kv_block=1),
        )
        ctx = _dump_ctx(
            tmp_path=tmp_path,
            incident=Incident(
                incident_type="token_repeat",
                req_id="r1",
                block_ids=[1],
                consume_quota=True,
            ),
            runner=runner,
            rc=_dump_rc(tmp_path, report_save_sensitive_info=lambda: True),
            detail={"repeat_sum": 1, "prompt_token_ids": [101], "output_token_ids": [11], "recent_token_ids": [11]},
            action_overrides={"dump_kv": {"scope": "all_requests"}},
        )
        DumpKvAction().run(ctx)
        assert guard.queue_kv_dump.call_count == 2
        req_ids = {c.args[0]["req_id"] for c in guard.queue_kv_dump.call_args_list}
        assert req_ids == {"r1", "r2"}
        arm_ids = {c.args[0]["arm_id"] for c in guard.queue_kv_dump.call_args_list}
        assert len(arm_ids) == 1
        from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

        proc = SimpleNamespace(
            runner=runner,
            runtime_config=ctx.runtime_config,
            quota=ctx.quota,
            action_executor=SimpleNamespace(_kv_reader=KvCacheReader(runner), submit_heavy=None),
            wave_tracker=SimpleNamespace(current_wave=lambda: 1),
        )
        RuntimeGuardProcessor._run_kv_dumps(proc, [c.args[0] for c in guard.queue_kv_dump.call_args_list])
        for rid, prompt, output, page in (("r1", [101], [11], 1), ("r2", [202], [22, 23], 2)):
            directory = tmp_path / "token_repeat" / rid / "wave_unknown"
            info = json.loads((directory / "request_info.json").read_text(encoding="utf-8"))
            shard = torch.load(next(directory.rglob("*.pt")), weights_only=True)
            assert info["req_id"] == shard["req_id"] == rid
            assert shard["block_ids"] == [page]
            assert shard["tensor"].item() == output[0]
            assert info["detail"]["prompt_token_ids"] == prompt
            assert info["detail"]["output_token_ids"] == output
            if rid == "r2":
                assert "repeat_sum" not in info["detail"] and "recent_token_ids" not in info["detail"]
    finally:
        RequestGuardStore.reset_for_tests()


def test_queue_kv_dump_dedupes_req_id_same_step():
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    from ._helpers import capture_logger_text

    proc = SimpleNamespace(_kv_dump_jobs=[])
    with capture_logger_text("vllm_ascend.observability.runtime_guard.processor_dump") as buf:
        assert RuntimeGuardProcessor.queue_kv_dump(proc, {"req_id": "r1", "arm_id": "a", "wave": 1}) is True
        assert RuntimeGuardProcessor.queue_kv_dump(proc, {"req_id": "r1", "arm_id": "b", "wave": 1}) is False
    assert "already pending" in buf.getvalue()
    # Different arm wave may queue again (previous job not yet drained).
    assert RuntimeGuardProcessor.queue_kv_dump(proc, {"req_id": "r1", "arm_id": "c", "wave": 2}) is True
    assert RuntimeGuardProcessor.queue_kv_dump(proc, {"req_id": "r2", "arm_id": "b", "wave": 1}) is True
    assert [(j["req_id"], j["wave"]) for j in proc._kv_dump_jobs] == [
        ("r1", 1),
        ("r1", 2),
        ("r2", 1),
    ]


def test_mrv1_host_mirror_table_is_not_used():
    """Alex #2: do not return manager-granularity ids from MRV1 host-mirror tables."""
    import numpy as np

    from vllm_ascend.observability.runtime_guard.dump import block_ids_for_request

    # Tempting MRV1-style batch table with manager ids — must be ignored.
    host_table = SimpleNamespace(
        num_blocks_per_row=[2],
        block_table=SimpleNamespace(np=np.array([[1, 2, 0]], dtype=np.int32)),
    )
    input_batch = SimpleNamespace(
        req_id_to_index={"r1": 0},
        req_ids=["r1"],
        block_table=SimpleNamespace(block_tables=[host_table]),
        idx_mapping_np=None,  # no V2 state mapping → cannot resolve via block_tables
    )
    runner = SimpleNamespace(
        requests=None,
        input_batch=input_batch,
        execute_model_state=None,
        block_tables=None,
        req_states=None,
    )
    assert block_ids_for_request(runner, "r1") == []


def test_bug4_block_ids_v2_without_input_batch():
    """BUG-4: after sample_tokens clears execute_model_state, still resolve via req_states."""
    import numpy as np

    from vllm_ascend.observability.runtime_guard.dump import block_ids_for_request

    # state slots 0..2; req lives at persistent index 2 with 3 blocks
    num_blocks = SimpleNamespace(np=np.array([[0, 0, 3]], dtype=np.int32))
    entry = SimpleNamespace(
        np=np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [10, 11, 12, 0],
            ],
            dtype=np.int32,
        ),
        gpu=None,
    )
    block_tables = SimpleNamespace(num_blocks=num_blocks, block_tables=[entry])
    req_states = SimpleNamespace(req_id_to_index={"cmpl-a": 2})
    runner = SimpleNamespace(
        requests=None,
        input_batch=None,
        execute_model_state=None,
        block_tables=block_tables,
        req_states=req_states,
    )
    assert block_ids_for_request(runner, "cmpl-a") == [10, 11, 12]
    assert block_ids_for_request(runner, "missing") == []


def test_bug4_block_ids_v2_gpu_row_when_no_host_np():
    """StagedWriteTensor-style: only ``.gpu``, sync row to host."""
    import numpy as np

    from vllm_ascend.observability.runtime_guard.dump import block_ids_for_request

    num_blocks = SimpleNamespace(np=np.array([[2]], dtype=np.int32))
    gpu_row = torch.tensor([[7, 8, 9]], dtype=torch.int32)
    entry = SimpleNamespace(np=None, gpu=gpu_row)
    block_tables = SimpleNamespace(num_blocks=num_blocks, block_tables=[entry])
    runner = SimpleNamespace(
        requests=None,
        input_batch=None,
        execute_model_state=None,
        block_tables=block_tables,
        req_states=SimpleNamespace(req_id_to_index={"r0": 0}),
    )
    assert block_ids_for_request(runner, "r0") == [7, 8]


def test_token_repeat_step_over_credits_diluted_burst(tmp_path: Path):
    """A burst diluted by trailing unique tokens still counts as one over step.

    wenjinhust review on #24706: with an end-state-only verdict, a chunk of
    ``[7]*6 + [8..13]`` ends under threshold and the step is treated as not
    over threshold, resetting the counter and losing recall for burst+tail
    repeats. A step is over threshold when ANY token in it pushes
    ``repeat_sum`` over the threshold; the counter still advances one step
    at a time, so a burst alone cannot satisfy ``consecutive_hits > 1``.
    """
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.detector.token_repeat import TokenRepeatDetector
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c_step_over.json",
        report_dir=tmp_path / "r_step_over",
        ensure_file=True,
        hot_reload=False,
    )
    tr = cfg._data["detector"]["token_repeat"]
    tr["enabled"] = True
    tr["window"] = 8
    tr["repeat_sum_threshold"] = 4
    tr["min_tokens"] = 3
    tr["consecutive_hits"] = 1

    det = TokenRepeatDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()

    # Warmup: three unique tokens.
    assert det.check_all([[10, 11, 12]], req_ids=["mix"]) == []

    # Burst + long unique tail: repeat_sum peaks at 15 mid-chunk (score 5 on
    # the 6th repeat), then the unique tail fully evicts the repeats and the
    # chunk ENDS at repeat_sum=0 with last_score=0. Step-over semantics still
    # credit this step and alert (consecutive_hits=1); the end-state-only
    # verdict would have stayed silent here.
    alerts = det.check_all(
        [[7, 7, 7, 7, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15]],
        req_ids=["mix"],
    )
    assert len(alerts) == 1
    assert alerts[0].req_id == "mix"
    state = det._states["mix"]
    assert state.consecutive_hits == 1
    assert alerts[0].detail["chunk_max_score"] == 5
    assert alerts[0].detail["last_score"] == 0
    assert alerts[0].detail["repeat_sum"] == 0

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_token_repeat_empty_chunk_leaves_no_orphan_state(tmp_path: Path):
    """An empty chunk for a NEW request returns None without creating state."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.detector.token_repeat import TokenRepeatDetector
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / "c_orphan.json",
        report_dir=tmp_path / "r_orphan",
        ensure_file=True,
        hot_reload=False,
    )
    cfg._data["detector"]["token_repeat"]["enabled"] = True
    det = TokenRepeatDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()

    assert det.check_one(0, "brand-new", []) is None
    assert det.check_one(0, "brand-new", ()) is None
    assert "brand-new" not in det._states

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def _spec_detector(tmp_path: Path, *, window: int = 4) -> SpecAcceptanceDetector:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / f"c_spec_{window}.json",
        report_dir=tmp_path / f"r_spec_{window}",
        ensure_file=True,
        hot_reload=False,
    )
    sec = cfg._data["detector"]["spec_acceptance"]
    sec["enabled"] = True
    sec["window"] = window
    det = SpecAcceptanceDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()
    return det


def test_spec_acceptance_detects_low_acceptance_after_window_fills(tmp_path: Path, monkeypatch):
    """Degraded steps trigger the low-side alert once the window rolls in.

    Also covers the defensive get_pp_group fallback: the parallel-state
    lookup raises (no initialized groups) and detection still proceeds,
    mirroring rank_gate's runner_tp_rank fallback.
    """
    import vllm_ascend.observability.runtime_guard.detector.spec_acceptance as spec_mod

    def _boom():
        raise RuntimeError("no parallel state in test")

    monkeypatch.setattr(spec_mod, "get_pp_group", _boom)

    det = _spec_detector(tmp_path, window=4)

    # Four healthy steps (3 accepted of draft_len 3, bonus included in acc).
    for _ in range(4):
        assert det.check_one(0, "r", None, accepted_token_num=3, sampled_ids=[1, 2, 3, 4], draft_len_hint=3) is None
    st = det._history["r"]
    assert len(st) == 4 and st[-1][0] == 2  # accepted_draft = acc - bonus

    # Two degraded steps dilute the window (rate 0.5, then 0.33) — no alert.
    for _ in range(2):
        assert det.check_one(0, "r", None, accepted_token_num=1, sampled_ids=[5], draft_len_hint=3) is None
    # Third degraded step rolls the window into [2,0,0,0]:
    # rate = 2/12 = 0.167 < 0.3 and len = 2/4 < 1.4 -> alert.
    alert = det.check_one(0, "r", None, accepted_token_num=1, sampled_ids=[6], draft_len_hint=3)
    assert alert is not None
    assert alert.incident_type == "spec_acceptance"
    assert alert.detail["acceptance_rate"] == 0.16666666666666666
    assert alert.detail["acceptance_len"] == 0.5
    assert alert.detail["accepted_draft_count"] == 0

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_spec_acceptance_clamps_corrupt_accepted_count(tmp_path: Path, monkeypatch):
    """acc beyond draft_len + 1 is clamped so rate cannot exceed 1.0."""
    import vllm_ascend.observability.runtime_guard.detector.spec_acceptance as spec_mod

    def _boom():
        raise RuntimeError("no parallel state in test")

    monkeypatch.setattr(spec_mod, "get_pp_group", _boom)
    det = _spec_detector(tmp_path, window=4)

    # Warm the window with fully-accepted steps (acc=4: 3 drafts + bonus).
    for _ in range(3):
        assert det.check_one(0, "r", None, accepted_token_num=4, sampled_ids=[1, 2, 3, 4], draft_len_hint=3) is None
    # Corrupt count: acc=10 with draft_len=3 -> acc clamps to draft_len + 1
    # (4), accepted_draft clamps to 3, so rate stays at 1.0 instead of
    # inflating to 3.0. The high side trips (rate 1.0 > 0.96, len 3.0 > 2.8)
    # and the report shows the clamped counts consistently.
    alert = det.check_one(0, "r", None, accepted_token_num=10, sampled_ids=[1, 2, 3, 4], draft_len_hint=3)
    assert alert is not None
    assert alert.detail["accepted_count"] == 4
    assert alert.detail["accepted_count_raw"] == 10
    assert alert.detail["accepted_count_clamped"] is True
    assert alert.detail["accepted_draft_count"] == 3
    assert alert.detail["acceptance_rate"] == 1.0

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_spec_acceptance_rejects_contradictory_thresholds(tmp_path: Path):
    """low >= high (either axis) rejects the whole section update atomically.

    The cross-field gate runs in the base ``_apply_detector_section``
    *before* the enabled flip, so a rejected update must not leave the
    detector enabled with stale thresholds — a half-applied state is
    impossible (Orla-see review on #24781).
    """
    det = _spec_detector(tmp_path, window=4)
    assert det._low_threshold == 0.3 and det._high_threshold == 0.96
    assert det._len_low_threshold == 1.4 and det._len_high_threshold == 2.8
    assert det.enabled is True

    # Start from disabled so the enable flip of a rejected update is
    # observable.
    det._apply_detector_section({"enabled": False})
    assert det.enabled is False

    # enabled=true + contradictory rate thresholds: rejected whole — the
    # detector is NOT left enabled, and previous values are kept.
    det._apply_detector_section({"enabled": True, "low_threshold": 0.9, "high_threshold": 0.5})
    assert det.enabled is False
    assert det._low_threshold == 0.3 and det._high_threshold == 0.96

    # Same for the length axis.
    det._apply_detector_section({"enabled": True, "len_low_threshold": 2.9, "len_high_threshold": 1.0})
    assert det.enabled is False
    assert det._len_low_threshold == 1.4 and det._len_high_threshold == 2.8

    # A valid update applies atomically: enable and values land together,
    # omitted fields keep their previous values.
    det._apply_detector_section({"enabled": True, "low_threshold": 0.2, "len_low_threshold": 1.0})
    assert det.enabled is True
    assert det._low_threshold == 0.2 and det._len_low_threshold == 1.0
    assert det._high_threshold == 0.96 and det._len_high_threshold == 2.8

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_spec_acceptance_pp_fallback_is_not_cached(tmp_path: Path, monkeypatch):
    """A failed PP resolution is step-local: the fallback is not cached.

    Orla-see review on #24781: after one transient failure a non-last PP
    rank must not be pinned to treat-as-last forever — only a successful
    resolution lands (and pins) the real value.
    """
    import vllm_ascend.observability.runtime_guard.detector.spec_acceptance as spec_mod

    class _Group:
        def __init__(self, last: bool) -> None:
            self.is_last_rank = last

    calls: list[int] = []

    def _flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("parallel state not ready")
        return _Group(False)

    monkeypatch.setattr(spec_mod, "get_pp_group", _flaky)
    det = _spec_detector(tmp_path, window=4)

    # First resolution fails: fallback True applies to this step only,
    # and nothing is cached on the instance.
    assert det._resolve_pp_is_last() is True
    assert det._pp_is_last is None

    # Second resolution succeeds: the real value lands and is pinned.
    assert det._resolve_pp_is_last() is False
    assert det._pp_is_last is False

    # Once pinned, no further resolution attempts are made.
    attempts = len(calls)
    assert det._resolve_pp_is_last() is False
    assert len(calls) == attempts

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_spec_acceptance_config_rejects_contradictory_thresholds():
    """validate_runtime_config rejects contradictory spec_acceptance thresholds.

    Major 1 / zhaochuang001 review on #24781: the rejection happens at the
    config layer, so the whole update is atomic — a detector stays disabled
    (or keeps prior thresholds) instead of being enabled with stale values.
    """
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config
    from vllm_ascend.observability.runtime_config.detector_catalog import build_detector_defaults

    def _runtime_config(low=None, high=None, len_low=None, len_high=None):
        """A complete runtime config (validate requires every top section)."""
        detector = {k: dict(v) for k, v in build_detector_defaults().items()}
        sa = detector["spec_acceptance"]
        sa["enabled"] = True
        if low is not None:
            sa["low_threshold"], sa["high_threshold"] = low, high
        if len_low is not None:
            sa["len_low_threshold"], sa["len_high_threshold"] = len_low, len_high
        return {
            "dump": {},
            "ascend_log": {},
            "metrics": {},
            "report": {},
            "actions": {},
            "detector": detector,
        }

    try:
        validate_runtime_config(_runtime_config(low=0.9, high=0.5))
        raise SystemExit("contradictory rate thresholds must raise")
    except ValueError as exc:
        assert "low_threshold" in str(exc)

    try:
        validate_runtime_config(_runtime_config(len_low=2.9, len_high=1.0))
        raise SystemExit("contradictory length thresholds must raise")
    except ValueError as exc:
        assert "len_low_threshold" in str(exc)

    # Healthy thresholds pass validation untouched.
    ok = _runtime_config(low=0.2, high=0.9)
    validate_runtime_config(ok)
    assert ok["detector"]["spec_acceptance"]["low_threshold"] == 0.2


def _draft_detector(tmp_path: Path, *, enabled: bool = True) -> DraftLogitsFiniteDetector:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
    from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()
    cfg = RuntimeConfig(
        config_path=tmp_path / f"c_draft_{int(enabled)}.json",
        report_dir=tmp_path / f"r_draft_{int(enabled)}",
        ensure_file=True,
        hot_reload=False,
    )
    cfg._data["detector"]["draft_logits_finite"]["enabled"] = enabled
    det = DraftLogitsFiniteDetector(runtime_config=cfg, runner=SimpleNamespace(tp_rank=0))
    det.refresh_from_config()
    return det


def test_draft_logits_finite_gate_attribution_and_kind(tmp_path: Path):
    """Async gate resolves at check_deferred; boundaries attribute rows."""
    import torch

    det = _draft_detector(tmp_path)

    # Two requests: r0 owns draft row 0, r1 owns rows 1-2. Row 2 has NaN.
    draft = torch.tensor(
        [
            [1.0, 2.0],
            [0.5, -1.0],
            [float("nan"), 3.0],
        ]
    )
    assert (
        det.check_all(
            draft_logits=draft,
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 3],
        )
        == []
    )

    alerts = det.check_deferred()
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.incident_type == "draft_logits_finite"
    assert alert.req_id == "r1"
    assert alert.req_idx == 1
    assert alert.is_ill is True
    assert alert.ill_type == 4  # ILL_TYPE_NAN
    assert alert.detail["stage"] == "draft_verify"
    assert alert.detail["finite_kind"] == "nan"
    assert alert.detail["bad_rows"] == [2]
    assert alert.detail["violation"] == "non_finite_draft_logits"

    # Already delivered: the deferred queue is drained.
    assert det.check_deferred() == []

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_pos_inf_and_clean_batch(tmp_path: Path):
    """A clean batch stays silent; +Inf rows report kind pos_inf."""
    import torch

    det = _draft_detector(tmp_path)

    clean = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert (
        det.check_all(
            draft_logits=clean,
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 2],
        )
        == []
    )
    assert det.check_deferred() == []

    inf_draft = torch.tensor([[1.0, float("inf")], [0.5, -1.0]])
    assert (
        det.check_all(
            draft_logits=inf_draft,
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 2],
        )
        == []
    )
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "r0"
    assert alerts[0].detail["finite_kind"] == "pos_inf"
    assert alerts[0].detail["bad_rows"] == [0]

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_never_guesses_and_skips(tmp_path: Path):
    """A1: unusable boundaries warn instead of alerting; skip + off stay quiet."""
    import torch

    det = _draft_detector(tmp_path)

    # A1: attribution follows the caller's declared boundaries. Rows inside
    # the covered range are attributed (contract, not guess); rows outside
    # the coverage are warned as unresolved, never guessed.
    draft = torch.tensor([[1.0, float("nan")], [0.5, -1.0], [2.0, 3.0]])
    assert (
        det.check_all(
            draft_logits=draft,
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 2],  # covers rows 0-1 only; row 2 uncovered
        )
        == []
    )
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "r0"
    assert alerts[0].detail["bad_rows"] == [0]

    # Wrong boundary length: unusable → skip the batch entirely.
    assert (
        det.check_all(
            draft_logits=draft,
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 2, 3],
        )
        == []
    )
    assert det.check_deferred() == []

    # Whole-batch skip (report.max_per_req write-full): no gate, no alert.
    assert (
        det.check_all(
            draft_logits=draft,
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 3],
            skip_req_ids={"r0", "r1"},
        )
        == []
    )
    assert det.check_deferred() == []

    # Disabled mid-flight: pending gates are dropped, not delivered.
    assert (
        det.check_all(
            draft_logits=torch.tensor([[1.0, float("nan")], [0.5, -1.0], [2.0, 3.0]]),
            req_ids=["r0", "r1"],
            cu_num_draft_tokens=[1, 3],
        )
        == []
    )
    det._enabled = False
    assert det.check_deferred() == []
    assert not det._pending_gates

    # Never-enabled detector stays silent even on a direct call.
    off = _draft_detector(tmp_path, enabled=False)
    assert (
        off.check_all(
            draft_logits=torch.tensor([[float("nan"), 1.0]]),
            req_ids=["r0"],
            cu_num_draft_tokens=[1],
        )
        == []
    )
    assert off.check_deferred() == []

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_cache_mode_gates_only_verifier_rows(tmp_path: Path):
    """DraftLogitsCache path: gate only scheduled slots x drafted steps.

    zhaochuang001 review on #24755: on current vLLM the runner passes a
    DraftLogitsCache whose ``values`` are indexed by request slot and draft
    step. Non-contiguous slots must be gathered individually, steps beyond
    a request's draft count hold fill values, and a NaN in an unused slot
    must never fire. A batch-sharded cache (row_mapping set) is skipped —
    the NPU rejection sampler rejects it too.
    """
    import torch

    det = _draft_detector(tmp_path)

    # Cache values: [num_rows=6, num_steps=3, V=3]. Non-contiguous slots:
    # r0 -> row 5, r1 -> row 2; each drafts 2 steps. Metadata arrives as the
    # device tensors the verifier itself reads: idx_mapping slots and
    # cu_num_logits (per-request counts = diff - 1 = [2, 2]).
    values = torch.zeros(6, 3, 3)
    cache = SimpleNamespace(values=values, row_mapping=None)
    slots = torch.tensor([5, 2])
    cu_logits = torch.tensor([3, 6, 9])

    # NaN in an UNUSED slot (row 0) and in slot 5's step 2 (beyond r0's
    # drafted steps): neither is in the verifier read set — no fire.
    values[0, 0, 1] = float("nan")
    values[5, 2, 0] = float("inf")
    assert (
        det.check_all(
            draft_logits=cache,
            req_ids=["r0", "r1"],
            draft_row_slots=slots,
            cu_num_logits_dev=cu_logits,
        )
        == []
    )
    assert det.check_deferred() == []

    # NaN inside a drafted step of slot 2 (r1): fires with kind + cache row.
    values[2, 1, 2] = float("nan")
    assert (
        det.check_all(
            draft_logits=cache,
            req_ids=["r0", "r1"],
            draft_row_slots=slots,
            cu_num_logits_dev=cu_logits,
        )
        == []
    )
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "r1"
    assert alerts[0].req_idx == 1
    assert alerts[0].detail["finite_kind"] == "nan"
    assert alerts[0].detail["cache_row"] == 2

    # Batch-sharded cache (row_mapping set): skipped, consistent with the
    # NPU rejection sampler.
    sharded = SimpleNamespace(values=values, row_mapping=torch.zeros(6, dtype=torch.int32))
    assert (
        det.check_all(
            draft_logits=sharded,
            req_ids=["r0", "r1"],
            draft_row_slots=slots,
            cu_num_logits_dev=cu_logits,
        )
        == []
    )
    assert det.check_deferred() == []

    # Missing slot mapping (cache mode): skipped, never guessed.
    assert (
        det.check_all(
            draft_logits=cache,
            req_ids=["r0", "r1"],
            cu_num_logits_dev=cu_logits,
        )
        == []
    )
    assert det.check_deferred() == []

    # Unsupported type: skipped.
    assert (
        det.check_all(
            draft_logits=object(),
            req_ids=["r0"],
            cu_num_draft_tokens=[1],
        )
        == []
    )
    assert det.check_deferred() == []

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_cache_tolerates_neg_inf_masks(tmp_path: Path):
    """Legitimate -inf vocab masks must not fire; full -inf rows must.

    Liuchenbing-2026 review on #24755: DFlash2/DSpark speculators fill
    unselected vocab entries of the DraftLogitsCache with -inf (top-k
    pruning / reduced-vocab scatter), so an any() over the vocab dim would
    false-alarm on every verify step. Only a step whose whole vocab row is
    -inf counts as -inf; NaN in any entry is still an anomaly.
    """
    import torch

    det = _draft_detector(tmp_path)

    # DFlash2-style cache: filled with -inf, only top-2 columns written.
    values = torch.full((6, 3, 5), float("-inf"))
    cache = SimpleNamespace(values=values, row_mapping=None)
    slots = torch.tensor([5, 2])
    cu_logits = torch.tensor([3, 6, 9])  # counts = [2, 2]

    # Healthy: top-2 columns hold finite values, rest are mask -inf.
    values[5, 0, 0] = 1.0
    values[5, 0, 1] = 2.0
    values[5, 1, 0] = 0.5
    values[5, 1, 1] = 1.5
    values[2, 0, 2] = 1.0
    values[2, 0, 3] = 2.0
    values[2, 1, 2] = 0.5
    values[2, 1, 3] = 1.5
    assert (
        det.check_all(
            draft_logits=cache,
            req_ids=["r0", "r1"],
            draft_row_slots=slots,
            cu_num_logits_dev=cu_logits,
        )
        == []
    )
    assert det.check_deferred() == []

    # Full -inf drafted step on r1's slot: the step carries no usable value.
    values[2, 1, :] = float("-inf")
    assert (
        det.check_all(
            draft_logits=cache,
            req_ids=["r0", "r1"],
            draft_row_slots=slots,
            cu_num_logits_dev=cu_logits,
        )
        == []
    )
    alerts = det.check_deferred()
    assert len(alerts) == 1 and alerts[0].req_id == "r1"
    assert alerts[0].detail["finite_kind"] == "neg_inf"

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_nan_with_neg_inf_mask_reports_nan(tmp_path: Path):
    """NaN inside a masked row still fires, with kind=nan (not neg_inf)."""
    import torch

    det = _draft_detector(tmp_path)
    values = torch.full((6, 3, 5), float("-inf"))
    cache = SimpleNamespace(values=values, row_mapping=None)
    slots = torch.tensor([4])
    cu_logits = torch.tensor([3, 6])  # count = [2]

    values[4, 0, 0] = 1.0
    values[4, 0, 1] = 2.0
    values[4, 1, 0] = float("nan")  # one NaN entry inside a masked row

    assert det.check_all(draft_logits=cache, req_ids=["rm"], draft_row_slots=slots, cu_num_logits_dev=cu_logits) == []
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].detail["finite_kind"] == "nan"

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_negative_slots_excluded(tmp_path: Path):
    """Negative slots (upstream skipped-request marker) are never attributed.

    wenjinhust Major 1 on #24755: upstream post_update marks skipped
    requests with req_state_idx < 0. A naive gather reads the LAST cache
    row via negative indexing, so a NaN sitting there would be falsely
    attributed to the skipped request whenever its draft count is positive.
    """
    import torch

    det = _draft_detector(tmp_path)
    values = torch.zeros(6, 3, 5)
    cache = SimpleNamespace(values=values, row_mapping=None)
    # r_neg is a skipped request (slot -1) whose draft count is 2 — without
    # the valid-slot mask the gather would read cache row 5 (= -1 index).
    slots = torch.tensor([-1, 2])
    cu_logits = torch.tensor([3, 6, 9])  # counts = [2, 2]
    values[5, 0, 0] = float("nan")  # "another request's" NaN in the last row
    values[2, 1, 1] = float("nan")  # real NaN inside r1's drafted steps

    assert (
        det.check_all(draft_logits=cache, req_ids=["r_neg", "r1"], draft_row_slots=slots, cu_num_logits_dev=cu_logits)
        == []
    )
    alerts = det.check_deferred()
    assert len(alerts) == 1
    assert alerts[0].req_id == "r1"
    assert alerts[0].detail["finite_kind"] == "nan"

    RequestGuardStore.reset_for_tests()
    RequestIoSnapshotManager.reset_for_tests()


def test_draft_logits_finite_truncated_device_metadata_is_unusable(tmp_path: Path):
    """Truncated idx_mapping/cu_num_logits never reach the detector launch.

    wenjinhust review on #24755: the processor's ``device_ok`` must check
    ``numel()``, not just ``is not None`` — a truncated tensor would make
    the detector-side gather raise on a shape mismatch, and the failure
    would only surface as a generic soft-fail log, silently disabling
    detection. Truncated metadata is treated as unusable instead: with no
    usable host mirror the batch is skipped with the explainable warning;
    with a usable host mirror the flat path still runs.
    """
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

    proc = object.__new__(RuntimeGuardProcessor)
    proc.detectors = MagicMock()
    proc._soft_fail = MagicMock(side_effect=lambda hook, fn: fn())

    cache = SimpleNamespace(values=torch.zeros(6, 3, 5), row_mapping=None)

    # slots shorter than num_reqs, cu shorter than num_reqs + 1, and no
    # host mirror: neither attribution source is usable -> the gate is
    # skipped before any launch.
    batch = SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping=torch.tensor([5]),
        cu_num_logits=torch.tensor([3]),
        cu_num_logits_np=None,
    )
    proc.check_before_verify_draft(draft_logits=cache, input_batch=batch)
    proc.detectors.check_before_verify_draft.assert_not_called()

    # A non-tensor slot mapping (no numel) is unusable the same way.
    batch_nontensor = SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping=[5],
        cu_num_logits=torch.tensor([3]),
        cu_num_logits_np=None,
    )
    proc.check_before_verify_draft(draft_logits=cache, input_batch=batch_nontensor)
    proc.detectors.check_before_verify_draft.assert_not_called()

    # Device metadata truncated but host mirror usable: the flat path
    # still runs — the cache attribution alone is disabled.
    batch_flat = SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping=torch.tensor([5]),
        cu_num_logits=torch.tensor([3]),
        cu_num_logits_np=[3, 6, 9],
    )
    proc.check_before_verify_draft(draft_logits=cache, input_batch=batch_flat)
    kwargs = proc.detectors.check_before_verify_draft.call_args.kwargs
    assert kwargs["draft_row_slots"] is None
    assert kwargs["cu_num_logits_dev"] is None
    assert kwargs["cu_num_draft_tokens"] == [2, 4]  # cumulative: 2 + 2
