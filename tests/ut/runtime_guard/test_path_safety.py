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

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import regex as re
import torch

from vllm_ascend.observability.runtime_guard import dump, paths
from vllm_ascend.observability.runtime_guard.action import actions
from vllm_ascend.observability.runtime_guard.paths import sanitize_path_segment
from vllm_ascend.observability.runtime_guard.processor_dump import RuntimeGuardDumpMixin
from vllm_ascend.observability.runtime_guard.rank_gate import dump_rank_tag
from vllm_ascend.observability.runtime_guard.report import ReportWriter
from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_REQ_ID, MANUAL_TRIGGER_TYPE, Incident

INCIDENT_TYPE = "token_repeat"


def _runner(req_id: str, layer: str = "L0") -> SimpleNamespace:
    return SimpleNamespace(
        kv_caches={layer: torch.arange(8).reshape(4, 2)},
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[layer])]),
        requests={req_id: SimpleNamespace(block_ids=([1],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
    )


def test_path_segments_preserve_standard_names(tmp_path: Path) -> None:
    safe = ["r1", "chatcmpl-abc123", "__manual_trigger__", "a_b", "a.b"]
    assert [sanitize_path_segment(value) for value in safe] == safe
    long_prefix = "a" * paths.MAX_PATH_SEGMENT_LEN
    unsafe = ["../outside", "a/b", "a\\b", "/absolute", ".", "..", ".hidden"] + [long_prefix + ch for ch in "xy"]
    encoded = {sanitize_path_segment(value) for value in unsafe}
    assert len(encoded) == len(unsafe)
    assert all(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*~[0-9a-f]{16}", value) for value in encoded)
    assert all(len(value) <= paths.MAX_PATH_SEGMENT_LEN and sanitize_path_segment(value) != value for value in encoded)
    rank = "dp0_tp1_pp?_pcp0_dcp0"
    wave_dir = paths.kv_dump_wave_dir(tmp_path, incident_type=INCIDENT_TYPE, req_id="r1", wave=7, rank_tag=rank)
    assert wave_dir.name == rank
    bad_rank = "../bad_rank"
    wave_dir = paths.kv_dump_wave_dir(tmp_path, incident_type=INCIDENT_TYPE, req_id="r1", wave=7, rank_tag=bad_rank)
    assert wave_dir.name == sanitize_path_segment(bad_rank, default="rank")
    layer = "model.layers.0.self_attn[0]"
    assert paths.kv_dump_snapshot_filename(req_id="r1", layer_name=layer) == f"r1_{layer}_req.pt"
    for layer in ("../model/layers.0[0]", "a" * (paths.MAX_LAYER_SEGMENT_LEN + 1)):
        safe_layer = sanitize_path_segment(layer, default="layer", max_len=paths.MAX_LAYER_SEGMENT_LEN)
        assert paths.kv_dump_snapshot_filename(req_id="r1", layer_name=layer) == f"r1_{safe_layer}_req.pt"


@pytest.mark.parametrize("value", ["../../outside_rel", "chatcmpl-/../../../outside_hdr-12345678", "absolute"])
def test_kv_dump_paths_keep_raw_request_ids(tmp_path: Path, value: str) -> None:
    dump_root = tmp_path / "dumps"
    req_id = str(tmp_path / "outside_abs") if value == "absolute" else value
    request = dict(incident_type=INCIDENT_TYPE, req_id=req_id, wave=7)
    out_dir = paths.kv_dump_wave_dir(dump_root, **request)
    marker = dump.write_kv_dump_skipped(dump_root, reason="test", **request)
    info = dump.write_kv_dump_request_info(dump_root, detail=None, **request)
    reader = dump.KvCacheReader(_runner(req_id))
    snapshots = list(reader.iter_request_snapshots(req_id=req_id, manager_block_ids_by_group=[[1]], out_dir=out_dir))
    (shard,) = reader.write_snapshots(snapshots)
    for path in (marker, info):
        assert path is not None and path.parent == out_dir
        assert path.resolve().is_relative_to(dump_root.resolve())
        assert json.loads(path.read_text(encoding="utf-8"))["req_id"] == req_id
    assert Path(shard).parent == out_dir and Path(shard).resolve().is_relative_to(dump_root.resolve())
    assert torch.load(shard, weights_only=True)["req_id"] == req_id


@pytest.mark.parametrize("req_id", ["part/child", "../../outside_rep", " padded/id "])
def test_reports_link_to_sanitized_dump_dirs(tmp_path: Path, req_id: str) -> None:
    report_dir, dump_root = tmp_path / "reports", tmp_path / "dumps"
    writer = ReportWriter(report_dir, dump_root_provider=lambda: dump_root)
    auto = writer.write(incident_type=INCIDENT_TYPE, req_id=req_id)
    siblings = [req_id, "another/id"]
    manual = writer.write(
        incident_type=MANUAL_TRIGGER_TYPE,
        req_id=MANUAL_TRIGGER_REQ_ID,
        detail={"requests": [{"req_id": rid} for rid in siblings]},
    )
    for path, raw_id, incident_type in (
        (auto, req_id, INCIDENT_TYPE),
        (manual, MANUAL_TRIGGER_REQ_ID, MANUAL_TRIGGER_TYPE),
    ):
        assert path is not None and path.resolve().is_relative_to(report_dir.resolve())
        assert path.parent == report_dir / incident_type
        assert sanitize_path_segment(raw_id, default="req") in path.name
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["req_id"] == raw_id
        assert record["dump_dir"] == str(paths.kv_dump_req_dir(dump_root, incident_type=incident_type, req_id=req_id))
    assert record["dump_dirs"] == [
        str(paths.kv_dump_req_dir(dump_root, incident_type=MANUAL_TRIGGER_TYPE, req_id=rid)) for rid in siblings
    ]


def test_dump_kv_prepare_probes_sanitized_type_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dump_root, incident_type, req_id = tmp_path / "dumps", "../outside/type", "../../outside_req"
    runner = _runner(req_id)
    free_bytes_at = Mock(return_value=0)
    monkeypatch.setattr(actions, "free_bytes_at", free_bytes_at)
    ctx = actions.ActionContext(
        incident=Incident(incident_type=incident_type, req_id=req_id),
        runner=runner,
        runtime_config=SimpleNamespace(dump_root=lambda: dump_root),
        report_writer=Mock(),
        kv_reader=dump.KvCacheReader(runner),
        quota=Mock(),
        rank_tag="dp0_tp0_pp?_pcp0_dcp0",
    )
    prepared = actions.DumpKvAction().prepare(ctx)
    base = paths.kv_dump_type_dir(dump_root, incident_type=incident_type)
    wave = paths.kv_dump_wave_dir(dump_root, incident_type=incident_type, req_id=req_id, wave=7, rank_tag=ctx.rank_tag)
    free_bytes_at.assert_called_once_with(base)
    assert base.resolve().is_relative_to(dump_root.resolve()) and wave.resolve().is_relative_to(base.resolve())
    assert prepared is not None and prepared.skip["reason"] == "insufficient_free_space"


def test_kv_dump_drain_sanitizes_shard_and_request_info_paths(tmp_path: Path) -> None:
    dump_root = tmp_path / "dumps"
    req_id, layer = "../../outside_drain", "bad/../layer"
    request = dict(incident_type="../outside/type", req_id=req_id, wave=7)
    runner = _runner(req_id, layer)
    config = SimpleNamespace(
        dump_root=lambda: dump_root,
        report_save_sensitive_info=lambda: False,
        report_decode_token_ids=lambda: False,
        report_max_prompt_token_ids=lambda: 10,
        report_max_output_token_ids=lambda: 10,
    )
    proc = SimpleNamespace(runner=runner, runtime_config=config, quota=Mock(), wave_tracker=Mock())
    proc.wave_tracker.current_wave.return_value = 8
    proc.action_executor = SimpleNamespace(_kv_reader=dump.KvCacheReader(runner), submit_heavy=None)
    RuntimeGuardDumpMixin._run_kv_dumps(proc, [dict(**request, manager_block_ids_by_group=[[1]])])

    rank_dir = paths.kv_dump_wave_dir(dump_root, **request, rank_tag=dump_rank_tag(runner))
    (shard,) = rank_dir.glob("*.pt")
    assert shard.name == paths.kv_dump_snapshot_filename(req_id=req_id, layer_name=layer)
    info = paths.kv_dump_wave_dir(dump_root, **request) / "request_info.json"
    assert all(dump_root.resolve() in path.resolve().parents for path in (shard, info))
    payload = torch.load(shard, weights_only=True)
    assert (payload["req_id"], payload["layer"]) == (req_id, layer)
    assert json.loads(info.read_text(encoding="utf-8"))["req_id"] == req_id
