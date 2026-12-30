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
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re
import torch

from vllm_ascend.observability.runtime_guard import dump, paths, rank_gate
from vllm_ascend.observability.runtime_guard.paths import sanitize_path_segment
from vllm_ascend.observability.runtime_guard.report import ReportWriter
from vllm_ascend.observability.runtime_guard.state import MANUAL_TRIGGER_REQ_ID, MANUAL_TRIGGER_TYPE

INCIDENT_TYPE = "token_repeat"


def _runner(req_id: str, layer: str) -> SimpleNamespace:
    return SimpleNamespace(
        kv_caches={layer: torch.arange(8).reshape(4, 2)},
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[layer])]),
        requests={req_id: SimpleNamespace(block_ids=([1],))},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
    )


def test_path_segments_preserve_standard_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    safe = ["r1", "chatcmpl-abc123", "__manual_trigger__", "a_b", "a.b"]
    assert [sanitize_path_segment(value) for value in safe] == safe
    long_prefix = "a" * paths.MAX_PATH_SEGMENT_LEN
    unsafe = ["../outside", "a/b", "a\\b", "/absolute", ".", "..", ".hidden", "请求/1", "req~0123456789abcdef"]
    unsafe.extend(long_prefix + ch for ch in "xy")
    encoded = {sanitize_path_segment(value) for value in unsafe}
    assert len(encoded) == len(unsafe)
    assert all(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*~[0-9a-f]{16}", value) for value in encoded)
    assert all(len(value) <= paths.MAX_PATH_SEGMENT_LEN and sanitize_path_segment(value) != value for value in encoded)
    assert paths.kv_dump_type_dir(tmp_path, incident_type="../bad/type").resolve().is_relative_to(tmp_path.resolve())
    runner = SimpleNamespace(tp_rank=1)
    wave_args = dict(incident_type=INCIDENT_TYPE, req_id="r1", wave=7)
    tag = rank_gate.dump_rank_tag(runner)
    assert "_pp?_" in tag
    assert paths.kv_dump_wave_dir(tmp_path, **wave_args, rank_tag=tag).name == tag
    monkeypatch.setattr(rank_gate, "get_pp_group", lambda: SimpleNamespace(rank_in_group=2))
    tag = rank_gate.dump_rank_tag(runner)
    assert "_pp2_" in tag
    assert paths.kv_dump_wave_dir(tmp_path, **wave_args, rank_tag=tag).name == tag
    bad_rank = "../bad_rank"
    wave_dir = paths.kv_dump_wave_dir(tmp_path, incident_type=INCIDENT_TYPE, req_id="r1", wave=7, rank_tag=bad_rank)
    assert wave_dir.name == sanitize_path_segment(bad_rank, default="rank")
    layer = "model.layers.0.self_attn[0]"
    assert paths.kv_dump_snapshot_filename(req_id="r1", layer_name=layer) == f"r1_{layer}_req.pt"
    for layer in ("../model/layers.0[0]", "a" * (paths.MAX_LAYER_SEGMENT_LEN + 1)):
        safe_layer = sanitize_path_segment(layer, default="layer", max_len=paths.MAX_LAYER_SEGMENT_LEN)
        assert paths.kv_dump_snapshot_filename(req_id="r1", layer_name=layer) == f"r1_{safe_layer}_req.pt"
    assert len(os.fsencode(paths.kv_dump_snapshot_filename(req_id="a" * 200, layer_name="b" * 200))) <= 255


@pytest.mark.parametrize("value", ["../../outside_rel", "chatcmpl-/../../../outside_hdr-12345678", "absolute"])
def test_kv_dump_paths_keep_raw_request_ids(tmp_path: Path, value: str) -> None:
    dump_root = tmp_path / "dumps"
    req_id = str(tmp_path / "outside_abs") if value == "absolute" else value
    request = dict(incident_type=INCIDENT_TYPE, req_id=req_id, wave=7)
    out_dir = paths.kv_dump_wave_dir(dump_root, **request)
    marker = dump.write_kv_dump_skipped(dump_root, reason="test", **request)
    info = dump.write_kv_dump_request_info(dump_root, detail=None, **request)
    reader = dump.KvCacheReader(_runner(req_id, "bad/../layer"))
    snapshots = list(reader.iter_request_snapshots(req_id=req_id, manager_block_ids_by_group=[[1]], out_dir=out_dir))
    (shard,) = reader.write_snapshots(snapshots)
    for path in (marker, info):
        assert path is not None and path.parent == out_dir
        assert path.resolve().is_relative_to(dump_root.resolve())
        assert json.loads(path.read_text(encoding="utf-8"))["req_id"] == req_id
    assert Path(shard).parent == out_dir and Path(shard).resolve().is_relative_to(dump_root.resolve())
    assert Path(shard).name == paths.kv_dump_snapshot_filename(req_id=req_id, layer_name="bad/../layer")
    payload = torch.load(shard, weights_only=True)
    assert payload["req_id"] == req_id
    assert payload["layer"] == "bad/../layer"


@pytest.mark.parametrize("req_id", ["part/child", "../../outside_rep", " padded/id "])
def test_reports_link_to_sanitized_dump_dirs(tmp_path: Path, req_id: str) -> None:
    report_dir, dump_root = tmp_path / "reports", tmp_path / "dumps"
    writer = ReportWriter(report_dir)
    auto = writer.write(incident_type=INCIDENT_TYPE, req_id=req_id, dump_root=dump_root)
    siblings = [req_id, "another/id"]
    manual = writer.write(
        incident_type=MANUAL_TRIGGER_TYPE,
        req_id=MANUAL_TRIGGER_REQ_ID,
        dump_root=dump_root,
        detail={"requests": [{"req_id": "   "}, *({"req_id": rid} for rid in siblings)]},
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
    blank = writer.write(incident_type=INCIDENT_TYPE, req_id="   ", dump_root=dump_root)
    assert blank is not None
    record = json.loads(blank.read_text(encoding="utf-8"))
    assert record["dump_dir"] == str(paths.kv_dump_req_dir(dump_root, incident_type=INCIDENT_TYPE, req_id="unknown"))


def test_path_builders_reject_symlink_escape(tmp_path: Path) -> None:
    dump_root, report_dir, outside = tmp_path / "dumps", tmp_path / "reports", tmp_path / "outside"
    outside.mkdir()
    for root in (dump_root, report_dir):
        root.mkdir()
        (root / INCIDENT_TYPE).symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError):
        paths.kv_dump_wave_dir(dump_root, incident_type=INCIDENT_TYPE, req_id="r1", wave=7)
    with pytest.raises(ValueError):
        paths.report_file_path(report_dir, incident_type=INCIDENT_TYPE, stamp="ts", req_id="r1", pid=1)
