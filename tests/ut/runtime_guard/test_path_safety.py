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
"""Unit tests for Runtime Guard path-segment sanitization and root containment."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import regex as re
import torch

from vllm_ascend.observability.runtime_guard import dump, paths, processor_dump, report
from vllm_ascend.observability.runtime_guard.action import actions
from vllm_ascend.observability.runtime_guard.dump import (
    KvCacheReader,
    write_kv_dump_request_info,
    write_kv_dump_skipped,
)
from vllm_ascend.observability.runtime_guard.paths import (
    MAX_LAYER_SEGMENT_LEN,
    MAX_PATH_SEGMENT_LEN,
    MAX_STAMP_SEGMENT_LEN,
    PATH_SEGMENT_HASH_LEN,
    kv_dump_req_dir,
    kv_dump_snapshot_path,
    kv_dump_type_dir,
    kv_dump_wave_dir,
    kv_dump_wave_parts,
    report_file_path,
    resolve_contained_path,
    sanitize_path_segment,
)
from vllm_ascend.observability.runtime_guard.processor_dump import RuntimeGuardDumpMixin
from vllm_ascend.observability.runtime_guard.rank_gate import dump_rank_tag
from vllm_ascend.observability.runtime_guard.report import ReportWriter
from vllm_ascend.observability.runtime_guard.state import (
    MANUAL_TRIGGER_REQ_ID,
    MANUAL_TRIGGER_TYPE,
    Incident,
    RequestGuardStore,
)

LONG_REQ_ID = "r" * 230
HEADER_PREFIXED_REQ_ID = "chatcmpl-/../../../other-12345678"
SURROGATE_REQ_ID = "a\ud800b"
INCIDENT_TYPE = "token_repeat"
DUMP_WAVE = 7
BLOCK_ROWS = ([1],)
DUMP_ROOT_ERRORS = (ValueError("invalid runtime_dump_dir"), RuntimeError("Could not determine home directory."))


def _assert_contained(path: Path, root: Path) -> None:
    assert path.resolve().is_relative_to(root.resolve())
    assert path.resolve() != root.resolve()


def _kv_runner(*req_ids: str, layer_name: str = "L0") -> SimpleNamespace:
    return SimpleNamespace(
        kv_caches={layer_name: torch.arange(8).reshape(4, 2)},
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[layer_name])]),
        requests={req_id: SimpleNamespace(block_ids=BLOCK_ROWS) for req_id in req_ids},
        block_tables=SimpleNamespace(blocks_per_kv_block=[1]),
        tp_rank=0,
        dp_rank=0,
    )


@pytest.mark.parametrize(
    "value",
    ["r1", "r-1", "cmpl-a", "chatcmpl-abc123-deadbeef", "__manual_trigger__", "token_repeat", "dp0_tp0_pp0_pcp0_dcp0"],
)
def test_sanitize_path_segment_preserves_standard_ids(value: str) -> None:
    assert sanitize_path_segment(value) == value


@pytest.mark.parametrize(
    ("value", "prefix"),
    [
        (".", "unknown"),
        ("..", "unknown"),
        (".hidden", "hidden"),
        ("a..b", "a_b"),
        ("a//_b", "a_b"),
        ("a\\b", "a_b"),
        ("../../other", "other"),
        (HEADER_PREFIXED_REQ_ID, "chatcmpl-_other-12345678"),
        ("/tmp/other", "tmp_other"),
        ("a\x00b", "a_b"),
        ("r1\n", "r1"),
        ("aé雪b", "a_b"),
        ("a\ud800b", "a_b"),
        (" \t", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_sanitize_path_segment_normalizes_and_hashes(value: str | None, prefix: str) -> None:
    digest = hashlib.sha256((value or "").encode("utf-8", errors="surrogatepass")).hexdigest()[:PATH_SEGMENT_HASH_LEN]
    assert sanitize_path_segment(value) == f"{prefix}~{digest}"


def test_sanitize_path_segment_truncates_but_distinguishes_long_ids() -> None:
    max_len = MAX_LAYER_SEGMENT_LEN
    first, second = (sanitize_path_segment(LONG_REQ_ID + suffix, max_len=max_len) for suffix in "ab")
    assert len(first) == len(second) == max_len
    prefix_len = max_len - PATH_SEGMENT_HASH_LEN - 1
    assert first[:prefix_len] == second[:prefix_len] == LONG_REQ_ID[:prefix_len]
    assert first != second


def test_sanitize_path_segment_distinguishes_same_readable_prefix() -> None:
    normal, slash, backslash = map(sanitize_path_segment, ("foo_bar", "foo/bar", "foo\\bar"))
    assert normal == "foo_bar"
    assert slash.startswith("foo_bar~")
    assert backslash.startswith("foo_bar~")
    assert len({normal, slash, backslash}) == 3


def test_sanitize_path_segment_separates_encoded_and_literal_names() -> None:
    encoded = sanitize_path_segment("foo/bar")
    assert sanitize_path_segment(encoded) != encoded


@pytest.mark.parametrize("default", ["", ".fallback", "a..b", "a/b"])
def test_sanitize_path_segment_uses_fallback_for_invalid_default(default: str) -> None:
    assert sanitize_path_segment(None, default=default) == sanitize_path_segment(None)


def test_sanitize_path_segment_checks_minimum_length() -> None:
    min_len = PATH_SEGMENT_HASH_LEN + 2
    with pytest.raises(ValueError):
        sanitize_path_segment("r1", max_len=min_len - 1)
    result = sanitize_path_segment(None, default="fallback", max_len=min_len)
    assert len(result) == min_len
    assert result.startswith("f~")


@pytest.mark.parametrize("segments", [(), ("",), (".",), ("..",), ("/",), ("\\",), ("\x00",), ("/absolute",)])
def test_resolve_contained_path_rejects_invalid_segments(tmp_path: Path, segments: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        resolve_contained_path(tmp_path, *segments)


def test_resolve_contained_path_rejects_symlinks_outside_or_equal_to_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    sibling = tmp_path / "root-sibling"
    sibling.mkdir()
    (root / "outside").symlink_to(sibling, target_is_directory=True)
    (root / "equal").symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        resolve_contained_path(root, "outside", "file")
    with pytest.raises(ValueError):
        resolve_contained_path(root, "equal")


def test_resolve_contained_path_keeps_the_supplied_root(tmp_path: Path) -> None:
    directory = tmp_path / "directory"
    directory.mkdir()
    root = tmp_path / "root"
    root.symlink_to(directory, target_is_directory=True)
    result = resolve_contained_path(root, "type", "r1")
    assert result == root / "type" / "r1"
    _assert_contained(result, root)


def test_resolve_contained_path_rejects_symlink_loop(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with pytest.raises(ValueError, match="failed to resolve path"):
        resolve_contained_path(tmp_path, "loop", "file")
    with pytest.raises(ValueError, match="failed to resolve path"):
        resolve_contained_path(loop, "file")


@pytest.mark.parametrize("swap_parent", [False, True])
def test_open_contained_write_rejects_symlink_added_after_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swap_parent: bool
) -> None:
    root = tmp_path / "root"
    parent = root / "incident"
    parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    file = parent / "file"

    def resolve_then_swap(*args):
        target = resolve_contained_path(*args)
        if swap_parent:
            parent.rmdir()
            parent.symlink_to(outside, target_is_directory=True)
        else:
            file.symlink_to(outside / file.name)
        return target

    monkeypatch.setattr(paths, "resolve_contained_path", resolve_then_swap)
    with pytest.raises(OSError), paths.open_contained_write(root, parent.name, file.name) as fh:
        fh.write("test")
    assert list(outside.iterdir()) == []


def test_open_contained_write_cleans_up_after_invalid_encoding(tmp_path: Path) -> None:
    with (
        pytest.raises(LookupError, match="nonexistent-encoding-xyz"),
        paths.open_contained_write(tmp_path, "target.json", encoding="nonexistent-encoding-xyz"),
    ):
        pytest.fail("invalid encoding was accepted")
    assert list(tmp_path.iterdir()) == []


def test_open_contained_write_rejects_fifo_without_opening_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fifo = tmp_path / "target"
    os.mkfifo(fifo)
    real_open = os.open

    def open_without_fifo(path, *args, **kwargs):
        assert path != fifo.name
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(paths.os, "open", open_without_fifo)
    with pytest.raises(OSError, match="unsafe target leaf") as exc, paths.open_contained_write(tmp_path, fifo.name):
        pytest.fail("FIFO was accepted")
    assert exc.value.errno == errno.EINVAL
    assert stat.S_ISFIFO(fifo.lstat().st_mode)
    assert list(tmp_path.iterdir()) == [fifo]


def test_open_contained_write_replaces_hard_link_without_modifying_peer(tmp_path: Path) -> None:
    peer = tmp_path / "peer.json"
    peer.write_text("original", encoding="utf-8")
    target = tmp_path / "target.json"
    target.hardlink_to(peer)

    with paths.open_contained_write(tmp_path, target.name) as fh:
        fh.write("replacement")
        fh.flush()
        assert target.read_text(encoding="utf-8") == "original"

    assert target.read_text(encoding="utf-8") == "replacement"
    assert peer.read_text(encoding="utf-8") == "original"
    assert set(tmp_path.iterdir()) == {peer, target}


def test_open_contained_write_preserves_private_file_mode(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("original", encoding="utf-8")
    target.chmod(0o600)

    with paths.open_contained_write(tmp_path, target.name) as fh:
        fh.write("replacement")

    assert target.read_text(encoding="utf-8") == "replacement"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_open_contained_write_does_not_recreate_deleted_root(tmp_path: Path) -> None:
    root = tmp_path / "dumps"
    root.mkdir()
    root_id = paths.require_directory_identity(root)
    root.rmdir()

    with pytest.raises(FileNotFoundError), paths.open_contained_write(root, "target.json", expected_root_id=root_id):
        pytest.fail("deleted root was reopened")

    assert not root.exists()


@pytest.mark.skipif(not hasattr(os, "O_PATH") or os.geteuid() == 0, reason="requires non-root Linux directory access")
def test_contained_write_traverses_directory_without_read_permission(tmp_path: Path) -> None:
    parent = tmp_path / "write_search_only"
    parent.mkdir()
    parent.chmod(0o300)
    try:
        target_dir = paths.ensure_contained_dir(tmp_path, parent.name, "nested")
        with paths.open_contained_write(tmp_path, parent.name, "nested", "target.json") as fh:
            fh.write("created")
    finally:
        parent.chmod(0o700)

    assert (target_dir / "target.json").read_text(encoding="utf-8") == "created"


def test_open_contained_write_preserves_target_on_write_failure(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("original", encoding="utf-8")

    with pytest.raises(OSError, match="disk full"), paths.open_contained_write(tmp_path, target.name) as fh:
        fh.write("incomplete replacement")
        raise OSError("disk full")

    assert target.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("req_id", ["../../other", HEADER_PREFIXED_REQ_ID, "/tmp/other", LONG_REQ_ID, SURROGATE_REQ_ID])
def test_kv_dump_metadata_paths_preserve_raw_values(tmp_path: Path, req_id: str) -> None:
    dump_root = tmp_path / "dumps"
    incident_type = "type/variant"
    rank_tag = "rank/shard"
    metadata = dict(req_id=req_id, incident_type=incident_type, rank_tag=rank_tag, wave=DUMP_WAVE)
    info = write_kv_dump_request_info(dump_root, detail=None, **metadata)
    marker = write_kv_dump_skipped(dump_root, reason="test", **metadata)
    wave_dir = kv_dump_wave_dir(dump_root, incident_type=incident_type, req_id=req_id, wave=DUMP_WAVE)
    assert info == wave_dir / "request_info.json"
    assert marker == wave_dir / sanitize_path_segment(rank_tag) / "dump_skipped.json"
    for path, rank_field in ((info, "rank"), (marker, "rank_tag")):
        _assert_contained(path, dump_root)
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["req_id"] == req_id
        assert record["incident_type"] == incident_type
        assert record[rank_field] == rank_tag


@pytest.mark.parametrize("symlink_filename", [None, "request_info.json", "dump_skipped.json"])
def test_kv_dump_metadata_rejects_symlink_escapes(tmp_path: Path, symlink_filename: str | None) -> None:
    dump_root = tmp_path / "dumps"
    outside = tmp_path / "outside"
    outside.mkdir()
    req_id = "r1"
    metadata = dict(req_id=req_id, incident_type=INCIDENT_TYPE, wave=DUMP_WAVE)
    if symlink_filename is None:
        dump_root.mkdir()
        (dump_root / INCIDENT_TYPE).symlink_to(outside, target_is_directory=True)
    else:
        wave_dir = kv_dump_wave_dir(dump_root, **metadata)
        wave_dir.mkdir(parents=True)
        (wave_dir / symlink_filename).symlink_to(outside / symlink_filename)
    if symlink_filename in (None, "request_info.json"):
        assert write_kv_dump_request_info(dump_root, detail=None, **metadata) is None
    if symlink_filename in (None, "dump_skipped.json"):
        assert write_kv_dump_skipped(dump_root, reason="test", **metadata) is None
    assert list(outside.iterdir()) == []


def test_kv_dump_metadata_rejects_symlink_loop(tmp_path: Path) -> None:
    loop = tmp_path / INCIDENT_TYPE
    loop.symlink_to(loop)
    metadata = dict(req_id="r1", incident_type=INCIDENT_TYPE, wave=DUMP_WAVE)
    assert write_kv_dump_request_info(tmp_path, detail=None, **metadata) is None
    assert write_kv_dump_skipped(tmp_path, reason="test", **metadata) is None
    assert list(tmp_path.iterdir()) == [loop]


def test_write_kv_dump_skipped_serializes_before_creating_paths(tmp_path: Path) -> None:
    dump_root = tmp_path / "dumps"
    with pytest.raises(TypeError, match="not JSON serializable"):
        write_kv_dump_skipped(
            dump_root, incident_type=INCIDENT_TYPE, req_id="r1", reason="test", detail={"bad": object()}
        )
    assert not dump_root.exists()


@pytest.mark.parametrize(
    ("rank_tag", "preserved"),
    [
        ("dp0_tp1_pp?_pcp0_dcp0", True),
        ("../pp?", False),
        ("rank?bad", False),
        (f"dp{'0' * MAX_PATH_SEGMENT_LEN}_tp1_pp?_pcp0_dcp0", False),
    ],
)
def test_kv_dump_wave_dir_normalizes_rank_tags(tmp_path: Path, rank_tag: str, preserved: bool) -> None:
    path = kv_dump_wave_dir(tmp_path, incident_type=INCIDENT_TYPE, req_id="r1", wave=DUMP_WAVE, rank_tag=rank_tag)
    sanitized = sanitize_path_segment(rank_tag, default="rank")
    assert "?" not in sanitized
    assert path.name == (rank_tag if preserved else sanitized)
    _assert_contained(path, tmp_path)


def test_kv_dump_snapshots_preserve_raw_ids(tmp_path: Path) -> None:
    req_id = f"{HEADER_PREFIXED_REQ_ID}-{LONG_REQ_ID}"
    layer_name = "../model/layers.0\\attn" + "a" * MAX_LAYER_SEGMENT_LEN
    reader = KvCacheReader(_kv_runner(req_id, layer_name=layer_name))
    snapshots = list(
        reader.iter_request_snapshots(req_id=req_id, manager_block_ids_by_group=list(BLOCK_ROWS), out_dir=tmp_path)
    )
    (snapshot,) = snapshots
    assert snapshot.root_id == paths.require_directory_identity(tmp_path)
    assert snapshot.path == kv_dump_snapshot_path(tmp_path, req_id=req_id, layer_name=layer_name)
    _assert_contained(snapshot.path, tmp_path)
    assert len(snapshot.path.name) <= MAX_PATH_SEGMENT_LEN + MAX_LAYER_SEGMENT_LEN + len("__req.pt")
    assert reader.write_snapshots(snapshots) == [str(snapshot.path)]
    record = torch.load(snapshot.path, weights_only=True)
    assert record["req_id"] == req_id
    assert record["layer"] == layer_name
    assert torch.equal(record["tensor"], torch.tensor([[2, 3]]))


@pytest.mark.parametrize("layer_name", ["L0[0]", "model.layers.0.self_attn[1]"])
def test_kv_dump_snapshot_path_preserves_standard_multipart_layers(tmp_path: Path, layer_name: str) -> None:
    assert kv_dump_snapshot_path(tmp_path, req_id="r1", layer_name=layer_name) == tmp_path / f"r1_{layer_name}_req.pt"


@pytest.mark.parametrize("layer_name", ["../a[0]", "L0[bad]", "L0~deadbeef01234567"])
def test_kv_dump_snapshot_path_encodes_unsafe_layers(tmp_path: Path, layer_name: str) -> None:
    path = kv_dump_snapshot_path(tmp_path, req_id="r1", layer_name=layer_name)
    assert path.parent == tmp_path
    assert re.fullmatch(r"r1_[A-Za-z0-9._-]+~[a-f0-9]{16}_req\.pt", path.name)


@pytest.mark.parametrize(("replace_dir", "req_id"), [(False, "r1"), (False, HEADER_PREFIXED_REQ_ID), (True, "r1")])
def test_write_snapshots_rejects_symlink_added_after_capture(tmp_path: Path, replace_dir: bool, req_id: str) -> None:
    dump_root = tmp_path / "dumps"
    outside = tmp_path / "outside"
    outside.mkdir()
    runner = _kv_runner(req_id)
    reader = KvCacheReader(runner)
    rank_tag = dump_rank_tag(runner)
    rank_parts = kv_dump_wave_parts(incident_type=INCIDENT_TYPE, req_id=req_id, wave=DUMP_WAVE, rank_tag=rank_tag)
    dir_parts = (*rank_parts, "snapshots") if replace_dir else rank_parts
    out_dir = dump_root.joinpath(*dir_parts)
    snapshots = list(
        reader.iter_request_snapshots(
            req_id=req_id,
            manager_block_ids_by_group=list(BLOCK_ROWS),
            out_dir=out_dir,
            containment_root=dump_root,
            relative_dir_parts=dir_parts,
        )
    )
    (snap,) = snapshots
    snap.payload.update(dump_root=str(dump_root), incident_type=INCIDENT_TYPE, dump_arm_wave=DUMP_WAVE)
    if replace_dir:
        out_dir.rmdir()
        out_dir.symlink_to(outside, target_is_directory=True)
    else:
        snap.path.symlink_to(outside / snap.path.name)

    assert reader.write_snapshots(snapshots) == []
    assert list(outside.iterdir()) == []
    marker = dump_root.joinpath(*rank_parts, "dump_skipped.json")
    _assert_contained(marker, dump_root)
    record = json.loads(marker.read_text(encoding="utf-8"))
    assert record["reason"] == "torch_save_failed"
    assert record["req_id"] == req_id


@pytest.mark.parametrize("use_symlink", [False, True])
def test_write_snapshots_rejects_replaced_root(tmp_path: Path, use_symlink: bool) -> None:
    dump_root = tmp_path / "dumps"
    req_id = "r1"
    runner = _kv_runner(req_id)
    reader = KvCacheReader(runner)
    parts = kv_dump_wave_parts(
        incident_type=INCIDENT_TYPE, req_id=req_id, wave=DUMP_WAVE, rank_tag=dump_rank_tag(runner)
    )
    snapshots = list(
        reader.iter_request_snapshots(
            req_id=req_id,
            manager_block_ids_by_group=list(BLOCK_ROWS),
            out_dir=dump_root.joinpath(*parts),
            containment_root=dump_root,
            relative_dir_parts=parts,
        )
    )
    (snapshot,) = snapshots
    assert snapshot.root_id == paths.require_directory_identity(dump_root)
    assert snapshot.root_id is not None
    snapshot.payload.update(dump_root=str(dump_root), incident_type=INCIDENT_TYPE, dump_arm_wave=DUMP_WAVE)
    dump_root.rename(tmp_path / "original")
    if use_symlink:
        replacement = tmp_path / "outside"
        replacement.mkdir()
        dump_root.symlink_to(replacement, target_is_directory=True)
    else:
        replacement = dump_root
        replacement.mkdir()

    assert reader.write_snapshots(snapshots) == []
    assert list(replacement.iterdir()) == []


def test_iter_request_snapshots_skips_only_the_escaping_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    req_id = "r1"
    out_dir = tmp_path / "dumps"
    out_dir.mkdir()
    outside = tmp_path / "outside"
    bad_path = kv_dump_snapshot_path(out_dir, req_id=req_id, layer_name="L0")
    bad_path.symlink_to(outside)
    runner = _kv_runner(req_id)
    runner.kv_cache_config.kv_cache_groups[0].layer_names.append("L1")
    runner.kv_caches["L1"] = runner.kv_caches["L0"].clone()
    reader = KvCacheReader(runner)
    slice_blocks = Mock(wraps=dump._slice_blocks)
    monkeypatch.setattr(dump, "_slice_blocks", slice_blocks)

    snapshots = list(
        reader.iter_request_snapshots(req_id=req_id, manager_block_ids_by_group=list(BLOCK_ROWS), out_dir=out_dir)
    )

    (snap,) = snapshots
    assert snap.payload["layer"] == "L1"
    slice_blocks.assert_called_once()
    assert reader.write_snapshots(snapshots) == [str(snap.path)]
    assert torch.load(snap.path, weights_only=True)["layer"] == "L1"
    assert not outside.exists()


@pytest.mark.parametrize(
    ("invalid_path", "existing_info"),
    [(None, None), ("escape", None), ("loop", None), (None, "file"), (None, "symlink")],
)
def test_run_kv_dumps_contains_shards_and_drain_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_path: str | None, existing_info: str | None
) -> None:
    dump_root = tmp_path / "dumps"
    req_id = HEADER_PREFIXED_REQ_ID
    req_ids = [req_id]
    if invalid_path is not None:
        outside = tmp_path / "outside"
        outside.mkdir()
        escaping_req_id = "r2"
        escaping_dir = kv_dump_req_dir(dump_root, incident_type=INCIDENT_TYPE, req_id=escaping_req_id)
        escaping_dir.parent.mkdir(parents=True)
        escaping_dir.symlink_to(outside if invalid_path == "escape" else escaping_dir, target_is_directory=True)
        req_ids.insert(0, escaping_req_id)

    runner = _kv_runner(*req_ids)
    proc = RuntimeGuardDumpMixin()
    proc.runner = runner
    proc.action_executor = SimpleNamespace(_kv_reader=KvCacheReader(runner), submit_heavy=None)
    proc.runtime_config = SimpleNamespace(
        dump_root=lambda: dump_root,
        report_save_sensitive_info=lambda: False,
        report_decode_token_ids=lambda: False,
        report_max_prompt_token_ids=lambda: 1000,
        report_max_output_token_ids=lambda: 1000,
    )
    proc.quota = Mock()
    proc.wave_tracker = SimpleNamespace(current_wave=lambda: DUMP_WAVE)
    jobs = [
        dict(
            req_id=rid,
            incident_type=INCIDENT_TYPE,
            wave=DUMP_WAVE,
            manager_block_ids_by_group=list(BLOCK_ROWS),
            arm_id=rid,
            consume_quota=True,
        )
        for rid in req_ids
    ]
    store = RequestGuardStore()
    monkeypatch.setattr(RequestGuardStore, "_instance", store)
    store.add_dump_jobs(req_ids)
    assert all(store.get_state(rid).dump_jobs == 1 for rid in req_ids)
    wave_dir = kv_dump_wave_dir(dump_root, incident_type=INCIDENT_TYPE, req_id=req_id, wave=DUMP_WAVE)
    info = wave_dir / "request_info.json"
    if existing_info is not None:
        wave_dir.mkdir(parents=True)
        if existing_info == "file":
            info.write_text(json.dumps({"req_id": req_id, "detail": {"origin": "arm"}}), encoding="utf-8")
        else:
            info_target = tmp_path / "info.json"
            info_target.write_text(json.dumps({"req_id": req_id}), encoding="utf-8")
            info.symlink_to(info_target)
    write_info = Mock(wraps=write_kv_dump_request_info)
    monkeypatch.setattr(processor_dump, "write_kv_dump_request_info", write_info)

    proc._run_kv_dumps(jobs)

    rank_dir = kv_dump_wave_dir(
        dump_root, incident_type=INCIDENT_TYPE, req_id=req_id, wave=DUMP_WAVE, rank_tag=dump_rank_tag(runner)
    )
    (shard,) = rank_dir.glob("*.pt")
    _assert_contained(shard, dump_root)
    assert torch.load(shard, weights_only=True)["req_id"] == req_id
    if existing_info == "file":
        write_info.assert_not_called()
        assert json.loads(info.read_text(encoding="utf-8"))["detail"] == {"origin": "arm"}
    elif existing_info == "symlink":
        write_info.assert_called_once()
        assert info.is_symlink()
        assert json.loads(info_target.read_text(encoding="utf-8")) == {"req_id": req_id}
    else:
        write_info.assert_called_once()
        _assert_contained(info, dump_root)
        assert json.loads(info.read_text(encoding="utf-8"))["req_id"] == req_id
    assert all(store.get_state(rid).dump_jobs == 0 for rid in req_ids)
    if invalid_path is not None:
        assert list(outside.iterdir()) == []
        proc.quota.refund.assert_called_once_with(consume_quota=True)
    else:
        proc.quota.refund.assert_not_called()


@pytest.mark.parametrize("error", DUMP_ROOT_ERRORS)
def test_run_kv_dumps_refunds_and_unpins_when_dump_root_raises(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    req_ids = ["r1", "r2"]
    store = RequestGuardStore()
    monkeypatch.setattr(RequestGuardStore, "_instance", store)
    store.add_dump_jobs(req_ids)
    proc = RuntimeGuardDumpMixin()
    proc.runner = _kv_runner(*req_ids)
    reader = Mock()
    proc.action_executor = SimpleNamespace(_kv_reader=reader, submit_heavy=None)
    proc.runtime_config = SimpleNamespace(dump_root=Mock(side_effect=error))
    proc.quota = Mock()
    jobs = [dict(req_id=rid, arm_id="shared", consume_quota=True) for rid in req_ids]

    proc._run_kv_dumps(jobs)

    proc.quota.refund.assert_called_once_with(consume_quota=True)
    reader.iter_request_snapshots.assert_not_called()
    assert all(store.get_state(rid).dump_jobs == 0 for rid in req_ids)


def test_report_file_path_limits_stamp_and_filename_length(tmp_path: Path) -> None:
    stamp = "s" * len(LONG_REQ_ID)
    path = report_file_path(tmp_path, incident_type=INCIDENT_TYPE, stamp=stamp, req_id=LONG_REQ_ID, pid=1234)
    stamp_part = path.name.removeprefix("report_").split("_", 1)[0]
    assert stamp_part == sanitize_path_segment(stamp, default="ts", max_len=MAX_STAMP_SEGMENT_LEN)
    assert len(stamp_part) == MAX_STAMP_SEGMENT_LEN
    assert len(path.name.encode("utf-8")) <= 255


@pytest.mark.parametrize("req_id", ["foo/bar", "../../other", "r1\n", LONG_REQ_ID, SURROGATE_REQ_ID])
def test_report_writer_normalizes_paths_and_preserves_raw_ids(tmp_path: Path, req_id: str) -> None:
    report_dir = tmp_path / "reports"
    dump_root = tmp_path / "dumps"
    incident_type = "type/variant"
    writer = ReportWriter(report_dir, dump_root_provider=lambda: dump_root)

    path = writer.write(incident_type=incident_type, req_id=req_id)

    assert path is not None
    _assert_contained(path, report_dir)
    assert path.parent == report_dir / sanitize_path_segment(incident_type)
    assert re.fullmatch(r"[A-Za-z0-9._~-]+", path.name)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["req_id"] == req_id
    assert record["incident_type"] == incident_type
    assert (incident_type, req_id) in writer._pair_state
    dump_dir = Path(record["dump_dir"])
    assert dump_dir == kv_dump_req_dir(dump_root, incident_type=incident_type, req_id=req_id)
    _assert_contained(dump_dir, dump_root)


def test_report_writer_normalizes_manual_request_dump_dirs(tmp_path: Path) -> None:
    dump_root = tmp_path / "dumps"
    writer = ReportWriter(tmp_path / "reports", dump_root_provider=lambda: dump_root)
    req_ids = ["ab/cd", "../other", "ab\\cd\n"]

    path = writer.write(
        incident_type=MANUAL_TRIGGER_TYPE,
        req_id=MANUAL_TRIGGER_REQ_ID,
        detail={"requests": [{"req_id": req_id} for req_id in req_ids]},
    )

    assert path is not None
    record = json.loads(path.read_text(encoding="utf-8"))
    expected_dirs = [kv_dump_req_dir(dump_root, incident_type=MANUAL_TRIGGER_TYPE, req_id=rid) for rid in req_ids]
    assert record["dump_dir"] == str(expected_dirs[0])
    assert record["dump_dirs"] == [str(path) for path in expected_dirs]
    for dump_dir in expected_dirs:
        _assert_contained(dump_dir, dump_root)


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("bad_entry", ["outside_symlink", "inside_symlink", "file"])
def test_report_writer_omits_invalid_dump_dirs(tmp_path: Path, manual: bool, bad_entry: str) -> None:
    report_dir = tmp_path / "reports"
    dump_root = tmp_path / "dumps"
    outside = tmp_path / "outside"
    outside.mkdir()
    writer = ReportWriter(report_dir, dump_root_provider=lambda: dump_root)
    incident_type = MANUAL_TRIGGER_TYPE if manual else INCIDENT_TYPE
    bad_req = "r1"
    good_req = "r2"
    bad_dir = kv_dump_req_dir(dump_root, incident_type=incident_type, req_id=bad_req)
    bad_dir.parent.mkdir(parents=True)
    if bad_entry == "file":
        bad_dir.touch()
    elif bad_entry == "inside_symlink":
        good_dir = bad_dir.with_name(good_req)
        good_dir.mkdir()
        bad_dir.symlink_to(good_dir, target_is_directory=True)
    else:
        bad_dir.symlink_to(outside, target_is_directory=True)
    req_id = MANUAL_TRIGGER_REQ_ID if manual else bad_req
    detail = {"requests": [{"req_id": bad_req}, {"req_id": good_req}]} if manual else None

    path = writer.write(incident_type=incident_type, req_id=req_id, detail=detail, dump_attempted=manual)

    assert path is not None
    _assert_contained(path, report_dir)
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = str(kv_dump_req_dir(dump_root, incident_type=incident_type, req_id=good_req)) if manual else None
    assert record["dump_dir"] == expected
    assert "dump_dirs" not in record
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("error", DUMP_ROOT_ERRORS)
def test_report_writer_keeps_report_when_dump_root_raises(tmp_path: Path, error: Exception) -> None:
    writer = ReportWriter(tmp_path / "reports", dump_root_provider=Mock(side_effect=error))

    path = writer.write(incident_type=INCIDENT_TYPE, req_id="r1", dump_attempted=True)

    assert path is not None
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["req_id"] == "r1"
    assert record["dump_dir"] is None
    assert "dump_dirs" not in record


def test_report_writer_keeps_whitespace_request_dump_dir(tmp_path: Path) -> None:
    dump_root = tmp_path / "dumps"
    writer = ReportWriter(tmp_path / "reports", dump_root_provider=lambda: dump_root)
    metadata = dict(incident_type=INCIDENT_TYPE, req_id="   ")
    info = write_kv_dump_request_info(dump_root, detail=None, wave=DUMP_WAVE, **metadata)
    path = writer.write(**metadata)

    assert info is not None
    assert path is not None
    wave_dir = kv_dump_wave_dir(dump_root, **metadata, wave=DUMP_WAVE)
    assert info.parent == wave_dir
    assert json.loads(path.read_text(encoding="utf-8"))["dump_dir"] == str(wave_dir.parent)


def test_report_writer_does_not_create_incident_dir_on_serialization_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = ReportWriter(tmp_path / "reports")
    dumps = Mock(side_effect=ValueError("serialization failed"))
    monkeypatch.setattr(report, "dumps_report_json", dumps)

    assert writer.write(incident_type=INCIDENT_TYPE, req_id="r1") is None
    dumps.assert_called_once()
    assert not (writer.report_dir / INCIDENT_TYPE).exists()


def test_report_writer_rejects_symlink_escape_and_rolls_back_quota(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    outside = tmp_path / "outside"
    outside.mkdir()
    writer = ReportWriter(report_dir)
    type_dir = report_dir / INCIDENT_TYPE
    type_dir.symlink_to(outside, target_is_directory=True)

    assert writer.write(incident_type=INCIDENT_TYPE, req_id="r1") is None
    assert list(outside.iterdir()) == []
    assert (INCIDENT_TYPE, "r1") not in writer._pair_state

    type_dir.unlink()
    assert writer.write(incident_type=INCIDENT_TYPE, req_id="r1") is not None


def test_dump_kv_prepare_checks_free_space_inside_dump_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    incident_type = "../other/type"
    req_id = "r1"
    runner = _kv_runner(req_id)
    free_bytes_at = Mock(return_value=0)
    monkeypatch.setattr(actions, "free_bytes_at", free_bytes_at)
    ctx = actions.ActionContext(
        incident=Incident(incident_type=incident_type, req_id=req_id),
        runner=runner,
        runtime_config=SimpleNamespace(dump_root=lambda: tmp_path),
        report_writer=Mock(),
        kv_reader=KvCacheReader(runner),
        quota=Mock(),
        rank_tag=dump_rank_tag(runner),
    )

    prepared = actions.DumpKvAction().prepare(ctx)

    expected = kv_dump_type_dir(tmp_path, incident_type=incident_type)
    free_bytes_at.assert_called_once_with(expected)
    _assert_contained(expected, tmp_path)
    assert prepared is not None
    assert prepared.skip["reason"] == "insufficient_free_space"


@pytest.mark.parametrize("error", [None, *DUMP_ROOT_ERRORS])
def test_dump_kv_prepare_skips_invalid_dump_path(tmp_path: Path, error: Exception | None) -> None:
    dump_root = tmp_path / "dumps"
    dump_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if error is not None:
        dump_root_provider = Mock(side_effect=error)
    else:
        (dump_root / INCIDENT_TYPE).symlink_to(outside, target_is_directory=True)
        dump_root_provider = Mock(return_value=dump_root)
    req_id = "escaping-incident-req"
    runner = _kv_runner(req_id)
    ctx = actions.ActionContext(
        incident=Incident(incident_type=INCIDENT_TYPE, req_id=req_id),
        runner=runner,
        runtime_config=SimpleNamespace(dump_root=dump_root_provider),
        report_writer=Mock(),
        kv_reader=KvCacheReader(runner),
        quota=Mock(),
        rank_tag=dump_rank_tag(runner),
    )

    prepared = actions.DumpKvAction().prepare(ctx)

    assert prepared is not None
    assert prepared.skip["reason"] == "invalid_dump_path"
    if error is not None:
        assert prepared.skip["dump_root"] == ""
    assert ctx.detail["dump_skip_reason"] == "invalid_dump_path"
    ctx.quota.try_consume_reason.assert_not_called()
    assert list(outside.iterdir()) == []
