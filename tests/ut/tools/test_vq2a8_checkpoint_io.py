# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint I/O failure modes against real JSON, headers and copied bytes."""

import hashlib
import json
import os
import struct
from pathlib import Path

import pytest

from tools import inspect_vq2a8_checkpoint as inspector
from tools import vq2a8_checkpoint_io as checkpoint_io


def checkpoint_file(tmp_path, header, payload=b"abcd"):
    path = tmp_path / "weights.safetensors"
    raw = header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path, raw


def tensor_entry(**changes):
    return {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4], **changes}


@pytest.mark.parametrize("raw", ['{"a": 1, "a": 2}', '{"weight_map": {"w": "a", "w": "b"}}'])
def test_read_json_rejects_duplicate_keys_at_every_depth(tmp_path, raw):
    path = tmp_path / "index.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        checkpoint_io.read_json(path)


@pytest.mark.parametrize("value", [[], None, 1, "config"])
def test_read_json_requires_object(tmp_path, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        checkpoint_io.read_json(path)


def test_json_size_limit_and_exclusive_publication(tmp_path):
    path = tmp_path / "config.json"
    value = {"name": "量化", "scale": 32}
    checkpoint_io.write_json(path, value)
    original = path.read_bytes()
    assert original.endswith(b"\n") and b"\r\n" not in original
    assert checkpoint_io.read_json(path, max_bytes=len(original)) == value
    with pytest.raises(ValueError, match="JSON exceeds"):
        checkpoint_io.read_json(path, max_bytes=len(original) - 1)
    with pytest.raises(FileExistsError):
        checkpoint_io.write_json(path, {"replacement": True})
    assert path.read_bytes() == original


@pytest.mark.parametrize("prefix", [b"", b"1234567", struct.pack("<Q", 0), struct.pack("<Q", 2**63)])
def test_header_rejects_truncated_or_unbounded_prefix(tmp_path, prefix):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(prefix)
    with pytest.raises(ValueError, match="prefix|header length"):
        checkpoint_io.read_safetensors_header(path)


@pytest.mark.parametrize("raw", [b"[]", b'{"w": {}, "w": {}}'])
def test_header_rejects_nonobject_or_duplicate_tensor_names(tmp_path, raw):
    path, _ = checkpoint_file(tmp_path, raw)
    with pytest.raises(ValueError, match="header object|Duplicate JSON key"):
        checkpoint_io.read_safetensors_header(path)


def test_header_limits_and_empty_tensor_extent(tmp_path):
    header = {
        "__metadata__": {"format": "source-v3"},
        "weight": tensor_entry(),
        "empty": tensor_entry(shape=[0], data_offsets=[4, 4]),
    }
    path, raw = checkpoint_file(tmp_path, header)
    parsed, base, preserved = checkpoint_io.read_safetensors_header(path, header_limit=len(raw))
    assert parsed == header and base == 8 + len(raw) and preserved == raw
    assert checkpoint_io.read_header(path) == (header, base)
    with pytest.raises(ValueError, match="header length"):
        checkpoint_io.read_safetensors_header(path, header_limit=len(raw) - 1)


@pytest.mark.parametrize(
    "entry",
    [
        tensor_entry(shape=[True, 2]),
        tensor_entry(shape=[-1, 2]),
        tensor_entry(shape=[1.0, 2]),
        tensor_entry(data_offsets=[False, 4]),
        tensor_entry(data_offsets=[-1, 3]),
        tensor_entry(data_offsets=[0, 3]),
        tensor_entry(data_offsets=[4, 0]),
        tensor_entry(data_offsets=[0]),
        tensor_entry(dtype="NEW_UNKNOWN_DTYPE"),
        None,
    ],
)
def test_strict_header_rejects_invalid_tensor_contract(tmp_path, entry):
    path, _ = checkpoint_file(tmp_path, {"weight": entry})
    with pytest.raises(ValueError):
        checkpoint_io.read_header(path)


@pytest.mark.parametrize("offsets", [[0, 4], [5, 9]])
def test_header_rejects_overlapping_or_gapped_payloads(tmp_path, offsets):
    path, _ = checkpoint_file(tmp_path, {"a": tensor_entry(), "b": tensor_entry(data_offsets=offsets)}, b"12345678")
    with pytest.raises(ValueError, match="Overlapping or non-contiguous"):
        checkpoint_io.read_header(path)


@pytest.mark.parametrize("payload", [b"abc", b"abcde"])
def test_header_rejects_truncated_and_trailing_payloads(tmp_path, payload):
    path, _ = checkpoint_file(tmp_path, {"weight": tensor_entry()}, payload)
    with pytest.raises(ValueError, match="Truncated or trailing"):
        checkpoint_io.read_header(path)


def test_inspector_retains_unknown_dtype_without_weakening_repacker_validation(tmp_path):
    path, raw = checkpoint_file(tmp_path, {"weight": tensor_entry(dtype="FUTURE_DTYPE")})
    header, base, _ = checkpoint_io.read_safetensors_header(path)
    assert base == len(raw) + 8 and header["weight"]["dtype"] == "FUTURE_DTYPE"
    assert inspector.read_header(path)[-1] == ["FUTURE_DTYPE"]
    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        checkpoint_io.read_header(path)


@pytest.mark.parametrize("metadata", [[], {"format": 3}])
def test_repacker_requires_string_metadata(tmp_path, metadata):
    path, _ = checkpoint_file(tmp_path, {"__metadata__": metadata, "weight": tensor_entry()})
    with pytest.raises(ValueError, match="metadata|Metadata"):
        checkpoint_io.read_header(path)


def test_local_file_accepts_nested_paths_but_rejects_escape_and_nonfiles(tmp_path):
    root = tmp_path / "model"
    nested = root / "rest" / "body.safetensors"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"payload")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside")
    assert checkpoint_io.local_file(root, "rest/body.safetensors") == nested.resolve()
    for relative in ("../outside.safetensors", outside, "rest", "missing", "", 17):
        with pytest.raises(ValueError):
            checkpoint_io.local_file(root, relative)


def test_local_file_rejects_symlink_escape_when_available(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside")
    try:
        (root / "weights.safetensors").symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symbolic-link privilege is unavailable")
        raise
    with pytest.raises(ValueError, match="outside source"):
        checkpoint_io.local_file(root, "weights.safetensors")


def test_verified_copy_streams_every_byte_and_never_overwrites(tmp_path, monkeypatch):
    source, destination = tmp_path / "source.bin", tmp_path / "nested" / "destination.bin"
    raw = bytes(range(251)) * 3
    source.write_bytes(raw)
    monkeypatch.setattr(checkpoint_io, "COPY_CHUNK", 7)
    assert checkpoint_io.copy_verified(source, destination) == hashlib.sha256(raw).hexdigest()
    assert destination.read_bytes() == source.read_bytes() == raw
    with pytest.raises(FileExistsError):
        checkpoint_io.copy_verified(source, destination)
    assert destination.read_bytes() == raw


def test_verified_copy_rejects_corrupt_destination_readback(tmp_path, monkeypatch):
    source, destination = tmp_path / "source.bin", tmp_path / "destination.bin"
    source.write_bytes(b"correct source payload")
    original_open = Path.open

    def corrupt_before_readback(path, mode="r", *args, **kwargs):
        if path == destination and mode == "rb":
            with original_open(path, "r+b") as stream:
                stream.write(b"X")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", corrupt_before_readback)
    with pytest.raises(ValueError, match="Copy checksum mismatch"):
        checkpoint_io.copy_verified(source, destination)
    assert source.read_bytes() == b"correct source payload"


def test_snapshot_detects_replaced_file_even_with_matching_size_and_mtime(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"first")
    info = path.stat()
    before = checkpoint_io.snapshot([path])
    path.rename(tmp_path / "old-config.json")
    path.write_bytes(b"other")
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    after = checkpoint_io.snapshot([path])
    assert after[str(path)][:2] == before[str(path)][:2]
    assert after != before
