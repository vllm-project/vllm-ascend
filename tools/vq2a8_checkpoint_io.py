# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard-library checkpoint I/O shared by inspectors and repackers.

Payload conversion and quantization belong to their callers. File publication
remains exclusive and copy verification rereads the destination bytes.
"""

import hashlib
import json
import math
import os
import struct
from pathlib import Path

HEADER_LIMIT = 100 * 1024 * 1024


COPY_CHUNK = 8 * 1024 * 1024


DTYPE_SIZES = (
    ("BOOL", 1),
    ("I8", 1),
    ("U8", 1),
    ("F8_E4M3", 1),
    ("F8_E5M2", 1),
    ("F8_E8M0", 1),
    ("I16", 2),
    ("U16", 2),
    ("F16", 2),
    ("BF16", 2),
    ("I32", 4),
    ("U32", 4),
    ("F32", 4),
    ("I64", 8),
    ("U64", 8),
    ("F64", 8),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path, *, max_bytes=None):
    if max_bytes is not None:
        require(path.stat().st_size <= max_bytes, f"JSON exceeds {max_bytes} bytes: {path}")
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=unique_object)
    require(isinstance(result, dict), f"Expected a JSON object: {path}")
    return result


def dtype_size(dtype):
    for name, size in DTYPE_SIZES:
        if name == dtype:
            return size
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def read_safetensors_header(path, *, header_limit=HEADER_LIMIT):
    """Read a bounded, duplicate-free header without loading payload bytes."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, f"Truncated safetensors prefix: {path}")
        length = struct.unpack("<Q", prefix)[0]
        require(0 < length <= header_limit and 8 + length <= size, f"Invalid header length: {path}")
        raw = stream.read(length)
        header = json.loads(raw, object_pairs_hook=unique_object)
    require(isinstance(header, dict), f"Invalid header object: {path}")
    return header, 8 + length, raw


def read_header(path: Path, *, dtype_sizes=DTYPE_SIZES, metadata_strings=True) -> tuple[dict, int]:
    """Validate offsets and byte sizes without reading tensor payloads."""
    size = path.stat().st_size
    header, base, _ = read_safetensors_header(path)
    metadata = header.get("__metadata__", {})
    require(isinstance(metadata, dict), f"Invalid metadata: {path}")
    if metadata_strings:
        require(all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()), "Metadata must be strings")
    widths = dict(dtype_sizes)
    spans = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        require(isinstance(entry, dict), f"Invalid tensor entry: {path}:{name}")
        shape, offsets = entry.get("shape"), entry.get("data_offsets")
        require(isinstance(shape, list) and all(type(x) is int and x >= 0 for x in shape), f"Bad shape: {name}")
        require(isinstance(offsets, list) and len(offsets) == 2, f"Bad offsets: {name}")
        require(all(type(x) is int and x >= 0 for x in offsets), f"Bad offsets: {name}")
        begin, end = offsets
        dtype = entry.get("dtype")
        require(isinstance(dtype, str) and dtype in widths, f"Unsupported safetensors dtype: {dtype}")
        expected = math.prod(shape) * widths[dtype]
        require(end - begin == expected, f"Byte size does not match shape/dtype: {path}:{name}")
        spans.append((begin, end))
    end = 0
    for begin, next_end in sorted(spans):
        require(begin == end, f"Overlapping or non-contiguous tensor offsets: {path}")
        end = next_end
    require(base + end == size, f"Truncated or trailing tensor data: {path}")
    return header, base


def local_file(root, relative):
    require(isinstance(relative, (str, Path)) and str(relative), "Invalid checkpoint path")
    root = Path(root).resolve()
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts, f"Unsafe source path: {relative}")
    path = (root / relative).resolve()
    require(path.is_relative_to(root) and path.is_file(), f"Missing file or path outside source: {relative}")
    return path


def snapshot(paths):
    result = {}
    for path in paths:
        info = path.stat()
        result[str(path)] = (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)
    return result


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def copy_verified(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as src, destination.open("xb") as dst:
        while data := src.read(COPY_CHUNK):
            digest.update(data)
            dst.write(data)
        dst.flush()
        os.fsync(dst.fileno())
    copied = hashlib.sha256()
    with destination.open("rb") as stream:
        while data := stream.read(COPY_CHUNK):
            copied.update(data)
    require(copied.digest() == digest.digest(), f"Copy checksum mismatch: {destination}")
    return digest.hexdigest()
