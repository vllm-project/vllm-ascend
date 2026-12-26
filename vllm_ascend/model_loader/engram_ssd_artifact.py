# SPDX-License-Identifier: Apache-2.0
"""CPU-only, persistent preparation of local Engram SSD tables.

Checkpoint tensors use the native DDR lookup layout: INT8/FP32 on A3
and FP8/E8M0 on A5. Completed files are immutable from the serving path.
"""

import fcntl
import hashlib
import json
import os
import shutil
import struct
import time
from functools import cache
from pathlib import Path

import numpy as np
from vllm.logger import logger

ROW_BYTES = 288
TILE_ROWS = 4096
CHUNK_ROWS = 65536
MAX_HEADER_BYTES = 64 * 1024 * 1024
FORMAT_VERSION = "engram-int8-fp32-aos288-v1"
FP8_FORMAT_VERSION = "engram-fp8-e8m0-aos264-v1"
SPACE_MARGIN_BYTES = 64 * 1024 * 1024
SAMPLE_BYTES = 64 * 1024


def _packed_row_bytes(sources):
    fp8 = [s["weight"]["dtype"] != "I8" for s in sources]
    if any(fp8) != all(fp8):
        raise ValueError("Engram SSD requires a uniform code encoding across cached layers")
    if all(fp8):
        if any(s["scale"]["dtype"] != "F8_E8M0" for s in sources):
            raise ValueError("Native FP8 Engram SSD requires E8M0 checkpoint scales")
        return 264
    return ROW_BYTES


def _format_version(sources):
    return FP8_FORMAT_VERSION if _packed_row_bytes(sources) == 264 else FORMAT_VERSION


def _sample_hash(path):
    """Bounded integrity check; intentionally not a full-file checksum."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for offset in sorted({0, max(0, (size - SAMPLE_BYTES) // 2), max(0, size - SAMPLE_BYTES)}):
            stream.seek(offset)
            digest.update(struct.pack("<Q", offset))
            digest.update(stream.read(SAMPLE_BYTES))
    return digest.hexdigest()


def _file_identity(path):
    st = path.stat()
    return dict(
        path=str(path),
        size=st.st_size,
        inode=st.st_ino,
        mtime_ns=st.st_mtime_ns,
        ctime_ns=st.st_ctime_ns,
        sample_hash=_sample_hash(path),
    )


def _header(path):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= MAX_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header size: {path}")
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError(f"Truncated safetensors header: {path}")
    return json.loads(raw), size + 8, hashlib.sha256(raw).hexdigest()


def _sources(model, layers):
    model = Path(model).resolve(strict=True)
    if not model.is_dir() or not layers:
        raise ValueError("Engram SSD preparation requires a local checkpoint and nonempty layers")
    indexes = sorted(model.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise ValueError("Ambiguous safetensors indexes in checkpoint")
    header = cache(_header)
    identity = cache(_file_identity)
    if indexes:
        mapping = json.loads(indexes[0].read_text())["weight_map"]
    else:
        mapping = {}
        for path in sorted(model.glob("*.safetensors")):
            for key in header(path)[0]:
                if key == "__metadata__":
                    continue
                if key in mapping:
                    raise ValueError(f"Duplicate safetensors key: {key}")
                mapping[key] = path.name
    result = []
    for layer, rows in sorted(layers.items()):
        entry = dict(layer=layer, rows=rows)
        for part, width, dtypes in [
            ("weight", 256, ("I8", "F8_E4M3", "F8_E4M3FN")),
            ("scale", 8, ("F8_E8M0", "F32")),
        ]:
            suffix = f"layers.{layer}.engram.embed.{part}"
            keys = [key for key in mapping if key == suffix or key.endswith("." + suffix)]
            if len(keys) != 1:
                raise ValueError(f"Expected exactly one checkpoint tensor {suffix}")
            path = (model / mapping[keys[0]]).resolve(strict=True)
            head, offset, digest = header(path)
            tensor = head[keys[0]]
            if rows <= 0 or tensor.get("shape") != [rows, width] or tensor.get("dtype") not in dtypes:
                raise ValueError(f"Unsupported Engram tensor dtype/shape: {keys[0]} {tensor}")
            begin, end = tensor["data_offsets"]
            itemsize = 4 if tensor["dtype"] == "F32" else 1
            if begin < 0 or end - begin != rows * width * itemsize or offset + end > path.stat().st_size:
                raise ValueError(f"Invalid tensor offsets: {keys[0]}")
            entry[part] = tensor
            entry[part + "_file"] = identity(path)
            entry[part + "_offset"] = offset + begin
            entry[part + "_header_hash"] = digest
        result.append(entry)
    return result


def _read_rows(stream, offset, start, count, width):
    stream.seek(offset + start * width)
    raw = stream.read(count * width)
    if len(raw) != count * width:
        raise OSError("Checkpoint was truncated during Engram preparation")
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, width)


def _write_table(path, sources, bases, file_bytes):
    row_bytes = _packed_row_bytes(sources)
    digest = hashlib.sha256()
    started = last_log = time.monotonic()
    with path.open("wb") as out:
        os.posix_fallocate(out.fileno(), 0, file_bytes)
        for src, base in zip(sources, bases):
            with (
                Path(src["weight_file"]["path"]).open("rb") as weight,
                Path(src["scale_file"]["path"]).open("rb") as scale,
            ):
                padded = (src["rows"] + TILE_ROWS - 1) // TILE_ROWS * TILE_ROWS
                for start in range(0, padded, CHUNK_ROWS):
                    count = min(CHUNK_ROWS, padded - start)
                    valid = max(0, min(count, src["rows"] - start))
                    packed = np.zeros((count, row_bytes), dtype=np.uint8)
                    packed[:valid, :256] = _read_rows(weight, src["weight_offset"], start, valid, 256)
                    width = 32 if src["scale"]["dtype"] == "F32" else 8
                    raw = _read_rows(scale, src["scale_offset"], start, valid, width)
                    if width == 8 and row_bytes == ROW_BYTES:
                        bits = raw.astype("<u4") << 23
                        bits[raw == 0] = 0x00400000
                        bits[raw == 255] = 0x7FC00000
                        raw = bits.view(np.uint8).reshape(valid, 32)
                    packed[:valid, 256:] = raw
                    data = packed.tobytes()
                    out.write(data)
                    digest.update(data)
                    if time.monotonic() - last_log >= 10:
                        logger.info(
                            "Preparing Engram SSD table: %.1f%% (%.1f seconds)",
                            100 * out.tell() / file_bytes,
                            time.monotonic() - started,
                        )
                        last_log = time.monotonic()
                assert out.tell() == (base + padded) * row_bytes
        out.flush()
        os.fsync(out.fileno())
    return digest.hexdigest()


def _table_identity(table):
    st = table.stat()
    return dict(
        file_bytes=st.st_size,
        table_inode=st.st_ino,
        table_mtime_ns=st.st_mtime_ns,
        table_ctime_ns=st.st_ctime_ns,
        table_sample_hash=_sample_hash(table),
    )


def _reusable(saved, table, expected):
    try:
        actual = _table_identity(table)
        return (
            actual["file_bytes"] == expected["file_bytes"]
            and all(saved.get(k) == v for k, v in (expected | actual).items())
            and saved["complete"] is True
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json_atomic(path, payload):
    """Publish under the caller's artifact or calibration lock, including directory durability."""
    tmp = path.with_suffix(path.suffix + ".incomplete")
    try:
        with tmp.open("w") as fp:
            json.dump(payload, fp, indent=2, allow_nan=False)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
        _sync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_artifact(model: str | Path, directory: str | Path, layers: dict[int, int]) -> dict:
    """Reuse or atomically pack the checkpoint identified by its headers and file samples."""
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = _sources(model, layers)
        identity = dict(format=_format_version(sources), sources=sources)
        version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        bases, total = [], 0
        for src in sources:
            bases.append(total)
            total += (src["rows"] + TILE_ROWS - 1) // TILE_ROWS * TILE_ROWS
        size = total * _packed_row_bytes(sources)
        meta = dict(identity, version=version, complete=True, layer_row_bases=bases, file_bytes=size)
        target = root / version
        manifest, table = target / "manifest.json", target / "table.bin"
        result = dict(manifest=str(manifest), artifact_version=version, table_paths=[str(table)])
        try:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            # No readable commit record for this generation. Reclaim its table before the space check.
            table.unlink(missing_ok=True)
        else:
            if _reusable(saved, table, meta):
                logger.info("Reusing complete Engram SSD table: %s", table)
                return result
        target.mkdir(exist_ok=True)
        tmp = target / "table.bin.incomplete"
        tmp.unlink(missing_ok=True)
        if shutil.disk_usage(root).free < size + SPACE_MARGIN_BYTES:
            raise OSError(f"Insufficient SSD space in {root}: need {size + SPACE_MARGIN_BYTES} free bytes")
        logger.info("Preparing Engram SSD table from %s: %d bytes -> %s", model, size, table)
        try:
            checksum = _write_table(tmp, sources, bases, size)
            if _sources(model, layers) != sources:
                raise ValueError("Checkpoint changed during Engram SSD preparation; result discarded")
            os.replace(tmp, table)
            write_json_atomic(manifest, meta | _table_identity(table) | {"sha256": checksum})
            _sync_directory(root)
        finally:
            tmp.unlink(missing_ok=True)
        return result
