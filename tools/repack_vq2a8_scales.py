#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy a source-v3 checkpoint, clearing only out_dim_scale's low 13 FP32 bits.

Requires Python 3.10+ and NumPy; no torch, CANN or NPU is needed. The original
checkpoint is read-only. Output must be a new directory outside the source.
Only flat checkpoint directories are supported. Headers, packed weights,
codebooks, non-routed tensors, config and tokenizer bytes remain unchanged.

This truncates stored FP32 scale values, without rounding. It preserves the
coefficient bits used by the current grouped FFN Fixpipe path, but does not
certify model accuracy. --dry-run validates all scales without copying files.
"""

from __future__ import annotations

# Keep tools/bisect from shadowing the standard-library bisect module.
# ruff: noqa: E402
import sys
from pathlib import Path

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import time
from datetime import datetime, timezone

import numpy as np

from tools.vq2a8_checkpoint_io import COPY_CHUNK, read_header, read_json, require, snapshot, write_json
from tools.vq2a8_source_contract import source_contract

LOW_BITS = np.uint64((1 << 13) - 1)
SCALE_MASK = np.uint64(0xFFFFFFFFFFFFE000)
SPACE_MARGIN = 256 * 1024 * 1024
REPORT_NAME = "scale13zero_repack_report.json"
REPARSE_POINT_ATTRIBUTE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
SCALE_NAME = re.compile(r"layers\.(0|[1-9][0-9]*)\.ffn\.experts\.(0|[1-9][0-9]*)\.(w13|w2)\.out_dim_scale")


def truncate_scales(data: bytes, *, name: str) -> tuple[bytes, dict]:
    """Validate packed positive FP32 coefficients, then clear their low bits."""
    require(len(data) > 0 and len(data) % 8 == 0, f"Invalid U64 scale payload: {name}")
    values = np.frombuffer(data, dtype="<u8")
    require(bool(((values >> 32) == 0).all()), f"Scale high 32 bits must be zero: {name}")
    original = values.astype("<u4").view("<f4")
    require(bool((np.isfinite(original) & (original > 0)).all()), f"Scale must be positive finite FP32: {name}")
    masked = values & SCALE_MASK
    converted = masked.astype("<u4").view("<f4")
    require(bool((converted > 0).all()), f"Clearing low 13 bits would produce a zero scale: {name}")
    relative = (original.astype(np.float64) - converted.astype(np.float64)) / original
    return masked.tobytes(), {
        "scale_values": int(values.size),
        "changed_values": int(np.count_nonzero(values & LOW_BITS)),
        "max_relative_scale_change": float(relative.max()),
    }


def plain_file(path: Path) -> bool:
    info = path.lstat()
    return (
        stat.S_ISREG(info.st_mode)
        and not path.is_symlink()
        and not (getattr(info, "st_file_attributes", 0) & REPARSE_POINT_ATTRIBUTE)
    )


def check_source_unchanged(source: Path, files: list[Path], identities: dict):
    require(sorted(source.iterdir()) == files, "Source file inventory changed during repack")
    require(all(plain_file(path) for path in files), "Source file type changed during repack")
    require(snapshot(files) == identities, "Source files changed during repack")


def plan_model(source: Path) -> dict:
    files = sorted(source.iterdir())
    require(files and all(plain_file(path) for path in files), "Only flat checkpoints without links are supported")
    require(not (source / REPORT_NAME).exists(), f"Source already contains {REPORT_NAME}; use the original model")
    identities = snapshot(files)
    config = read_json(source / "config.json")
    contract = source_contract()
    folded = contract["validate_source_config"](config.get("quantization_config"))
    if folded:
        contract["validate_rotation_config"](read_json(source / "rotation_config.json"))
    dimensions = (config.get("hidden_size"), config.get("moe_intermediate_size"))
    require(all(type(value) is int and value > 0 for value in dimensions), "Invalid model dimensions")
    hidden, intermediate = dimensions
    index = read_json(source / "model.safetensors.index.json").get("weight_map")
    require(isinstance(index, dict) and bool(index), "Missing/non-object checkpoint weight_map")
    indexed = {}
    plans = []
    totals = {"scale_tensors": 0, "scale_values": 0, "changed_values": 0, "max_relative_scale_change": 0.0}
    for path in files:
        ranges = []
        if path.suffix == ".safetensors":
            header, base = read_header(path)
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                require(name not in indexed, f"Duplicate tensor: {name}")
                indexed[name] = path.name
                if not name.endswith(".out_dim_scale"):
                    continue
                match = SCALE_NAME.fullmatch(name)
                require(match is not None, f"Unexpected out_dim_scale tensor: {name}")
                rows = 2 * intermediate if match[3] == "w13" else hidden
                require(entry["dtype"] == "U64" and entry["shape"] == [rows], f"Invalid scale dtype/shape: {name}")
                begin, end = entry["data_offsets"]
                ranges.append((base + begin, base + end, name))
        ranges.sort()
        scale_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for begin, end, name in ranges:
                stream.seek(begin)
                data = stream.read(end - begin)
                require(len(data) == end - begin, f"Truncated scale payload: {name}")
                _, stats = truncate_scales(data, name=name)
                scale_digest.update(data)
                totals["scale_tensors"] += 1
                for key in ("scale_values", "changed_values"):
                    totals[key] += stats[key]
                totals["max_relative_scale_change"] = max(
                    totals["max_relative_scale_change"], stats["max_relative_scale_change"]
                )
        plans.append({"path": path, "ranges": ranges, "scale_sha256": scale_digest.hexdigest()})
    require(indexed == index, "Index weight_map does not exactly match all safetensors headers")
    require(totals["scale_tensors"] > 0, "Checkpoint has no VQ2 out_dim_scale tensors")
    check_source_unchanged(source, files, identities)
    return {
        "files": files,
        "identities": identities,
        "plans": plans,
        "total_bytes": sum(path.stat().st_size for path in files),
        **totals,
    }


def copy_repacked_file(plan: dict, destination: Path) -> dict:
    source = plan["path"]
    source_digest, expected_digest, scale_digest = (hashlib.sha256() for _ in range(3))
    with source.open("rb") as src, destination.open("xb") as dst:
        position = 0

        def copy_until(end):
            nonlocal position
            while position < end:
                data = src.read(min(COPY_CHUNK, end - position))
                require(bool(data), f"Truncated source: {source}")
                source_digest.update(data)
                expected_digest.update(data)
                dst.write(data)
                position += len(data)

        for begin, end, name in plan["ranges"]:
            copy_until(begin)
            data = src.read(end - begin)
            require(len(data) == end - begin, f"Truncated scale payload: {name}")
            source_digest.update(data)
            scale_digest.update(data)
            converted, _ = truncate_scales(data, name=name)
            expected_digest.update(converted)
            dst.write(converted)
            position = end
        copy_until(source.stat().st_size)
        require(not src.read(1), f"Source grew during copying: {source}")
        dst.flush()
        os.fsync(dst.fileno())
    require(scale_digest.hexdigest() == plan["scale_sha256"], f"Scales changed since preflight: {source}")
    actual_digest, source_readback = hashlib.sha256(), hashlib.sha256()
    with source.open("rb") as src, destination.open("rb") as dst:
        while data := dst.read(COPY_CHUNK):
            actual_digest.update(data)
            original = src.read(len(data))
            require(len(original) == len(data), f"Source size changed: {source}")
            source_readback.update(original)
        require(not src.read(1), f"Source size changed: {source}")
        require(actual_digest.digest() == expected_digest.digest(), f"Output SHA256 mismatch: {destination}")
        require(source_readback.digest() == source_digest.digest(), f"Source SHA256 changed: {source}")
        # Independently verify the exact mask relation on every stored scale.
        for begin, end, name in plan["ranges"]:
            src.seek(begin)
            dst.seek(begin)
            original = np.frombuffer(src.read(end - begin), dtype="<u8")
            actual = np.frombuffer(dst.read(end - begin), dtype="<u8")
            require(np.array_equal(actual, original & SCALE_MASK), f"Scale mask mismatch: {name}")
            require(not bool((actual & LOW_BITS).any()), f"Nonzero low bits remain: {name}")
    return {
        "name": source.name,
        "bytes": destination.stat().st_size,
        "scale_tensors": len(plan["ranges"]),
        "source_sha256": source_digest.hexdigest(),
        "output_sha256": actual_digest.hexdigest(),
        "readback_verified": True,
    }


def repack(source: Path, output: Path, *, dry_run=False) -> dict:
    source, output = Path(source), Path(output)
    require(source.is_dir() and not source.is_symlink(), f"Missing source directory or symbolic link: {source}")
    require(
        not (getattr(source.lstat(), "st_file_attributes", 0) & REPARSE_POINT_ATTRIBUTE),
        "Source directory must not be a junction/reparse point",
    )
    require(not os.path.lexists(output), f"Output already exists: {output}")
    source, output = source.resolve(), output.resolve()
    require(
        not source.is_relative_to(output) and not output.is_relative_to(source),
        "Source and output must be separate directory trees",
    )
    plan = plan_model(source)
    report = {
        "schema_version": 1,
        "status": "planned",
        "created_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - Python 3.10 support
        "source": str(source),
        "output": str(output),
        "operation": "out_dim_scale uint64 & 0xFFFFFFFFFFFFE000; truncate, no rounding",
        "source_files": len(plan["files"]),
        "model_bytes": plan["total_bytes"],
        "model_gib": plan["total_bytes"] / (1024**3),
        **{key: plan[key] for key in ("scale_tensors", "scale_values", "changed_values", "max_relative_scale_change")},
        "model_executed": False,
        "limitations": ["Stored FP32 scales change; no NPU inference or accuracy certification."],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(output.parent).free >= plan["total_bytes"] + SPACE_MARGIN,
        "Insufficient space for an independent checkpoint copy",
    )
    staging = output.parent / f".{output.name}.repacking-{os.urandom(8).hex()}"
    staging.mkdir()
    print(f"STAGING_DIR={staging}", flush=True)
    started = time.perf_counter()
    try:
        report["files"] = []
        for number, file_plan in enumerate(plan["plans"], 1):
            check_source_unchanged(source, plan["files"], plan["identities"])
            record = copy_repacked_file(file_plan, staging / file_plan["path"].name)
            report["files"].append(record)
            print(f"FILE_VERIFIED={number}/{len(plan['files'])} {record['name']}", flush=True)
        check_source_unchanged(source, plan["files"], plan["identities"])
        require(
            sorted(path.name for path in staging.iterdir()) == sorted(path.name for path in plan["files"]),
            "Output inventory differs from source",
        )
        report.update(
            status="complete",
            elapsed_seconds=round(time.perf_counter() - started, 2),
            verification={
                "all_output_bytes_reread_sha256": True,
                "all_source_files_reread_sha256": True,
                "source_snapshot_unchanged": True,
                "scale_values_equal_source_mask": True,
                "all_other_model_bytes_unchanged": True,
            },
        )
        write_json(staging / REPORT_NAME, report)
        require(not os.path.lexists(output), f"Output appeared during repack: {output}")
        staging.rename(output)
    except BaseException:
        print(f"Repack failed; partial output retained at: {staging}", file=sys.stderr, flush=True)
        raise
    print(f"OUTPUT_DIR={output}\nREPACK_REPORT={output / REPORT_NAME}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original flat source-v3 checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="New independent directory; must not exist")
    parser.add_argument("--dry-run", action="store_true", help="Check every scale and print the plan; write no files")
    args = parser.parse_args(argv)
    repack(args.source, args.output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
