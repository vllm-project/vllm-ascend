#!/usr/bin/env python3
"""Verify raw BF16 MixedW2W4 output against a golden from the same inputs.

Requires NumPy only. This script compares saved outputs; it does not launch
the operator or reconstruct a reference from the packed weight blobs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROUTE_NAMES = {"00": "W2+W2", "01": "W2+W4", "11": "W4+W4"}


def read_exact(path, dtype, count):
    expected = count * np.dtype(dtype).itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path}: {actual} bytes, expected {expected}")
    return np.fromfile(path, dtype=dtype, count=count)


def bf16_to_fp32(raw):
    return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)


def fp32_to_bf16_bits(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((bits + bias) >> np.uint32(16)).astype(np.uint16)


def check_finite(values, name):
    count = int(np.count_nonzero(~np.isfinite(values)))
    if count:
        raise ValueError(f"{name}: {count} NaN/Inf elements")


def infer_case(input_dir):
    group_path = input_dir / "input_group_list.bin"
    size = group_path.stat().st_size
    if size == 0 or size % 8:
        raise ValueError("input_group_list.bin must contain a nonempty INT64 array")
    group_list = read_exact(group_path, "<i8", size // 8)
    e = len(group_list)
    m = sum(int(v) for v in group_list)
    if not 1 <= e <= 256 or np.any(group_list < 0) or m <= 0:
        raise ValueError("requires 1<=E<=256, nonnegative expert counts, sum(counts)>0")

    x_bytes = (input_dir / "input_x.bin").stat().st_size
    gu_scale_bytes = (input_dir / "input_gate_up_norm_scale.bin").stat().st_size
    down_scale_bytes = (input_dir / "input_down_norm_scale.bin").stat().st_size
    if x_bytes % m or gu_scale_bytes % (8 * e) or down_scale_bytes % (8 * e):
        raise ValueError("input/scale file lengths cannot determine integral K/N/D")
    k, n, d = x_bytes // m, gu_scale_bytes // (8 * e), down_scale_bytes // (8 * e)
    if k <= 0 or k % 64 or n <= 0 or n % 128 or d <= 0 or d % 32:
        raise ValueError(f"invalid K/N/D={k}/{n}/{d}: require multiples of 64/128/32")
    scale_path = input_dir / "input_x_scale.bin"
    x_scale = read_exact(scale_path, "u1", m * k // 32)
    if np.any(x_scale == 255):
        raise ValueError("input_x_scale.bin contains reserved E8M0 code 255")

    routes = []
    bits = []
    words = (e + 31) // 32
    for filename in ("input_is_gate_up_weight_w4.bin", "input_is_down_weight_w4.bin"):
        bitmap = read_exact(input_dir / filename, "<u4", words)
        if e % 32 and int(bitmap[-1]) >> (e % 32):
            raise ValueError(f"{filename}: unused high bits must be zero")
        bits.append([int((bitmap[i // 32] >> np.uint32(i % 32)) & np.uint32(1)) for i in range(e)])
    for expert, (gate_w4, down_w4) in enumerate(zip(*bits)):
        route = f"{gate_w4}{down_w4}"
        if route not in ROUTE_NAMES:
            raise ValueError(f"expert {expert}: unsupported route {route} (W4+W2)")
        routes.append(route)

    expected_lengths = {
        "input_gate_up_weight.bin": k * n // 4 * (e + sum(bits[0])),
        "input_gate_up_weight_aux.bin": e * k * n // 32,
        "input_down_weight.bin": (n // 2) * d // 4 * (e + sum(bits[1])),
        "input_down_weight_aux.bin": e * (n // 2) * d // 32,
    }
    for filename, expected in expected_lengths.items():
        actual = (input_dir / filename).stat().st_size
        if actual != expected:
            raise ValueError(f"{filename}: {actual} bytes, expected {expected} for the route bitmaps")

    swiglu_variant = None
    metadata_path = input_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        swiglu_variant = metadata.get("swiglu_variant")
        expected_meta = {
            "experts": e,
            "total_m": m,
            "k": k,
            "n": n,
            "d": d,
            "group_list": group_list.tolist(),
            "is_gate_up_weight_w4": bits[0],
            "is_down_weight_w4": bits[1],
        }
        for key, expected in expected_meta.items():
            if key in metadata and metadata[key] != expected:
                raise ValueError(f"metadata.json {key} disagrees with the binary inputs")

    return {
        "e": e,
        "m": m,
        "k": k,
        "n": n,
        "d": d,
        "group_list": group_list,
        "routes": routes,
        "swiglu_variant": swiglu_variant,
    }


def load_golden(output_dir, golden_path, golden_format, count):
    if golden_path is None:
        bf16_path = output_dir / "golden_output.bin"
        fp32_path = output_dir / "golden_output_fp32.bin"
        if bf16_path.exists():
            golden_path, golden_format = bf16_path, "bf16"
        elif fp32_path.exists():
            golden_path, golden_format = fp32_path, "fp32"
        else:
            raise ValueError("no golden_output.bin or golden_output_fp32.bin; provide --golden and --golden-format")
        if bf16_path.exists() and fp32_path.exists():
            raw = read_exact(bf16_path, "<u2", count)
            fp32 = read_exact(fp32_path, "<f4", count)
            check_finite(fp32, "FP32 golden")
            rounded = fp32_to_bf16_bits(fp32)
            if not np.array_equal(raw, rounded):
                raise ValueError("BF16/FP32 golden files disagree after RNE rounding; check for stale files")
    if golden_format is None:
        raise ValueError("when using --golden, specify --golden-format bf16 or fp32 explicitly")
    if golden_format == "bf16":
        raw = read_exact(golden_path, "<u2", count)
    else:
        fp32 = read_exact(golden_path, "<f4", count)
        check_finite(fp32, "FP32 golden")
        raw = fp32_to_bf16_bits(fp32)
    values = bf16_to_fp32(raw)
    check_finite(values, "BF16 golden")
    return raw, values, golden_path, golden_format


def ordered_bf16(raw):
    values = raw.astype(np.int32)
    magnitude = values & 0x7FFF
    return np.where(values & 0x8000, 0x8000 - magnitude, 0x8000 + magnitude)


def metrics(actual_raw, reference_raw, rtol, atol):
    actual = bf16_to_fp32(actual_raw).astype(np.float64)
    reference = bf16_to_fp32(reference_raw).astype(np.float64)
    delta = np.abs(actual - reference)
    close = delta <= atol + rtol * np.abs(reference)
    ulps = np.abs(ordered_bf16(actual_raw) - ordered_bf16(reference_raw))
    a, b = actual.reshape(-1), reference.reshape(-1)
    a_norm, b_norm = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if a_norm == 0 or b_norm == 0:
        cosine = 1.0 if a_norm == b_norm == 0 else 0.0
    else:
        cosine = float(np.clip(np.dot(a, b) / (a_norm * b_norm), -1.0, 1.0))
    return (
        {
            "elements": int(actual_raw.size),
            "matched": int(np.count_nonzero(close)),
            "match_percent": float(np.mean(close) * 100),
            "bitwise_percent": float(np.mean(actual_raw == reference_raw) * 100),
            "within_one_ulp_percent": float(np.mean(ulps <= 1) * 100),
            "max_abs": float(np.max(delta)),
            "mean_abs": float(np.mean(delta)),
            "cosine": cosine,
        },
        close,
        delta,
    )


def print_metrics(label, result, passed):
    print(
        f"{label}: match={result['match_percent']:.6f}%, "
        f"max_abs={result['max_abs']:.8e}, mean_abs={result['mean_abs']:.8e}, "
        f"cosine={result['cosine']:.9f}, {'PASS' if passed else 'FAIL'}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="raw little-endian BF16 output; default OUTPUT_DIR/output.bin")
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--golden-format", choices=("bf16", "fp32"))
    parser.add_argument(
        "--swiglu-variant",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="0=standard, 1=DeepSeek clipped, 2=Kimi SiTU-GLU",
    )
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument(
        "--required-match-rate",
        type=float,
        default=99.9,
        help="required percentage for overall output and every nonempty expert",
    )
    parser.add_argument("--show", type=int, default=20)
    parser.add_argument("--report", type=Path, help="save the precision report as JSON")
    return parser.parse_args()


def run(args):
    """Validate binary outputs against the golden, including each nonempty expert."""
    if args.swiglu_variant not in (0, 1, 2):
        raise ValueError("swigluVariant must be 0, 1 or 2")
    if not all(math.isfinite(v) and v >= 0 for v in (args.rtol, args.atol)):
        raise ValueError("rtol/atol must be finite and nonnegative")
    if not math.isfinite(args.required_match_rate) or not 0 <= args.required_match_rate <= 100:
        raise ValueError("required-match-rate must be in [0,100]")
    if args.show < 0:
        raise ValueError("show must be nonnegative")
    case = infer_case(args.input_dir)
    if case["swiglu_variant"] is not None and case["swiglu_variant"] != args.swiglu_variant:
        raise ValueError("metadata.json swiglu_variant disagrees with --swiglu-variant")
    shape = (case["m"], case["d"])
    count = shape[0] * shape[1]
    actual_path = args.output if args.output is not None else args.output_dir / "output.bin"
    actual_raw = read_exact(actual_path, "<u2", count).reshape(shape)
    check_finite(bf16_to_fp32(actual_raw), "hardware output")
    golden_raw, _, golden_path, golden_format = load_golden(args.output_dir, args.golden, args.golden_format, count)
    golden_raw = golden_raw.reshape(shape)

    print(f"E/M/K/N/D={case['e']}/{case['m']}/{case['k']}/{case['n']}/{case['d']}")
    print(f"group_list={case['group_list'].tolist()} (counts, not prefix sums)")
    print(f"hardware={actual_path} (BF16, expected {2 * count} bytes)")
    print(f"golden={golden_path} ({golden_format})")
    print(
        f"criterion: abs(output-golden) <= {args.atol} + {args.rtol} * abs(golden); "
        f"required={args.required_match_rate}% per nonempty expert"
    )

    overall, close, delta = metrics(actual_raw, golden_raw, args.rtol, args.atol)
    overall_ok = overall["match_percent"] >= args.required_match_rate
    print_metrics("overall", overall, overall_ok)
    print(
        f"diagnostics: bitwise={overall['bitwise_percent']:.6f}%, "
        f"within_1_BF16_ULP={overall['within_one_ulp_percent']:.6f}% (not pass/fail criteria)"
    )

    row_begin = 0
    expert_results = []
    passed = overall_ok
    for expert, (mi, route) in enumerate(zip(case["group_list"], case["routes"])):
        mi = int(mi)
        row_end = row_begin + mi
        entry = {"expert": expert, "mi": mi, "route": ROUTE_NAMES[route], "row_begin": row_begin, "row_end": row_end}
        if mi == 0:
            print(f"expert {expert}: {ROUTE_NAMES[route]}, M_i=0, SKIP (no output rows)")
            entry["status"] = "SKIP"
        else:
            result, _, _ = metrics(actual_raw[row_begin:row_end], golden_raw[row_begin:row_end], args.rtol, args.atol)
            expert_ok = result["match_percent"] >= args.required_match_rate
            passed = passed and expert_ok
            print_metrics(
                f"expert {expert} {ROUTE_NAMES[route]} M_i={mi} rows=[{row_begin},{row_end})", result, expert_ok
            )
            entry.update(result)
            entry["status"] = "PASS" if expert_ok else "FAIL"
        expert_results.append(entry)
        row_begin = row_end

    mismatch = np.flatnonzero(~close)
    if mismatch.size and args.show:
        errors = delta.reshape(-1)[mismatch]
        top = min(args.show, len(mismatch))
        selected = np.argpartition(errors, len(errors) - top)[-top:]
        selected = selected[np.argsort(errors[selected])[::-1]]
        group_ends = np.cumsum(case["group_list"])
        output = bf16_to_fp32(actual_raw)
        golden = bf16_to_fp32(golden_raw)
        print(f"largest {top} mismatches:")
        for rank, selected_index in enumerate(selected, 1):
            row, column = divmod(int(mismatch[selected_index]), shape[1])
            expert = int(np.searchsorted(group_ends, row, side="right"))
            begin = 0 if expert == 0 else int(group_ends[expert - 1])
            print(
                f"  {rank}: expert={expert} {ROUTE_NAMES[case['routes'][expert]]}, "
                f"local_m={row - begin}, token={row}, d={column}, "
                f"output={output[row, column]:.8e}, golden={golden[row, column]:.8e}, "
                f"abs={delta[row, column]:.8e}, "
                f"bits=0x{int(actual_raw[row, column]):04x}/0x{int(golden_raw[row, column]):04x}"
            )

    report = {
        "status": "PASS" if passed else "FAIL",
        "dimensions": {key: case[key] for key in ("e", "m", "k", "n", "d")},
        "input_dir": str(args.input_dir.resolve()),
        "hardware_output": str(actual_path.resolve()),
        "golden": str(golden_path.resolve()),
        "golden_format": golden_format,
        "swiglu_variant": args.swiglu_variant,
        "rtol": args.rtol,
        "atol": args.atol,
        "required_match_percent": args.required_match_rate,
        "overall": overall,
        "experts": expert_results,
        "golden_provenance": "Caller must ensure the golden was generated from these exact binary inputs.",
    }
    if args.report is not None:
        protected = {actual_path.resolve(), golden_path.resolve()}
        protected.update(path.resolve() for path in args.input_dir.iterdir() if path.is_file())
        protected.update((args.output_dir / name).resolve() for name in ("golden_output.bin", "golden_output_fp32.bin"))
        if args.report.resolve() in protected:
            raise ValueError("--report must not overwrite an input, hardware output or golden")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"report={args.report}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def main():
    args = parse_args()
    try:
        return run(args)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
