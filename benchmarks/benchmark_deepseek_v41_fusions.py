# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure native-versus-fused DeepSeek V4.1 epilogues on an Ascend NPU.

Read dimensions from the deployed config; inputs are synthetic. Run device
acceptance tests first. No projection GEMM, model quality, end-to-end serving,
ACL graph replay latency, or startup compilation count is measured here.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

STATE_RING_ROWS = 32
DEFAULT_PAGE_SIZE = 16


@dataclass(frozen=True)
class ModelDimensions:
    index_head_dim: int
    qk_rope_head_dim: int
    head_dim: int
    rms_norm_eps: float


@dataclass
class BenchmarkCase:
    name: str
    parameters: dict[str, Any]
    baseline: Callable[[], Any]
    fused: Callable[[], Any]
    reset_baseline: Callable[[], None]
    reset_fused: Callable[[], None]
    check: Callable[[Any, Any], None]


def load_dimensions(path: Path) -> ModelDimensions:
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("config.json must contain an object")
    config = config.get("text_config", config)
    if not isinstance(config, dict):
        raise ValueError("text_config must contain an object")
    names = ("index_head_dim", "qk_rope_head_dim", "head_dim", "rms_norm_eps")
    missing = [name for name in names if name not in config]
    if missing:
        raise ValueError(f"Model config is missing: {', '.join(missing)}")
    index, rotary, width, eps = (config[name] for name in names)
    if any(type(value) is not int or value <= 0 for value in (index, rotary, width)):
        raise ValueError("Model dimensions must be positive integers")
    if index < 2 or index & (index - 1) or width & (width - 1):
        raise ValueError("Indexer and C2 widths must be powers of two; indexer width must be even")
    if rotary % 2 or rotary > index:
        raise ValueError("Rotary width must be even and no greater than indexer width")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("rms_norm_eps must be finite and positive")
    return ModelDimensions(index, rotary, width, float(eps))


def percentile(values: list[float], fraction: float) -> float:
    if not values or not 0 <= fraction <= 1:
        raise ValueError("Require nonempty samples and a fraction in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values: list[float]) -> dict[str, Any]:
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Timing samples must be finite and positive")
    return dict(median_us=statistics.median(values), p95_us=percentile(values, 0.95), raw_us=values)


def benchmark_case(case: BenchmarkCase, measure, *, warmup: int, rounds: int) -> dict[str, Any]:
    if warmup < 1 or rounds < 1:
        raise ValueError("warmup and rounds must be positive")
    # Correctness and mutable-state initialization are outside timed regions.
    case.reset_baseline()
    expected = case.baseline()
    case.reset_fused()
    actual = case.fused()
    case.check(actual, expected)
    for _ in range(warmup):
        case.reset_baseline()
        case.baseline()
        case.reset_fused()
        case.fused()
    timings: dict[str, list[float]] = {"baseline": [], "fused": []}
    for _ in range(rounds):
        # ABBA ordering reduces drift; keep every raw sample in the report.
        for label, call, reset in (
            ("baseline", case.baseline, case.reset_baseline),
            ("fused", case.fused, case.reset_fused),
            ("fused", case.fused, case.reset_fused),
            ("baseline", case.baseline, case.reset_baseline),
        ):
            timings[label].append(measure(call, reset))
    baseline, fused = summarize(timings["baseline"]), summarize(timings["fused"])
    return dict(
        operation=case.name,
        parameters=case.parameters,
        correctness="passed",
        baseline=baseline,
        fused=fused,
        speedup=baseline["median_us"] / fused["median_us"],
        latency_reduction_percent=100 * (1 - fused["median_us"] / baseline["median_us"]),
    )


def measure_once(npu, call, reset) -> float:
    reset()
    npu.synchronize()
    start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
    start.record()
    call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000


def _load_runtime(device: int):
    # Keep CPU report/config tests importable without initializing a device.
    import torch
    import torch_npu

    torch.npu.set_device(device)

    from vllm_ascend.attention.dsa_v41 import scatter_cache_sk
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.triton import indexer_k_fusion
    from vllm_ascend.ops.triton.compressor import compressor_triton
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.utils import enable_custom_op

    init_device_properties_triton()
    family = get_ascend_device_type()
    if family not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        raise ValueError("DeepSeek V4.1 benchmark requires A2/A3/A5")
    return SimpleNamespace(
        torch=torch,
        torch_npu=torch_npu,
        indexer=indexer_k_fusion,
        compressor=compressor_triton,
        scatter=scatter_cache_sk,
        rotary=DeviceOperator.apply_partial_rotary_inplace,
        family=family.name,
        ordinary_cache=family in (AscendDeviceType.A2, AscendDeviceType.A3),
        custom_ops=enable_custom_op(),
    )


def _bias(runtime, width, dtype_name):
    if dtype_name == "none":
        return None
    dtype = runtime.torch.bfloat16 if dtype_name == "bf16" else runtime.torch.float32
    return runtime.torch.randn(width, dtype=dtype, device="npu")


def make_indexer_case(runtime, dimensions, *, tokens, bias_dtype, page_size):
    if not runtime.custom_ops:
        raise RuntimeError("The original indexer baseline requires the Ascend native custom operators")
    torch, native = runtime.torch, runtime.torch_npu
    width, rotary = dimensions.index_head_dim, dimensions.qk_rope_head_dim
    projection = torch.randn(tokens, width, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(width, dtype=torch.bfloat16, device="npu")
    bias = _bias(runtime, width, bias_dtype)
    angles = torch.randn(tokens, rotary // 2, device="npu")
    cos = angles.cos().repeat_interleave(2, dim=-1)[:, None, None, :].contiguous()
    sin = angles.sin().repeat_interleave(2, dim=-1)[:, None, None, :].contiguous()
    rows = torch.arange(tokens, device="npu")
    slots = torch.stack((rows // page_size, rows % page_size), dim=1).int()
    blocks = (tokens + page_size - 1) // page_size + 1
    baseline_keys = torch.empty(blocks, page_size, 1, width, dtype=torch.int8, device="npu")
    fused_keys = torch.empty_like(baseline_keys)
    baseline_scales = torch.empty(blocks, page_size, 1, 1, dtype=torch.float16, device="npu")
    fused_scales = torch.empty_like(baseline_scales)

    def baseline():
        key, _ = native.npu_rms_norm(projection, weight, dimensions.rms_norm_eps)
        if bias is not None:
            key.add_(bias)
        runtime.rotary(key.view(-1, 1, width), cos, sin, start=width - rotary, end=width)
        quantized, scale = native.npu_dynamic_quant(key, dst_type=torch.int8)
        runtime.scatter(baseline_keys, slots, quantized)
        runtime.scatter(baseline_scales, slots, scale.unsqueeze(-1).half())
        return baseline_keys, baseline_scales

    def fused():
        runtime.indexer.indexer_k_norm_rope_int8_store(
            projection, weight, dimensions.rms_norm_eps, cos, sin, slots, fused_keys, fused_scales, bias=bias
        )
        return fused_keys, fused_scales

    def reset(keys, scales):
        keys.fill_(-91)
        scales.fill_(-7)

    def check(actual, expected):
        torch.npu.synchronize()
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        # Random normal inputs have representable positive scales. No fixed
        # atol may hide zero publication; untouched sentinel entries are exact.
        expected_scales = expected[1].flatten()
        actual_scales = actual[1].flatten()
        torch.testing.assert_close(actual_scales[tokens:], expected_scales[tokens:], rtol=0, atol=0)
        assert bool((expected_scales[:tokens] > 0).all())
        assert bool((actual_scales[:tokens] > 0).all())
        torch.testing.assert_close(actual_scales[:tokens].float(), expected_scales[:tokens].float(), rtol=2**-9, atol=0)

    return BenchmarkCase(
        "indexer_k",
        dict(tokens=tokens, width=width, rotary_dim=rotary, bias_dtype=bias_dtype, page_size=page_size),
        baseline,
        fused,
        lambda: reset(baseline_keys, baseline_scales),
        lambda: reset(fused_keys, fused_scales),
        check,
    )


def request_layout(tokens: int, requests: int, start: int) -> list[list[int]]:
    if tokens < 1 or requests < 1 or requests > tokens or start < 0:
        raise ValueError("Require tokens >= requests >= 1 and start >= 0")
    lengths = [tokens // requests + (row < tokens % requests) for row in range(requests)]
    bases = [sum(lengths[:row]) for row in range(requests)]
    return [[start] * requests, lengths, [0] * requests, bases, list(range(1, requests + 1))]


def make_c2_case(runtime, dimensions, *, tokens, bias_dtype, requests, start, mode):
    torch, native = runtime.torch, runtime.torch_npu
    width = dimensions.head_dim
    kv = torch.randn(tokens, width, dtype=torch.float32, device="npu")
    scores = torch.randn_like(kv)
    weight = torch.randn(width, dtype=torch.bfloat16, device="npu")
    bias = _bias(runtime, width, bias_dtype)
    controls = request_layout(tokens, requests, start)
    metadata = torch.tensor(controls, dtype=torch.int32, device="npu")
    initial_state = torch.randn(requests + 1, STATE_RING_ROWS, 2 * width, dtype=torch.float32, device="npu")
    baseline_state, fused_state = initial_state.clone(), initial_state.clone()
    baseline_out = torch.empty_like(kv, dtype=torch.bfloat16)
    fused_out = torch.empty_like(baseline_out)
    gathered = torch.randn(requests, 2 * width, device="npu") if mode == "gather" else None
    indices = torch.arange(requests, dtype=torch.int64, device="npu") if mode == "gather" else None
    kwargs = dict(
        max_query_len=max(controls[1]),
        num_cores=runtime.compressor._cube_core_num(),
        prev_rows=gathered,
        prev_row_indices=indices,
        rms_eps=dimensions.rms_norm_eps,
    )

    def baseline():
        pooled = runtime.compressor.compressor_from_projected(
            kv, scores, baseline_state, metadata, baseline_out, **kwargs, norm_w=None
        )
        result, _ = native.npu_rms_norm(pooled, weight, dimensions.rms_norm_eps)
        if bias is not None:
            result.add_(bias)
        return result

    def fused():
        return runtime.compressor.compressor_from_projected(
            kv, scores, fused_state, metadata, fused_out, **kwargs, norm_w=weight, norm_b=bias
        )

    def check(actual, expected):
        torch.npu.synchronize()
        error = (actual.float() - expected.float()).abs()
        assert bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
        assert (error <= 2**-6 + 2**-6 * expected.float().abs()).float().mean().item() >= 0.99
        assert error.max().item() <= 1
        torch.testing.assert_close(fused_state, baseline_state, rtol=0, atol=0)

    return BenchmarkCase(
        "c2_pool",
        dict(tokens=tokens, requests=requests, start=start, mode=mode, width=width, bias_dtype=bias_dtype),
        baseline,
        fused,
        lambda: baseline_state.copy_(initial_state),
        lambda: fused_state.copy_(initial_state),
        check,
    )


def environment(runtime, config_path: Path, dimensions: ModelDimensions) -> dict[str, Any]:
    versions = {}
    for package in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton-ascend"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    sources = {}
    for name, module in (("indexer", runtime.indexer), ("compressor", runtime.compressor)):
        path = Path(module.__file__).resolve()
        sources[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True
    )
    return dict(
        python=platform.python_version(),
        versions=versions,
        device_family=runtime.family,
        device_name=runtime.torch.npu.get_device_name(),
        cann=getattr(runtime.torch.version, "cann", None),
        source_revision=revision.stdout.strip() if revision.returncode == 0 else None,
        implementation_sources=sources,
        config_path=str(config_path.resolve()),
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        dimensions=asdict(dimensions),
    )


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--tokens", type=positive_int, nargs="+", required=True)
    parser.add_argument("--operation", choices=("both", "indexer", "c2"), default="both")
    parser.add_argument("--bias-dtypes", choices=("none", "bf16", "fp32"), nargs="+", default=["none", "bf16", "fp32"])
    parser.add_argument("--c2-modes", choices=("ring", "gather"), nargs="+", default=["ring", "gather"])
    parser.add_argument("--requests", type=positive_int, default=1)
    parser.add_argument("--c2-start", type=int, default=1)
    parser.add_argument("--page-size", type=positive_int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--rounds", type=positive_int, default=20)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.device < 0 or args.c2_start < 0:
        parser.error("device and c2-start must be nonnegative")
    if args.operation != "indexer" and args.requests > min(args.tokens):
        parser.error("requests must not exceed any token count")
    return args


def main(argv=None):
    args = parse_args(argv)
    dimensions = load_dimensions(args.model_config)
    runtime = _load_runtime(args.device)
    if args.operation == "indexer" and not runtime.ordinary_cache:
        raise ValueError("Ordinary-cache indexer fusion applies to A2/A3; use --operation c2 on A5")
    runtime.torch.manual_seed(args.seed)
    report = dict(
        environment=environment(runtime, args.model_config, dimensions),
        cases=[],
        methodology=dict(
            inputs="synthetic",
            timer="eager NPU events",
            order="ABBA",
            state_reset="outside timing",
            warmup=args.warmup,
            rounds=args.rounds,
            seed=args.seed,
            projection_gemms_included=False,
        ),
        skipped=[]
        if runtime.ordinary_cache or args.operation == "c2"
        else ["Ordinary-cache indexer is not applicable on A5"],
    )
    measure = lambda call, reset: measure_once(runtime.torch.npu, call, reset)
    with runtime.torch.inference_mode():
        for tokens in args.tokens:
            for bias_dtype in args.bias_dtypes:
                cases = []
                if args.operation != "c2" and runtime.ordinary_cache:
                    cases.append(
                        make_indexer_case(
                            runtime, dimensions, tokens=tokens, bias_dtype=bias_dtype, page_size=args.page_size
                        )
                    )
                if args.operation != "indexer":
                    cases.extend(
                        make_c2_case(
                            runtime,
                            dimensions,
                            tokens=tokens,
                            bias_dtype=bias_dtype,
                            requests=args.requests,
                            start=args.c2_start,
                            mode=mode,
                        )
                        for mode in args.c2_modes
                    )
                for case in cases:
                    result = benchmark_case(case, measure, warmup=args.warmup, rounds=args.rounds)
                    report["cases"].append(result)
                    print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
