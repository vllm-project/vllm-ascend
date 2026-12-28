# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the A2 Engram layer's rotated gate with capability on and off."""

import argparse
import hashlib
import json
import statistics
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.models.deepseek_v41.engram import layer as layer_module


def capture(operation):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = operation()
    return graph.replay, result


def summarize(samples):
    p95 = statistics.quantiles(samples, n=100, method="inclusive")[94]
    return {"mean_us": statistics.mean(samples), "median_us": statistics.median(samples), "p95_us": p95}


def make_layer(dim, generator):
    layer = object.__new__(layer_module.AscendEngram)
    torch.nn.Module.__init__(layer)
    layer.wkv = torch.nn.Identity()
    layer.hc_mult, layer.dim, layer.eps = 4, dim, 1e-6
    layer.q_weight = torch.nn.Parameter(torch.randn(4, dim, generator=generator).bfloat16().npu(), requires_grad=False)
    layer.k_weight = torch.nn.Parameter(torch.randn(4, dim, generator=generator).bfloat16().npu(), requires_grad=False)
    return layer


def measure(function, replays):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def compare(layer, inputs, profiles, *, graph_mode, pairs, repetitions):
    samples = [[], []]
    outputs = []
    operations = []

    def forward():
        return layer(*inputs)

    for profile in profiles:
        with patch.object(layer_module, "get_current_hardware_profile", new=lambda profile=profile: profile):
            for _ in range(8):
                output = forward()
            torch.npu.synchronize()
            operation = forward
            if graph_mode:
                operation, output = capture(forward)
                for _ in range(8):
                    operation()
                torch.npu.synchronize()
            operations.append(operation)
            outputs.append(output)

    hidden, _, mask, _ = inputs
    torch.testing.assert_close(outputs[1][~mask], hidden[~mask], atol=0, rtol=0)
    reference, candidate = (output.cpu() for output in outputs)
    absolute = (candidate.float() - reference.float()).abs()
    # The fused BF16 rotation differs from the FP32 fallback reference.
    within_tolerance = (absolute <= (2**-6) * (1 + reference.float().abs())).float().mean().item()
    assert within_tolerance >= 0.99
    assert absolute.max().item() <= 1.0

    for i in range(pairs):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            with patch.object(layer_module, "get_current_hardware_profile", new=lambda profile=profiles[j]: profile):
                samples[j].append(measure(operations[j], repetitions))
    baseline, fused = map(summarize, samples)
    return {
        "baseline": baseline,
        "fused": fused,
        "median_reduction_pct": 100 * (1 - fused["median_us"] / baseline["median_us"]),
        "p95_reduction_pct": 100 * (1 - fused["p95_us"] / baseline["p95_us"]),
        "max_abs": absolute.max().item(),
        "mean_abs": absolute.mean().item(),
        "within_bf16_tolerance": within_tolerance,
        "elementwise_agreement_pct": (candidate == reference).float().mean().item() * 100,
        "raw_baseline_us": samples[0],
        "raw_fused_us": samples[1],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--repetitions", type=int, default=16)
    parser.add_argument("--rotation-block", type=Path, help="Optional raw row-major FP32 32x32 checkpoint rotation")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(args.seed)
    profile = get_hardware_profile(AscendDeviceType.A2)
    capability = HardwareCapability.ENGRAM_ROTATED_GATE
    assert profile.supports(capability)
    profiles = (replace(profile, capabilities=profile.capabilities - {capability}), profile)
    rotation_source = "seeded QR"
    if args.rotation_block:
        raw = args.rotation_block.read_bytes()
        rotation = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(32, 32).npu()
        rotation_source = "checkpoint block SHA256 " + hashlib.sha256(raw).hexdigest()
    else:
        rotation = torch.linalg.qr(torch.randn(32, 32, generator=generator)).Q.npu()
    dim = 5120
    layer = make_layer(dim, generator)
    results = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "seed": args.seed,
        "rotation": rotation_source,
        "pairs": args.pairs,
        "iterations_per_sample": args.repetitions,
        "cases": [],
    }
    for tokens in (1, 16, 132, 432, 2048):
        hidden = torch.randn(tokens, 4, dim, generator=generator).bfloat16().npu()
        kv = torch.randn(tokens, 5 * dim, generator=generator).bfloat16().npu()
        mask = (torch.arange(tokens) % 3 != 1).npu()
        for mode in ("aclgraph", "eager"):
            case = compare(
                layer,
                (hidden, kv, mask, rotation),
                profiles,
                graph_mode=mode == "aclgraph",
                pairs=args.pairs,
                repetitions=args.repetitions,
            )
            results["cases"].append({"tokens": tokens, "mode": mode, **case})
            print(tokens, mode, round(case["median_reduction_pct"], 2), round(case["p95_reduction_pct"], 2), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
