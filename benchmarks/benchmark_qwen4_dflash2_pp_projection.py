# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
r"""Offline Qwen4 DFlash2 hc_mix PP payload accounting.

Pass the ordered layers, per-stage global slots from the raw relay and
actual padded row counts for each hop. The last stage owns the remaining
slots. Example (synthetic PP3 with cuts before layers 20 and 32):

python benchmarks/benchmark_qwen4_dflash2_pp_projection.py \
    --layers 19 23 27 31 35 --stage 0 --stage 1 2 3 --stage 4 \
    --widths 2048 2048 2048 2048 2048 --output 2048 --rows 1024 1024

Use an empty --stage for a stage with no taps. Only auxiliary bytes are
counted. This assumes BF16 inputs and an FP32 running sum. Append
--cpu-rows 17 to time a separate synthetic chunk. For loaded FC weights,
call compare(taps, stages, fc.weight.cpu(), bias) with CPU tensors after
verifying the FC is dense, unrotated and has no coupled input transform.
Timings include concatenation but exclude weight preparation and transport.
"""

import argparse
import json
import time
from itertools import accumulate

import torch
import torch.nn.functional as F


def _validate_slots(stages: list[list[int]], widths: list[int]) -> None:
    if not widths or min(widths) <= 0 or [i for stage in stages for i in stage] != list(range(len(widths))):
        raise ValueError("Expected contiguous global slots and positive widths")


def payload(layers: list[int], stages: list[list[int]], widths: list[int], output: int, rows: list[int]) -> list[dict]:
    """Use global capture slots so PP boundary placement stays with the model."""
    if not layers or layers != sorted(set(layers)) or layers[0] < 0:
        raise ValueError("Expected unique layers in capture order")
    if len(stages) != len(rows) + 1 or not rows or min(rows) < 0:
        raise ValueError("Expected a nonnegative padded row count per hop")
    if len(widths) != len(layers) or output <= 0:
        raise ValueError("Expected positive tap and projection widths")
    _validate_slots(stages, widths)

    hops = []
    end = 0
    for rank, count in enumerate(rows):
        end += len(stages[rank])
        hops.append(
            dict(
                sender=rank,
                rows=count,
                layers=layers[:end],
                raw_bytes=count * sum(widths[:end]) * 2,
                projected_bytes=count * output * 4 if end else 0,
            )
        )
    return hops


def split_fc(stages: list[list[int]], widths: list[int], weight: torch.Tensor) -> list[tuple[list[int], torch.Tensor]]:
    """Prepare dense, post-load BF16 weight slices outside the timed loop."""
    if weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] != sum(widths):
        raise ValueError("FC input columns must match the concatenated taps")
    if weight.dtype != torch.bfloat16 or weight.layout != torch.strided:
        raise ValueError("Expected a dense BF16 FC")
    _validate_slots(stages, widths)
    offsets = list(accumulate(widths, initial=0))
    return [(stage, weight[:, offsets[stage[0]] : offsets[stage[-1] + 1]].contiguous()) for stage in stages if stage]


def project(
    taps: list[torch.Tensor], parts: list[tuple[list[int], torch.Tensor]], bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Simulate empty-stage passthrough and a single final bias and cast."""
    total = None
    for slots, weight in parts:
        x = taps[slots[0]] if len(slots) == 1 else torch.cat([taps[i] for i in slots], dim=-1)
        partial = F.linear(x.to(weight.dtype), weight).float()
        total = partial if total is None else total + partial
    if total is None:
        raise ValueError("Expected at least one tap")
    if bias is not None:
        if bias.shape != (total.shape[-1],):
            raise ValueError("Expected one bias per output feature")
        total = total + bias.float()
    return total.bfloat16()


@torch.inference_mode()
def compare(
    taps: list[torch.Tensor],
    stages: list[list[int]],
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    repeats: int = 3,
) -> dict:
    """Compare one CPU chunk. Call with unrotated loaded FC tensors or synthetic data."""
    if (
        not taps
        or repeats < 1
        or any(
            x.ndim != 2 or x.shape[0] != taps[0].shape[0] or x.dtype != torch.bfloat16 or x.device.type != "cpu"
            for x in taps
        )
        or not taps[0].shape[0]
    ):
        raise ValueError("Expected nonempty BF16 CPU taps with matching rows and positive repeats")
    if weight.device.type != "cpu" or (bias is not None and (bias.device.type != "cpu" or bias.dtype != weight.dtype)):
        raise ValueError("Expected CPU FC parameters with matching dtype")
    parts = split_fc(stages, [x.shape[1] for x in taps], weight)
    fp_weight = weight.float()
    fp_bias = None if bias is None else bias.float()

    def reference():
        return F.linear(torch.cat(taps, dim=-1).float(), fp_weight, fp_bias)

    def raw():
        return F.linear(torch.cat(taps, dim=-1), weight, bias)

    def projected():
        return project(taps, parts, bias)

    paths = {"fp32": reference, "raw": raw, "projected": projected}
    outputs = {key: fn().float() for key, fn in paths.items()}
    timings: dict[str, list[float]] = {key: [] for key in paths}
    for i in range(repeats):
        for key in reversed(paths) if i % 2 else iter(paths):
            start = time.perf_counter()
            paths[key]()
            timings[key].append((time.perf_counter() - start) * 1000)

    return {
        "cpu_ms": timings,
        "max_abs_vs_fp32": {key: (y - outputs["fp32"]).abs().max().item() for key, y in outputs.items()},
        "max_abs_vs_raw": (outputs["projected"] - outputs["raw"]).abs().max().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--stage", type=int, nargs="*", action="append", required=True)
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=int, required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--cpu-rows", type=int, help="Also compare a synthetic CPU chunk of this many rows")
    args = parser.parse_args()
    hops = payload(args.layers, args.stage, args.widths, args.output, args.rows)
    saved = sum(hop["raw_bytes"] - hop["projected_bytes"] for hop in hops)
    result = {
        "layers": args.layers,
        "stage_slots": args.stage,
        "widths": args.widths,
        "output": args.output,
        "hops": hops,
        "saved_bytes": saved,
    }
    if args.cpu_rows is not None:
        if args.cpu_rows < 1:
            parser.error("--cpu-rows must be positive")
        rng = torch.Generator().manual_seed(0)
        taps = [torch.randn(args.cpu_rows, width, generator=rng).bfloat16() for width in args.widths]
        weight = torch.randn(args.output, sum(args.widths), generator=rng) / sum(args.widths) ** 0.5
        result["synthetic"] = {"rows": args.cpu_rows, "seed": 0, **compare(taps, args.stage, weight.bfloat16())}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
