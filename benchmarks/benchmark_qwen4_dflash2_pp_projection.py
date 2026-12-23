# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Offline Qwen4 DFlash2 hc_mix PP payload accounting.

Pass the ordered layers, per-stage global slots from the raw relay and
actual padded row counts for each hop. The last stage owns the remaining
slots. Example (synthetic PP3 with cuts before layers 20 and 32):

python benchmarks/benchmark_qwen4_dflash2_pp_projection.py \
    --layers 19 23 27 31 35 --stage 0 --stage 1 2 3 --stage 4 \
    --widths 2048 2048 2048 2048 2048 --output 2048 --rows 1024 1024

Use an empty --stage for a stage with no taps. Only auxiliary bytes are
counted. This assumes BF16 inputs and an FP32 running sum.
"""

import argparse
import json


def payload(layers: list[int], stages: list[list[int]], widths: list[int], output: int, rows: list[int]) -> list[dict]:
    """Use global capture slots so PP boundary placement stays with the model."""
    if not layers or layers != sorted(set(layers)) or layers[0] < 0:
        raise ValueError("Expected unique layers in capture order")
    if len(stages) != len(rows) + 1 or not rows or min(rows) < 0:
        raise ValueError("Expected a nonnegative padded row count per hop")
    if len(widths) != len(layers) or min(widths) <= 0 or output <= 0:
        raise ValueError("Expected positive tap and projection widths")
    if [slot for stage in stages for slot in stage] != list(range(len(layers))):
        raise ValueError("Stages must partition global slots exactly once in order")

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--stage", type=int, nargs="*", action="append", required=True)
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=int, required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    hops = payload(args.layers, args.stage, args.widths, args.output, args.rows)
    saved = sum(hop["raw_bytes"] - hop["projected_bytes"] for hop in hops)
    print(json.dumps(dict(hops=hops, saved_bytes=saved), indent=2))


if __name__ == "__main__":
    main()
