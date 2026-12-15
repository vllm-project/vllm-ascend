# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Benchmark V4.1 image span assembly on one NPU with host role metadata.

Run from the repository root with the verified vLLM main revision installed:
python benchmarks/benchmark_dsv41_image_span.py
"""

import argparse
import json
import math
import statistics
import time
from types import SimpleNamespace

import torch
import torch_npu
from torch import nn
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    image_token_types,
)

from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM


class Baseline(AscendDeepseekV41ForCausalLM):
    def _build_image_span(self, image_embeds, types):
        types = types.to(image_embeds.device)
        span = image_embeds.new_empty(types.numel(), image_embeds.shape[-1])
        dtype = image_embeds.dtype
        span[types == IMAGE_START] = self.image_start.to(dtype)
        span[types == IMAGE_END] = self.image_end.to(dtype)
        span[types == IMAGE_NEW_LINE] = self.image_newline.to(dtype)
        span[types == IMAGE] = image_embeds
        return span


def make_wrapper(cls, delimiters, rows):
    wrapper = object.__new__(cls)
    nn.Module.__init__(wrapper)
    wrapper.config = SimpleNamespace(vision_downsample_ratio=3)
    wrapper.aligner = SimpleNamespace(downsample_ratio=3, w1=SimpleNamespace(weight=rows))
    wrapper.image_start, wrapper.image_newline, wrapper.image_end = delimiters
    wrapper._encode_image = lambda *_: rows
    wrapper.encoder_eager_forward = lambda _: rows
    return wrapper


def run_path(wrapper, path, rows, grids, types):
    if path == "eager":
        return wrapper._process_image_input(rows, grids * 3, grids, types)
    indices = list(range(grids.shape[0]))
    span_lens = [h * (w + 1) + 2 for h, w in grids.tolist()]
    result = {}
    wrapper.postprocess_encoder_output(
        {"default": rows},
        indices,
        span_lens,
        result,
        batch_mm_kwargs={"vit_grid": grids * 3, "llm_grid": grids, "types": types},
    )
    return tuple(result[i] for i in indices)


def stats(samples):
    return {
        "mean_us": statistics.mean(samples),
        "median_us": statistics.median(samples),
        "p95_us": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
        "samples_us": samples,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=60)
    args = parser.parse_args()
    torch.manual_seed(551)
    hidden_size = 5120
    delimiters = tuple(nn.Parameter(torch.randn(hidden_size, device="npu")) for _ in range(3))
    records = []
    cases = (((1, 1),), ((11, 15),), ((40, 38),), ((3, 5), (11, 15), (7, 11)))
    for dtype in (torch.bfloat16, torch.float16):
        for grids in cases:
            grid_tensor = torch.tensor(grids)
            types = torch.cat([image_token_types(*grid) for grid in grids])
            rows = torch.randn(sum(h * w for h, w in grids), hidden_size, dtype=dtype, device="npu")
            wrappers = {
                "baseline": make_wrapper(Baseline, delimiters, rows),
                "candidate": make_wrapper(AscendDeepseekV41ForCausalLM, delimiters, rows),
            }
            for path in ("eager", "graph_postprocess"):
                expected = run_path(wrappers["baseline"], path, rows, grid_tensor, types)
                actual = run_path(wrappers["candidate"], path, rows, grid_tensor, types)
                assert all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))
                for wrapper in wrappers.values():
                    for _ in range(10):
                        run_path(wrapper, path, rows, grid_tensor, types)
                    torch.npu.synchronize()
                for round_idx in range(args.rounds):
                    samples = {name: [] for name in wrappers}
                    for pair in range(args.pairs):
                        order = ("baseline", "candidate") if (pair + round_idx) % 2 == 0 else ("candidate", "baseline")
                        for name in order:
                            start = time.perf_counter_ns()
                            run_path(wrappers[name], path, rows, grid_tensor, types)
                            torch.npu.synchronize()
                            samples[name].append((time.perf_counter_ns() - start) / 1000)
                    records.append(
                        {
                            "dtype": str(dtype),
                            "llm_grids": grids,
                            "path": path,
                            "round": round_idx + 1,
                            **{name: stats(values) for name, values in samples.items()},
                        }
                    )
    print(json.dumps({"torch": torch.__version__, "torch_npu": torch_npu.__version__, "cases": records}))


if __name__ == "__main__":
    main()
