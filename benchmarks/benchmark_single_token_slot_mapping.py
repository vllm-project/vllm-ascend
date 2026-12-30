# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare MRV2 slot mapping with and without direct single-token lookup on A2."""

import argparse
import json
import statistics
import time
from dataclasses import replace
from unittest.mock import patch

import torch
import torch_npu
from vllm.triton_utils import triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.worker.v2 import block_table


def make_case(requests, lengths, sizes):
    device = torch.device("npu")
    capacity = 4096
    widths = [triton.cdiv(capacity, size) for size in sizes]
    tables = block_table.AscendBlockTables(sizes, requests, capacity, widths, device)
    rows = torch.arange(requests - 1, -1, -1, dtype=torch.int32)
    offsets = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    positions = torch.cat([torch.arange(127, 127 + length) for length in lengths])
    expected = torch.full((len(sizes), capacity), -1, dtype=torch.int32)
    owners = rows.repeat_interleave(torch.tensor(lengths))
    for group, (size, width) in enumerate(zip(sizes, widths)):
        ids = torch.arange(1, requests * width + 1, dtype=torch.int32).view(requests, width)
        expected[group, : positions.numel()] = ids[owners, positions // size] * size + positions % size
    for row in range(requests):
        tables.append_block_ids(row, tuple(list(range(row * w + 1, (row + 1) * w + 1)) for w in widths), overwrite=True)
    tables.apply_staged_writes()
    args = (rows.to(device), offsets.to(device), positions.to(device), capacity)
    return tables, args, expected


def measure(tables, args, expected, profiles, pairs, repeats, graph_mode):
    graphs = []
    for profile in profiles:
        with patch.object(block_table, "get_current_hardware_profile", return_value=profile):
            for _ in range(10):
                output = tables.compute_slot_mappings(*args)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            if graph_mode:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for _ in range(repeats):
                        tables.compute_slot_mappings(*args)
                graph.replay()
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                graphs.append(graph)
    samples = [[], []]
    torch.npu.synchronize()
    for pair in range(pairs):
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            with patch.object(block_table, "get_current_hardware_profile", return_value=profiles[index]):
                start = time.perf_counter_ns()
                if graph_mode:
                    graphs[index].replay()
                else:
                    for _ in range(repeats):
                        tables.compute_slot_mappings(*args)
                torch.npu.synchronize()
                samples[index].append((time.perf_counter_ns() - start) / (1000 * repeats))
    torch.testing.assert_close(tables.slot_mappings.cpu(), expected, rtol=0, atol=0)
    return [
        dict(
            median_us=statistics.median(values),
            mean_us=statistics.mean(values),
            p95_us=sorted(values)[(95 * pairs - 1) // 100],
            samples_us=values,
        )
        for values in samples
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    options = parser.parse_args()
    torch.npu.set_device(0)
    profile = get_current_hardware_profile()
    capability = HardwareCapability.DIRECT_SINGLE_TOKEN_SLOT_MAPPING
    if not profile.supports(capability):
        raise RuntimeError("This benchmark requires direct single-token slot mapping support")
    profiles = (replace(profile, capabilities=profile.capabilities - {capability}), profile)
    cases = [([1] * n, [128]) for n in (1, 16, 64, 128, 256)]
    cases.extend(
        [
            ([1] * 64, [128, 4096, 32, 32, 2, 8]),
            ([1] * 63 + [1025], [128]),
            ([4] * 64, [128]),
            ([2048], [128]),
        ]
    )
    for round_id in range(1, options.rounds + 1):
        for lengths, sizes in cases:
            case = make_case(len(lengths), lengths, sizes)
            for graph_mode in (False, True):
                baseline, direct = measure(*case, profiles, options.pairs, options.repeats, graph_mode)
                print(
                    json.dumps(
                        dict(
                            round=round_id,
                            device=torch.npu.get_device_name(0),
                            torch=torch.__version__,
                            torch_npu=torch_npu.__version__,
                            triton=triton.__version__,
                            requests=len(lengths),
                            tokens=sum(lengths),
                            block_sizes=sizes,
                            graph=graph_mode,
                            repeats=options.repeats,
                            baseline=baseline,
                            direct=direct,
                            reduction_pct=100 * (1 - direct["median_us"] / baseline["median_us"]),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
