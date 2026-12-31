# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu

from vllm_ascend.hisparse import cache_ops as avsg
from vllm_ascend.hisparse.worker import AVSGConnectorWorker


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("replay", [False, True], ids=["eager", "graph"])
def test_capture_reset_survives_small_then_large_batch(replay):
    if not hasattr(torch.ops.custom, "npu_avsg_match") and avsg.find_spec("custom_ops") is None:
        pytest.skip("requires the CANN AVSG decode extension")
    indexer = torch_npu.npu_quant_lightning_indexer
    sfa = torch_npu.npu_kv_quant_sparse_flash_attention
    match = avsg._load_avsg()
    assert torch_npu.npu_quant_lightning_indexer is indexer
    assert torch_npu.npu_kv_quant_sparse_flash_attention is sfa

    size, page, pages, width = 8, 128, 64, 2048
    states = torch.arange(size, dtype=torch.int32, device="npu")
    source = torch.arange(size * pages, dtype=torch.int32, device="npu").view(size, pages) + 1
    hot = source + size * pages
    hot[7, 0] = 0  # Page 0 remains valid when this request moves to the first batch row.
    worker = object.__new__(AVSGConnectorWorker)
    worker.request_state_indices = states
    worker.status = states.new_full((2, size, 2 * page * pages), -1)
    group = NS(status=worker.status[1], match=match)
    ops = avsg.AVSGOps(None, group, attention_block_stride=536)
    topk = states.new_full((size, width), -1)
    topk[:, 0] = 0
    resident = torch.zeros_like(source)
    selected = torch.empty_like(topk)
    lengths = torch.full_like(states, 15)
    ends = states + 1

    def step(n):
        ops.decode_lengths = lengths[:n], ends[:n], n
        ops._resolve(
            group,
            dict(
                source_block_size=page,
                resident_block_size=page,
                valid_counts=None,
                global_indices=topk[:n],
                attention_indices=selected[:n],
                request_state_indices=states,
                source_block_table=source,
                hot_block_table=hot,
                resident_block_table=resident,
                num_valid_rows=ends[n - 1 : n],
            ),
        )
        return group.step[2].flatten()

    graphs = {}
    counts = {}
    if replay:
        step(size)
        for n in (size, 2):
            graphs[n] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[n]):
                counts[n] = step(n)
        worker.reset_hot_state()

    observed = []
    for n, length in ((8, 16), (2, 17), (8, 18)):
        if length == 17:
            worker.reset_hot_state()
        lengths.fill_(length)
        if replay:
            graphs[n].replay()
            misses = counts[n]
        else:
            misses = step(n)
        observed.append(misses.tolist())
        assert torch.equal(selected[:n, 0], hot[:n, 0] * 536)
        assert (selected[:n, 1:] == -1).all()
    assert observed == [[1] * 8, [1] * 2, [0, 0] + [1] * 6]

    # Keep request 0 and its old pages intact. Each of the next four rows
    # independently changes a different part of the binding.
    lengths.add_(1)
    source[1, 0] += 100
    hot[2, 0] += 900
    worker.reset_admissions(
        NS(scheduled_new_reqs=[NS(req_id=str(i)) for i in (1, 2, 3)]), [str(i) for i in range(size)]
    )
    states[4] = -1
    source[5, -1] += 1  # Extending an unused suffix cannot invalidate a hit.
    if replay:
        graphs[size].replay()
        misses = counts[size]
    else:
        misses = step(size)
    assert misses.tolist() == [0, 1, 1, 1, 0, 0, 0, 0]
    assert (selected[4] == -1).all()
    states[4] = 4
    worker.reset_hot_state(states[4:5])
    lengths.add_(1)
    if replay:
        graphs[size].replay()
        misses = counts[size]
    else:
        misses = step(size)
    assert misses.tolist() == [0, 0, 0, 0, 1, 0, 0, 0]

    # Batch compaction retains the two high-numbered states and their Hot data.
    states[:2].copy_(states.new_tensor([7, 5]))
    source[:2].copy_(source[[7, 5]])
    hot[:2].copy_(hot[[7, 5]])
    lengths.add_(1)
    if replay:
        graphs[2].replay()
        misses = counts[2]
    else:
        misses = step(2)
    assert misses.tolist() == [0, 0]
    assert torch.equal(selected[:2, 0], hot[:2, 0] * 536)
