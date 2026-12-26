# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.spec_decode.tree.commit import AscendKeyValueCommit, AscendMambaCommit


@pytest.mark.parametrize(
    ("budget", "kernel_block_size", "graph_mode"),
    [
        (3, 8, CUDAGraphMode.FULL),
        (16, 8, CUDAGraphMode.FULL),
        (32, 4, CUDAGraphMode.FULL),
        (128, 8, CUDAGraphMode.FULL),
        (7, 8, CUDAGraphMode.NONE),
        (16, 4, CUDAGraphMode.PIECEWISE),
    ],
)
def test_accepted_path_moves_match_snapshot_reference(budget, kernel_block_size, graph_mode):
    """Compare overlapping KV and query moves with immutable host snapshots."""
    device = "npu"
    full = graph_mode == CUDAGraphMode.FULL
    slots, prefix, block_size, draft_depth = budget + 1, 7, 8, 15
    # Logical positions 8 and 9 are destinations. Node 2 is initially at
    # position 9, so the copy must preserve the original source payloads.
    # Leave a rejected trailing node in both non-FULL cases.
    accepted_nodes = [2, budget if full else budget - 1]
    path = accepted_nodes + [-1] * (draft_depth - len(accepted_nodes))
    page_count = (prefix + slots + block_size - 1) // block_size
    block_ids = list(range(page_count, 0, -1))
    head_dim = 128
    rows = torch.arange((page_count + 1) * block_size, dtype=torch.float32)
    key_snapshot = rows[:, None].expand(-1, head_dim).reshape(-1, kernel_block_size, 1, head_dim)
    value_snapshot = -key_snapshot
    keys, values = key_snapshot.contiguous().npu(), value_snapshot.contiguous().npu()
    query_snapshot = torch.arange(slots, dtype=torch.float32)[:, None].repeat(1, head_dim)
    aux_snapshot = -query_snapshot - 1
    graph_rows, graph_aux = query_snapshot.npu(), aux_snapshot.npu()
    # Keep graph buffers present even when this step owns its own outputs.
    query_rows = graph_rows if full else graph_rows.clone()
    aux_rows = graph_aux if full else graph_aux.clone()
    positions_snapshot = 100 + 3 * torch.arange(slots, dtype=torch.int64)
    positions = positions_snapshot.npu()
    block_table = torch.tensor([block_ids], dtype=torch.int32, device=device)
    mamba = AscendMambaCommit(torch.zeros(1, dtype=torch.int32, device=device), 16)
    mamba.prev_path.fill_(-99)
    committer = AscendKeyValueCommit(
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["attention"], kv_cache_spec=SimpleNamespace())]),
        SimpleNamespace(block_tables=[SimpleNamespace(gpu=block_table)], block_sizes=[block_size]),
        [kernel_block_size],
        {"attention": SimpleNamespace(kv_cache=(keys, values))},
        set(),
        torch.tensor([prefix], dtype=torch.int32, device=device),
        page_count * block_size,
    )
    batch = SimpleNamespace(
        idx_mapping=torch.zeros(1, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, slots], dtype=torch.int32, device=device),
        cu_num_logits=torch.tensor([0, slots], dtype=torch.int32, device=device),
        num_tokens=slots,
        positions=positions,
        spec_tree_path=torch.tensor([path], dtype=torch.int64, device=device),
        spec_tree_hidden_states=(query_rows, aux_rows),
    )
    sampled = len(accepted_nodes) + 1
    committer.commit(batch, torch.tensor([sampled], dtype=torch.int32, device=device), graph_mode, mamba)

    def physical_slot(position):
        page, offset = divmod(position, block_size)
        return divmod(block_ids[page] * block_size + offset, kernel_block_size)

    expected_keys, expected_values = key_snapshot.clone(), value_snapshot.clone()
    expected_queries, expected_aux = query_snapshot.clone(), aux_snapshot.clone()
    expected_positions = positions_snapshot.clone()
    for destination, node in enumerate(accepted_nodes, start=1):
        src = physical_slot(prefix + node)
        dst = physical_slot(prefix + destination)
        expected_keys[dst] = key_snapshot[src]
        expected_values[dst] = value_snapshot[src]
        expected_queries[destination] = query_snapshot[node]
        expected_aux[destination] = aux_snapshot[node]
        expected_positions[destination] = positions_snapshot[0] + destination

    for actual, expected in (
        (keys, expected_keys),
        (values, expected_values),
        (query_rows, expected_queries),
        (aux_rows, expected_aux),
        (positions, expected_positions),
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if not full:
        torch.testing.assert_close(graph_rows.cpu(), query_snapshot, rtol=0, atol=0)
        torch.testing.assert_close(graph_aux.cpu(), aux_snapshot, rtol=0, atol=0)
    assert mamba.cursor.cpu().tolist() == [accepted_nodes[-1] + 1]
    assert mamba.prev_sampled.cpu().tolist() == [sampled]
    assert mamba.prev_path.cpu().tolist() == [path + [-99]]
