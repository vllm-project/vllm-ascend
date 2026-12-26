# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.spec_decode.tree.commit import TreeCommitCoordinator
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance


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
    prev_path = torch.full((1, 16), -99, dtype=torch.int32, device=device)
    prev_sampled = torch.zeros(1, dtype=torch.int32, device=device)
    model_state = SimpleNamespace(
        num_accepted_tokens_gpu=torch.zeros_like(prev_sampled),
        _tree_buffers=lambda _: (prev_path, prev_sampled),
    )
    runner = SimpleNamespace(
        num_speculative_steps=draft_depth,
        max_model_len=page_count * block_size,
        kernel_block_sizes=[kernel_block_size],
        compilation_config=SimpleNamespace(
            static_forward_context={"attention": SimpleNamespace(kv_cache=(keys, values))},
        ),
        req_states=SimpleNamespace(
            num_computed_tokens=SimpleNamespace(gpu=torch.tensor([prefix], dtype=torch.int32, device=device)),
        ),
        speculator=SimpleNamespace(draft_attn_layer_names=()),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["attention"], kv_cache_spec=SimpleNamespace())],
        ),
        block_tables=SimpleNamespace(block_tables=[SimpleNamespace(gpu=block_table)], block_sizes=[block_size]),
        cudagraph_manager=SimpleNamespace(hidden_states=graph_rows, aux_hidden_states=[graph_aux]),
    )
    batch = SimpleNamespace(
        tree_target_graph_desc=SimpleNamespace(cg_mode=graph_mode),
        query_start_loc=torch.tensor([0, slots], dtype=torch.int32, device=device),
        num_tokens=slots,
        positions=positions,
    )
    sampled = len(accepted_nodes) + 1
    committer = TreeCommitCoordinator(runner, model_state)
    committer.commit(
        torch.zeros(1, dtype=torch.int32, device=device),
        TreeAcceptance(
            path_node_ids=torch.tensor([path], dtype=torch.int64, device=device),
            num_sampled=torch.tensor([sampled], dtype=torch.int32, device=device),
            last_accepted_node_id=torch.tensor([accepted_nodes[-1]], dtype=torch.int64, device=device),
            active=torch.ones(1, dtype=torch.bool, device=device),
        ),
        num_rejected=torch.tensor([slots - sampled], dtype=torch.int32, device=device),
        input_batch=batch,
        hidden_states=None if full else query_rows,
        aux_hidden_states=None if full else [aux_rows],
    )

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
    assert model_state.num_accepted_tokens_gpu.cpu().tolist() == [accepted_nodes[-1] + 1]
    assert prev_sampled.cpu().tolist() == [sampled]
    assert prev_path.cpu().tolist() == [path + [-99]]
