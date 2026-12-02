#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
import math

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT,
    FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT,
    SparseKVOffloadManager,
)
from vllm_ascend.utils import enable_custom_op

enable_custom_op()


def _reference_row_attention(
    query_nope: torch.Tensor,
    query_rope: torch.Tensor,
    full_kv: torch.Tensor,
    full_rope: torch.Tensor,
    token_ids: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    flat_kv = full_kv.reshape(-1, full_kv.shape[-1])
    flat_rope = full_rope.reshape(-1, full_rope.shape[-1])
    idx = token_ids.to(torch.int64)
    selected_kv = flat_kv[idx]
    selected_rope = flat_rope[idx]
    q = torch.cat([query_nope, query_rope], dim=-1).float()
    k = torch.cat([selected_kv, selected_rope], dim=-1).float()
    weights = torch.softmax(torch.matmul(q, k.transpose(0, 1)) * scale, dim=-1)
    return torch.matmul(weights, selected_kv.float()).to(query_nope.dtype)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="The FSA device planner requires A3")
def test_single_slot_plan_rewrites_current_and_historical_tokens():
    device = torch.device("npu:0")
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.topk = manager.topk_buffer_size = 1
    manager.max_num_topk_rows = 3
    manager.max_model_len = 8
    manager.tp_size = 1
    manager.tp_rank = 0
    manager.fsa_plan_ipc = None
    manager._fsa_plan_ipc_bytes = 0
    manager._fused_device_plan_library = manager._load_fused_device_planner()
    manager._init_fused_device_planner(device)
    manager.fused_plan_metadata_npu = torch.empty(4, dtype=torch.int32, device=device)

    ids = torch.tensor([10, 20], dtype=torch.int64, device=device)
    last_ids, _, _ = manager._get_fused_device_planner_layer_state(0, False)
    last_ids[:2].copy_(ids.flip(0))
    payload = manager.fused_device_planner_payload
    membership = torch.empty((3, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT), dtype=torch.int16, device=device)
    offset = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - 1

    for tokens, lengths, expected_codes in (([3, 2], [4, 6], [1, 0]), ([-1, 4], [0, 5], [0, 1])):
        topk = torch.tensor(tokens, dtype=torch.int32, device=device).view(2, 1)
        visible = torch.tensor(lengths, dtype=torch.int32, device=device)
        poison = -12345
        membership.fill_(poison)
        payload.fill_(poison)
        manager.fused_plan_metadata_npu.fill_(poison)
        manager._submit_fused_device_plan(0, 2, (ids, topk, visible, visible), membership, capturing=False)

        # The current token is injected into physical slot 0 of each row.
        # A historical token uses the host pool. The last row is inactive.
        expected_payload = torch.full_like(payload, poison, device="cpu")
        expected_membership = torch.full_like(membership, poison, device="cpu")
        for row, (physical, code) in enumerate(zip((1, 0), expected_codes)):
            expected_payload[row].zero_()
            packet = [code, -1, 0x5A45, 1, offset, physical, 0x5A44, 1, 0x5A56] + [-1] * 8
            wire = torch.tensor(packet, dtype=torch.int16)
            expected_payload[row].view(torch.int16)[: len(packet)] = wire
            expected_payload[row, -8] = physical
            expected_membership[row, offset:] = wire
        torch.testing.assert_close(payload.cpu(), expected_payload)
        torch.testing.assert_close(membership.cpu(), expected_membership)
        assert manager.fused_plan_metadata_npu.cpu().tolist() == [0, 1, 0, poison]


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="The FSA device planner requires A3")
@torch.inference_mode()
def test_full_capacity_cold_row_current_token_last_miss_parity_and_attention():
    device = torch.device("npu:0")
    topk = 2048
    capacity = topk
    rows = 1
    max_model_len = 4096
    visible_len = max_model_len
    stable_len = visible_len - 1
    block_size = 128
    kv_dim = 512
    rope_dim = 64
    q_heads = 4
    scale = 1.0 / math.sqrt(kv_dim + rope_dim)

    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.topk = topk
    manager.topk_buffer_size = capacity
    manager.max_num_topk_rows = rows
    manager.max_model_len = max_model_len
    manager.tp_size = 1
    manager.tp_rank = 0
    manager.use_fused_overlap = True
    manager.fused_plan_multitoken_capture = False
    manager.fsa_plan_ipc = None
    manager._fsa_plan_ipc_bytes = 0
    manager._fused_device_plan_library = manager._load_fused_device_planner()
    manager._init_fused_device_planner(device)
    manager.fused_plan_metadata_npu = torch.empty(1 + rows, dtype=torch.int32, device=device)
    manager.fused_plan_status_npu = manager.fused_plan_metadata_npu[:1]
    manager.fused_plan_current_linear_slots_npu = manager.fused_plan_metadata_npu[1:]
    manager.layer_name_to_offload_id = {"layer0": 0}
    manager.fused_overlap_plan_owner_layer_id = 0

    ids = torch.tensor([101], dtype=torch.int64, device=device)
    stable = torch.tensor([stable_len], dtype=torch.int32, device=device)
    visible = torch.tensor([visible_len], dtype=torch.int32, device=device)
    # Cold row with K == C == 2048 distinct tokens and current token last.
    topk_cpu = torch.cat(
        [torch.arange(topk - 1, dtype=torch.int32), torch.tensor([visible_len - 1], dtype=torch.int32)]
    ).view(rows, topk)
    topk_npu = topk_cpu.to(device)
    membership = torch.full((rows, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT), -1, dtype=torch.int16, device=device)
    manager._submit_fused_device_plan(0, rows, (ids, topk_npu, stable, visible), membership, capturing=False)
    torch.npu.synchronize()

    # Parity check against the CPU reference planner on identical inputs.
    plan_start = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - topk
    cpu_membership = torch.full((rows, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT), -1, dtype=torch.int16)
    cpu_plan_storage = cpu_membership[:, plan_start : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + 8]
    last_req_ids = torch.full((rows,), -1, dtype=torch.int64)
    slot_to_token = torch.full((rows, capacity), -1, dtype=torch.int32)
    lru_slots = torch.arange(capacity, dtype=torch.int32).view(1, -1).repeat(rows, 1).contiguous()
    current_slots = torch.empty((rows, topk), dtype=torch.int32)
    miss_count = torch.empty((rows,), dtype=torch.int32)
    miss_tokens = torch.empty((rows, topk), dtype=torch.int32)
    miss_slots = torch.empty((rows, topk), dtype=torch.int32)
    token_mark = torch.zeros((1, max_model_len), dtype=torch.int32)
    token_pos = torch.full((1, max_model_len), -1, dtype=torch.int32)
    slot_ws = torch.empty((1, capacity * 3), dtype=torch.int32)
    miss_pos_ws = torch.empty((1, topk), dtype=torch.int32)
    epochs = torch.zeros((1,), dtype=torch.int32)
    phys_ws = torch.empty((rows * 3,), dtype=torch.int32)
    ids_cpu = ids.cpu()
    stable_cpu = stable.cpu()
    visible_cpu = visible.cpu()
    torch.ops._C_ascend.sparse_kv_lru_resident_compact_with_plan_stable_rows(
        ids_cpu.data_ptr(),
        last_req_ids.data_ptr(),
        topk_cpu.data_ptr(),
        stable_cpu.data_ptr(),
        slot_to_token.data_ptr(),
        lru_slots.data_ptr(),
        current_slots.data_ptr(),
        miss_count.data_ptr(),
        miss_tokens.data_ptr(),
        miss_slots.data_ptr(),
        token_mark.data_ptr(),
        token_pos.data_ptr(),
        slot_ws.data_ptr(),
        miss_pos_ws.data_ptr(),
        epochs.data_ptr(),
        phys_ws.data_ptr(),
        rows,
        cpu_plan_storage.data_ptr(),
        cpu_membership.stride(0),
        rows,
        topk,
        capacity,
        max_model_len,
        1,
        1,
        visible_cpu.data_ptr(),
    )
    dev_plan = membership.cpu()[0, plan_start:FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT]
    cpu_plan = cpu_plan_storage[0, :topk]
    torch.testing.assert_close(dev_plan, cpu_plan, rtol=0, atol=0)
    assert int(dev_plan[-1]) == capacity
    assert int(manager.fused_plan_metadata_npu.cpu()[1]) == capacity - 1
    assert int(phys_ws[rows * 2]) == capacity - 1

    # Poison host KV at visible_len - 1 so only reading the reserved slot succeeds.
    torch.manual_seed(22793)
    num_full_blocks = visible_len // block_size
    num_sel_blocks = capacity // block_size
    query_nope = torch.randn(1, q_heads, kv_dim, dtype=torch.bfloat16)
    query_rope = torch.randn(1, q_heads, rope_dim, dtype=torch.bfloat16)
    full_kv_cpu = torch.randn(num_full_blocks, block_size, kv_dim, dtype=torch.bfloat16)
    full_rope_cpu = torch.randn(num_full_blocks, block_size, rope_dim, dtype=torch.bfloat16)
    ref_out = _reference_row_attention(query_nope[0], query_rope[0], full_kv_cpu, full_rope_cpu, topk_cpu[0], scale)

    cur_kv = full_kv_cpu[-1, -1].clone().view(1, kv_dim).to(device)
    cur_rope = full_rope_cpu[-1, -1].clone().view(1, rope_dim).to(device)
    full_kv = full_kv_cpu.to(device)
    full_rope = full_rope_cpu.to(device)
    full_kv[-1, -1].fill_(float("nan"))
    full_rope[-1, -1].fill_(float("nan"))

    selection_kv = torch.zeros(num_sel_blocks, block_size, kv_dim, dtype=torch.bfloat16, device=device)
    selection_rope = torch.zeros(num_sel_blocks, block_size, rope_dim, dtype=torch.bfloat16, device=device)
    manager.current_kv_by_layer = {0: (cur_kv, cur_rope)}
    manager.inject_current_kv_into_selection("layer0", 1, selection_kv, selection_rope, capturing=False)

    status_stride = ((topk + 1 + 7) // 8) * 8
    out = torch.ops._C_ascend.npu_fused_sparse_attention_overlap(
        query=torch.cat([query_nope, query_rope], dim=-1).contiguous().to(device),
        selection_k_rope=selection_rope,
        selection_kv_cache=selection_kv,
        selection_kv_block_table=torch.arange(num_sel_blocks, dtype=torch.int32, device=device).view(1, -1),
        selection_kv_block_status=torch.full((1, 1, status_stride), -1, dtype=torch.int32, device=device),
        selection_membership_map=membership,
        selection_topk_indices=topk_npu.view(1, 1, topk),
        full_k_rope=full_rope,
        full_kv_cache=full_kv,
        full_kv_block_table=torch.arange(num_full_blocks, dtype=torch.int32, device=device).view(1, -1),
        full_kv_actual_seq=visible,
        full_q_actual_seq=torch.tensor([1], dtype=torch.int32, device=device),
        scale_value=scale,
        sparse_block_size=1,
        selection_topk_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
    )
    torch.npu.synchronize()
    actual = out[0, :, :kv_dim].cpu()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, ref_out, rtol=1e-2, atol=1e-2)

    # Duplicate current-token occurrences (e.g. 2045 historical + 3 current tokens
    # on a cold row) must all route to the single injected slot (2046) and leave
    # the earlier duplicate slot (2045) empty (-1) in both device and CPU LRU state.
    dup_ids = torch.tensor([202], dtype=torch.int64, device=device)
    dup_topk_cpu = torch.cat(
        [torch.arange(topk - 3, dtype=torch.int32), torch.full((3,), visible_len - 1, dtype=torch.int32)]
    ).view(rows, topk)
    dup_topk_npu = dup_topk_cpu.to(device)
    manager._submit_fused_device_plan(0, rows, (dup_ids, dup_topk_npu, stable, visible), membership, capturing=False)
    torch.npu.synchronize()
    dup_ids_cpu = dup_ids.cpu()
    torch.ops._C_ascend.sparse_kv_lru_resident_compact_with_plan_stable_rows(
        dup_ids_cpu.data_ptr(),
        last_req_ids.data_ptr(),
        dup_topk_cpu.data_ptr(),
        stable_cpu.data_ptr(),
        slot_to_token.data_ptr(),
        lru_slots.data_ptr(),
        current_slots.data_ptr(),
        miss_count.data_ptr(),
        miss_tokens.data_ptr(),
        miss_slots.data_ptr(),
        token_mark.data_ptr(),
        token_pos.data_ptr(),
        slot_ws.data_ptr(),
        miss_pos_ws.data_ptr(),
        epochs.data_ptr(),
        phys_ws.data_ptr(),
        rows,
        cpu_plan_storage.data_ptr(),
        cpu_membership.stride(0),
        rows,
        topk,
        capacity,
        max_model_len,
        1,
        1,
        visible_cpu.data_ptr(),
    )
    dup_dev_plan = membership.cpu()[0, plan_start:FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT]
    dup_cpu_plan = cpu_plan_storage[0, :topk]
    torch.testing.assert_close(dup_dev_plan, dup_cpu_plan, rtol=0, atol=0)
    assert dup_dev_plan[-3:].tolist() == [capacity - 1, capacity - 1, capacity - 1]
    assert int(manager.fused_plan_metadata_npu.cpu()[1]) == capacity - 2
    assert int(phys_ws[rows * 2]) == capacity - 2
    assert int(slot_to_token[0, capacity - 3]) == -1
    assert int(slot_to_token[0, capacity - 2]) == visible_len - 1
    _, banks, state = manager._get_fused_device_planner_layer_state(0, capturing=False)
    active_bank = int(banks.cpu()[0])
    dev_tokens = state.cpu()[0, active_bank, 0, : capacity - 1]
    dev_slots = state.cpu()[0, active_bank, 1, : capacity - 1]
    dev_slot_to_token = torch.full((capacity - 1,), -1, dtype=torch.int32)
    dev_slot_to_token[dev_slots.to(torch.int64)] = dev_tokens
    assert int(dev_slot_to_token[capacity - 3]) == -1
    assert int(dev_slot_to_token[capacity - 2]) == visible_len - 1


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="The FSA device planner requires A3")
@torch.inference_mode()
def test_tp1_multitoken_full_graph_capture_orders_owner_writeback():
    device = torch.device("npu:0")
    topk = 128
    capacity = 256
    rows = 2
    max_model_len = 512
    block_size = 128
    kv_dim = 512
    rope_dim = 64
    q_heads = 4
    scale = 1.0 / math.sqrt(kv_dim + rope_dim)

    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.topk = topk
    manager.topk_buffer_size = capacity
    manager.max_num_topk_rows = rows
    manager.max_model_len = max_model_len
    manager.tp_size = 1
    manager.tp_rank = 0
    manager.use_fused_overlap = True
    manager.fused_plan_multitoken_capture = True
    manager.fsa_plan_ipc = None
    manager._fsa_plan_ipc_bytes = 0
    manager.current_kv_save_stream = torch.npu.Stream()
    manager.fused_plan_stream = torch.npu.Stream()
    manager._fused_device_plan_library = manager._load_fused_device_planner()
    manager._init_fused_device_planner(device)
    manager.fused_plan_metadata_npu = torch.empty(1 + rows, dtype=torch.int32, device=device)
    manager.fused_plan_status_npu = manager.fused_plan_metadata_npu[:1]
    manager.fused_plan_current_linear_slots_npu = manager.fused_plan_metadata_npu[1:]
    manager.layer_name_to_offload_id = {"layer0": 0}
    manager.fused_overlap_plan_owner_layer_id = 0
    last_ids, _, _ = manager._get_fused_device_planner_layer_state(0, capturing=False)

    torch.manual_seed(22794)
    num_full_blocks = max_model_len // block_size
    sel_blocks_per_row = capacity // block_size
    query_nope = torch.randn(rows, q_heads, kv_dim, dtype=torch.bfloat16)
    query_rope = torch.randn(rows, q_heads, rope_dim, dtype=torch.bfloat16)
    full_kv_cpu = torch.randn(num_full_blocks, block_size, kv_dim, dtype=torch.bfloat16)
    full_rope_cpu = torch.randn(num_full_blocks, block_size, rope_dim, dtype=torch.bfloat16)
    ref_token1 = _reference_row_attention(
        query_nope[1], query_rope[1], full_kv_cpu, full_rope_cpu, torch.arange(5, dtype=torch.int32), scale
    )

    ids = torch.tensor([101, 101], dtype=torch.int64, device=device)
    stable = torch.tensor([3, 3], dtype=torch.int32, device=device)
    visible = torch.tensor([4, 5], dtype=torch.int32, device=device)
    topk_npu = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    topk_npu[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    topk_npu[1, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)

    full_kv = full_kv_cpu.to(device)
    full_rope = full_rope_cpu.to(device)
    cur_kv = full_kv_cpu[0, 3:5].clone().to(device)
    cur_rope = full_rope_cpu[0, 3:5].clone().to(device)
    manager.current_kv_by_layer = {0: (cur_kv, cur_rope)}

    query_npu = torch.cat([query_nope, query_rope], dim=-1).contiguous().to(device)
    selection_kv = torch.zeros(rows * sel_blocks_per_row, block_size, kv_dim, dtype=torch.bfloat16, device=device)
    selection_rope = torch.zeros(rows * sel_blocks_per_row, block_size, rope_dim, dtype=torch.bfloat16, device=device)
    membership = torch.full((rows, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT), -1, dtype=torch.int16, device=device)
    sel_block_table = torch.arange(rows * sel_blocks_per_row, dtype=torch.int32, device=device).view(
        rows, sel_blocks_per_row
    )
    full_block_table = torch.arange(num_full_blocks, dtype=torch.int32, device=device).view(1, -1).expand(rows, -1)
    full_block_table = full_block_table.contiguous()
    status_stride = ((topk + 1 + 7) // 8) * 8
    sel_status = torch.full((rows, 1, status_stride), -1, dtype=torch.int32, device=device)
    q_actual_seq = torch.tensor([1, 2], dtype=torch.int32, device=device)
    spin_a = torch.randn(1024, 1024, dtype=torch.float32, device=device)
    spin_b = torch.randn(1024, 1024, dtype=torch.float32, device=device)
    captured_out = torch.empty((rows, q_heads, kv_dim), dtype=torch.bfloat16, device=device)

    def run_step(capturing: bool) -> None:
        if capturing:
            ready = torch.npu.current_stream().record_event()
            with torch.npu.stream(manager.current_kv_save_stream):
                manager.current_kv_save_stream.wait_event(ready)
                # Delay token-0 KV writeback so missing stream synchronization reads NaN.
                spin = spin_a
                for _ in range(4):
                    spin = torch.matmul(spin, spin_b)
                full_kv[0, 3].copy_(cur_kv[0])
                full_rope[0, 3].copy_(cur_rope[0])
        else:
            full_kv[0, 3].copy_(cur_kv[0])
            full_rope[0, 3].copy_(cur_rope[0])
        manager._submit_fused_device_plan(0, rows, (ids, topk_npu, stable, visible), membership, capturing=capturing)
        manager.inject_current_kv_into_selection(
            "layer0", rows, selection_kv, selection_rope, capturing=capturing, multi_token_decode=True
        )
        out = torch.ops._C_ascend.npu_fused_sparse_attention_overlap(
            query=query_npu,
            selection_k_rope=selection_rope,
            selection_kv_cache=selection_kv,
            selection_kv_block_table=sel_block_table,
            selection_kv_block_status=sel_status,
            selection_membership_map=membership,
            selection_topk_indices=topk_npu.view(rows, 1, topk),
            full_k_rope=full_rope,
            full_kv_cache=full_kv,
            full_kv_block_table=full_block_table,
            full_kv_actual_seq=visible,
            full_q_actual_seq=q_actual_seq,
            scale_value=scale,
            sparse_block_size=1,
            selection_topk_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
        )
        captured_out.copy_(out[..., :kv_dim])
        manager.wait_for_current_kv_writeback(capturing=capturing)

    run_step(capturing=False)
    torch.npu.synchronize()

    last_ids.fill_(-1)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run_step(capturing=True)

    # Reset resident state and poison token 3 before replay so token 1 must wait for writeback.
    last_ids.fill_(-1)
    full_kv[0, 3].fill_(float("nan"))
    full_rope[0, 3].fill_(float("nan"))
    torch.npu.synchronize()

    graph.replay()
    torch.npu.synchronize()
    actual_token1 = captured_out[1].cpu()
    assert torch.isfinite(actual_token1).all()
    torch.testing.assert_close(actual_token1, ref_token1, rtol=1e-2, atol=1e-2)
