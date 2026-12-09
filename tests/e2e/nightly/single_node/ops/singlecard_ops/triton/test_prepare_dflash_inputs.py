# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import prepare_dflash_inputs

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import prepare_dflash_inputs_triton
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.dflash import speculator as dflash_worker

ACCURACY_CASES = [
    {
        "name": "business_b8_t1626",
        "req_lens": [192, 197, 201, 205, 209, 211, 215, 196],
        "position_starts": [0, 256, 512, 768, 1024, 1280, 1536, 1792],
        "idx_mapping": [7, 1, 12, 3, 20, 5, 31, 9],
        "max_num_reqs": 64,
        "max_num_tokens": 8192,
        "max_model_len": 8192,
        "block_size": 128,
        "num_query_per_req": 9,
        "num_speculative_steps": 8,
        "parallel_drafting_token_id": 151669,
    },
    {
        "name": "business_b64_t576",
        "req_lens": [9] * 64,
        "position_starts": [i * 64 for i in range(64)],
        "idx_mapping": list(range(64)),
        "max_num_reqs": 64,
        "max_num_tokens": 8192,
        "max_model_len": 8192,
        "block_size": 128,
        "num_query_per_req": 9,
        "num_speculative_steps": 8,
        "parallel_drafting_token_id": 151669,
    },
    {
        # Regression for the Triton-Ascend 1-element-vector lowering issue.
        "name": "min_context_compile_boundary",
        "req_lens": [1],
        "position_starts": [10],
        "idx_mapping": [1],
        "max_num_reqs": 4,
        "max_num_tokens": 16,
        "max_model_len": 64,
        "block_size": 4,
        "num_query_per_req": 3,
        "num_speculative_steps": 2,
        "parallel_drafting_token_id": 123,
    },
    {
        # One valid context token remains after rejecting the speculative suffix.
        "name": "context_equals_spec_steps_plus_one_rejected",
        "req_lens": [5],
        "position_starts": [7],
        "idx_mapping": [1],
        "num_rejected": [4],
        "max_num_reqs": 2,
        "max_num_tokens": 12,
        "max_model_len": 64,
        "block_size": 4,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 234,
    },
    {
        # The second request retains only its first context token after
        # rejecting the speculative suffix, independently of the first request.
        "name": "one_valid_context_after_another_request",
        "req_lens": [2, 5],
        "position_starts": [0, 7],
        "idx_mapping": [0, 1],
        "num_sampled": [1, 1],
        "num_rejected": [0, 4],
        "max_num_reqs": 4,
        "max_num_tokens": 16,
        "max_model_len": 64,
        "block_size": 4,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 235,
    },
    {
        "name": "ragged_nondefault_block",
        "req_lens": [3, 17, 29, 61],
        "position_starts": [0, 64, 160, 320],
        "idx_mapping": [6, 1, 7, 3],
        "max_num_reqs": 8,
        "max_num_tokens": 512,
        "max_model_len": 1024,
        "block_size": 16,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 321,
    },
    {
        "name": "mixed_prefill_rejected",
        "req_lens": [6, 9, 12, 15],
        "position_starts": [0, 32, 64, 96],
        "idx_mapping": [3, 0, 7, 2],
        "num_sampled": [1, 0, 1, 0],
        "num_rejected": [0, 0, 2, 0],
        "max_num_reqs": 8,
        "max_num_tokens": 128,
        "max_model_len": 256,
        "block_size": 8,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 456,
    },
    {
        "name": "null_block_mapping",
        "req_lens": [2],
        "position_starts": [0],
        "idx_mapping": [0],
        "null_blocks": [(0, 0)],
        "max_num_reqs": 2,
        "max_num_tokens": 8,
        "max_model_len": 64,
        "block_size": 4,
        "num_query_per_req": 3,
        "num_speculative_steps": 2,
        "parallel_drafting_token_id": 777,
    },
    {
        # A 256-token manager block can back two 128-token attention blocks.
        # Context and query slots cover the null block and the next valid block.
        "name": "null_manager_block_spans_two_kernel_blocks",
        "req_lens": [255],
        "position_starts": [0],
        "idx_mapping": [0],
        "null_blocks": [(0, 0)],
        "max_num_reqs": 2,
        "max_num_tokens": 512,
        "max_model_len": 512,
        "block_size": 256,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 778,
    },
    {
        "name": "dcp_rank0_interleave1_null_block",
        "req_lens": [17, 9],
        "position_starts": [6, 30],
        "idx_mapping": [2, 0],
        "null_blocks": [(0, 1)],
        "max_num_reqs": 4,
        "max_num_tokens": 48,
        "max_model_len": 128,
        "block_size": 8,
        "cp_rank": 0,
        "cp_size": 2,
        "cp_interleave": 1,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 778,
    },
    {
        "name": "dcp_rank1_interleave1",
        "req_lens": [17, 9],
        "position_starts": [6, 30],
        "idx_mapping": [2, 0],
        "max_num_reqs": 4,
        "max_num_tokens": 48,
        "max_model_len": 128,
        "block_size": 8,
        "cp_rank": 1,
        "cp_size": 2,
        "cp_interleave": 1,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 779,
    },
    {
        "name": "dcp_rank1_interleave4",
        "req_lens": [18],
        "position_starts": [10],
        "idx_mapping": [1],
        "max_num_reqs": 4,
        "max_num_tokens": 32,
        "max_model_len": 128,
        "block_size": 8,
        "cp_rank": 1,
        "cp_size": 2,
        "cp_interleave": 4,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 780,
    },
    {
        "name": "dcp_rank2_interleave2_cross_block",
        "req_lens": [33],
        "position_starts": [14],
        "idx_mapping": [1],
        "max_num_reqs": 4,
        "max_num_tokens": 64,
        "max_model_len": 128,
        "block_size": 8,
        "cp_rank": 2,
        "cp_size": 4,
        "cp_interleave": 2,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 781,
    },
    {
        # Manager blocks are 384 tokens for both ownership and table lookup.
        # Position 2048 belongs to rank 5, not rank 0.
        "name": "dcp_manager384_rank5",
        "req_lens": [8],
        "position_starts": [2045],
        "idx_mapping": [0],
        "max_num_reqs": 2,
        "max_num_tokens": 32,
        "max_model_len": 8192,
        "block_size": 384,
        "cp_rank": 5,
        "cp_size": 16,
        "cp_interleave": 384,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 782,
    },
    {
        # Crosses both QUERY_BLOCK_SIZE=16 and SAMPLE_BLOCK_SIZE=16.
        "name": "query_sample_tile_boundary",
        "req_lens": [2] * 32,
        "position_starts": [i * 32 for i in range(32)],
        "idx_mapping": list(reversed(range(32))),
        "max_num_reqs": 32,
        "max_num_tokens": 1024,
        "max_model_len": 2048,
        "block_size": 16,
        "num_query_per_req": 18,
        "num_speculative_steps": 17,
        "parallel_drafting_token_id": 789,
    },
    {
        "name": "query_position_clamp",
        # Queries 62 and 63 keep their slots. The three rows past 63 must skip KV writes.
        "req_lens": [2],
        "position_starts": [60],
        "idx_mapping": [1],
        "max_num_reqs": 2,
        "max_num_tokens": 8,
        "max_model_len": 64,
        "block_size": 4,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 654,
    },
    {
        # No seq/sample/query-slot padding except the terminal query_start_loc entry.
        "name": "full_capacity_no_padding",
        "req_lens": [3, 4, 5, 6],
        "position_starts": [0, 8, 16, 24],
        "idx_mapping": [3, 2, 1, 0],
        "max_num_reqs": 4,
        "max_num_tokens": 20,
        "max_model_len": 128,
        "block_size": 8,
        "num_query_per_req": 5,
        "num_speculative_steps": 4,
        "parallel_drafting_token_id": 987,
    },
]


def _build_query_start_loc(req_lens):
    values = [0]
    for length in req_lens:
        values.append(values[-1] + length)
    return values


def _build_positions(req_lens, position_starts):
    values: list[int] = []
    for length, start in zip(req_lens, position_starts):
        values.extend(range(start, start + length))
    return values


def _local_slot(position, block_table_row, block_size, block_stride, cp_rank, cp_size, cp_interleave):
    if cp_size == 1:
        local_position = position
    else:
        virtual_block_size = block_size * cp_size
        virtual_block_idx, virtual_offset = divmod(position, virtual_block_size)
        if (virtual_offset // cp_interleave) % cp_size != cp_rank:
            return PAD_SLOT_ID
        local_offset = (virtual_offset // (cp_interleave * cp_size)) * cp_interleave + virtual_offset % cp_interleave
        local_position = virtual_block_idx * block_size + local_offset

    block_idx = min(local_position // block_size, len(block_table_row) - 1)
    kernel_block = block_table_row[block_idx]
    if kernel_block == 0:
        return PAD_SLOT_ID
    return kernel_block * block_stride + local_position % block_size


def _allocate_outputs(max_num_reqs, max_num_tokens, num_speculative_steps, device):
    input_buffers = SimpleNamespace(
        input_ids=torch.full((max_num_tokens,), -12345, dtype=torch.int32, device=device),
        positions=torch.full((max_num_tokens,), -12345, dtype=torch.int64, device=device),
        query_start_loc=torch.full((max_num_reqs + 1,), -12345, dtype=torch.int32, device=device),
        seq_lens=torch.full((max_num_reqs,), -12345, dtype=torch.int32, device=device),
        # Graph capture leaves the buffer all True; the kernel must rewrite it.
        is_padding=torch.ones((max_num_tokens,), dtype=torch.bool, device=device),
    )
    sample_capacity = max_num_reqs * num_speculative_steps
    return SimpleNamespace(
        input_buffers=input_buffers,
        query_slot_mapping=torch.full((max_num_tokens,), -12345, dtype=torch.int32, device=device),
        context_positions=torch.full((max_num_tokens,), -12345, dtype=torch.int64, device=device),
        context_slot_mapping=torch.full((max_num_tokens,), -12345, dtype=torch.int32, device=device),
        sample_indices=torch.full((sample_capacity,), -12345, dtype=torch.int64, device=device),
        sample_pos=torch.full((sample_capacity,), -12345, dtype=torch.int64, device=device),
        sample_idx_mapping=torch.full((sample_capacity,), -12345, dtype=torch.int32, device=device),
        temperature=torch.full((max_num_reqs,), float("nan"), dtype=torch.float32, device=device),
        seeds=torch.full((max_num_reqs,), -12345, dtype=torch.int64, device=device),
    )


def _build_inputs(case, device):
    req_lens = case["req_lens"]
    position_starts = case["position_starts"]
    idx_values = case["idx_mapping"]
    num_reqs = len(req_lens)
    max_num_reqs = case["max_num_reqs"]
    max_num_tokens = case["max_num_tokens"]

    assert len(position_starts) == num_reqs
    assert len(idx_values) == num_reqs
    assert num_reqs <= max_num_reqs
    assert sum(req_lens) <= max_num_tokens
    assert num_reqs * case["num_query_per_req"] <= max_num_tokens

    query_start_loc = _build_query_start_loc(req_lens)
    positions = _build_positions(req_lens, position_starts)

    idx_mapping = torch.zeros((max_num_reqs,), dtype=torch.int32, device=device)
    idx_mapping[:num_reqs] = torch.tensor(idx_values, dtype=torch.int32, device=device)
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_scheduled_tokens=np.asarray(req_lens, dtype=np.int32),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32, device=device),
        idx_mapping=idx_mapping,
    )

    num_sampled_values = case.get("num_sampled", [1] * num_reqs)
    num_rejected_values = case.get("num_rejected", [0] * num_reqs)
    assert len(num_sampled_values) == num_reqs
    assert len(num_rejected_values) == num_reqs
    assert all(0 <= rejected < length for rejected, length in zip(num_rejected_values, req_lens))
    assert all(sampled > 0 or rejected == 0 for sampled, rejected in zip(num_sampled_values, num_rejected_values))

    num_sampled = torch.tensor(num_sampled_values, dtype=torch.int32, device=device)
    num_rejected = torch.tensor(num_rejected_values, dtype=torch.int32, device=device)
    last_sampled = torch.arange(1000, 1000 + max_num_reqs, dtype=torch.int64, device=device)
    next_prefill_tokens = torch.arange(2000, 2000 + max_num_reqs, dtype=torch.int32, device=device)
    input_temperature = torch.linspace(0.5, 1.5, max_num_reqs, dtype=torch.float32, device=device)
    input_seeds = torch.arange(10000, 10000 + max_num_reqs, dtype=torch.int64, device=device)

    max_query_position = max(
        start + length - 1 + case["num_query_per_req"] for start, length in zip(position_starts, req_lens)
    )
    block_table_width = max(64, max_query_position // case["block_size"] + 2)
    block_table = torch.arange(
        1,
        max_num_reqs * block_table_width + 1,
        dtype=torch.int32,
        device=device,
    ).view(max_num_reqs, block_table_width)
    for req_idx, logical_block in case.get("null_blocks", []):
        block_table[req_idx, logical_block] = 0

    outputs = _allocate_outputs(max_num_reqs, max_num_tokens, case["num_speculative_steps"], device)
    return SimpleNamespace(
        input_batch=input_batch,
        outputs=outputs,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        last_sampled=last_sampled,
        next_prefill_tokens=next_prefill_tokens,
        input_temperature=input_temperature,
        input_seeds=input_seeds,
        block_table=block_table,
    )


def _build_reference(data, case):
    sample_from_anchor = case.get("sample_from_anchor", False)
    sample_off = 0 if sample_from_anchor else 1
    expected_steps = case["num_query_per_req"] - sample_off
    assert case["num_speculative_steps"] == expected_steps

    num_reqs = case.get("num_reqs_override", data.input_batch.num_reqs)
    max_num_reqs = case["max_num_reqs"]
    max_num_tokens = case["max_num_tokens"]
    num_query_per_req = case["num_query_per_req"]
    num_speculative_steps = case["num_speculative_steps"]
    block_size = case["block_size"]
    block_stride = case.get("block_stride", block_size)
    cp_rank = case.get("cp_rank", 0)
    cp_size = case.get("cp_size", 1)
    cp_interleave = case.get("cp_interleave", 1)
    max_model_len = case["max_model_len"]

    positions = data.input_batch.positions.cpu().tolist()
    query_start_loc = data.input_batch.query_start_loc.cpu().tolist()
    total_context = query_start_loc[num_reqs]
    idx_mapping = data.input_batch.idx_mapping.cpu().tolist()
    num_sampled = data.num_sampled.cpu().tolist()
    num_rejected = data.num_rejected.cpu().tolist()
    last_sampled = data.last_sampled.cpu().tolist()
    next_prefill_tokens = data.next_prefill_tokens.cpu().tolist()
    input_temperature = data.input_temperature.cpu().tolist()
    input_seeds = data.input_seeds.cpu().tolist()
    block_table = data.block_table.cpu().tolist()

    ref = SimpleNamespace(
        input_ids=[None] * (num_reqs * num_query_per_req),
        query_positions=[None] * (num_reqs * num_query_per_req),
        query_start_loc=[None] * (max_num_reqs + 1),
        seq_lens=[None] * max_num_reqs,
        query_slot_mapping=[None] * max_num_tokens,
        context_positions=[None] * total_context,
        context_slot_mapping=[None] * total_context,
        sample_indices=[None] * (max_num_reqs * num_speculative_steps),
        sample_pos=[None] * (max_num_reqs * num_speculative_steps),
        sample_idx_mapping=[None] * (max_num_reqs * num_speculative_steps),
        temperature={},
        seeds={},
    )

    for req_idx in range(num_reqs):
        state_idx = idx_mapping[req_idx]
        ctx_start = query_start_loc[req_idx]
        ctx_end = query_start_loc[req_idx + 1]
        valid_ctx_end = ctx_end - num_rejected[req_idx]
        if valid_ctx_end > ctx_start:
            last_valid_pos = positions[valid_ctx_end - 1]
        else:
            last_valid_pos = positions[ctx_start] - 1
        bonus_token = last_sampled[state_idx] if num_sampled[req_idx] > 0 else next_prefill_tokens[state_idx]

        for ctx_idx in range(ctx_start, ctx_end):
            if ctx_idx >= valid_ctx_end:
                ref.context_positions[ctx_idx] = 0
                ref.context_slot_mapping[ctx_idx] = PAD_SLOT_ID
                continue
            ctx_pos = positions[ctx_idx]
            ref.context_positions[ctx_idx] = ctx_pos
            ref.context_slot_mapping[ctx_idx] = _local_slot(
                ctx_pos, block_table[req_idx], block_size, block_stride, cp_rank, cp_size, cp_interleave
            )

        query_base = req_idx * num_query_per_req
        ref.query_start_loc[req_idx] = query_base
        ref.seq_lens[req_idx] = min(last_valid_pos + 1 + num_query_per_req, max_model_len)
        ref.temperature[state_idx] = input_temperature[state_idx]
        ref.seeds[state_idx] = input_seeds[state_idx]

        for query_off in range(num_query_per_req):
            query_idx = query_base + query_off
            query_pos = last_valid_pos + 1 + query_off
            ref.input_ids[query_idx] = bonus_token if query_off == 0 else case["parallel_drafting_token_id"]
            ref.query_positions[query_idx] = min(query_pos, max_model_len - 1)
            if query_pos >= max_model_len:
                ref.query_slot_mapping[query_idx] = PAD_SLOT_ID
                continue
            ref.query_slot_mapping[query_idx] = _local_slot(
                query_pos, block_table[req_idx], block_size, block_stride, cp_rank, cp_size, cp_interleave
            )

        for sample_local in range(num_speculative_steps):
            query_off = sample_local + sample_off
            sample_idx = req_idx * num_speculative_steps + sample_local
            query_idx = query_base + query_off
            query_pos = last_valid_pos + 1 + query_off
            ref.sample_indices[sample_idx] = query_idx
            ref.sample_pos[sample_idx] = query_pos + 1 if sample_from_anchor else query_pos
            ref.sample_idx_mapping[sample_idx] = state_idx

    last_query_end = num_reqs * num_query_per_req
    for i in range(num_reqs, max_num_reqs + 1):
        ref.query_start_loc[i] = last_query_end
    for i in range(num_reqs, max_num_reqs):
        ref.seq_lens[i] = 0

    sample_pad_start = num_reqs * num_speculative_steps
    sample_pad_end = max_num_reqs * num_speculative_steps
    for i in range(sample_pad_start, sample_pad_end):
        ref.sample_indices[i] = 0
        ref.sample_pos[i] = 0
        ref.sample_idx_mapping[i] = -1

    query_pad_start = num_reqs * num_query_per_req
    for i in range(query_pad_start, max_num_tokens):
        ref.query_slot_mapping[i] = PAD_SLOT_ID

    return ref


def _assert_exact(actual, expected):
    expected_tensor = torch.tensor(expected, dtype=actual.dtype, device=actual.device)
    torch.testing.assert_close(actual, expected_tensor, rtol=0, atol=0, equal_nan=True)


def _validate_outputs(data, case, ref):
    outputs = data.outputs
    num_reqs = case.get("num_reqs_override", data.input_batch.num_reqs)
    total_context = int(data.input_batch.query_start_loc[num_reqs].item())
    total_query = num_reqs * case["num_query_per_req"]

    _assert_exact(outputs.input_buffers.input_ids[:total_query], ref.input_ids)
    _assert_exact(outputs.input_buffers.positions[:total_query], ref.query_positions)
    _assert_exact(outputs.input_buffers.query_start_loc, ref.query_start_loc)
    _assert_exact(outputs.input_buffers.seq_lens, ref.seq_lens)
    # Same contract as upstream's prepare kernel: query rows real, the rest padding.
    _assert_exact(
        outputs.input_buffers.is_padding,
        [False] * total_query + [True] * (case["max_num_tokens"] - total_query),
    )
    _assert_exact(outputs.query_slot_mapping, ref.query_slot_mapping)
    _assert_exact(outputs.context_positions[:total_context], ref.context_positions)
    _assert_exact(outputs.context_slot_mapping[:total_context], ref.context_slot_mapping)
    _assert_exact(outputs.sample_indices, ref.sample_indices)
    _assert_exact(outputs.sample_pos, ref.sample_pos)
    _assert_exact(outputs.sample_idx_mapping, ref.sample_idx_mapping)

    for state_idx, expected in ref.temperature.items():
        expected_tensor = torch.tensor(expected, dtype=torch.float32, device=outputs.temperature.device)
        torch.testing.assert_close(outputs.temperature[state_idx], expected_tensor, rtol=0, atol=0)

    for state_idx, expected in ref.seeds.items():
        assert outputs.seeds[state_idx].item() == expected


def _impl_args(data, case):
    return [
        data.outputs.input_buffers,
        data.outputs.query_slot_mapping,
        data.outputs.context_positions,
        data.outputs.context_slot_mapping,
        data.outputs.sample_indices,
        data.outputs.sample_pos,
        data.outputs.sample_idx_mapping,
        data.outputs.temperature,
        data.outputs.seeds,
        data.input_batch,
        data.num_sampled,
        data.num_rejected,
        data.last_sampled,
        data.next_prefill_tokens,
        data.input_temperature,
        data.input_seeds,
        data.block_table,
        case["block_size"],
        case.get("cp_rank", 0),
        case.get("cp_size", 1),
        case.get("cp_interleave", 1),
        case["parallel_drafting_token_id"],
        case["num_query_per_req"],
        case["num_speculative_steps"],
        case["max_num_reqs"],
        case["max_num_tokens"],
        case["max_model_len"],
        case.get("sample_from_anchor", False),
    ]


def _cleanup():
    gc.collect()
    torch.npu.empty_cache()


def _run_case(case):
    data = _build_inputs(case, "npu")
    prepare_dflash_inputs_triton(*_impl_args(data, case))
    _validate_outputs(data, case, _build_reference(data, case))
    _cleanup()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("case", ACCURACY_CASES, ids=lambda case: case["name"])
def test_prepare_dflash_inputs_impl(case):
    _run_case(case)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("num_reqs,context_len", [(39, 9), (40, 9), (41, 9), (48, 9), (8, 1024), (1, 16384)])
def test_prepare_dflash_inputs_partition_boundaries(num_reqs, context_len):
    case = {
        "req_lens": [context_len] * num_reqs,
        "position_starts": [0] * num_reqs,
        "idx_mapping": list(range(num_reqs)),
        "max_num_reqs": 64,
        "max_num_tokens": num_reqs * context_len,
        "max_model_len": 32768,
        "block_size": 128,
        "num_query_per_req": 9,
        "num_speculative_steps": 8,
        "parallel_drafting_token_id": 151669,
    }
    _run_case(case)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "case_name,sample_from_anchor",
    [
        ("dcp_manager384_rank5", False),
        ("null_manager_block_spans_two_kernel_blocks", False),
        ("null_manager_block_spans_two_kernel_blocks", True),
    ],
)
def test_upstream_prepare_dflash_inputs_with_manager_blocks(case_name, sample_from_anchor):
    case = next(case for case in ACCURACY_CASES if case["name"] == case_name).copy()
    if sample_from_anchor:
        case["sample_from_anchor"] = True
        case["num_speculative_steps"] = case["num_query_per_req"]
    data = _build_inputs(case, "npu")
    args = _impl_args(data, case)
    if not vllm_version_is("0.34.0"):
        # vLLM main takes block_stride after block_size. These cache pages are contiguous.
        args.insert(18, case["block_size"])
    prepare_dflash_inputs(*args)
    _validate_outputs(data, case, _build_reference(data, case))
    _cleanup()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_worker_entry_point_uses_ascend_launcher(monkeypatch):
    case = next(case for case in ACCURACY_CASES if case["name"] == "dcp_manager384_rank5").copy()
    has_block_stride = not vllm_version_is("0.34.0")
    if has_block_stride:
        case["block_stride"] = 768
    data = _build_inputs(case, "npu")
    args = _impl_args(data, case)
    if has_block_stride:
        args.insert(18, case["block_stride"])

    # Keep the global binding scoped to this test.
    monkeypatch.setattr(dflash_speculator, "prepare_dflash_inputs", prepare_dflash_inputs)
    launcher = Mock(wraps=prepare_dflash_inputs_triton)
    monkeypatch.setattr(dflash_worker, "prepare_dflash_inputs_triton", launcher)
    dflash_worker.install_ascend_dflash_input_preparation()
    dflash_speculator.prepare_dflash_inputs(*args)
    launcher.assert_called_once()
    _validate_outputs(data, case, _build_reference(data, case))
    _cleanup()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_prepare_dflash_inputs_num_reqs_override() -> None:
    case = next(case for case in ACCURACY_CASES if case["name"] == "one_valid_context_after_another_request").copy()
    case["num_reqs_override"] = 1
    data = _build_inputs(case, "npu")
    outputs = data.outputs
    context_end = cast(list[int], case["req_lens"])[0]
    query_end = cast(int, case["num_query_per_req"])
    skipped_state = cast(list[int], case["idx_mapping"])[1]
    untouched = (
        outputs.context_positions[context_end:],
        outputs.context_slot_mapping[context_end:],
        outputs.input_buffers.input_ids[query_end:],
        outputs.input_buffers.positions[query_end:],
        outputs.temperature[skipped_state],
        outputs.seeds[skipped_state],
    )
    initial_values = tuple(tensor.clone() for tensor in untouched)
    outputs.input_buffers.is_padding.fill_(False)

    prepare_dflash_inputs_triton(*_impl_args(data, case), num_reqs_override=case["num_reqs_override"])

    _validate_outputs(data, case, _build_reference(data, case))
    for actual, initial in zip(untouched, initial_values):
        torch.testing.assert_close(actual, initial, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_prepare_dflash_inputs_query_overflow_clamped_to_max_num_tokens() -> None:
    # Context-KV-only prefill can schedule num_reqs * num_query_per_req > max_num_tokens.
    # Allocate 16 entries (10 logical + 6 guard sentinels) so removing any of the three
    # query_idx < max_num_tokens Triton store masks or the is_padding clamp fails.
    logical_capacity = 10
    total_query = 16
    guard_id, guard_pos, guard_slot = -77771, -77772, -77773
    req_lens = [2, 2, 2, 2]
    case: dict[str, Any] = {
        "req_lens": req_lens,
        "position_starts": [0, 8, 16, 24],
        "idx_mapping": [3, 1, 2, 0],
        "num_sampled": [1, 0, 1, 1],
        "num_rejected": [0, 0, 1, 0],
        "max_num_reqs": 4,
        "max_num_tokens": total_query,
        "max_model_len": 64,
        "block_size": 4,
        "num_query_per_req": 4,
        "num_speculative_steps": 3,
        "parallel_drafting_token_id": 321,
    }
    data = _build_inputs(case, "npu")
    ref = _build_reference(data, case)

    outputs = data.outputs
    outputs.input_buffers.input_ids[logical_capacity:].fill_(guard_id)
    outputs.input_buffers.positions[logical_capacity:].fill_(guard_pos)
    outputs.query_slot_mapping[logical_capacity:].fill_(guard_slot)
    outputs.input_buffers.is_padding.fill_(True)

    overflow_case = {**case, "max_num_tokens": logical_capacity}
    prepare_dflash_inputs_triton(*_impl_args(data, overflow_case))

    guard_len = total_query - logical_capacity
    total_context = sum(req_lens)
    _assert_exact(outputs.input_buffers.input_ids[:logical_capacity], ref.input_ids[:logical_capacity])
    _assert_exact(outputs.input_buffers.positions[:logical_capacity], ref.query_positions[:logical_capacity])
    _assert_exact(outputs.query_slot_mapping[:logical_capacity], ref.query_slot_mapping[:logical_capacity])
    _assert_exact(outputs.input_buffers.is_padding[:logical_capacity], [False] * logical_capacity)

    _assert_exact(outputs.input_buffers.input_ids[logical_capacity:], [guard_id] * guard_len)
    _assert_exact(outputs.input_buffers.positions[logical_capacity:], [guard_pos] * guard_len)
    _assert_exact(outputs.query_slot_mapping[logical_capacity:], [guard_slot] * guard_len)
    _assert_exact(outputs.input_buffers.is_padding[logical_capacity:], [True] * guard_len)

    _assert_exact(outputs.input_buffers.query_start_loc, ref.query_start_loc)
    _assert_exact(outputs.input_buffers.seq_lens, ref.seq_lens)
    _assert_exact(outputs.context_positions[:total_context], ref.context_positions)
    _assert_exact(outputs.context_slot_mapping[:total_context], ref.context_slot_mapping)
    _assert_exact(outputs.sample_indices, ref.sample_indices)
    _assert_exact(outputs.sample_pos, ref.sample_pos)
    _assert_exact(outputs.sample_idx_mapping, ref.sample_idx_mapping)
    for state_idx, expected in ref.temperature.items():
        expected_tensor = torch.tensor(expected, dtype=torch.float32, device=outputs.temperature.device)
        torch.testing.assert_close(outputs.temperature[state_idx], expected_tensor, rtol=0, atol=0)
    for state_idx, expected in ref.seeds.items():
        assert outputs.seeds[state_idx].item() == expected
    _cleanup()
