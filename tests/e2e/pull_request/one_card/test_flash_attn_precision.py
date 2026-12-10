# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Compare eager DFlash2 FlashAttn with explicit matmul/softmax."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.fa_v1 import (
    AscendFlashAttentionBackend,
    AscendFlashAttentionImpl,
    AscendFlashAttentionMetadataBuilder,
)
from vllm_ascend.core.kv_cache_interface import AscendDraftRingSpec


def golden(query, key, value, block_table, lengths, window, query_len, causal):
    results = []
    offset = 0
    ratio = query.shape[1] // key.shape[2]
    for req, length in enumerate(lengths):
        size = query_len
        indices = block_table[req].long()
        k = key[indices].flatten(0, 1)[:length].float().repeat_interleave(ratio, dim=1)
        v = value[indices].flatten(0, 1)[:length].float().repeat_interleave(ratio, dim=1)
        q = query[offset : offset + size].float()
        offset += size
        scores = torch.matmul(q.transpose(0, 1), k.permute(1, 2, 0)) * query.shape[-1] ** -0.5
        if window is not None or causal:
            q_pos = torch.arange(size, device=query.device) + length - size
            kv_pos = torch.arange(length, device=query.device)
            delta = kv_pos[None, :] - q_pos[:, None]
            mask = delta.abs() >= window if window is not None else torch.zeros_like(delta, dtype=torch.bool)
            if causal:
                mask = mask | (delta > 0)
            scores = scores.masked_fill(mask, float("-inf"))
        results.append(torch.matmul(scores.softmax(-1), v.transpose(0, 1)).transpose(0, 1))
    return torch.cat(results).to(query.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("window", [None, 2048])
@pytest.mark.parametrize("layout", ["PA_BBND", "PA_BNBD"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [128, 192])
def test_strided_paged_flash_attn_matches_golden(dtype, window, layout, causal, head_dim):
    torch.npu.set_device(0)
    torch.manual_seed(42)
    device = "npu"
    block_size, query_len = 128, 6
    physical_dim = AscendFlashAttentionBackend.get_padded_head_size(head_dim)
    num_blocks = 56
    page_stride = 2 * block_size * physical_dim + 128
    backing = torch.full((num_blocks, page_stride), float("nan"), dtype=dtype, device=device)
    key = backing.as_strided((num_blocks, block_size, 1, physical_dim), (page_stride, physical_dim, physical_dim, 1))
    value = backing.as_strided(key.shape, key.stride(), storage_offset=block_size * physical_dim)
    key.copy_(torch.randn(key.shape, dtype=key.dtype, device=device))
    value.copy_(torch.randn(value.shape, dtype=value.dtype, device=device))
    key[..., head_dim:] = 0
    value[..., head_dim:] = 0
    query = torch.randn(3 * query_len, 8, head_dim, dtype=key.dtype, device=device)
    permutation = torch.randperm(num_blocks, device=device).to(torch.int32)
    block_table = torch.zeros(3, 32, dtype=torch.int32, device=device)
    block_table[0].copy_(permutation[:32])
    block_table[1, :24].copy_(permutation[32:])
    optimistic = torch.tensor([4096, 3072, 0], dtype=torch.int32, device=device)
    rejected = torch.tensor([0, 2, 0], dtype=torch.int32, device=device)
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8, device=device), diagonal=1)
    builder = AscendFlashAttentionMetadataBuilder.__new__(AscendFlashAttentionMetadataBuilder)
    builder.model_config = SimpleNamespace(runner_type="draft")
    builder.num_heads, builder.num_kv_heads, builder.head_size = 8, 1, physical_dim
    builder.sliding_window, builder.layout_kv = window, layout
    builder.plan_buffer = None
    builder.ring_pages = 0
    builder.attn_mask_builder = SimpleNamespace(
        get_splitfuse_attn_mask=lambda: mask,
    )
    common = SimpleNamespace(
        num_reqs=3,
        num_actual_tokens=query.shape[0],
        query_start_loc=torch.tensor([0, 6, 12, 12], dtype=torch.int32, device=device),
        block_table_tensor=block_table,
        slot_mapping=torch.arange(query.shape[0], dtype=torch.int32, device=device),
        max_query_len=query_len,
        causal=causal,
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    k_view, v_view = (key, value) if layout == "PA_BBND" else (key.transpose(1, 2), value.transpose(1, 2))
    impl = AscendFlashAttentionImpl.__new__(AscendFlashAttentionImpl)
    impl.key_cache, impl.value_cache = k_view, v_view
    impl.num_heads, impl.num_kv_heads = 8, 1
    impl.scale, impl.sliding_window = head_dim**-0.5, window
    impl.use_bnsd_kv_cache, impl.sinks = layout == "PA_BNBD", None
    output = torch.empty_like(query)

    def run():
        common.seq_lens = optimistic - rejected
        metadata = builder.build(0, common)
        return impl.forward_impl(query, None, None, (k_view, v_view), metadata, output)

    result = run()
    reference = golden(
        query, key[..., :head_dim], value[..., :head_dim], block_table, [4096, 3070], window, query_len, causal
    )
    torch.testing.assert_close(result[:12], reference, rtol=1e-2, atol=1e-3)
    rejected.copy_(torch.tensor([3, 5, 0], dtype=torch.int32, device=device))
    result = run()
    reference = golden(
        query, key[..., :head_dim], value[..., :head_dim], block_table, [4093, 3067], window, query_len, causal
    )
    torch.testing.assert_close(result[:12], reference, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("layout", ["PA_BBND", "PA_BNBD"])
@pytest.mark.parametrize("capture", [False, True])
def test_draft_ring_wrap_and_rejection_match_full_history(monkeypatch, layout, capture):
    torch.npu.set_device(0)
    torch.manual_seed(42)
    device, capacity, owner = "npu", 2304, 2
    query_len, heads, head_dim = 6, 8, 128
    pages = capacity // 128
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8, device=device), diagonal=1)
    spec = AscendDraftRingSpec(
        block_size=128,
        ring_capacity=capacity,
        window_size=2048,
        num_kv_heads=1,
        head_size=head_dim,
        dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        impl=SimpleNamespace(
            num_heads=heads,
            sliding_window=2048,
            use_bnsd_kv_cache=layout == "PA_BNBD",
        )
    )
    monkeypatch.setattr("vllm_ascend.attention.fa_v1.AscendAttentionMetadataBuilder.__init__", lambda *_: None)
    monkeypatch.setattr("vllm_ascend.attention.fa_v1.get_layers_from_vllm_config", lambda *_: {"draft": layer})
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL if capture else CUDAGraphMode.NONE),
    )
    builder = AscendFlashAttentionMetadataBuilder(spec, ["draft"], config, torch.device(device))
    builder.model_config = SimpleNamespace(runner_type="draft")
    builder.attn_mask_builder = SimpleNamespace(get_splitfuse_attn_mask=lambda: mask)
    source_table = torch.arange(owner * pages, (owner + 1) * pages, dtype=torch.int32, device=device)[None]
    absolute = torch.tensor([2048], dtype=torch.int32, device=device)
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=query_len,
        max_query_len=query_len,
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32, device=device),
        seq_lens=absolute,
        block_table_tensor=source_table,
        slot_mapping=torch.full((query_len,), -1, dtype=torch.int32, device=device),
        causal=False,
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    full_k = torch.randn(40, 128, 1, head_dim, dtype=torch.bfloat16, device=device)
    full_v = torch.randn_like(full_k)
    key = torch.zeros((owner + 1) * pages, 128, 1, head_dim, dtype=full_k.dtype, device=device)
    value = torch.zeros_like(key)
    k_view, v_view = (key, value) if layout == "PA_BBND" else (key.transpose(1, 2), value.transpose(1, 2))
    impl = AscendFlashAttentionImpl.__new__(AscendFlashAttentionImpl)
    impl.key_cache, impl.value_cache = k_view, v_view
    impl.num_heads, impl.num_kv_heads, impl.scale = heads, 1, head_dim**-0.5
    impl.sliding_window, impl.use_bnsd_kv_cache, impl.sinks = 2048, layout == "PA_BNBD", None
    query = torch.randn(query_len, heads, head_dim, dtype=full_k.dtype, device=device)
    output = torch.empty_like(query)
    metadata = builder._build_metadata(common)

    def run():
        builder.update_draft_decode_metadata(metadata)
        impl.forward_impl(query, None, None, (k_view, v_view), metadata, output)

    run()
    graph = None
    if capture:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
    for end in (2048, 2304, 2305, 4612, 4609):
        # Include the previously proposed suffix on rejection. The reader must
        # exclude it using the current device length without moving/zeroing KV.
        written_end = max(end, 4612 if end == 4609 else end)
        positions = torch.arange(max(0, written_end - capacity), written_end, device=device)
        slots = owner * capacity + positions % capacity
        key.flatten(0, 1)[slots] = full_k.flatten(0, 1)[positions]
        value.flatten(0, 1)[slots] = full_v.flatten(0, 1)[positions]
        absolute.fill_(end)
        if graph is None:
            run()
        else:
            graph.replay()
        reference = golden(
            query,
            full_k,
            full_v,
            torch.arange(40, device=device)[None],
            [end],
            2048,
            query_len,
            False,
        )
        torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-3)
