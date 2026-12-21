# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU tests for Ling CSA index quantization, strided page access and graph replay."""

from types import SimpleNamespace

import torch
import torch_npu

import vllm_ascend.ops  # noqa: F401  # Register ops before attention/device imports.
from vllm_ascend.models.bailing_moe_v3.attention import BailingSFAImpl, _gather_strided_sfa_cache
from vllm_ascend.models.bailing_moe_v3.indexer import _quantize

BLOCK_SIZE = 256
NOPE_DIM = 512
ROPE_DIM = 64
FUSED_DIM = NOPE_DIM + ROPE_DIM
SENTINEL = -37


def _cache(blocks=3, offset=16):
    page = BLOCK_SIZE * FUSED_DIM + 128
    backing = torch.full((offset + blocks * page + 32,), SENTINEL, dtype=torch.bfloat16, device="npu")
    nope = backing.as_strided((blocks, BLOCK_SIZE, 1, NOPE_DIM), (page, NOPE_DIM, NOPE_DIM, 1), offset)
    rope = backing.as_strided(
        (blocks, BLOCK_SIZE, 1, ROPE_DIM), (page, ROPE_DIM, ROPE_DIM, 1), offset + BLOCK_SIZE * NOPE_DIM
    )
    return backing, (nope, rope)


def _inputs():
    kv = torch.randn(4, FUSED_DIM, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(4, ROPE_DIM // 2, device="npu")
    cos = angles.cos().to(kv.dtype).repeat(1, 2)[:, None, None]
    sin = angles.sin().to(kv.dtype).repeat(1, 2)[:, None, None]
    slots = torch.tensor([BLOCK_SIZE - 1, BLOCK_SIZE, 2 * BLOCK_SIZE + 5, -1], device="npu")
    return kv, cos, sin, slots


def _dense_reference(impl, kv, cos, sin):
    nope = torch.empty(1, BLOCK_SIZE, 1, NOPE_DIM, dtype=kv.dtype, device=kv.device)
    rope = torch.empty(1, BLOCK_SIZE, 1, ROPE_DIM, dtype=kv.dtype, device=kv.device)
    torch_npu.npu_kv_rmsnorm_rope_cache(
        kv.view(4, 1, 1, FUSED_DIM),
        impl.kv_a_layernorm.weight,
        cos,
        sin,
        torch.arange(4, dtype=torch.int64, device=kv.device),
        rope,
        nope,
        epsilon=impl.kv_a_layernorm.variance_epsilon,
        cache_mode="PA",
        is_output_kv=False,
    )
    return rope.flatten(0, 1)[:4].cpu(), nope.flatten(0, 1)[:4].cpu()


def _expected_backing(backing, cache, slots, reference):
    expected = backing.cpu().clone()
    for component, values in zip(cache, reversed(reference)):
        view = expected.as_strided(component.shape, component.stride(), component.storage_offset())
        for token, slot in enumerate(slots.cpu().tolist()):
            if slot >= 0:
                view[slot // BLOCK_SIZE, slot % BLOCK_SIZE].copy_(values[token])
    return expected


@torch.inference_mode()
def test_bailing_sfa_interleaved_kv_write_preserves_shared_pages():
    torch.npu.set_device(0)
    sfa = BailingSFAImpl.__new__(BailingSFAImpl)
    sfa.kv_lora_rank, sfa.qk_rope_head_dim, sfa.num_kv_heads = NOPE_DIM, ROPE_DIM, 1
    sfa.kv_a_layernorm = SimpleNamespace(
        weight=torch.rand(NOPE_DIM, dtype=torch.bfloat16, device="npu"), variance_epsilon=1e-6
    )
    sfa.enable_sparse_sfa_c8 = sfa.enable_sparse_sfa_turboquant = False
    backing, cache = _cache(blocks=6)
    kv, cos, sin, slots = _inputs()
    reference = _dense_reference(sfa, kv, cos, sin)
    # The KV writer must use the same GPT-J pair ordering as the SFA query.
    rotated = sfa.rope_single(kv[:, None, NOPE_DIM:].contiguous(), cos, sin)
    torch.testing.assert_close(reference[0], rotated.cpu(), rtol=0.02, atol=0.02)
    expected = _expected_backing(backing, cache, slots, reference)
    sfa.exec_kv(kv, cos, sin, cache, slots, SimpleNamespace())
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_bailing_csa_quantize_replays_after_other_scalar_shifts():
    torch.npu.set_device(0)
    # Six verification rows and 32 index heads. Power-of-two inputs and a
    # scaled identity make the expected E4M3 values exactly representable.
    transform = (torch.eye(128, dtype=torch.float32) * 128**0.5).npu()
    values = torch.zeros(6, 32, 128, dtype=torch.bfloat16, device="npu")
    _quantize(values, transform)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = _quantize(values, transform)

    scales = torch.exp2(torch.arange(32, dtype=torch.float32) - 15)
    probe = torch.arange(6 * 32, device="npu", dtype=torch.int32)
    for shift in (1, 7, 19, 0):
        expected = scales.roll(shift)[None, :, None].expand_as(values).contiguous().bfloat16()
        expected[1::2].neg_()
        values.copy_(expected)
        # A scalar shift in another operation must not change the captured
        # exponent extraction when the graph is replayed.
        torch.bitwise_right_shift(probe, shift)
        torch.npu.synchronize()
        graph.replay()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_bailing_sfa_strided_gather_replays_new_lengths_and_tables():
    torch.npu.set_device(0)
    page_size = 128
    pages = torch.randn(6, page_size * FUSED_DIM, dtype=torch.bfloat16, device="npu")
    key, rope = pages.split((page_size * NOPE_DIM, page_size * ROPE_DIM), dim=1)
    cache = (key.view(6, page_size, 1, NOPE_DIM), rope.view(6, page_size, 1, ROPE_DIM))
    table = torch.tensor([[4, 3, -1], [1, -1, -1]], dtype=torch.int32, device="npu")
    lengths = torch.tensor([129, 5], dtype=torch.int32, device="npu")
    capacity = 4  # A packed upper bound can be smaller than the full page table.
    _gather_strided_sfa_cache(cache, table, lengths, capacity)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        local_cache, local_table = _gather_strided_sfa_cache(cache, table, lengths, capacity)
    for batch, new_table in (
        ([129, 5], [[4, 3, -1], [1, -1, -1]]),
        ([1, 257], [[2, -1, -1], [3, 5, 1]]),
        ([0, 128], [[-1, -1, -1], [4, -1, -1]]),
        ([129, 0], [[-1, 6, -1], [-1, -1, -1]]),
        ([0, 0], [[-1, -1, -1], [-1, -1, -1]]),
    ):
        for component in local_cache:
            component.fill_(SENTINEL)
        table.copy_(table.new_tensor(new_table))
        lengths.copy_(lengths.new_tensor(batch))
        graph.replay()
        active = sum((length + page_size - 1) // page_size for length in batch)
        for source, gathered in zip(cache, local_cache):
            assert gathered.is_contiguous() and gathered.shape[0] == capacity
            result = gathered.cpu()
            assert (result[active:] == SENTINEL).all()
            for request, length in enumerate(batch):
                for page in range((length + page_size - 1) // page_size):
                    block = new_table[request][page]
                    actual = result[local_table.cpu()[request, page]]
                    expected = source[block].cpu() if 0 <= block < source.shape[0] else torch.zeros_like(actual)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
