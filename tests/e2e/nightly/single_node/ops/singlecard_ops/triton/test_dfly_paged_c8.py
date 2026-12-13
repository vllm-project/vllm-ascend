# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.draft_paged_c8_attention import draft_paged_c8_attention
from vllm_ascend.ops.triton.hy_v4_flash.merge_paged_c8_partitions import merge_paged_c8_partitions
from vllm_ascend.ops.triton.hy_v4_flash.prepare_paged_c8_metadata import prepare_paged_c8_metadata
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
    reason="packed C8/MXFP8 QSFA requires Ascend 950",
)


@torch.inference_mode()
def test_paged_qsfa_matches_dense_attention_with_one_sink():
    """Exercise the actual QSFA max/sum DMA, not just synthetic statistics."""
    enable_custom_op()
    torch.manual_seed(1024)
    history, queries, heads, block_size = 75, 6, 32, 64
    latent = torch.randn(history + queries, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(history + queries, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent.unsqueeze(1), dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=SFA_QSFA_TILE_SIZE
    )
    rows = pack_c8_components(payload, rope, scales)
    cache = torch.zeros(3 * block_size, C8_ROW_BYTES, dtype=torch.uint8, device="npu")

    def write(slots, q_payload, q_rope, q_scales):
        packed = pack_c8_components(q_payload, q_rope.contiguous(), q_scales)
        cache.view(torch.int32).index_copy_(0, slots, packed.view(torch.int32))

    cache[:history].copy_(rows[:history])
    original = cache[: 2 * block_size].clone()
    selected = torch.full((1, queries, 128 + queries), -1, dtype=torch.int32, device="npu")
    recalled = torch.tensor([1, 3, 60, 74], device="npu")
    selected[:, :, :4] = recalled
    for step in range(queries):
        selected[0, step, 128 : 128 + step + 1] = torch.arange(history, history + step + 1, device="npu")
    positions = torch.arange(history, history + queries, dtype=torch.int32, device="npu")[None]
    query = torch.randn(queries, heads, 576, dtype=torch.bfloat16, device="npu")
    sinks = torch.linspace(-2, 2, heads, device="npu")
    scale = 576**-0.5

    def attend(q, draft_payload, draft_rope):
        return draft_paged_c8_attention(
            q,
            cache,
            torch.tensor([[0, 1]], dtype=torch.int32, device="npu"),
            block_size,
            2,
            draft_payload,
            draft_rope,
            scales[history:],
            positions,
            selected,
            sinks,
            scale,
            write_cache=write,
        )

    actual = attend(query, payload[history:], rope[history:])
    # Reconstruct quantized KV on CPU independently of the DFly decoder.
    dense_latent = (payload.cpu().float().reshape(-1, 4, 128) * scales.cpu().reshape(-1, 4, 1)).flatten(1)
    dense_rows = torch.cat((dense_latent, rope.cpu().float()), dim=-1)
    cpu_query, cpu_sinks = query.cpu().float(), sinks.cpu()
    reference = []
    for step in range(queries):
        ids = torch.cat((recalled.cpu(), torch.arange(history, history + step + 1)))
        kv = dense_rows[ids]
        scores = cpu_query[step] @ kv.T * scale
        probability = torch.cat((scores, cpu_sinks[:, None]), dim=-1).softmax(-1)[:, :-1]
        reference.append(probability @ kv[:, :512])
    expected = torch.stack(reference)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2**-6, rtol=2**-6)
    assert (actual.cpu().float() - expected).abs().max() <= 1
    torch.testing.assert_close(cache[: 2 * block_size], original, rtol=0, atol=0)
    scratch = cache[2 * block_size : 2 * block_size + queries]
    torch.testing.assert_close(scratch, rows[history:], rtol=0, atol=0)
    # Reuse the same scratch pages with different draft KV. Zero query logits
    # give an independent sum/(count + exp(sink)) reference for the second step.
    next_payload = (-payload[history:].float()).to(payload.dtype)
    next_rope = -rope[history:]
    updated = attend(torch.zeros_like(query), next_payload, next_rope)
    numerator = dense_latent[recalled.cpu()].sum(0) - dense_latent[history:].cumsum(0)
    counts = recalled.numel() + torch.arange(1, queries + 1)
    expected_update = numerator[:, None] / (counts[:, None, None] + cpu_sinks.exp()[None, :, None])
    torch.testing.assert_close(updated.cpu().float(), expected_update, atol=2**-6, rtol=2**-6)
    assert (updated.cpu().float() - expected_update).abs().max() <= 1
    torch.testing.assert_close(cache[: 2 * block_size], original, rtol=0, atol=0)
    torch.testing.assert_close(scratch, pack_c8_components(next_payload, next_rope, scales[history:]), rtol=0, atol=0)


@pytest.mark.parametrize(("batch", "page_count", "column_stride"), [(2, 32, 1), (3, 2080, 2)])
@torch.inference_mode()
def test_paged_c8_metadata_and_merge(batch, page_count, column_stride):
    queries, heads, value_dim, block_size = 6, 32, 512, 64
    count = batch * queries
    selected = torch.full((batch, queries, 2048 + queries), -1, dtype=torch.int32)
    positions = torch.arange(queries, dtype=torch.int32).expand(batch, -1).clone()
    positions[:-1] += 75
    selected[:-1, :, 0] = 3
    selected[:-1, :, 2] = 66
    causal = torch.tril(torch.ones(queries, queries, dtype=torch.bool))
    selected[:-1, :, -queries:] = (75 + torch.arange(queries)).masked_fill(~causal, -1)
    selected[0, 1, -queries] = -1
    table = torch.arange(batch * page_count * column_stride, device="npu", dtype=torch.int32)
    table = table.view(batch, -1)[:, ::column_stride]
    scratch_page = batch * page_count * column_stride

    indices, tables, lengths, live, slots = prepare_paged_c8_metadata(
        selected.npu(), positions.npu(), table, block_size, scratch_page, index_alignment=SFA_QSFA_TILE_SIZE
    )

    history = selected[:, :, :-queries].clone()
    history[:-1, :, 1] = 66
    history[:, :, 2] = -1
    local = torch.full_like(history, -1)
    local[:-1, :, :queries] = torch.arange(queries).masked_fill(~causal, -1)
    local[0, 1, :2] = torch.tensor([1, -1], dtype=torch.int32)
    torch.testing.assert_close(indices.view(2 * count, -1).cpu(), torch.cat((history, local)).flatten(0, 1))
    scratch_pages = scratch_page + torch.arange(batch, dtype=torch.int32)
    expected_tables = torch.cat((table.cpu(), scratch_pages[:, None].expand(-1, page_count)))
    torch.testing.assert_close(tables.cpu(), expected_tables.repeat_interleave(queries, dim=0))
    expected_slots = scratch_pages.long()[:, None] * block_size + torch.arange(queries)
    torch.testing.assert_close(slots.cpu(), expected_slots.flatten())
    history_lengths = positions[:, :1].clamp_min(1).expand(-1, queries)
    torch.testing.assert_close(
        lengths.cpu(), torch.cat((history_lengths.flatten(), torch.full_like(positions.flatten(), queries)))
    )
    live_queries = (torch.arange(batch) < batch - 1).repeat_interleave(queries).repeat(2)
    torch.testing.assert_close(live.cpu(), live_queries)

    rng = torch.Generator().manual_seed(11)
    maximum = torch.randn(2, count, heads, generator=rng)
    sinks = torch.randn(heads, generator=rng)
    sinks[0] = -torch.inf
    context = torch.randn(2, count, heads, value_dim, generator=rng).bfloat16()
    sums = torch.ones_like(maximum)
    output = merge_paged_c8_partitions(
        context.flatten(0, 1).npu(), maximum.flatten(0, 1).npu(), sums.flatten(0, 1).npu(), live, sinks.npu()
    )
    sinks = torch.where(live_queries[:count, None], sinks, 0)
    logits = torch.cat((maximum.masked_fill(~live_queries.view(2, count, 1), -torch.inf), sinks[None]))
    reference = (logits.softmax(0)[:2, ..., None] * context.float()).sum(0).bfloat16()
    torch.testing.assert_close(output.cpu(), reference, atol=2**-6, rtol=2**-6)
    assert (output.cpu().float() - reference.float()).abs().max() <= 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_partition_merge_ignores_empty_statistics(dtype):
    context = torch.ones(4, 2, 512, dtype=dtype)
    maximum, sums = torch.zeros(4, 2), torch.ones(4, 2)
    context[0] = torch.nan
    maximum[0, 0], sums[0, 1] = -torch.inf, 0
    live = torch.tensor([True, True, False, False], device="npu")
    sinks = torch.tensor([-torch.inf, 0.0], device="npu")
    actual = merge_paged_c8_partitions(context.npu(), maximum.npu(), sums.npu(), live, sinks)
    expected = torch.tensor([[0.0, 0.0], [1.0, 0.5]], dtype=dtype).unsqueeze(-1).expand(-1, -1, 512)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
