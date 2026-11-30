# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.attention_dispatch import (
    build_qsa_request_plan,
    dispatch_qsa_attention,
    prepare_qsa_union_batches,
)
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl
from vllm_ascend.ops.triton.qwen4_exp.union_cache import (
    materialize_int8_union_pages,
    materialize_prepared_pages,
    prepare_union_pages,
)

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Requires Triton")
requires_a5 = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5 MXFP8 and Union GBSA"
)


@requires_a5
def test_padded_slots_cannot_overwrite_valid_rows():
    # The highest physical page is selected, page zero is absent from the layout.
    slots = torch.tensor([-1, 255, 256, 7, 128], device="npu")
    table = torch.tensor([[1]], dtype=torch.int32, device="npu")
    lengths = torch.tensor([128], dtype=torch.int32, device="npu")
    # Dense preparation uses the request table and lengths.
    indices = torch.empty((1, 4), dtype=torch.int32, device="npu")
    pages, destinations, _ = prepare_union_pages(2, slots, indices, lengths - 1, lengths, lengths * 0, table, 1)
    assert pages.tolist() == [1]
    assert destinations.tolist() == [-1, 127, -1, -1, 0]


@requires_a5
def test_invalid_page_entries_and_empty_materialization_stay_safe():
    slots = torch.tensor([-1, -1], device="npu")
    table = torch.tensor([[-1, 99, 1], [-1, -1, -1]], dtype=torch.int32, device="npu")
    lengths = torch.tensor([300, 0], dtype=torch.int32, device="npu")
    positions = torch.tensor([258, -1], dtype=torch.int32, device="npu")
    requests = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    indices = torch.tensor([[0, 33, 64, -1, -1, -1, -1], [-1] * 7], dtype=torch.int32, device="npu")

    dense_pages, _, _ = prepare_union_pages(2, slots, indices, positions, lengths, requests, table, 3)
    sparse_pages, _, _ = prepare_union_pages(2, slots, indices, positions, lengths, requests, table, 0)
    assert dense_pages.tolist() == [1]
    assert sparse_pages.tolist() == [1]

    empty_table = torch.full((1, 2), -1, dtype=torch.int32, device="npu")
    neg_pos = torch.tensor([-1], dtype=torch.int32, device="npu")
    empty_pages, empty_current, _ = prepare_union_pages(
        2, slots[:1], indices[:1], neg_pos, lengths[1:], requests[:1], empty_table, 0
    )
    assert empty_pages.numel() == 0
    dummy_k = torch.empty((2, 128, 1, 192), dtype=torch.float8_e4m3fn, device="npu")
    dummy_ks = torch.empty((2, 128, 1, 6), dtype=torch.uint8, device="npu")
    dummy_vs = torch.empty((2, 2, 1, 384), dtype=torch.uint8, device="npu")
    curr = torch.full((1, 1, 192), float("nan"), dtype=torch.bfloat16, device="npu")
    out_k, out_v = materialize_prepared_pages(
        (dummy_k, dummy_k, dummy_ks, dummy_vs), (curr, curr), empty_pages, empty_current
    )
    assert out_k.shape == out_v.shape == (1, 128, 1, 192)
    assert torch.all(out_k == 0) and torch.all(out_v == 0)


def _layer_cache(num_pages, dim, slots, generator):
    shape = (num_pages, 128, 1, dim)
    key = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    value = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    packed_k, k_scales = torch_npu.npu_dynamic_mx_quant(key.npu(), dst_type=torch.float8_e4m3fn)
    k_scales = k_scales.view(torch.uint8).reshape(*shape[:-1], dim // 32)
    channel_bytes = torch.randint(124, 130, (dim,), dtype=torch.uint8, generator=generator)
    channel_scale = torch.exp2(channel_bytes.float() - 127)
    packed_v = (value.float() / channel_scale).to(torch.float8_e4m3fn)
    v_scales = channel_bytes.repeat_interleave(2).expand(num_pages, 2, 1, dim * 2).contiguous()
    cache = packed_k, packed_v.npu(), k_scales, v_scales.npu()

    # Decode the full physical pool independently. Preserve original BF16 values for
    # rows written by this chunk, including the partial page shared with history.
    reference_k = (
        packed_k.cpu().float() * torch.exp2(k_scales.cpu().float() - 127).repeat_interleave(32, -1)
    ).bfloat16()
    reference_v = (packed_v.float() * channel_scale).bfloat16()
    current_k, current_v = key.flatten(0, 1)[slots], value.flatten(0, 1)[slots]
    reference_k.flatten(0, 1)[slots] = current_k
    reference_v.flatten(0, 1)[slots] = current_v
    return cache, (current_k.npu(), current_v.npu()), (reference_k.npu(), reference_v.npu())


@requires_a5
@pytest.mark.parametrize("head_dim", [192, 256])
@torch.inference_mode()
def test_two_layers_share_dense_layout_with_independent_kv(head_dim):
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401

    generator = torch.Generator().manual_seed(453)
    counts = [515, 257]
    history = [389, 131]
    rows = sum(counts)
    lengths = torch.tensor([h + c for h, c in zip(history, counts)], dtype=torch.int32)
    positions = torch.cat([torch.arange(h, h + c, dtype=torch.int32) for h, c in zip(history, counts)])
    requests = torch.repeat_interleave(torch.arange(2, dtype=torch.int32), torch.tensor(counts))
    columns = (max(lengths.tolist()) + 127) // 128
    num_pages = 2 * columns
    table = torch.randperm(num_pages, generator=generator).int().reshape(2, columns)
    slots = (128 * table[requests.long(), positions.long() // 128] + positions % 128).long()

    table, requests, positions, lengths = (t.npu() for t in (table, requests, positions, lengths))
    starts = torch.tensor([0, counts[0], rows], dtype=torch.int32)
    plan = prepare_qsa_union_batches(
        build_qsa_request_plan(starts, rows, torch.ones(2, dtype=torch.bool)), positions + 1, lengths, table
    )
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=table,
        slot_mapping=slots.npu(),
        qsa_request_plan=plan,
        qsa_dense_page_layouts={},
    )
    impl = AscendQSAImpl(12, head_dim, head_dim**-0.5, 1, "mxfp8")
    query = torch.randn(rows, 12, head_dim, dtype=torch.bfloat16, generator=generator).npu()
    first_layout = None
    for layer_idx in range(2):
        cache, current_kv, (reference_k, reference_v) = _layer_cache(num_pages, head_dim, slots, generator)
        # Layer-specific selections include both history and current tokens.
        indices = torch.full((rows, 515), -1, dtype=torch.int32)
        for row, position in enumerate(positions.tolist()):
            groups = torch.randperm((position + 1) // 4, generator=generator)[:140]
            indices[row, : len(groups)] = groups
        indices = indices.npu()
        layer = SimpleNamespace(indexer=SimpleNamespace(token_topk=2048, compress_ratio=4), topk_indices_buffer=indices)
        expected = dispatch_qsa_attention(
            query, reference_k, reference_v, indices, table, requests, positions, lengths, torch.empty_like(query), plan
        )
        actual = impl.forward(
            layer,
            query,
            cache,
            metadata,
            torch.empty_like(query),
            token_to_req=requests,
            logical_positions=positions,
            seq_lens=lengths,
            current_kv=current_kv,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        (layout,) = metadata.qsa_dense_page_layouts.values()
        if layer_idx == 0:
            first_layout = layout
        else:
            assert layout is first_layout


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")
@pytest.mark.parametrize(("heads", "dim"), [(1, 192), (1, 256), (2, 256)])
@torch.inference_mode()
def test_int8_union_pages_restore_history_and_overlay_fresh_bf16_rows(heads, dim):
    pages, page_size = 4, 128
    generator = torch.Generator().manual_seed(19)
    backing = torch.randint(-128, 128, (pages, 2, page_size, heads, dim), generator=generator, dtype=torch.int8).npu()
    key, value = backing.unbind(dim=1)
    k_scale = torch.rand(pages, heads, page_size, generator=generator).mul_(0.1).npu()
    v_scale = torch.rand(heads, dim, generator=generator).mul_(0.1).npu()
    fresh = torch.randn(4, 2, heads, dim, generator=generator, dtype=torch.bfloat16).npu()
    current_kv = fresh.unbind(1)
    selection = torch.tensor([0, 3], device="npu")
    destinations = torch.tensor([page_size + 19, page_size - 1, 0, -1], dtype=torch.int32, device="npu")

    actual_k, actual_v = materialize_prepared_pages(
        (key, value, k_scale), current_kv, selection, destinations, v_scale=v_scale
    )
    direct_k, direct_v = materialize_int8_union_pages(
        (key, value, k_scale), current_kv, selection, destinations, v_scale
    )
    expected_k = (key[selection].float() * k_scale[selection].transpose(1, 2).unsqueeze(-1)).bfloat16()
    expected_v = (value[selection].float() * v_scale).bfloat16()
    valid = destinations[:3].long()
    expected_k.flatten(0, 1)[valid] = current_kv[0][:3]
    expected_v.flatten(0, 1)[valid] = current_kv[1][:3]
    torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)
    torch.testing.assert_close(direct_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(direct_v, expected_v, rtol=0, atol=0)
