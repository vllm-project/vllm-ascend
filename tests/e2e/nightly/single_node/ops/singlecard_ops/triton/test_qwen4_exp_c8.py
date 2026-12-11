# SPDX-License-Identifier: Apache-2.0
"""Single-card A2/A3 INT8 C8 operator tests for Qwen4Exp QSA."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: E402,F401

enable_custom_op()

from vllm_ascend.models.qwen4_exp.c8_formats import (  # noqa: E402
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
    quantize_qsa_values,
)
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.c8 import (  # noqa: E402
    prepare_qli_metadata_inputs,
    prepare_qli_query,
    qli_padded_query_heads,
    store_qsa_c8_kv_rows,
    store_qsa_c8_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_compress_groups_with_ratio  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import (  # noqa: E402
    _mark_pages,
    _mark_pages_vectorized,
    materialize_prepared_pages,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION),
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)


@pytest.fixture(scope="module", autouse=True)
def _initialize_triton():
    init_device_properties_triton()


@torch.inference_mode()
def test_c8_store_rounding_strides_and_invalid_slots():
    torch.manual_seed(1)
    backing = torch.full((4, 2, 128, 1, 256), 19, dtype=torch.int8, device="npu")
    k_cache, v_cache = backing[:, 0], backing[:, 1]
    k_scales = torch.full((4, 1, 128, 1), 0.25, dtype=torch.float32, device="npu")
    v_scale = torch.rand(1, 256, device="npu") * 0.1 + 0.01
    k_rows = torch.randn(6, 1, 256, dtype=torch.bfloat16, device="npu")
    v_rows = torch.randn(6, 1, 256, dtype=torch.bfloat16, device="npu") * 100
    # Include exact halfway and near-halfway values on row 0 to verify round-to-nearest-even parity.
    k_rows[0, 0, :6] = torch.tensor([127.0, -127.0, 0.5, 1.5, 2.5, 3.5], dtype=torch.bfloat16, device="npu")
    v_scale[0, :4] = 1.0
    v_rows[0, 0, :4] = torch.tensor([0.5, 1.5, 2.5, -3.5], dtype=torch.bfloat16, device="npu")
    slots = torch.tensor([0, 127, 128, 511, -1, 512], dtype=torch.int64, device="npu")
    store_qsa_c8_kv_rows(k_cache, v_cache, k_scales, slots, k_rows, v_rows, v_scale)
    ref_k_codes, ref_k_scales = quantize_qsa_rows(k_rows)
    ref_v_codes = quantize_qsa_values(v_rows, v_scale)
    for row, slot in enumerate((0, 127, 128, 511)):
        page, off = divmod(slot, 128)
        torch.testing.assert_close(k_cache[page, off].cpu(), ref_k_codes[row].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(v_cache[page, off].cpu(), ref_v_codes[row].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(k_scales[page, :, off, 0].cpu(), ref_k_scales[row].cpu())
    assert (k_cache[2].cpu() == 19).all() and (v_cache[2].cpu() == 19).all()

    idx_raw = torch.full((4, 2, 32, 1, 132), 19, dtype=torch.int8, device="npu")
    idx_cache = idx_raw[:, 1]
    idx_rows = torch.randn(4, 1, 128, dtype=torch.bfloat16, device="npu")
    idx_rows[0, 0, :6] = torch.tensor([127.0, -127.0, 0.5, 1.5, 2.5, 3.5], dtype=torch.bfloat16, device="npu")
    idx_slots = torch.tensor([0, 31, 32, -1], dtype=torch.int64, device="npu")
    store_qsa_c8_rows(idx_cache, idx_slots, idx_rows)
    idx_codes, idx_scales = qsa_int8_c8_indexer_cache_views(idx_cache)
    ref_idx_codes, ref_idx_scales = quantize_qsa_rows(idx_rows)
    for row, slot in enumerate((0, 31, 32)):
        page, off = divmod(slot, 32)
        torch.testing.assert_close(idx_codes[page, off].cpu(), ref_idx_codes[row].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(idx_scales[page, off].cpu(), ref_idx_scales[row].half().cpu())

    # Verify fused _compress_qsa_groups_kernel (FUSE_C8_STORE=True) matches unfused store_qsa_c8_rows.
    fused_cache = torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu")
    unfused_cache = torch.zeros_like(fused_cache)
    raw_k = torch.repeat_interleave(idx_rows[:1], 4, dim=0)
    raw_pos = torch.zeros((4, 1, 3), dtype=torch.int64, device="npu")
    ring_k = torch.zeros((1, 768, 1, 128), dtype=torch.bfloat16, device="npu")
    ring_pos = torch.zeros((1, 768, 1, 3), dtype=torch.int64, device="npu")
    norm_w = torch.ones(128, dtype=torch.bfloat16, device="npu")
    rotary = torch.cat((torch.ones(8, 32), torch.zeros(8, 32)), dim=-1).to(dtype=torch.bfloat16, device="npu")
    btable = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    t2req = torch.zeros(4, dtype=torch.int32, device="npu")
    cu_q = torch.tensor([0, 4], dtype=torch.int32, device="npu")
    lpos = torch.arange(4, dtype=torch.int32, device="npu")
    cslots = torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu")
    unfused_res = qsa_compress_groups_with_ratio(raw_k, raw_pos, ring_k, btable, t2req, cu_q, lpos, cslots, 4, ring_pos)
    assert unfused_res is not None
    pooled, _ = unfused_res
    weight = 1.0 + norm_w.float()
    normed = (pooled.float() * torch.rsqrt(pooled.float().pow(2).mean(-1, keepdim=True) + 1e-6) * weight).bfloat16()
    store_qsa_c8_rows(unfused_cache, cslots, normed)
    qsa_compress_groups_with_ratio(
        raw_k,
        raw_pos,
        ring_k,
        btable,
        t2req,
        cu_q,
        lpos,
        cslots,
        4,
        ring_pos,
        norm_weight=norm_w,
        rotary_cache=rotary,
        compressed_cache=fused_cache,
        norm_eps=1e-6,
    )
    f_codes, f_scales = qsa_int8_c8_indexer_cache_views(fused_cache)
    u_codes, u_scales = qsa_int8_c8_indexer_cache_views(unfused_cache)
    torch.testing.assert_close(f_codes[0, 0].cpu(), u_codes[0, 0].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(f_scales[0, 0].cpu(), u_scales[0, 0].cpu(), rtol=0, atol=0)


def _dense_reference(query, key_cache, value_cache, key_scales, table, lengths, v_scale):
    codes_q, scales_q = quantize_qsa_rows(query.cpu())
    q = codes_q.float() * scales_q.unsqueeze(-1)
    kc, vc = key_cache.cpu(), value_cache.cpu()
    ks = (key_scales.squeeze(-1) if key_scales.ndim == 4 else key_scales).cpu().transpose(1, 2)
    expected = torch.zeros_like(q)
    repeats = query.shape[1] // kc.shape[2]
    for row, length in enumerate(lengths):
        token = torch.arange(length)
        page = table[row, token // 128].long().cpu()
        keys = (kc[page, token % 128].float() * ks[page, token % 128].unsqueeze(-1)).repeat_interleave(repeats, 1)
        values = (vc[page, token % 128].float() * v_scale.cpu()).repeat_interleave(repeats, 1)
        score = torch.einsum("hd,shd->hs", q[row], keys) / query.shape[-1] ** 0.5
        exp = (score - score.amax(-1, keepdim=True)).exp()
        expected[row] = torch.einsum("hs,shd->hd", (exp * 127).round() / 127, values) / exp.sum(-1, keepdim=True)
    return expected


@torch.inference_mode()
def test_c8_attention_eager_and_graph_replay():
    torch.manual_seed(2)
    row_count, kv_heads, query_heads, dim = 4, 1, 4, 256
    query = torch.randn(row_count, query_heads, dim, dtype=torch.bfloat16, device="npu")
    backing = torch.zeros(4, 2, 128, kv_heads, dim, dtype=torch.int8, device="npu")
    key_cache, value_cache = backing[:, 0], backing[:, 1]
    key_scales = torch.empty(4, kv_heads, 128, 1, dtype=torch.float32, device="npu")
    v_scale = torch.rand(kv_heads, dim, device="npu") * 0.01 + 0.01
    p_scale = torch.tensor([127.0], device="npu")
    store_qsa_c8_kv_rows(
        key_cache,
        value_cache,
        key_scales,
        torch.arange(512, dtype=torch.int64, device="npu"),
        torch.randn(512, kv_heads, dim, dtype=torch.bfloat16, device="npu"),
        torch.randn(512, kv_heads, dim, dtype=torch.bfloat16, device="npu"),
        v_scale,
    )
    row_indices = torch.arange(row_count, dtype=torch.int32, device="npu")
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")[row_indices.long() % 2]
    initial_lengths = [131 + row for row in range(row_count)]
    lengths = torch.tensor(initial_lengths, dtype=torch.int32, device="npu")
    positions = lengths - 1
    compact = torch.full((row_count, 515), -1, dtype=torch.int32, device="npu")

    def fill_compact(lens: list[int]) -> None:
        compact.fill_(-1)
        for r, length in enumerate(lens):
            complete = length // 4
            compact[r, :complete] = torch.arange(complete, dtype=torch.int32, device="npu")
            tail = length % 4
            if tail:
                compact[r, 512 : 512 + tail] = torch.arange(complete * 4, length, dtype=torch.int32, device="npu")

    fill_compact(initial_lengths)
    output = torch.empty_like(query)

    def run():
        return qsa_int8_c8_attention(
            query,
            key_cache,
            value_cache,
            compact,
            table,
            row_indices,
            positions,
            lengths,
            output,
            v_scale,
            p_scale,
            key_scales=key_scales,
        )

    torch.testing.assert_close(
        run().float().cpu(),
        _dense_reference(query, key_cache, value_cache, key_scales, table, initial_lengths, v_scale),
        rtol=2e-2,
        atol=2e-2,
    )
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    query.mul_(0.75)
    replay_lengths = [129 + row for row in range(row_count)]
    lengths.copy_(torch.tensor(replay_lengths, dtype=torch.int32, device="npu"))
    positions.copy_(lengths - 1)
    fill_compact(replay_lengths)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.float().cpu(),
        _dense_reference(query, key_cache, value_cache, key_scales, table, replay_lengths, v_scale),
        rtol=2e-2,
        atol=2e-2,
    )


@torch.inference_mode()
def test_c8_qli_query_and_selection():
    query = torch.randn(2, 128, 4, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    codes, scales, weights = prepare_qli_query(query)
    ref_codes, ref_scales = quantize_qsa_rows(query)
    assert codes.shape == (2, qli_padded_query_heads(4), 128)
    torch.testing.assert_close(codes, ref_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scales.half(), rtol=0, atol=0)
    torch.testing.assert_close(weights, torch.full_like(ref_scales.half(), 1 / math.sqrt(128)))

    cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    store_qsa_c8_rows(
        cache,
        torch.arange(128, dtype=torch.int64, device="npu"),
        torch.randn(128, 1, 128, dtype=torch.bfloat16, device="npu"),
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_prefills=0,
        decode_query_len=1,
        max_query_len=1,
        block_table=torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu"),
        slot_mapping=torch.arange(2, dtype=torch.int64, device="npu"),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        logical_positions=torch.tensor([130, 136], dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([131, 137], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="npu"),
    )
    selected = qsa_select_paged_tokens_lightning_v2(
        query,
        cache,
        attn_metadata,
        2048,
        4,
    ).cpu()
    for row, groups in enumerate((32, 34)):
        torch.testing.assert_close(selected[row, :groups].sort().values, torch.arange(groups, dtype=torch.int32))
        assert (selected[row, groups:512] == -1).all()

    meta_table = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32, device="npu")
    meta_req = torch.tensor([0, 1, -1, 2], dtype=torch.int32, device="npu")
    meta_pos = torch.tensor([3, 4, -1, 7], dtype=torch.int32, device="npu")
    meta_lens = torch.tensor([8, 3, 7], dtype=torch.int32, device="npu")
    npu_cu, npu_vis, npu_rt = prepare_qli_metadata_inputs(meta_table, meta_req, meta_pos, meta_lens, 4)
    ref_cu, ref_vis, ref_rt = prepare_qli_metadata_inputs(
        meta_table.cpu(), meta_req.cpu(), meta_pos.cpu(), meta_lens.cpu(), 4
    )
    torch.testing.assert_close(npu_cu.cpu(), ref_cu)
    torch.testing.assert_close(npu_vis.cpu(), ref_vis)
    torch.testing.assert_close(npu_rt.cpu(), ref_rt)


@torch.inference_mode()
def test_c8_union_page_materialization():
    pages, page_size, heads, dim = 4, 128, 2, 256
    generator = torch.Generator().manual_seed(19)
    backing = torch.randint(-128, 128, (pages, 2, page_size, heads, dim), generator=generator, dtype=torch.int8).npu()
    key, value = backing.unbind(dim=1)
    k_scale = torch.rand(pages, heads, page_size, 1, generator=generator).mul_(0.1).npu()
    v_scale = torch.rand(heads, dim, generator=generator).mul_(0.1).npu()
    fresh = torch.randn(4, 2, heads, dim, generator=generator, dtype=torch.bfloat16).npu()
    current_kv = fresh.unbind(1)
    selection = torch.tensor([0, 3], device="npu")
    destinations = torch.tensor([page_size + 19, page_size - 1, 0, -1], dtype=torch.int32, device="npu")

    unified_k, unified_v = materialize_prepared_pages(
        (key, value, k_scale), current_kv, selection, destinations, v_scale=v_scale
    )
    ks_3d = k_scale.squeeze(-1)
    expected_k = (key[selection].float() * ks_3d[selection].transpose(1, 2).unsqueeze(-1)).bfloat16()
    expected_v = (value[selection].float() * v_scale).bfloat16()
    valid = destinations[:3].long()
    expected_k.flatten(0, 1)[valid] = current_kv[0][:3]
    expected_v.flatten(0, 1)[valid] = current_kv[1][:3]
    torch.testing.assert_close(unified_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(unified_v, expected_v, rtol=0, atol=0)

    # Exercise _restore_int8_pages(USE_RESTORE_INDICES=True) with -1 and a non-identity permutation.
    perm_pages = torch.tensor([3, 1, 2], dtype=torch.int64, device="npu")
    restore_indices = torch.tensor([2, -1, 0], dtype=torch.int32, device="npu")
    perm_dest = torch.tensor([page_size, page_size + 5, 2 * page_size + 3, -1], dtype=torch.int32, device="npu")
    part_k, part_v = materialize_prepared_pages(
        (key, value, k_scale),
        current_kv,
        perm_pages,
        perm_dest,
        v_scale=v_scale,
        restore_indices=restore_indices,
    )
    exp_k0 = (key[3].float() * ks_3d[3].transpose(0, 1).unsqueeze(-1)).bfloat16()
    exp_v0 = (value[3].float() * v_scale).bfloat16()
    exp_k1 = torch.zeros_like(exp_k0)
    exp_v1 = torch.zeros_like(exp_v0)
    exp_k1[0] = current_kv[0][0]
    exp_v1[0] = current_kv[1][0]
    exp_k1[5] = current_kv[0][1]
    exp_v1[5] = current_kv[1][1]
    exp_k2 = (key[2].float() * ks_3d[2].transpose(0, 1).unsqueeze(-1)).bfloat16()
    exp_v2 = (value[2].float() * v_scale).bfloat16()
    exp_k2[3] = current_kv[0][2]
    exp_v2[3] = current_kv[1][2]
    torch.testing.assert_close(part_k[0], exp_k0, rtol=0, atol=0)
    torch.testing.assert_close(part_v[0], exp_v0, rtol=0, atol=0)
    torch.testing.assert_close(part_k[1], exp_k1, rtol=0, atol=0)
    torch.testing.assert_close(part_v[1], exp_v1, rtol=0, atol=0)
    torch.testing.assert_close(part_k[2], exp_k2, rtol=0, atol=0)
    torch.testing.assert_close(part_v[2], exp_v2, rtol=0, atol=0)

    # Verify NPU parity between Triton `_mark_pages` and `_mark_pages_vectorized`.
    mark_indices = torch.tensor(
        [[0, 33, 99, -1, 0, 0, 0], [1, 32, -1, -1, 0, 0, 0], [0, 31, -1, -1, 0, 0, 0]],
        dtype=torch.int32,
        device="npu",
    )
    mark_pos = torch.tensor([134, 129, 127], dtype=torch.int32, device="npu")
    mark_lens = torch.tensor([260, 130, 128], dtype=torch.int32, device="npu")
    mark_reqs = torch.tensor([0, 1, 2], dtype=torch.int32, device="npu")
    mark_table = torch.tensor([[5, 2, 7], [4, 6, -1], [1, 3, -1]], dtype=torch.int32, device="npu")
    used_vec = torch.zeros(8, dtype=torch.int32, device="npu")
    used_tri = torch.zeros(8, dtype=torch.int32, device="npu")
    _mark_pages_vectorized(mark_indices, mark_pos, mark_lens, mark_reqs, mark_table, used_vec, groups=4, num_pages=8)
    _mark_pages[(mark_indices.shape[0],)](
        mark_indices,
        mark_pos,
        mark_lens,
        mark_reqs,
        mark_table,
        used_tri,
        mark_indices.stride(0),
        mark_table.stride(0),
        mark_table.stride(1),
        mark_table.shape[0],
        mark_table.shape[1],
        8,
        PAGE_SIZE=GBSA_PAGE_SIZE,
        COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
        GROUPS=4,
        TILE=4,
    )
    assert torch.equal(used_tri, used_vec)
