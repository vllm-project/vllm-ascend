# SPDX-License-Identifier: Apache-2.0
"""Single-card A2/A3 INT8 C8 end-to-end operator test for Qwen4Exp QSA."""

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
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import (  # noqa: E402
    prepare_qli_query,
    qli_padded_query_heads,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_compress_groups_with_ratio  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.quantize_qsa_query import quantize_qsa_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_rows import store_qsa_c8_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION),
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)


def _dense_ref(query, kc, vc, ks, table, lengths, v_scale):
    cq, sq = quantize_qsa_rows(query.cpu())
    q = cq.float() * sq.unsqueeze(-1)
    kc_c, vc_c, ks_c = kc.cpu(), vc.cpu(), ks.squeeze(-1).cpu().transpose(1, 2)
    if kc_c.shape[2] == 128:
        kc_c, vc_c = kc_c.transpose(1, 2), vc_c.transpose(1, 2)
    repeat = query.shape[1] // kc_c.shape[2]
    out = torch.zeros_like(q)
    for row, length in enumerate(lengths):
        tok = torch.arange(length)
        page = table[row, tok // 128].long().cpu()
        keys = (kc_c[page, tok % 128].float() * ks_c[page, tok % 128].unsqueeze(-1)).repeat_interleave(repeat, 1)
        vals = (vc_c[page, tok % 128].float() * v_scale.cpu()).repeat_interleave(repeat, 1)
        score = torch.einsum("hd,shd->hs", q[row], keys) / query.shape[-1] ** 0.5
        exp = (score - score.amax(-1, keepdim=True)).exp()
        out[row] = torch.einsum("hs,shd->hd", (exp * 127).round() / 127, vals) / exp.sum(-1, keepdim=True)
    return out


@pytest.mark.parametrize("dim", [128, 256])
@torch.inference_mode()
def test_quantize_qsa_query(dim):
    init_device_properties_triton()
    # Twenty rows exercise the final partial 16-row tile and a non-contiguous query.
    query = torch.randn(5, dim, 4, dtype=torch.bfloat16).transpose(1, 2)
    query[0, 0].zero_()
    query[0, 1, :5] = torch.tensor([127, 0.5, 1.5, -0.5, -1.5])
    # Compare against device FP32 division. A one-ULP CPU scale difference can
    # move a halfway value across the round-to-nearest-even boundary.
    query = query.npu()
    expected_codes, expected_scales = quantize_qsa_rows(query)
    codes, scales = quantize_qsa_query(query)
    assert codes[0, 1, :5].cpu().tolist() == [127, 0, 2, 0, -2]
    torch.testing.assert_close(codes.cpu(), expected_codes.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(scales.cpu(), expected_scales.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(("heads", "padded"), [(4, 4), (5, 8), (16, 16), (17, 32), (64, 64)])
@torch.inference_mode()
def test_prepare_qli_query(heads, padded):
    init_device_properties_triton()
    query = torch.randn(3, 128, heads, dtype=torch.bfloat16).transpose(1, 2)
    query = query.npu()
    expected_codes, expected_scales = quantize_qsa_rows(query)
    codes, scales, weights = prepare_qli_query(query)
    assert codes.shape == (3, padded, 128)
    torch.testing.assert_close(codes[:, :heads].cpu(), expected_codes.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(scales[:, :heads].cpu(), expected_scales.half().cpu(), rtol=0, atol=0)
    expected_weights = torch.zeros(3, padded, dtype=torch.float16)
    expected_weights[:, :heads] = query.shape[-1] ** -0.5
    torch.testing.assert_close(weights.cpu(), expected_weights, rtol=0, atol=0)
    if heads < padded:
        assert not codes[:, heads:].cpu().any()
        assert (scales[:, heads:].cpu() == 1).all()


@torch.inference_mode()
def test_prepare_qli_metadata_inputs():
    table = torch.arange(12, dtype=torch.int32).view(2, 6)[:, ::2]
    requests = torch.tensor([0, 0, 1, -1], dtype=torch.int32)
    positions = torch.tensor([2, 3, 15, -1], dtype=torch.int32)
    lengths = torch.tensor([8, 11], dtype=torch.int32)
    cu_q, visible, pages = prepare_qli_metadata_inputs(
        table.npu(), requests.npu(), positions.npu(), lengths.npu(), compress_ratio=4
    )
    torch.testing.assert_close(cu_q.cpu(), torch.arange(5, dtype=torch.int32))
    torch.testing.assert_close(visible.cpu(), torch.tensor([0, 1, 2, 0], dtype=torch.int32))
    torch.testing.assert_close(pages.cpu(), table[requests.long()])


@torch.inference_mode()
def test_store_indexer_rows_across_pages():
    init_device_properties_triton()
    cache = torch.zeros(2, 32, 1, 132, dtype=torch.int8)
    rows = torch.randn(4, 1, 128, dtype=torch.bfloat16)
    slots = torch.tensor([-1, 31, 32, 64])
    actual = cache.npu()
    store_qsa_c8_rows(actual, slots.npu(), rows.npu())
    codes, scales = qsa_int8_c8_indexer_cache_views(cache)
    expected_codes, expected_scales = quantize_qsa_rows(rows[1:3].npu())
    codes[0, 31], codes[1, 0] = expected_codes.cpu().unbind()
    scales[0, 31], scales[1, 0] = expected_scales.half().cpu().unbind()
    torch.testing.assert_close(actual.cpu(), cache, rtol=0, atol=0)


@pytest.mark.parametrize("is_hnd", [False, True])
@torch.inference_mode()
def test_store_kv_rows_across_pages(is_hnd):
    init_device_properties_triton()
    keys = torch.randn(4, 2, 128, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    v_scale = torch.linspace(0.01, 0.04, 256).view(2, 128)
    slots = torch.tensor([-1, 127, 128, 256])
    page_shape = (2, 128, 128) if is_hnd else (128, 2, 128)
    cache = torch.zeros(2, 2, *page_shape, dtype=torch.int8)
    scales = torch.zeros(2, 2, 128)
    actual, actual_scales = cache.npu(), scales.npu()
    store_qsa_c8_kv_rows(
        actual[:, 0], actual[:, 1], actual_scales, slots.npu(), keys.npu(), values.npu(), v_scale.npu()
    )
    k_codes, k_scales = quantize_qsa_rows(keys[1:3].npu())
    v_codes = quantize_qsa_values(values[1:3].npu(), v_scale.npu())
    for row, (page, offset) in enumerate(((0, 127), (1, 0))):
        if is_hnd:
            cache[page, 0, :, offset] = k_codes[row].cpu()
            cache[page, 1, :, offset] = v_codes[row].cpu()
        else:
            cache[page, 0, offset] = k_codes[row].cpu()
            cache[page, 1, offset] = v_codes[row].cpu()
        scales[page, :, offset] = k_scales[row].cpu()
    torch.testing.assert_close(actual.cpu(), cache, rtol=0, atol=0)
    torch.testing.assert_close(actual_scales.cpu(), scales, rtol=0, atol=0)


@pytest.mark.parametrize(("kv_heads", "is_hnd"), [(1, False), (2, True)])
@torch.inference_mode()
def test_qwen4_exp_c8_end_to_end(kv_heads, is_hnd):
    init_device_properties_triton()
    torch.manual_seed(2)
    rows, dim = 2, 256

    # 1. Strided INT8 KV store + fused/unfused indexer C8 store
    page_axes = (kv_heads, 128) if is_hnd else (128, kv_heads)
    backing = torch.zeros(4, 2, *page_axes, dim, dtype=torch.int8, device="npu")
    kc, vc = backing[:, 0], backing[:, 1]
    ks = torch.empty(4, kv_heads, 128, 1, dtype=torch.float32, device="npu")
    v_scale, p_scale = torch.rand(kv_heads, dim, device="npu") * 0.01 + 0.01, torch.tensor([127.0], device="npu")
    k_in = torch.randn(512, kv_heads, dim, dtype=torch.bfloat16, device="npu")
    v_in = torch.randn(512, kv_heads, dim, dtype=torch.bfloat16, device="npu")
    store_qsa_c8_kv_rows(kc, vc, ks, torch.arange(512, device="npu"), k_in, v_in, v_scale)
    first_kc = kc[0, :, 0] if is_hnd else kc[0, 0]
    first_vc = vc[0, :, 0] if is_hnd else vc[0, 0]
    torch.testing.assert_close(first_kc.cpu(), quantize_qsa_rows(k_in[:1])[0][0].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(first_vc.cpu(), quantize_qsa_values(v_in[:1], v_scale)[0].cpu(), rtol=0, atol=0)

    fused, unfused = (
        torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu"),
        torch.zeros((1, 32, 1, 132), dtype=torch.int8, device="npu"),
    )
    raw_k = torch.randn(1, 1, 128, dtype=torch.bfloat16, device="npu").repeat(4, 1, 1)
    cargs = (
        raw_k,
        torch.zeros((4, 1, 3), dtype=torch.int64, device="npu"),
        torch.zeros((1, 768, 1, 128), dtype=torch.bfloat16, device="npu"),
        torch.zeros((1, 1), dtype=torch.int32, device="npu"),
        torch.zeros(4, dtype=torch.int32, device="npu"),
        torch.tensor([0, 4], dtype=torch.int32, device="npu"),
        torch.arange(4, dtype=torch.int32, device="npu"),
        torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu"),
        4,
        torch.zeros((1, 768, 1, 3), dtype=torch.int64, device="npu"),
    )
    pooled = qsa_compress_groups_with_ratio(*cargs)[0].float()  # type: ignore[index]
    store_qsa_c8_rows(
        unfused, cargs[7], (pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + 1e-6) * 2.0).bfloat16()
    )
    rotary = torch.cat((torch.ones(8, 32), torch.zeros(8, 32)), dim=-1).to(dtype=torch.bfloat16, device="npu")
    qsa_compress_groups_with_ratio(
        *cargs,
        norm_weight=torch.ones(128, dtype=torch.bfloat16, device="npu"),
        rotary_cache=rotary,
        compressed_cache=fused,
        norm_eps=1e-6,
    )
    torch.testing.assert_close(fused.cpu(), unfused.cpu(), rtol=0, atol=0)

    # 2. 4-head QLI query prep & top-k selection
    qli_q = torch.randn(rows, 128, 4, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    codes, _, _ = prepare_qli_query(qli_q)
    assert codes.shape == (rows, qli_padded_query_heads(4), 128)
    idx_cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    store_qsa_c8_rows(
        idx_cache, torch.arange(128, device="npu"), torch.randn(128, 1, 128, dtype=torch.bfloat16, device="npu")
    )
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")
    reqs = torch.arange(rows, dtype=torch.int32, device="npu")
    init_lens = [131, 137]
    lengths = torch.tensor(init_lens, dtype=torch.int32, device="npu")
    positions = lengths - 1
    meta = SimpleNamespace(
        num_actual_tokens=rows,
        num_prefills=0,
        decode_query_len=1,
        max_query_len=1,
        block_table=table,
        slot_mapping=torch.arange(rows, device="npu"),
        token_to_req=reqs,
        logical_positions=positions,
        seq_lens=lengths,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="npu"),
    )
    compact = qsa_select_paged_tokens_lightning_v2(qli_q, idx_cache, meta, 2048, 4)[:, :515]
    torch.testing.assert_close(compact[0, :32].cpu().sort().values, torch.arange(32, dtype=torch.int32))

    # 3. INT8 GBSA attention (eager + NPUGraph replay)
    query, output = (
        torch.randn(rows, 4, dim, dtype=torch.bfloat16, device="npu"),
        torch.empty((rows, 4, dim), dtype=torch.bfloat16, device="npu"),
    )
    out = qsa_int8_c8_attention(
        query, kc, vc, compact, table, reqs, positions, lengths, output, v_scale, p_scale, key_scales=ks
    )
    torch.testing.assert_close(
        out.float().cpu(), _dense_ref(query, kc, vc, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )
    if is_hnd:
        nhd_out = torch.empty_like(output)
        qsa_int8_c8_attention(
            query,
            kc.transpose(1, 2).contiguous(),
            vc.transpose(1, 2).contiguous(),
            compact,
            table,
            reqs,
            positions,
            lengths,
            nhd_out,
            v_scale,
            p_scale,
            key_scales=ks,
        )
        torch.testing.assert_close(out, nhd_out, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        qsa_int8_c8_attention(
            query, kc, vc, compact, table, reqs, positions, lengths, output, v_scale, p_scale, key_scales=ks
        )
    query.mul_(0.75)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.float().cpu(), _dense_ref(query, kc, vc, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )

    # 4. Union BF16 page materialization (including skipped -1 restore page)
    cur_k, cur_v = k_in[:2], v_in[:2]
    dest = torch.tensor([128, 259, -1], dtype=torch.int32, device="npu")
    part_k, _ = materialize_prepared_pages(
        (kc, vc, ks),
        (cur_k, cur_v),
        torch.tensor([3, 1, 2], device="npu"),
        dest,
        v_scale=v_scale,
        restore_indices=torch.tensor([2, -1, 0], dtype=torch.int32, device="npu"),
    )
    if is_hnd:
        exp_k0 = (kc[3].float() * ks[3]).bfloat16()
        torch.testing.assert_close(part_k[0], exp_k0, rtol=0, atol=0)
        torch.testing.assert_close(part_k[1, :, 0], cur_k[0], rtol=0, atol=0)
        assert not part_k[1, :, 1:].any()
    else:
        exp_k0 = (kc[3].float() * ks[3, :, :, 0].transpose(0, 1).unsqueeze(-1)).bfloat16()
        torch.testing.assert_close(part_k[0], exp_k0, rtol=0, atol=0)
        torch.testing.assert_close(part_k[1, 0], cur_k[0], rtol=0, atol=0)
        assert not part_k[1, 1:].any()
