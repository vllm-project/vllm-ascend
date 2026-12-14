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
    QSAInt8C8Spec,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
    quantize_qsa_values,
)
from vllm_ascend.models.qwen4_exp.cache_config import make_qsa_int8_c8_kernel_page_cache  # noqa: E402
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
    group_size = query.shape[1] // kc.shape[2]
    cq, sq = quantize_qsa_rows(query.cpu())
    q = cq.float() * sq.unsqueeze(-1)
    kc_c, vc_c, ks_c = kc.cpu(), vc.cpu(), ks.squeeze(-1).cpu().transpose(1, 2)
    out = torch.zeros_like(q)
    for row, length in enumerate(lengths):
        tok = torch.arange(length)
        page = table[row, tok // 128].long().cpu()
        keys = (kc_c[page, tok % 128].float() * ks_c[page, tok % 128].unsqueeze(-1)).repeat_interleave(group_size, 1)
        vals = (vc_c[page, tok % 128].float() * v_scale.cpu()).repeat_interleave(group_size, 1)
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
    expected = torch.full((2, 32, 1, 132), -7, dtype=torch.int8)
    rows = torch.randn(4, 1, 128, dtype=torch.bfloat16, device="npu")
    codes, scales = qsa_int8_c8_indexer_cache_views(expected)
    expected_codes, expected_scales = quantize_qsa_rows(rows[1:3])
    codes[0, 31], codes[1, 0] = expected_codes.cpu().unbind()
    scales[0, 31], scales[1, 0] = expected_scales.half().cpu().unbind()
    slot_backing = torch.tensor([-1, 5, 31, 9, 32, 14, 64, 20], device="npu")
    for strided in (False, True):
        slots = slot_backing[::2] if strided else slot_backing[::2].contiguous()
        assert slots.stride() == ((2,) if strided else (1,))
        actual = torch.full((2, 32, 1, 132), -7, dtype=torch.int8, device="npu")
        store_qsa_c8_rows(actual, slots, rows)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_store_kv_rows_across_pages():
    init_device_properties_triton()
    keys = torch.randn(4, 2, 128, dtype=torch.bfloat16, device="npu")
    values = torch.randn_like(keys)
    v_scale = torch.linspace(0.01, 0.04, 256, device="npu").view(2, 128)
    expected = torch.full((2, 2, 128, 2, 128), -7, dtype=torch.int8)
    expected_scales = torch.full((2, 2, 128), -3.5)
    k_codes, k_scales = quantize_qsa_rows(keys[1:3])
    v_codes = quantize_qsa_values(values[1:3], v_scale)
    for row, (page, offset) in enumerate(((0, 127), (1, 0))):
        expected[page, 0, offset] = k_codes[row].cpu()
        expected[page, 1, offset] = v_codes[row].cpu()
        expected_scales[page, :, offset] = k_scales[row].cpu()
    slot_backing = torch.tensor([-1, 5, 127, 9, 128, 14, 256, 20], device="npu")
    for strided in (False, True):
        slots = slot_backing[::2] if strided else slot_backing[::2].contiguous()
        assert slots.stride() == ((2,) if strided else (1,))
        actual = torch.full((2, 2, 128, 2, 128), -7, dtype=torch.int8, device="npu")
        actual_scales = torch.full((2, 2, 128), -3.5, device="npu")
        store_qsa_c8_kv_rows(actual[:, 0], actual[:, 1], actual_scales, slots, keys, values, v_scale)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_scales.cpu(), expected_scales, rtol=0, atol=0)


@torch.inference_mode()
def test_qwen4_exp_c8_end_to_end():
    init_device_properties_triton()
    torch.manual_seed(2)
    rows, dim = 2, 256

    # 1. Strided INT8 KV store + fused/unfused indexer C8 store
    backing = torch.zeros(4, 2, 128, 1, dim, dtype=torch.int8, device="npu")
    kc, vc = backing[:, 0], backing[:, 1]
    ks = torch.empty(4, 1, 128, 1, dtype=torch.float32, device="npu")
    v_scale, p_scale = torch.rand(1, dim, device="npu") * 0.01 + 0.01, torch.tensor([127.0], device="npu")
    k_in = torch.randn(512, 1, dim, dtype=torch.bfloat16, device="npu")
    v_in = torch.randn(512, 1, dim, dtype=torch.bfloat16, device="npu")
    store_qsa_c8_kv_rows(kc, vc, ks, torch.arange(512, device="npu"), k_in, v_in, v_scale)
    torch.testing.assert_close(kc[0, 0].cpu(), quantize_qsa_rows(k_in[:1])[0][0].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(vc[0, 0].cpu(), quantize_qsa_values(v_in[:1], v_scale)[0].cpu(), rtol=0, atol=0)

    sentinel = torch.full((1, 32, 1, 132), -7, dtype=torch.int8, device="npu")
    fused, unfused, contig_ref = sentinel.clone(), sentinel.clone(), sentinel.clone()
    raw_k = torch.randn(1, 1, 128, dtype=torch.bfloat16, device="npu").repeat(4, 1, 1)
    strided_slots = torch.tensor([-1, 5, -1, 9, -1, 14, 19, 25], dtype=torch.int64, device="npu")[::2]
    assert strided_slots.stride() == (2,)
    cargs = (
        raw_k,
        torch.zeros((4, 1, 3), dtype=torch.int64, device="npu"),
        torch.zeros((1, 768, 1, 128), dtype=torch.bfloat16, device="npu"),
        torch.zeros((1, 1), dtype=torch.int32, device="npu"),
        torch.zeros(4, dtype=torch.int32, device="npu"),
        torch.tensor([0, 4], dtype=torch.int32, device="npu"),
        torch.arange(4, dtype=torch.int32, device="npu"),
        strided_slots,
        4,
        torch.zeros((1, 768, 1, 3), dtype=torch.int64, device="npu"),
    )
    pooled = qsa_compress_groups_with_ratio(*cargs)[0].float()  # type: ignore[index]
    store_qsa_c8_rows(
        unfused, strided_slots, (pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + 1e-6) * 2.0).bfloat16()
    )
    rotary = torch.cat((torch.ones(8, 32), torch.zeros(8, 32)), dim=-1).to(dtype=torch.bfloat16, device="npu")
    norm_weight = torch.ones(128, dtype=torch.bfloat16, device="npu")
    qsa_compress_groups_with_ratio(
        *cargs,
        norm_weight=norm_weight,
        rotary_cache=rotary,
        compressed_cache=fused,
        norm_eps=1e-6,
    )
    qsa_compress_groups_with_ratio(
        *cargs[:7],
        strided_slots.contiguous(),
        *cargs[8:],
        norm_weight=norm_weight,
        rotary_cache=rotary,
        compressed_cache=contig_ref,
        norm_eps=1e-6,
    )
    torch.testing.assert_close(fused.cpu(), unfused.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(fused.cpu(), contig_ref.cpu(), rtol=0, atol=0)
    fused_codes, fused_scales = qsa_int8_c8_indexer_cache_views(fused)
    orig_codes, orig_scales = qsa_int8_c8_indexer_cache_views(sentinel)
    assert torch.equal(fused_codes[0, :19], orig_codes[0, :19])
    assert torch.equal(fused_codes[0, 20:], orig_codes[0, 20:])
    assert torch.equal(fused_scales[0, :19], orig_scales[0, :19])
    assert torch.equal(fused_scales[0, 20:], orig_scales[0, 20:])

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
    exp_k0 = (kc[3].float() * ks[3, :, :, 0].transpose(0, 1).unsqueeze(-1)).bfloat16()
    torch.testing.assert_close(part_k[0], exp_k0, rtol=0, atol=0)
    torch.testing.assert_close(part_k[1, 0], cur_k[0], rtol=0, atol=0)
    assert not part_k[1, 1:].any()


@pytest.mark.parametrize("layout", ["BLNHC", "BLHNC"])
@torch.inference_mode()
def test_c8_two_head_page_layout(layout):
    """Exercise the real interleaved C8 page pitch, including per-token K scales."""
    init_device_properties_triton()
    torch.manual_seed(41)
    heads, dim = 2, 256
    spec = QSAInt8C8Spec(block_size=128, num_kv_heads=heads, head_size=dim, head_size_v=dim, dtype=torch.int8)
    pitch = 128 * heads * (2 * dim + 4)
    kc, vc, ks = make_qsa_int8_c8_kernel_page_cache(
        torch.zeros(4 * pitch, dtype=torch.uint8, device="npu"),
        spec=spec,
        num_blocks=4,
        storage_offset=0,
        block_stride=pitch,
        kv_cache_layout=layout,
    )
    hnd = layout == "BLHNC"
    assert kc.shape == ((4, heads, 128, dim) if hnd else (4, 128, heads, dim))
    k = torch.randn(512, heads, dim, dtype=torch.bfloat16, device="npu")
    v = torch.randn_like(k)
    # Exact power-of-two scales isolate addressing from division rounding at INT8 ties.
    k.clamp_(-3, 3)
    k[..., 0] = 127.0 / 32
    vs = torch.full((heads, dim), 1.0 / 32, device="npu")
    vs[1] = 1.0 / 16
    store_qsa_c8_kv_rows(kc, vc, ks, torch.arange(512, device="npu"), k, v, vs)
    k_codes, scales = quantize_qsa_rows(k.cpu())
    v_codes = quantize_qsa_values(v.cpu(), vs.cpu())

    def token_major(x):
        return x.transpose(1, 2) if hnd else x

    for actual, expected in ((kc, k_codes), (vc, v_codes)):
        torch.testing.assert_close(token_major(actual).cpu(), expected.view(4, 128, heads, dim), rtol=0, atol=0)
    torch.testing.assert_close(ks.squeeze(-1).transpose(1, 2).cpu(), scales.view(4, 128, heads), rtol=0, atol=0)

    pages = torch.tensor([3, 1], dtype=torch.int32, device="npu")
    dest = torch.tensor([127, 128], dtype=torch.int32, device="npu")
    restored = materialize_prepared_pages((kc, vc, ks), (k[:2], v[:2]), pages, dest, v_scale=vs)
    for result, codes, scale, fresh in (
        (restored[0], k_codes, scales.unsqueeze(-1), k),
        (restored[1], v_codes, vs.cpu(), v),
    ):
        expected = (codes.float() * scale).bfloat16().view(4, 128, heads, dim)[pages.long().cpu()]
        expected[0, 127], expected[1, 0] = fresh[0].cpu(), fresh[1].cpu()
        torch.testing.assert_close(token_major(result).cpu(), expected, rtol=0, atol=0)

    query = torch.randn(2, 16, dim, dtype=torch.bfloat16, device="npu")
    compact = torch.full((2, 515), -1, dtype=torch.int32, device="npu")
    compact[:, :32] = torch.arange(32, dtype=torch.int32, device="npu")
    table = pages.view(2, 1)
    reqs = torch.arange(2, dtype=torch.int32, device="npu")
    lengths = torch.full_like(reqs, 128)
    out = qsa_int8_c8_attention(
        query,
        kc,
        vc,
        compact,
        table,
        reqs,
        lengths - 1,
        lengths,
        torch.empty_like(query),
        vs,
        torch.tensor([127.0], device="npu"),
        key_scales=ks,
    )
    ref = _dense_ref(query, token_major(kc), token_major(vc), ks, table, [128, 128], vs)
    torch.testing.assert_close(out.float().cpu(), ref, rtol=2e-2, atol=2e-2)
