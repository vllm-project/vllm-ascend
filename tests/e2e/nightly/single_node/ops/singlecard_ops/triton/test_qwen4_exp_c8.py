# SPDX-License-Identifier: Apache-2.0
"""Single-card Qwen4Exp QSA tests for A2/A3 INT8 C8 and the A3 INT4 indexer."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: E402,F401

enable_custom_op()

from vllm.v1.kv_cache_interface import MLAAttentionSpec  # noqa: E402
from vllm.v1.kv_cache_layout import KVCacheLayout  # noqa: E402

from vllm_ascend.models.qwen4_exp.c8_formats import (  # noqa: E402
    INT8_C8_SCALE_MIN,
    QSAInt8C8Spec,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
)
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import (  # noqa: E402
    qsa_select_paged_tokens_lightning_v2,
    store_quantized_indexer_rows,
)
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.int4_indexer import prepare_qli_int4_query, store_qli_int4_keys  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa import qsa_compress_groups_with_ratio  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.quantize_qsa_query import quantize_qsa_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_rows import store_qsa_c8_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
from vllm_ascend.worker.v2.attn_utils import (  # noqa: E402
    create_cache_component_views,
    create_contiguous_cache_component_views,
)

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION),
    reason="Requires Ascend A2/A3 INT8 sparse attention hardware support",
)


@pytest.mark.skipif(not get_current_hardware_profile().supports(HardwareCapability.QLI_INT4), reason="A3 INT4 QLI")
@pytest.mark.parametrize("rows,heads,batched", [(1, 4, True), (4, 3, False), (16, 4, True), (5, 17, True)])
@torch.inference_mode()
def test_qli_int4_selection(rows, heads, batched):
    init_device_properties_triton()
    rng = torch.Generator().manual_seed(42)
    pages, states, dim, length = 32, 32, 128, 3997
    capacity = pages * states

    def reference(x):
        scale = (x.float().abs().amax(-1) / 7).clamp_min(2**-23)
        values = (x.float() / scale[..., None]).round().clamp(-7, 7).to(torch.int8)
        codes = ((values[..., ::2] & 15) | ((values[..., 1::2] & 15) << 4)).byte()
        return codes, scale.half(), values.float() * scale.half().float().unsqueeze(-1)

    raw = torch.randn(capacity + 2, 1, dim, generator=rng).bfloat16()
    raw[0].zero_()
    slots = torch.full((capacity + 2, 3), -1, dtype=torch.int64)
    slots[:capacity, 1] = torch.randperm(capacity, generator=rng)
    slots[-1, 1] = capacity
    indexer_spec = MLAAttentionSpec(
        block_size=states * 4,
        num_kv_heads=1,
        head_size=66,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    cache_shapes, cache_dtypes = AscendQSAIndexerBackend.get_runtime_shapes_and_dtypes(indexer_spec, pages)
    cache = create_contiguous_cache_component_views(
        torch.empty(pages * states * 66, device="npu", dtype=torch.uint8),
        cache_shapes,
        cache_dtypes,
    )
    store_quantized_indexer_rows(cache, slots.npu()[:, 1], raw.npu())
    keys, scales, k = reference(raw[:capacity][slots[:capacity, 1].argsort()])
    torch.testing.assert_close(cache[0].cpu().view_as(keys), keys, atol=0, rtol=0)
    torch.testing.assert_close(cache[1].cpu().view_as(scales), scales, atol=0, rtol=0)

    query = torch.randn(rows, heads, dim, generator=rng).bfloat16()
    # Exercise nearest-even rounding and signed nibble order at scale 1.
    query[0, 0, :8] = torch.tensor([7.0, -7.0, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    q_codes, q_scales, weights = prepare_qli_int4_query(query.npu())
    q_codes, q_scales, weights = q_codes.cpu(), q_scales.cpu(), weights.cpu()
    codes, scales, q = reference(query)
    torch.testing.assert_close(q_codes[:, :heads], codes, atol=0, rtol=0)
    torch.testing.assert_close(q_scales[:, :heads], scales, atol=0, rtol=0)
    assert not q_codes[:, heads:].any()
    assert (q_scales[:, heads:] == 1).all()
    expected_weights = torch.zeros_like(weights)
    expected_weights[:, :heads] = dim**-0.5
    torch.testing.assert_close(weights, expected_weights, atol=0, rtol=0)
    table = torch.randperm(pages, generator=rng, dtype=torch.int32)
    meta = SimpleNamespace(
        num_actual_tokens=rows,
        max_query_len=rows if batched else 0,
        block_table=table.view(1, -1).npu(),
        token_to_req=torch.zeros(rows, device="npu", dtype=torch.int32),
        logical_positions=torch.arange(length - rows, length, device="npu", dtype=torch.int32),
        seq_lens=torch.tensor([length], device="npu", dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows], device="npu", dtype=torch.int32),
    )
    selected = qsa_select_paged_tokens_lightning_v2(query.npu(), cache, meta, 2048, 4).cpu()
    scores = (q @ k.view(pages, states, dim)[table.long()].reshape(-1, dim).T).relu().sum(1)
    for i, indices in enumerate(selected[:, :512]):
        visible = (length - rows + i + 1) // 4
        assert indices.min() >= 0 and indices.max() < visible and indices.unique().numel() == 512
        expected = scores[i, :visible].topk(512).indices
        # FP16 reduction can exchange nearly tied entries at the Top-K boundary.
        assert torch.isin(indices, expected).sum() >= 510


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


@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
@torch.inference_mode()
def test_qwen4_exp_c8_end_to_end(layout: str) -> None:
    init_device_properties_triton()
    torch.manual_seed(2)
    rows, heads, dim = 2, 2, 256
    hnd = layout == "LBHNC"

    # 1. Query quantization and QLI preparation operators
    query = torch.randn(rows, 16, dim, dtype=torch.bfloat16, device="npu")
    q_codes, q_scales = quantize_qsa_query(query)
    _, exp_qs = quantize_qsa_rows(query)
    # The NPU quotient itself can miss a tie. Check codes using CPU FP32 division.
    exp_qc = (query.cpu().float() / q_scales.cpu().unsqueeze(-1)).round().to(torch.int8)
    torch.testing.assert_close(q_codes.cpu(), exp_qc.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(q_scales.cpu(), exp_qs.cpu(), rtol=0, atol=0)

    qli_q = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    qli_codes, _, _ = prepare_qli_query(qli_q)
    assert qli_codes.shape == (rows, 4, 128)

    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")
    reqs = torch.arange(rows, dtype=torch.int32, device="npu")
    init_lens = [131, 137]
    lengths = torch.tensor(init_lens, dtype=torch.int32, device="npu")
    positions = lengths - 1
    cu_q, vis, row_table = prepare_qli_metadata_inputs(table, reqs, positions, lengths, compress_ratio=4)
    assert cu_q.cpu().tolist() == [0, 1, 2] and vis.cpu().tolist() == [32, 34] and torch.equal(row_table, table)

    # 2. Strided-slot INT8 KV and indexer paged cache writes
    spec = QSAInt8C8Spec(block_size=128, num_kv_heads=heads, head_size=dim, head_size_v=dim, dtype=torch.int8)
    pitch = 128 * heads * (2 * dim + 4)
    shapes, dtypes = AscendQSABackend.get_runtime_shapes_and_dtypes(
        spec,
        num_blocks=4,
        layout=KVCacheLayout[layout],
    )
    kc, vc, ks = create_cache_component_views(
        torch.zeros(4 * pitch, dtype=torch.uint8, device="npu"),
        shapes,
        dtypes,
        block_stride=pitch,
    )
    v_scale = torch.rand(heads, dim, device="npu") * 0.01 + 0.01
    k_in = torch.randn(512, heads, dim, dtype=torch.bfloat16, device="npu")
    v_in = torch.randn_like(k_in)
    # Half of each BF16 peak lies near 63.5 after division by its FP32 scale.
    peak = torch.arange(128, 256, dtype=torch.float32, device="cpu") / 128
    keys = torch.zeros(128, heads, dim, dtype=torch.bfloat16, device="cpu")
    keys[:, 0, :3] = torch.stack((peak, peak / 2, -peak / 2), dim=1)
    keys[1:, 1, :5] = torch.tensor([127, 0.5, 1.5, -0.5, -1.5], device="cpu")
    k_in[128:256] = keys.npu()
    kv_slots = torch.arange(512, device="npu")
    for parity in (0, 1):
        store_qsa_c8_kv_rows(kc, vc, ks, kv_slots[parity::2], k_in[parity::2], v_in[parity::2], v_scale)

    kc_tok = kc.transpose(1, 2) if hnd else kc
    scale = ks[1].cpu().transpose(0, 1)
    expected = (keys.float() / scale).round().to(torch.int8)
    torch.testing.assert_close(kc_tok[1].cpu(), expected, rtol=0, atol=0)

    idx_cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    idx_in = keys[:, :1, :128].contiguous()
    idx_expected, _ = quantize_qsa_rows(idx_in)
    idx_in = idx_in.npu()
    idx_slots = torch.arange(128, device="npu")
    for parity in (0, 1):
        store_qsa_c8_rows(idx_cache, idx_slots[parity::2], idx_in[parity::2])

    idx_codes, _ = qsa_int8_c8_indexer_cache_views(idx_cache)
    torch.testing.assert_close(idx_codes.cpu().view_as(idx_expected), idx_expected, rtol=0, atol=0)

    # 3. End-to-end QLI top-k selection, INT8 GBSA attention, and Union BF16 page restore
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

    out = qsa_int8_c8_attention(
        query,
        kc,
        vc,
        compact,
        table,
        reqs,
        positions,
        lengths,
        torch.empty_like(query),
        v_scale,
        torch.tensor([127.0], device="npu"),
        key_scales=ks,
    )
    vc_tok = vc.transpose(1, 2) if hnd else vc
    torch.testing.assert_close(
        out.float().cpu(), _dense_ref(query, kc_tok, vc_tok, ks, table, init_lens, v_scale), rtol=2e-2, atol=2e-2
    )

    part_k, _ = materialize_prepared_pages(
        (kc, vc, ks),
        (k_in[:2], v_in[:2]),
        torch.tensor([3, 1], device="npu"),
        torch.tensor([128, -1], dtype=torch.int32, device="npu"),
        v_scale=v_scale,
    )
    part_k_tok = part_k.transpose(1, 2) if hnd else part_k
    exp_k0 = (kc_tok[3].float() * ks[3, :, :, 0].transpose(0, 1).unsqueeze(-1)).bfloat16()
    torch.testing.assert_close(part_k_tok[0], exp_k0, rtol=0, atol=0)
    torch.testing.assert_close(part_k_tok[1, 0], k_in[0], rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize("heads,dim", [(16, 256), (4, 128)])
def test_c8_query_rounding_at_half_steps(heads: int, dim: int) -> None:
    init_device_properties_triton()
    peak = torch.arange(128, 256, dtype=torch.float32, device="cpu") / 128
    # One extra token covers BF16 extremes, the scale floor and zero rows.
    query = torch.zeros(128 // heads + 1, heads, dim, dtype=torch.bfloat16, device="cpu")
    query[:-1].view(128, dim)[:, :3] = torch.stack((peak, peak / 2, -peak / 2), dim=1)
    limit = torch.finfo(torch.bfloat16).max
    query[-1, 0, :4] = torch.tensor([limit, -limit, limit / 2, -limit / 2], device="cpu")
    query[-1, 1, :4] = INT8_C8_SCALE_MIN * torch.tensor([0.5, -0.5, 1.5, -1.5], device="cpu")

    # Use the device encoding scale. Recomputing amax / 127 on CPU can
    # shift a tie by one ULP, and the indexer only returns a packed FP16 scale.
    query_npu = query.npu()
    actual, scale = quantize_qsa_query(query_npu)
    if dim == 128:
        actual, _, _ = prepare_qli_query(query_npu)
    expected = (query.float() / scale.cpu().unsqueeze(-1)).round().to(torch.int8)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_c8_fused_indexer_matches_standalone_store() -> None:
    init_device_properties_triton()
    generator = torch.Generator(device="cpu").manual_seed(817)
    groups, ratio = 1024, 4
    tokens = groups * ratio
    raw = torch.randn(tokens, 1, 128, generator=generator, device="cpu").bfloat16().npu()
    pos = torch.arange(tokens, dtype=torch.int32, device="npu")
    angles = torch.randn(tokens, 32, generator=generator, device="cpu")
    rotary = torch.cat([angles.cos(), angles.sin()], dim=1).bfloat16().npu()
    bf16 = torch.zeros(groups // 32, 32, 1, 128, dtype=torch.bfloat16, device="npu")
    fused = torch.zeros(groups // 32, 32, 1, 132, dtype=torch.int8, device="npu")
    for cache in (bf16, fused):
        qsa_compress_groups_with_ratio(
            raw,
            pos[:, None, None].expand(-1, 1, 3).contiguous(),
            raw[:ratio].view(1, ratio, 1, 128),
            torch.zeros(1, 1, dtype=torch.int32, device="npu"),
            torch.zeros_like(pos),
            torch.tensor([0, tokens], dtype=torch.int32, device="npu"),
            pos,
            torch.where(pos % ratio == ratio - 1, pos // ratio, -1),
            ratio,
            norm_weight=torch.ones(128, dtype=torch.bfloat16, device="npu"),
            rotary_cache=rotary,
            compressed_cache=cache,
        )
    standalone = torch.zeros_like(fused)
    store_qsa_c8_rows(standalone, torch.arange(groups, device="npu"), bf16.view(groups, 1, 128))
    torch.testing.assert_close(fused.cpu(), standalone.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not get_current_hardware_profile().supports(HardwareCapability.QLI_INT4), reason="A3 INT4 QLI")
@pytest.mark.parametrize(
    "start,rows,group_slots,with_rope_cache",
    [(131, 1, [0], False), (130, 18, [31, 32, 7, 64, -1], True)],
    ids=["decode", "chunked-mrope"],
)
@torch.inference_mode()
def test_qli_int4_fused_indexer_matches_standalone_store(start, rows, group_slots, with_rope_cache):
    init_device_properties_triton()
    rng = torch.Generator().manual_seed(817)
    ratio, ring_size, dim = 4, 128, 128
    pos = torch.arange(start, start + rows)
    # The first group reads positions 128 and 129 (also 130 for decode) from the wrapped ring.
    raw = torch.randn(rows, 1, dim, generator=rng).bfloat16()
    raw[pos // ratio == start // ratio + 2] = 0  # A complete zero group exercises the minimum scale.
    ring = torch.randn(1, ring_size, 1, dim, generator=rng).bfloat16()
    positions = torch.randint(256, (rows, 1, 3), generator=rng)
    rope_cache = torch.randint(256, (1, ring_size, 1, 3), generator=rng).npu() if with_rope_cache else None
    slots = torch.full((rows, 3), -1, dtype=torch.int64)
    slots[pos % ratio == ratio - 1, 1] = torch.tensor(group_slots)
    slots = slots.npu()[:, 1]
    args = (
        raw.npu(),
        positions.npu(),
        ring.npu(),
        torch.zeros(1, 1, dtype=torch.int32, device="npu"),
        torch.zeros(rows, dtype=torch.int32, device="npu"),
        torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        pos.npu(),
        slots,
        ratio,
        rope_cache,
    )
    weight = torch.randn(dim, generator=rng).bfloat16().npu()
    angles = torch.randn(256, 32, generator=rng)
    rotary = torch.cat([angles.cos(), angles.sin()], dim=1).bfloat16().npu()
    # Guard pages catch stray writes at slots -1 and 64 outside the two live pages.
    keys = torch.full((4, 32, 1, 64), 0x88, dtype=torch.uint8, device="npu")
    scales = torch.full((4, 32, 1, 1), -1, dtype=torch.float16, device="npu")
    expected_keys, expected_scales = keys.clone(), scales.clone()
    pooled, first_positions = qsa_compress_groups_with_ratio(*args)
    normalized = triton_qsa_rmsnorm_mrope(
        pooled, weight, rotary, 1e-6, [11, 11, 10], 64, positions=first_positions.transpose(0, 1)
    )
    store_qli_int4_keys(normalized, expected_keys[1:-1], expected_scales[1:-1], slots)
    qsa_compress_groups_with_ratio(
        *args, norm_weight=weight, rotary_cache=rotary, compressed_cache=(keys[1:-1], scales[1:-1])
    )
    torch.testing.assert_close(keys.cpu(), expected_keys.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(scales.cpu(), expected_scales.cpu(), rtol=0, atol=0)
