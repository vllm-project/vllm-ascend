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
    INT8_C8_SCALE_MIN,
    QSAInt8C8Spec,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
)
from vllm_ascend.models.qwen4_exp.cache_config import make_qsa_int8_c8_kernel_page_cache  # noqa: E402
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query  # noqa: E402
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


@pytest.mark.parametrize("layout", ["BLNHC", "BLHNC"])
@torch.inference_mode()
def test_qwen4_exp_c8_end_to_end(layout: str) -> None:
    init_device_properties_triton()
    torch.manual_seed(2)
    rows, heads, dim = 2, 2, 256
    hnd = layout == "BLHNC"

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
    kc, vc, ks = make_qsa_int8_c8_kernel_page_cache(
        torch.zeros(4 * pitch, dtype=torch.uint8, device="npu"),
        spec=spec,
        num_blocks=4,
        storage_offset=0,
        block_stride=pitch,
        kv_cache_layout=layout,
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

    # A history-only list excludes page 1. Even when current inputs are
    # poisoned, both valid output pages must match the committed C8 cache.
    poison = torch.full_like(k_in[:2], float("nan"))
    for history in (None, [0], []):
        part_k, part_v = materialize_prepared_pages(
            (kc, vc, ks),
            (poison, poison),
            torch.tensor([3, 1, -1], dtype=torch.int32, device="npu"),
            torch.tensor([128, -1], dtype=torch.int32, device="npu"),
            v_scale=v_scale,
            restore_indices=None if history is None else torch.tensor(history, dtype=torch.int32, device="npu"),
        )
        part_k_tok = part_k.transpose(1, 2) if hnd else part_k
        part_v_tok = part_v.transpose(1, 2) if hnd else part_v
        for slot, page in enumerate((3, 1)):
            scales = ks[page, :, :, 0].cpu().transpose(0, 1).unsqueeze(-1)
            exp_k = (kc_tok[page].cpu().float() * scales).bfloat16()
            exp_v = (vc_tok[page].cpu().float() * v_scale.cpu()).bfloat16()
            torch.testing.assert_close(part_k_tok[slot].cpu(), exp_k, rtol=0, atol=0)
            torch.testing.assert_close(part_v_tok[slot].cpu(), exp_v, rtol=0, atol=0)
        for result in (part_k_tok, part_v_tok):
            assert not result[2].cpu().count_nonzero()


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


@pytest.mark.parametrize("count", [519, 520, 768])
@pytest.mark.parametrize("start", [16381, 16383, 16384])
@pytest.mark.parametrize("batched", [False, True])
def test_qli_boundary_rescores_strided_cache(count, start, batched):
    from vllm_ascend.ops.triton.qwen4_exp.qli_boundary import rerank_boundary

    # Reverse candidates and physical page order. All-zero queries tie,
    # and a negative head contribution must be removed before reduction.
    ids = torch.arange(520, dtype=torch.int32).repeat(3, 1)
    ids[:, 504:] = ids[:, 504:].flip(1)
    table = torch.arange(5, -1, -1, dtype=torch.int32).repeat(3, 1)
    q = torch.zeros((3, 4, 128), dtype=torch.int8)
    q[1:, 0, 0] = 2
    q[1:, 1, 1] = 3
    qs = torch.ones((3, 4), dtype=torch.float16)
    qs[2, 1] = 4
    weights = torch.ones_like(qs)
    raw = torch.zeros((6, 128, 1, 132), dtype=torch.int8, device="npu")
    key, ks = qsa_int8_c8_indexer_cache_views(raw)
    k = torch.zeros((6, 128, 1, 128), dtype=torch.int8)
    scales = torch.ones((6, 128, 1), dtype=torch.float16)
    k[1, 7, 0, :2] = torch.tensor([10, -100])
    k[2, 120, 0, 1] = 3
    scales[2, 120, 0] = 2
    key.copy_(k)
    ks.copy_(scales)
    mapping = torch.tensor([1, 0, 1], dtype=torch.int32) if batched else torch.arange(3)
    if batched:
        table[0] = torch.arange(6)
        table = torch.nn.functional.pad(table[:2], (0, 2)).npu()[:, :6]
    actual = ids.npu()
    rerank_boundary(
        actual,
        q.npu(),
        qs.npu(),
        weights.npu(),
        key,
        ks,
        table.npu(),
        torch.full((table.shape[0],), count, dtype=torch.int32, device="npu"),
        torch.arange(start, start + 3, dtype=torch.int64, device="npu"),
        mapping.npu() if batched else None,
    )
    table = table.cpu()[mapping.long()]
    expected = ids.clone()
    if count >= 520:
        for row in range(max(0, 16384 - start), 3):
            candidates = torch.arange(504, 520)
            pages, offsets = table[row, candidates // 128].long(), candidates % 128
            dots = k[pages, offsets, 0].double() @ q[row].double().T
            score = (dots.relu() * qs[row].double()).sum(1) * scales[pages, offsets, 0].double()
            expected[row, 504:] = candidates[score.argsort(descending=True, stable=True)].int()
    assert torch.equal(actual.cpu(), expected)
