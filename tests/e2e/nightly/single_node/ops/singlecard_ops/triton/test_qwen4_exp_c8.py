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
    kv_slots = torch.arange(512, device="npu")
    for parity in (0, 1):
        store_qsa_c8_kv_rows(kc, vc, ks, kv_slots[parity::2], k_in[parity::2], v_in[parity::2], v_scale)

    idx_cache = torch.zeros(4, 32, 1, 132, dtype=torch.int8, device="npu")
    idx_in = torch.randn(128, 1, 128, dtype=torch.bfloat16, device="npu")
    idx_slots = torch.arange(128, device="npu")
    for parity in (0, 1):
        store_qsa_c8_rows(idx_cache, idx_slots[parity::2], idx_in[parity::2])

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
    kc_tok = kc.transpose(1, 2) if hnd else kc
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


@pytest.mark.parametrize("layout", ["BLNHC", "BLHNC"])
@torch.inference_mode()
def test_c8_key_rounding_at_half_steps(layout: str) -> None:
    init_device_properties_triton()
    rows, heads, dim = 128, 2, 256
    spec = QSAInt8C8Spec(block_size=rows, num_kv_heads=heads, head_size=dim, head_size_v=dim, dtype=torch.int8)
    pitch = rows * heads * (2 * dim + 4)
    kc, vc, ks = make_qsa_int8_c8_kernel_page_cache(
        torch.zeros(pitch, dtype=torch.uint8, device="npu"),
        spec=spec,
        num_blocks=1,
        storage_offset=0,
        block_stride=pitch,
        kv_cache_layout=layout,
    )
    # Sweep all BF16 significands. Half the row maximum divided by the
    # rounded scale can land on either side of 63.5 in FP32.
    keys = torch.zeros(rows, heads, dim, dtype=torch.bfloat16, device="cpu")
    peak = torch.arange(128, 256, dtype=torch.float32, device="cpu") / 128
    keys[:, 0, 0] = peak
    keys[:, 0, 1] = peak / 2
    keys[:, 0, 2] = -peak / 2
    # Unit scale covers exact ties with both even and odd lower neighbors.
    keys[:, 1, 0] = 127
    keys[:, 1, 1:7] = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], device="cpu")
    keys[0, 1].zero_()
    store_qsa_c8_kv_rows(
        kc,
        vc,
        ks,
        torch.arange(rows, device="npu"),
        keys.npu(),
        torch.zeros_like(keys, device="npu"),
        torch.ones(heads, dim, device="npu"),
    )
    # Use the stored scale to isolate division and rounding from scale generation.
    scale = ks.cpu()[0].transpose(0, 1)
    expected = (keys.float() / scale).round().clamp(-127, 127).to(torch.int8)
    actual = kc.cpu()[0]
    if layout == "BLHNC":
        actual = actual.transpose(0, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("path", ["main_query", "indexer_query", "indexer_key"])
@torch.inference_mode()
def test_c8_query_and_indexer_half_steps(path: str) -> None:
    init_device_properties_triton()
    heads, dim = {"main_query": (16, 256), "indexer_query": (4, 128), "indexer_key": (1, 128)}[path]
    # Exercise both signs near 63.5 without relying on random input.
    peak = torch.arange(128, 256, dtype=torch.float32, device="cpu") / 128
    rows = torch.zeros(len(peak), heads, dim, dtype=torch.bfloat16, device="cpu")
    rows[:, :, 0] = peak[:, None]
    rows[:, :, 1] = peak[:, None] / 2
    rows[:, :, 2] = -peak[:, None] / 2
    if path == "main_query":
        codes, scale = quantize_qsa_query(rows.npu())
        expected = (rows.float() / scale.cpu().unsqueeze(-1)).round().to(torch.int8)
    else:
        # Indexer scales are packed as FP16 only after encoding.
        if path == "indexer_query":
            # Reproduce vector scale generation before the indexer packs it to FP16.
            _, scale = quantize_qsa_rows(rows.npu())
            expected = (rows.float() / scale.cpu().unsqueeze(-1)).round().to(torch.int8)
            codes, _, _ = prepare_qli_query(rows.npu())
        else:
            expected, _ = quantize_qsa_rows(rows)
            cache = torch.zeros((4, 32, 1, 132), dtype=torch.int8, device="npu")
            store_qsa_c8_rows(cache, torch.arange(len(peak), device="npu"), rows.npu())
            codes, _ = qsa_int8_c8_indexer_cache_views(cache)
    torch.testing.assert_close(codes.cpu().reshape_as(expected), expected, rtol=0, atol=0)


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
