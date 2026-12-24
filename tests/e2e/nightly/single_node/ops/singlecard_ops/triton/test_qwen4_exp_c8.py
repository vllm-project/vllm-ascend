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
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (  # noqa: E402
    triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa import (  # noqa: E402
    pack_qsa_group_indices_npu,
    qsa_compress_groups_with_ratio,
    qsa_store_key_position_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_post_qli import pack_and_prepare_qsa_gbsa_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_prepare import qsa_c8_prepare  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import (  # noqa: E402
    try_qsa_compress_groups_norm_rope_store,
)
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


@torch.inference_mode()
@pytest.mark.parametrize("layout", ["BLNHC", "BLHNC"])
@pytest.mark.parametrize("idx_q_heads", [4, 2])
def test_qsa_c8_prepare_and_post_qli_bit_exact(layout: str, idx_q_heads: int) -> None:
    init_device_properties_triton()
    gen = torch.Generator(device="cpu").manual_seed(2026)
    num_q_heads, num_kv_heads, head_dim = 16, 2, 256
    idx_dim, rope_dim, ratio = 128, 64, 4
    q_size, kv_size = num_q_heads * head_dim, num_kv_heads * head_dim
    idx_q_size = idx_q_heads * idx_dim

    # Two requests: req 0 crosses chunk boundary (chunk_start=2, len=7 -> pos 2..8, reads ring slots 0..1 and overwrites ring!);
    # req 1 is 1-token decode-like (chunk_start=11, len=1 -> pos 11, completes group 8..11 reading ring slots 8..10!).
    q_starts = torch.tensor([0, 7, 8], dtype=torch.int32, device="npu")
    seq_lens = torch.tensor([9, 12], dtype=torch.int32, device="npu")
    tokens = 8
    token_to_req = torch.tensor([0] * 7 + [1], dtype=torch.int32, device="npu")
    logical_pos = torch.tensor([2, 3, 4, 5, 6, 7, 8, 11], dtype=torch.int64, device="npu")
    pos_2d = torch.stack((logical_pos, logical_pos + 1, logical_pos + 2), dim=0)
    state_size = 4
    state_table = torch.tensor([[1], [2]], dtype=torch.int32, device="npu")
    # Retained suffix slots per request (last min(q_len, state_size) tokens):
    raw_slots = torch.tensor([-1, -1, -1, 1 * 4 + (5 % 4), 1 * 4 + (6 % 4), 1 * 4 + (7 % 4), 1 * 4 + (8 % 4), 2 * 4 + (11 % 4)], dtype=torch.int64, device="npu")
    comp_slots = torch.where((logical_pos + 1) % ratio == 0, torch.tensor([0, 5, 1, 6, 2, 7, 3, 19], device="npu"), -1)
    # Req 0 completes 2 groups (pos 3, 7 -> work 0, 1); Req 1 completes 1 group (pos 11 -> work 0).
    k_work = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.int32, device="npu")

    proj = torch.randn(tokens, 2 * q_size + 2 * kv_size + idx_q_size + idx_dim, generator=gen).bfloat16().npu()
    q_w = torch.randn(head_dim, generator=gen).bfloat16().npu()
    k_w = torch.randn(head_dim, generator=gen).bfloat16().npu()
    iq_w = torch.randn(idx_dim, generator=gen).bfloat16().npu()
    ik_w = torch.randn(idx_dim, generator=gen).bfloat16().npu()
    angles = torch.randn(64, 32, generator=gen)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16().npu()

    init_state = torch.randn(3, state_size, 1, idx_dim, generator=gen).bfloat16().npu()
    init_rope = torch.randint(0, 30, (3, state_size, 1, 3), generator=gen, dtype=torch.int64).npu()

    # Reference unfused chain
    ref_state, ref_rope = init_state.clone(), init_rope.clone()
    ref_comp = torch.zeros(2, 32, 1, 132, dtype=torch.int8, device="npu")
    ref_gate = torch.empty(tokens, q_size, dtype=torch.bfloat16, device="npu")
    ref_q, ref_kv, ref_iq, ref_ik, _ = triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
        projection=proj,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        cos_sin=cos_sin,
        positions=pos_2d,
        gate_output=ref_gate,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        index_num_q_heads=idx_q_heads,
        index_head_size=idx_dim,
        eps=1e-6,
        index_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=rope_dim,
        planar_kv=True,
    )
    pos_rows = pos_2d.transpose(0, 1).unsqueeze(1).contiguous()
    assert try_qsa_compress_groups_norm_rope_store(
        ref_ik,
        pos_rows,
        ref_state,
        state_table,
        token_to_req,
        q_starts,
        logical_pos,
        comp_slots,
        ratio,
        ref_rope,
        ik_w,
        cos_sin,
        ref_comp,
        1e-6,
    )
    qsa_store_key_position_rows(ref_state, ref_rope, raw_slots, ref_ik, pos_rows)
    ref_qli_c, ref_qli_s, ref_qli_w = prepare_qli_query(ref_iq)
    ref_qc, ref_qs = quantize_qsa_query(ref_q.view(tokens, num_q_heads, head_dim))

    spec = QSAInt8C8Spec(block_size=128, num_kv_heads=num_kv_heads, head_size=head_dim, head_size_v=head_dim, dtype=torch.int8)
    pitch = 128 * num_kv_heads * (2 * head_dim + 4)
    ref_kc, ref_vc, ref_ks = make_qsa_int8_c8_kernel_page_cache(
        torch.zeros(2 * pitch, dtype=torch.uint8, device="npu"),
        spec=spec,
        num_blocks=2,
        storage_offset=0,
        block_stride=pitch,
        kv_cache_layout=layout,
    )
    act_kc, act_vc, act_ks = make_qsa_int8_c8_kernel_page_cache(
        torch.zeros(2 * pitch, dtype=torch.uint8, device="npu"),
        spec=spec,
        num_blocks=2,
        storage_offset=0,
        block_stride=pitch,
        kv_cache_layout=layout,
    )
    v_scale = (torch.rand(num_kv_heads, head_dim, generator=gen) * 0.02 + 0.01).npu()
    main_slots = torch.tensor([2, 3, 4, 5, 6, 7, 8, 139], dtype=torch.int64, device="npu")
    store_qsa_c8_kv_rows(
        ref_kc,
        ref_vc,
        ref_ks,
        main_slots,
        ref_kv[:, 0].view(tokens, num_kv_heads, head_dim),
        ref_kv[:, 1].view(tokens, num_kv_heads, head_dim),
        v_scale,
    )

    # 1) Test Decode-mode qsa_c8_prepare (inline C8 Q + inline C8 KV + QLI Q + K compress + ring commit)
    dec_state, dec_rope = init_state.clone(), init_rope.clone()
    dec_comp = torch.zeros_like(ref_comp)
    dec_gate = torch.empty_like(ref_gate)
    q_bf16, kv_bf16, dec_c8_q, dec_qli = qsa_c8_prepare(
        proj,
        index_projection=None,
        positions=pos_2d,
        cos_sin=cos_sin,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        index_k_weight=ik_w,
        gate_output=dec_gate,
        compressor_state_cache=dec_state,
        rope_position_cache=dec_rope,
        compressor_state_table=state_table,
        raw_slots=raw_slots,
        query_start_loc=q_starts,
        logical_positions=logical_pos,
        compressed_slots=comp_slots,
        k_work_metadata=k_work,
        compressed_cache=dec_comp,
        num_live_tokens=tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        index_num_q_heads=idx_q_heads,
        index_head_size=idx_dim,
        main_eps=1e-6,
        index_q_eps=1e-6,
        index_k_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=rope_dim,
        write_bf16_qkv=False,
        fuse_qli_query=True,
        fuse_main_c8_query=True,
        main_key_cache=act_kc,
        main_value_cache=act_vc,
        main_key_scale_cache=act_ks,
        main_v_scale=v_scale,
        main_slot_mapping=main_slots,
    )
    assert q_bf16 is None and kv_bf16 is None and dec_c8_q is not None and dec_qli is not None
    assert torch.equal(dec_gate, ref_gate)
    assert torch.equal(dec_state, ref_state)
    assert torch.equal(dec_rope, ref_rope)
    assert torch.equal(dec_comp, ref_comp)
    assert torch.equal(dec_qli[0], ref_qli_c) and torch.equal(dec_qli[1], ref_qli_s) and torch.equal(dec_qli[2], ref_qli_w)
    assert torch.equal(dec_c8_q[0], ref_qc) and torch.equal(dec_c8_q[1], ref_qs)
    assert torch.equal(act_kc, ref_kc) and torch.equal(act_vc, ref_vc) and torch.equal(act_ks, ref_ks)

    # 2) Test Prefill-mode qsa_c8_prepare (BF16 Q/KV + QLI Q + K compress + ring commit)
    pre_state, pre_rope = init_state.clone(), init_rope.clone()
    pre_comp = torch.zeros_like(ref_comp)
    pre_gate = torch.empty_like(ref_gate)
    pre_q, pre_kv, pre_c8_q, pre_qli = qsa_c8_prepare(
        proj,
        index_projection=None,
        positions=pos_2d,
        cos_sin=cos_sin,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        index_k_weight=ik_w,
        gate_output=pre_gate,
        compressor_state_cache=pre_state,
        rope_position_cache=pre_rope,
        compressor_state_table=state_table,
        raw_slots=raw_slots,
        query_start_loc=q_starts,
        logical_positions=logical_pos,
        compressed_slots=comp_slots,
        k_work_metadata=k_work,
        compressed_cache=pre_comp,
        num_live_tokens=tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        index_num_q_heads=idx_q_heads,
        index_head_size=idx_dim,
        main_eps=1e-6,
        index_q_eps=1e-6,
        index_k_eps=1e-6,
        mrope_section=[11, 11, 10],
        rope_dim=rope_dim,
        write_bf16_qkv=True,
        fuse_qli_query=True,
        fuse_main_c8_query=False,
    )
    assert pre_q is not None and pre_kv is not None and pre_c8_q is None and pre_qli is not None
    assert torch.equal(pre_q, ref_q) and torch.equal(pre_kv, ref_kv) and torch.equal(pre_gate, ref_gate)
    assert torch.equal(pre_state, ref_state) and torch.equal(pre_rope, ref_rope) and torch.equal(pre_comp, ref_comp)

    # 3) Test fused post-QLI pack + sorted GBSA input preparation bit-exactness
    raw_groups = torch.randint(-1, 8, (tokens, 512), generator=gen, dtype=torch.int32).npu()
    block_table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="npu")
    cu_q64 = q_starts.to(torch.int64)
    ref_compact = torch.full((tokens, 515), -99, dtype=torch.int32, device="npu")
    act_compact = torch.full((tokens, 515), -99, dtype=torch.int32, device="npu")
    pack_qsa_group_indices_npu(raw_groups, logical_pos, seq_lens, token_to_req, ratio, 2048, ref_compact)
    ref_used_q = torch.empty_like(seq_lens)
    act_used_q = torch.empty_like(seq_lens)
    ref_gbsa = prepare_qsa_gbsa_inputs(
        ref_compact, logical_pos, seq_lens, token_to_req, block_table, num_kv_heads, cu_q64, used_q_out=ref_used_q
    )
    act_gbsa = pack_and_prepare_qsa_gbsa_inputs(
        raw_groups,
        act_compact,
        logical_pos,
        seq_lens,
        token_to_req,
        block_table,
        num_kv_heads,
        cu_q64,
        used_q_out=act_used_q,
    )
    assert torch.equal(act_compact, ref_compact) and torch.equal(act_used_q, ref_used_q)
    for act_t, ref_t in zip(act_gbsa, ref_gbsa):
        assert torch.equal(act_t, ref_t)
