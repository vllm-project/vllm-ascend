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

from vllm.v1.kv_cache_layout import KVCacheLayout  # noqa: E402

from vllm_ascend.models.qwen4_exp.c8_formats import (  # noqa: E402
    INT8_C8_SCALE_MIN,
    QSAInt8C8Spec,
    qsa_int8_c8_indexer_cache_views,
    quantize_qsa_rows,
)
from vllm_ascend.models.qwen4_exp.gbsa import qsa_int8_c8_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2  # noqa: E402
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.broadcast_union_inputs import broadcast_union_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_metadata_inputs import prepare_qli_metadata_inputs  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.prepare_qli_query import prepare_qli_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.qsa import (  # noqa: E402
    qsa_compress_groups_with_ratio,
    qsa_store_key_position_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_prepare import try_qsa_c8_prepare  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.quantize_qsa_query import quantize_qsa_query  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_rows import store_qsa_c8_rows  # noqa: E402
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views  # noqa: E402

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


@torch.inference_mode()
@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize("head_cfg", [(8, 2, 2), (12, 1, 4)])
@pytest.mark.parametrize("regime", ["decode", "small_prefill", "tiled_prefill"])
def test_qsa_c8_prepare_matches_unfused_chain(
    layout: str,
    head_cfg: tuple[int, int, int],
    regime: str,
) -> None:
    """Verify qsa_c8_prepare matches the unfused kernel chain on decode, small prefill, and tiled prefill (T > 256)."""
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope  # noqa: F401

    init_device_properties_triton()
    decode_mode = regime == "decode"
    tiled = regime == "tiled_prefill"
    num_q_heads, num_kv_heads, idx_q_heads = head_cfg
    gen = torch.Generator(device="cpu").manual_seed(
        2026 + num_q_heads * 13 + idx_q_heads * 7 + int(decode_mode) + 31 * int(tiled)
    )
    head_dim = 256
    idx_dim, rope_dim, ratio = 128, 64, 4
    q_size, kv_size = num_q_heads * head_dim, num_kv_heads * head_dim
    # Request 0 starts at logical position 2 to cross chunk_start=2 and read historical ring slots 0,1.
    req_starts = [0, 189, 293] if tiled else [0, 9, 15]
    live_rows, total_rows = (293, 297) if tiled else (15, 17)
    req0_len, req1_len = req_starts[1] - req_starts[0], req_starts[2] - req_starts[1]
    width = 2 * q_size + 2 * kv_size + idx_q_heads * idx_dim + idx_dim

    projection = torch.randn(total_rows, width, generator=gen, dtype=torch.bfloat16).npu()
    positions = torch.randint(0, 512, (3, total_rows), generator=gen, dtype=torch.int64).npu()
    if tiled:
        # Exercise contiguous uniform text MRoPE fast-path on Request 0 and multimodal 3D MRoPE on Request 1.
        text_pos = torch.arange(2, 2 + req0_len, dtype=torch.int64, device="npu")
        positions[:, :req0_len] = text_pos.unsqueeze(0).expand(3, -1)
    angles = torch.randn(512, 32, generator=gen)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).bfloat16().npu()
    q_w = (torch.randn(head_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    k_w = (torch.randn(head_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    iq_w = (torch.randn(idx_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    ik_w = (torch.randn(idx_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()

    logical_pos = torch.tensor(
        [*range(2, 2 + req0_len), *range(0, req1_len)],
        dtype=torch.int64,
        device="npu",
    )
    token_to_req = torch.tensor([0] * req0_len + [1] * req1_len, dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(req_starts, dtype=torch.int32, device="npu")
    state_size = 6
    state_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    raw_slots = torch.tensor(
        [
            *(p % state_size for p in range(2, 2 + req0_len)),
            *(state_size + (p % state_size) for p in range(0, req1_len)),
        ],
        dtype=torch.int64,
        device="npu",
    )
    comp_slots_list = []
    k_work_list = []
    next_cslot = 0
    for r, (s, e) in enumerate(zip(req_starts[:-1], req_starts[1:])):
        w_idx = 0
        for tok in range(s, e):
            lp = int(logical_pos[tok].item())
            if (lp + 1) % ratio == 0:
                comp_slots_list.append(next_cslot)
                k_work_list.append([r, w_idx])
                next_cslot += 1
                w_idx += 1
            else:
                comp_slots_list.append(-1)
        if w_idx == 0:
            k_work_list.append([r, 0])
    compressed_slots = torch.tensor(comp_slots_list, dtype=torch.int64, device="npu")
    k_work_metadata = torch.tensor(k_work_list, dtype=torch.int32, device="npu")

    init_raw = torch.randn(2, state_size, 1, idx_dim, generator=gen, dtype=torch.bfloat16).npu()
    init_rope = torch.randint(0, 64, (2, state_size, 1, 3), generator=gen, dtype=torch.int64).npu()
    raw_ref, raw_act = init_raw.clone(), init_raw.clone()
    rope_ref, rope_act = init_rope.clone(), init_rope.clone()
    num_comp_blocks = max((next_cslot + 31) // 32, 2)
    comp_ref = torch.zeros(num_comp_blocks, 32, 1, 132, dtype=torch.int8, device="npu")
    comp_act = torch.zeros_like(comp_ref)

    num_main_blocks = max((live_rows + 127) // 128 + 1, 2)
    spec = QSAInt8C8Spec(
        block_size=128, num_kv_heads=num_kv_heads, head_size=head_dim, head_size_v=head_dim, dtype=torch.int8
    )
    pitch = 128 * num_kv_heads * (2 * head_dim + 4)
    shapes, dtypes = AscendQSABackend.get_runtime_shapes_and_dtypes(
        spec,
        num_blocks=num_main_blocks,
        layout=KVCacheLayout[layout],
    )
    kc_ref, vc_ref, ks_ref = create_cache_component_views(
        torch.zeros(num_main_blocks * pitch, dtype=torch.uint8, device="npu"),
        shapes,
        dtypes,
        block_stride=pitch,
    )
    kc_act, vc_act, ks_act = create_cache_component_views(
        torch.zeros(num_main_blocks * pitch, dtype=torch.uint8, device="npu"),
        shapes,
        dtypes,
        block_stride=pitch,
    )
    v_scale = (torch.rand(num_kv_heads, head_dim, generator=gen) * 0.02 + 0.01).npu()
    main_slots = torch.arange(live_rows, dtype=torch.int64, device="npu") + (5 if tiled else 0)

    gate_ref = torch.empty(total_rows, q_size, dtype=torch.bfloat16, device="npu")
    q_ref, kv_ref, iq_ref, ik_ref, _ = torch.ops.vllm.triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
        projection=projection,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        cos_sin=cos_sin,
        positions=positions,
        gate_output=gate_ref,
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
    pos_rows = positions[:, :live_rows].transpose(0, 1).unsqueeze(1).contiguous()
    qsa_compress_groups_with_ratio(
        ik_ref[:live_rows],
        pos_rows,
        raw_ref,
        state_table,
        token_to_req,
        query_start_loc,
        logical_pos,
        compressed_slots,
        ratio,
        rope_ref,
        norm_weight=ik_w,
        rotary_cache=cos_sin,
        compressed_cache=comp_ref,
        norm_eps=1e-6,
    )
    tail_rows = [tok for s, e in zip(req_starts[:-1], req_starts[1:]) for tok in range(max(s, e - state_size), e)]
    tail_idx = torch.tensor(tail_rows, dtype=torch.int64, device="npu")
    qsa_store_key_position_rows(
        raw_ref,
        rope_ref,
        raw_slots.index_select(0, tail_idx),
        ik_ref[:live_rows].index_select(0, tail_idx),
        pos_rows.index_select(0, tail_idx),
    )
    qli_qc_ref, qli_qs_ref, qli_w_ref = prepare_qli_query(iq_ref[:live_rows])
    q_ref_3d = q_ref[:live_rows].view(live_rows, num_q_heads, head_dim)
    k_ref_3d = kv_ref[:live_rows, 0].view(live_rows, num_kv_heads, head_dim)
    v_ref_3d = kv_ref[:live_rows, 1].view(live_rows, num_kv_heads, head_dim)
    store_qsa_c8_kv_rows(kc_ref, vc_ref, ks_ref, main_slots, k_ref_3d, v_ref_3d, v_scale)
    if decode_mode:
        main_qc_ref, main_qs_ref = quantize_qsa_query(q_ref_3d)

    gate_act = torch.empty_like(gate_ref)
    prepared = try_qsa_c8_prepare(
        projection,
        index_projection=None,
        positions=positions,
        cos_sin=cos_sin,
        q_weight=q_w,
        k_weight=k_w,
        index_q_weight=iq_w,
        index_k_weight=ik_w,
        gate_output=gate_act,
        compressor_state_cache=raw_act,
        rope_position_cache=rope_act,
        compressor_state_table=state_table,
        raw_slots=raw_slots,
        query_start_loc=query_start_loc,
        logical_positions=logical_pos,
        compressed_slots=compressed_slots,
        k_work_metadata=k_work_metadata,
        compressed_cache=comp_act,
        num_live_tokens=live_rows,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        index_num_q_heads=idx_q_heads,
        index_head_size=idx_dim,
        main_eps=1e-6,
        index_q_eps=1e-6,
        index_k_eps=1e-6,
        rope_dim=rope_dim,
        write_bf16_qkv=not decode_mode,
        fuse_qli_query=True,
        fuse_main_c8_query=decode_mode,
        main_key_cache=kc_act,
        main_value_cache=vc_act,
        main_key_scale_cache=ks_act,
        main_v_scale=v_scale,
        main_slot_mapping=main_slots,
    )
    assert prepared is not None
    q_act, kv_act, c8_q_act, qli_act = prepared
    assert torch.equal(gate_act, gate_ref)
    assert torch.equal(comp_act, comp_ref)
    assert torch.equal(raw_act, raw_ref)
    assert torch.equal(rope_act, rope_ref)
    assert qli_act is not None
    assert torch.equal(qli_act[0], qli_qc_ref)
    assert torch.equal(qli_act[1], qli_qs_ref)
    assert torch.equal(qli_act[2], qli_w_ref)
    assert torch.equal(vc_act, vc_ref)
    torch.testing.assert_close(ks_act, ks_ref, rtol=1e-6, atol=1e-7)
    # Vector vdiv vs scalar fdiv on amax / 127 can shift an exact half-step tie by 1 FP32 ULP;
    # verify 0-ULP rounding against the stored device FP32 scale (matching test_c8_query_rounding_at_half_steps).
    kc_tok = (kc_act.transpose(1, 2) if layout == "LBHNC" else kc_act).reshape(-1, num_kv_heads, head_dim)
    kc_ref_tok = (kc_ref.transpose(1, 2) if layout == "LBHNC" else kc_ref).reshape(-1, num_kv_heads, head_dim)
    ks_tok = ks_act.squeeze(-1).transpose(1, 2).reshape(-1, num_kv_heads)[main_slots]
    exp_kc_rows = (k_ref_3d.cpu().float() / ks_tok.cpu().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    assert torch.equal(kc_tok[main_slots].cpu(), exp_kc_rows)
    assert int((kc_act.int() - kc_ref.int()).abs().max().item()) <= 1
    untouched = torch.ones(kc_tok.shape[0], dtype=torch.bool, device="npu")
    untouched[main_slots] = False
    assert torch.equal(kc_tok[untouched], kc_ref_tok[untouched])
    if decode_mode:
        assert q_act is None and kv_act is None and c8_q_act is not None
        assert torch.equal(c8_q_act[0], main_qc_ref)
        assert torch.equal(c8_q_act[1], main_qs_ref)
    else:
        assert q_act is not None and kv_act is not None and c8_q_act is None
        assert torch.equal(q_act, q_ref)
        assert torch.equal(kv_act, kv_ref)


@torch.inference_mode()
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_broadcast_union_inputs_npu(kv_heads: int) -> None:
    """Verify multi-tile NPU replication of UnionSparseGen outputs across kv_heads."""
    init_device_properties_triton()
    gen = torch.Generator(device="cpu").manual_seed(900 + kv_heads)
    u_idx = torch.randint(-1, 512, (1, 63, 131), generator=gen, dtype=torch.int32).npu()
    u_cnt = torch.randint(0, 131, (1, 63), generator=gen, dtype=torch.int32).npu()
    exact = torch.randint(0, 256, (1, 503, 37), generator=gen, dtype=torch.int32).npu()
    inputs = (u_idx, u_cnt, exact)
    outputs = broadcast_union_inputs(inputs, kv_heads)
    if kv_heads == 1:
        assert outputs == inputs
    else:
        for act, src in zip(outputs, inputs):
            assert act.is_contiguous()
            assert torch.equal(act, src.expand(kv_heads, *src.shape[1:]).contiguous())
