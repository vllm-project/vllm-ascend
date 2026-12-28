# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    qsa_store_key_position_rows,
    quantize_qsa_indexer_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_prepare import try_qsa_c8_prepare
from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import try_qsa_compress_groups_norm_rope_store
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION),
    reason="Requires FP8 attention",
)


@pytest.mark.parametrize(
    ("n", "h"), [(1, 0), (2, 1), (3, 3), (9, 2), (52, 124), (1274, 129792), (6650, 123136), (8186, 0)]
)
def test_mxfp8_prepare(n, h):
    head_cfg, decode_mode = (16, 2, 4), False
    import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope  # noqa: F401

    init_device_properties_triton()
    num_q_heads, num_kv_heads, idx_q_heads = head_cfg
    gen = torch.Generator(device="cpu").manual_seed(2026 + num_q_heads * 13 + idx_q_heads * 7 + int(decode_mode))
    head_dim = 256
    idx_dim, rope_dim, ratio = 128, 64, 4
    q_size, kv_size = num_q_heads * head_dim, num_kv_heads * head_dim
    # Request 0 starts at h and may read earlier ring slots.
    # Request 1 spans logical positions [0..5].
    req_starts = [0, n, n + 6]
    live_rows, total_rows = n + 6, n + 8
    width = 2 * q_size + 2 * kv_size + idx_q_heads * idx_dim + idx_dim

    projection = torch.randn(total_rows, width, generator=gen, dtype=torch.bfloat16).npu()
    positions = torch.randint(0, 128, (3, total_rows), generator=gen, dtype=torch.int64).npu()
    angles = torch.randn(256, 32, generator=gen)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).bfloat16().npu()
    q_w = (torch.randn(head_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    k_w = (torch.randn(head_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    iq_w = (torch.randn(idx_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()
    ik_w = (torch.randn(idx_dim, generator=gen, dtype=torch.bfloat16) * 0.1).npu()

    logical_pos = torch.tensor([*range(h, h + n), *range(0, 6)], dtype=torch.int64, device="npu")
    token_to_req = torch.tensor([0] * n + [1] * 6, dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(req_starts, dtype=torch.int32, device="npu")
    state_size = 6
    state_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    raw_slots = torch.tensor(
        [*(p % state_size for p in range(h, h + n)), *(state_size + (p % state_size) for p in range(0, 6))],
        dtype=torch.int64,
        device="npu",
    )
    comp_slots_list = []
    k_work_list = []
    next_cslot = 0
    for r, (s, e) in enumerate(zip(req_starts[:-1], req_starts[1:])):
        w_idx = 0
        for tok in range(s, e):
            lp = h + tok if r == 0 else tok - n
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
    comp_ref = torch.zeros(70, 32, 1, 128, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    comp_act = comp_ref.view(torch.uint8).clone().view(torch.float8_e4m3fn)
    scale_ref = torch.zeros(70, 32, 1, device="npu")
    scale_act = scale_ref.clone()
    # Reference unfused chain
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
    assert try_qsa_compress_groups_norm_rope_store(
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
        ik_w,
        cos_sin,
        comp_ref,
        1e-6,
        compressed_scale_cache=scale_ref,
    )
    # Match QSAIndexerMetadataBuilder's retained-tail ring contract (`min(query_len, state_size)` rows per request).
    tail_rows = [tok for s, e in zip(req_starts[:-1], req_starts[1:]) for tok in range(max(s, e - state_size), e)]
    tail_idx = torch.tensor(tail_rows, dtype=torch.int64, device="npu")
    qsa_store_key_position_rows(
        raw_ref,
        rope_ref,
        raw_slots.index_select(0, tail_idx),
        ik_ref[:live_rows].index_select(0, tail_idx),
        pos_rows.index_select(0, tail_idx),
    )
    qc, qs = quantize_qsa_indexer_rows(iq_ref[:live_rows])

    # Also verify the fallback compression path when the full Prepare kernel is unavailable.
    raw_state, rope_state = init_raw.clone(), init_rope.clone()
    comp_state = torch.zeros_like(comp_ref.view(torch.uint8)).view(torch.float8_e4m3fn)
    scale_state = torch.zeros_like(scale_ref)
    assert try_qsa_compress_groups_norm_rope_store(
        ik_ref[:live_rows],
        pos_rows,
        raw_state,
        state_table,
        token_to_req,
        query_start_loc,
        logical_pos,
        compressed_slots,
        ratio,
        rope_state,
        ik_w,
        cos_sin,
        comp_state,
        1e-6,
        compressed_scale_cache=scale_state,
        raw_slots=raw_slots,
    )
    assert torch.equal(raw_state, raw_ref)
    assert torch.equal(rope_state, rope_ref)
    assert torch.equal(comp_state.view(torch.uint8), comp_ref.view(torch.uint8))
    assert torch.equal(scale_state, scale_ref)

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
        fp8_scale_cache=scale_act,
    )
    assert prepared is not None
    q_act, kv_act, c8_q_act, qli_act = prepared
    assert torch.equal(gate_act, gate_ref)
    assert torch.equal(comp_act.view(torch.uint8), comp_ref.view(torch.uint8))
    assert torch.equal(scale_act, scale_ref)
    assert torch.equal(raw_act, raw_ref)
    assert torch.equal(rope_act, rope_ref)
    assert torch.equal(qli_act[0].view(torch.uint8), qc.view(torch.uint8))
    assert torch.equal(qli_act[1], qs.squeeze(-1))
    assert torch.equal(q_act, q_ref)
    assert torch.equal(kv_act, kv_ref)
