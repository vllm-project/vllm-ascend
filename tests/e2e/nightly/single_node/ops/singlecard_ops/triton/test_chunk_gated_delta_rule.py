import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.base import PytestBase
from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import chunk_gated_delta_rule_pytorch
from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from vllm_ascend.ops.triton.fla.chunk_delta_hupdate import chunk_gated_delta_rule_fwd_hupdate
from vllm_ascend.ops.triton.fla.chunk_o import chunk_fwd_o
from vllm_ascend.ops.triton.fla.wy_fast import recompute_w_u_fwd


class TestChunkGatedDeltaRule(PytestBase):
    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    def test_triton_fusion_ops(self):
        mock_attn_metadata = MagicMock()
        mock_attn_metadata.num_decodes = 1
        mock_forward_context = MagicMock()
        mock_forward_context.attn_metadata = mock_attn_metadata

        q = torch.randn(1, 17, 4, 128, dtype=torch.bfloat16).npu()
        k = torch.randn(1, 17, 4, 128, dtype=torch.bfloat16).npu()
        v = torch.randn(1, 17, 8, 128, dtype=torch.bfloat16).npu()
        g = torch.randn(1, 17, 8, dtype=torch.float32).npu()
        beta = torch.randn(1, 17, 8, dtype=torch.bfloat16).npu()
        initial_state = torch.randn(3, 8, 128, 128, dtype=torch.bfloat16).npu()
        q_start_loc = torch.tensor([0, 1, 9, 17], dtype=torch.int32, device="npu")
        builder = SimpleNamespace(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_value_heads=8)),
                parallel_config=SimpleNamespace(tensor_parallel_size=1),
            )
        )
        chunk_metadata = _build_non_spec_chunked_prefill_metadata(builder, q_start_loc.cpu(), q.device)
        chunk_metadata.num_decodes = mock_attn_metadata.num_decodes
        assert chunk_metadata.cu_seqlens_host == (0, 1, 9, 17)
        assert chunk_metadata.chunk_indices_chunk64_host == (0, 0, 1, 0, 2, 0)

        with (
            patch("vllm_ascend.ops.triton.fla.chunk.get_forward_context", return_value=mock_forward_context),
            patch("vllm_ascend.ops.triton.fla.chunk.get_pcp_group", return_value=MagicMock(world_size=1)),
        ):
            (
                core_attn_out_non_spec,
                last_recurrent_state,
            ) = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=q_start_loc,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                prebuilt_meta=chunk_metadata,
            )

        assert core_attn_out_non_spec.shape == (1, 17, 8, 128)
        assert last_recurrent_state.shape == (3, 8, 128, 128)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_chunk_gated_delta_rule_310_state_layout_matches_vllm():
    q = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float32)
    k = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float32)
    v = torch.tensor([[[[10.0, 20.0, 30.0]]]], dtype=torch.float32)
    g = torch.zeros(1, 1, 1, dtype=torch.float32)
    beta = torch.ones(1, 1, 1, dtype=torch.float32)
    initial_state = torch.tensor(
        [[[[1.0, 2.0], [4.0, 8.0], [16.0, 32.0]]]],
        dtype=torch.float32,
    )

    out, final_state = chunk_gated_delta_rule_pytorch(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=None,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )

    expected_out = torch.tensor([[[[10.0, 20.0, 30.0]]]], dtype=torch.float32) / (2.0**0.5)
    expected_state = torch.tensor(
        [[[[10.0, 2.0], [20.0, 8.0], [30.0, 32.0]]]],
        dtype=torch.float32,
    )

    torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-5)
    assert final_state is not None
    torch.testing.assert_close(final_state, expected_state, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_fla_chunk_kernels_batched_decay_and_optional_guards():
    # RFC #27461 §3 repro across all four [B, H, T] FLA chunk kernels at K=V=128.
    B, T, H, K, V = 2, 64, 2, 128, 128
    ref_decay = math.exp(-1.0)
    k = torch.zeros((B, T, H, K), dtype=torch.bfloat16, device="npu")
    w = torch.zeros((B, T, H, K), dtype=torch.bfloat16, device="npu")
    u = torch.zeros((B, T, H, V), dtype=torch.bfloat16, device="npu")
    g_bht = torch.zeros((B, H, T), dtype=torch.float32, device="npu")
    g_bht[1, 0, :] = -1.0
    h0 = torch.ones((B, H, K, V), dtype=torch.float32, device="npu")

    # 1. chunk_delta_h (batched decay + g=None + save_new_value=False)
    _, v_new, ht = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g_bht, initial_state=h0, output_final_state=True, save_new_value=True
    )
    assert v_new is not None and ht is not None
    expected_ht = torch.ones((B, H, K, V), dtype=torch.float32)
    expected_ht[1, 0] = ref_decay
    torch.testing.assert_close(ht.cpu(), expected_ht, rtol=1e-4, atol=1e-4)

    _, v_none, ht_nog = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=None, initial_state=h0, output_final_state=True, save_new_value=False
    )
    assert v_none is None and ht_nog is not None
    torch.testing.assert_close(ht_nog.cpu(), h0.cpu(), rtol=1e-5, atol=1e-5)

    # 2. chunk_delta_hupdate (batched multi-chunk NT=2, T=100 + g=None)
    T2 = 100
    k2 = torch.zeros((B, T2, H, K), dtype=torch.bfloat16, device="npu")
    w2 = torch.zeros((B, T2, H, K), dtype=torch.bfloat16, device="npu")
    u2 = torch.zeros((B, T2, H, V), dtype=torch.bfloat16, device="npu")
    g2_bht = torch.zeros((B, H, T2), dtype=torch.float32, device="npu")
    g2_bht[1, 0, :] = -0.5
    h_upd = chunk_gated_delta_rule_fwd_hupdate(k=k2, w=w2, u=u2, g=g2_bht)
    eye = torch.eye(K, dtype=torch.float32)
    torch.testing.assert_close(h_upd[1, 0, 0].cpu(), eye, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[1, 2, 0].cpu(), eye * math.exp(-1.0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[1, 2, 1].cpu(), eye, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[0, 2, 1].cpu(), eye, rtol=1e-4, atol=1e-4)
    h_upd_nog = chunk_gated_delta_rule_fwd_hupdate(k=k2, w=w2, u=u2, g=None)
    torch.testing.assert_close(h_upd_nog[1, 2, 0].cpu(), eye, rtol=1e-4, atol=1e-4)

    # 3. chunk_o (batched decay + g=None)
    q = torch.zeros((B, T, H, K), dtype=torch.float32, device="npu")
    q[..., 0] = 1.0
    hs = torch.ones((B, 1, H, K, V), dtype=torch.float32, device="npu")
    g_bth = torch.zeros((B, T, H), dtype=torch.float32, device="npu")
    g_bth[1, :, 0] = -1.0
    o = chunk_fwd_o(q=q, k=torch.zeros_like(q), v=torch.zeros_like(q), h=hs, g=g_bth, scale=1.0)
    expected_o = torch.ones((B, T, H, V), dtype=torch.float32)
    expected_o[1, :, 0, :] = ref_decay
    torch.testing.assert_close(o.cpu(), expected_o, rtol=1e-4, atol=1e-4)
    o_nog = chunk_fwd_o(q=q, k=torch.zeros_like(q), v=torch.zeros_like(q), h=hs, g=None, scale=1.0)
    torch.testing.assert_close(o_nog.cpu(), torch.ones_like(expected_o), rtol=1e-4, atol=1e-4)

    # 4. wy_fast (batched multi-chunk tail T=100 + GQA H=4, Hg=2 + varlen)
    Hg, H4, BT = 2, 4, 64
    k_wy = torch.ones((B, T2, Hg, K), dtype=torch.float32, device="npu")
    k_wy[:, :, 1, :] = 3.0
    v_wy = torch.ones((B, T2, H4, V), dtype=torch.float32, device="npu")
    A_wy = torch.zeros((B, T2, H4, BT), dtype=torch.float32, device="npu")
    for t_idx in range(T2):
        A_wy[:, t_idx, :, t_idx % BT] = 1.0
    beta_bth = torch.ones((B, T2, H4), dtype=torch.float32, device="npu")
    beta_bth[1, :, 2] = 2.0
    g_wy = torch.zeros((B, H4, T2), dtype=torch.float32, device="npu")
    g_wy[1, 2, :] = -1.0
    w_out, u_out = recompute_w_u_fwd(k=k_wy, v=v_wy, beta=beta_bth, g_cumsum=g_wy, A=A_wy)
    expected_u = torch.ones((B, T2, H4, V), dtype=torch.float32)
    expected_u[1, :, 2, :] = 2.0
    expected_w = torch.ones((B, T2, H4, K), dtype=torch.float32)
    expected_w[1, :, 2, :] = 2.0 * ref_decay
    expected_w[:, :, 2:, :] *= 3.0
    torch.testing.assert_close(u_out.cpu(), expected_u, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_out.cpu(), expected_w, rtol=1e-4, atol=1e-4)

    # 5. Varlen (cu_seqlens=[0, 64, 100]) sanity across all 4 kernels
    cu = torch.tensor([0, 64, 100], dtype=torch.int64, device="npu")
    k_vl = torch.zeros((1, T2, H, K), dtype=torch.bfloat16, device="npu")
    w_vl = torch.zeros((1, T2, H, K), dtype=torch.bfloat16, device="npu")
    u_vl = torch.zeros((1, T2, H, V), dtype=torch.bfloat16, device="npu")
    g_vl_bht = torch.zeros((1, H, T2), dtype=torch.float32, device="npu")
    g_vl_bht[0, 0, 64:] = -1.0
    h0_vl = torch.ones((2, H, K, V), dtype=torch.float32, device="npu")
    h_vl, _, ht_vl = chunk_gated_delta_rule_fwd_h(
        k=k_vl, w=w_vl, u=u_vl, g=g_vl_bht, initial_state=h0_vl, output_final_state=True, cu_seqlens=cu
    )
    assert ht_vl is not None
    torch.testing.assert_close(ht_vl.cpu(), expected_ht, rtol=1e-4, atol=1e-4)
    hu_vl = chunk_gated_delta_rule_fwd_hupdate(k=k_vl, w=w_vl, u=u_vl, g=g_vl_bht, cu_seqlens=cu)
    torch.testing.assert_close(hu_vl[0, 3, 0].cpu(), eye * ref_decay, rtol=1e-4, atol=1e-4)
    q_vl = torch.zeros((1, T2, H, K), dtype=torch.float32, device="npu")
    q_vl[..., 0] = 1.0
    o_vl = chunk_fwd_o(
        q=q_vl,
        k=torch.zeros_like(q_vl),
        v=torch.zeros_like(q_vl),
        h=h_vl.float(),
        g=g_vl_bht.transpose(1, 2).contiguous(),
        scale=1.0,
        cu_seqlens=cu,
    )
    torch.testing.assert_close(o_vl[0, 64:, 0].cpu(), torch.full((36, V), ref_decay), rtol=1e-4, atol=1e-4)
    A_vl = torch.zeros((1, T2, H, BT), dtype=torch.float32, device="npu")
    for t_idx in range(64):
        A_vl[0, t_idx, :, t_idx] = 1.0
    for t_idx in range(36):
        A_vl[0, 64 + t_idx, :, t_idx] = 1.0
    beta_vl = torch.ones((1, T2, H), dtype=torch.float32, device="npu")
    beta_vl[0, 64:, 0] = 2.0
    w_vl_o, u_vl_o = recompute_w_u_fwd(
        k=torch.ones((1, T2, H, K), dtype=torch.float32, device="npu"),
        v=torch.ones((1, T2, H, V), dtype=torch.float32, device="npu"),
        beta=beta_vl,
        g_cumsum=g_vl_bht,
        A=A_vl,
        cu_seqlens=cu,
    )
    torch.testing.assert_close(u_vl_o[0, 64:, 0].cpu(), torch.full((36, V), 2.0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_vl_o[0, 64:, 0].cpu(), torch.full((36, K), 2.0 * ref_decay), rtol=1e-4, atol=1e-4)
    torch.npu.empty_cache()
