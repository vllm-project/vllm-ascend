# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
@pytest.mark.parametrize("num_tokens", [1, 4])
def test_flat_gdn_forward_dispatches_packed_z_on_a3(device_type, num_tokens):
    head_size, local_v_heads, z_head_offset = 128, 2, 4
    qkv_width = z_head_offset * head_size
    width = qkv_width + local_v_heads * head_size
    qkvz = (torch.arange(num_tokens * width).reshape(num_tokens, width) % 11).to(torch.bfloat16)
    ba = torch.arange(num_tokens * 2 * local_v_heads, dtype=torch.bfloat16).reshape(num_tokens, -1)
    norm = Mock(side_effect=torch.mul)
    norm.norm_before_gate, norm.group_size, norm.bias = True, None, None
    norm.weight, norm.eps, norm.activation = torch.ones(head_size), 1e-6, "silu"

    def core(qkv, b, a, out, prefix, use_aiter):
        torch.testing.assert_close(qkv, qkvz[:, :qkv_width])
        torch.testing.assert_close(b, ba[:, :local_v_heads])
        torch.testing.assert_close(a, ba[:, local_v_heads:])
        assert b.is_contiguous() and a.is_contiguous()
        assert prefix == "test" and use_aiter is False
        out.fill_(2)

    def packed(out, projection, weight, eps, offset, activation):
        assert projection is qkvz and offset == z_head_offset
        assert weight is norm.weight and eps == norm.eps and activation == norm.activation
        return out.flatten(1) * projection[:, qkv_width:]

    packed_norm = Mock(side_effect=packed)
    layer = SimpleNamespace(
        in_proj_qkvz=lambda _: (qkvz, None),
        in_proj_ba=lambda _: (ba, None),
        out_proj=lambda x: (x, None),
        _split_ba_for_tp=lambda x: x.chunk(2, dim=-1),
        gqa_interleaved_layout=False,
        key_dim=2 * head_size,
        value_dim=4 * head_size,
        head_v_dim=head_size,
        num_v_heads=4,
        tp_size=2,
        norm=norm,
        prefix="test",
    )
    with (
        patch.object(torch.ops.vllm, "qwen_gdn_attention_core", side_effect=core, create=True),
        patch("vllm_ascend.attention.gdn.get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
        patch("vllm_ascend.attention.gdn.gdn_rms_norm_packed_z", packed_norm),
    ):
        result = AscendGatedDeltaNetAttention.forward(layer, torch.zeros(num_tokens, 1, dtype=torch.bfloat16))

    assert packed_norm.call_count == int(device_type == AscendDeviceType.A3)
    assert norm.call_count == int(device_type == AscendDeviceType.A2)
    torch.testing.assert_close(result, 2 * qkvz[:, qkv_width:])


@pytest.mark.parametrize("kind", ["head_first", "sequence_first", "mixed_slice"])
@pytest.mark.parametrize("chunk32_enabled", [False, True])
def test_a5_prefill_layout_preserves_values_and_output(kind, chunk32_enabled):
    tokens, nk, nv, dim = 7, 2, 4, 16
    qkv = [torch.randn(1, h, tokens, dim).transpose(1, 2) for h in (nk, nk, nv)]
    if kind == "sequence_first":
        qkv = [x.contiguous() for x in qkv]
    elif kind == "mixed_slice":
        qkv = [x[:, 2:] for x in qkv]
    count = qkv[0].shape[1]
    state = torch.randn(1, nv, dim, dim)
    output = torch.randn(1, count, nv, dim)
    gate = torch.randn(1, count, nv)
    meta = SimpleNamespace(
        cu_seqlens_host=(0, count),
        chunk_indices_chunk64_host=(0, 0),
        chunk_indices_chunk32_host=(0, 0) if chunk32_enabled else None,
        keep_meta=None,
    )

    def fused(q, k, v, g, beta, **kwargs):
        expected_layout = "BNSD" if kind == "head_first" else "BSND"
        assert kwargs["layout"] == expected_layout
        assert kwargs["chunk_size"] == (32 if chunk32_enabled else 64)
        expected_indices = meta.chunk_indices_chunk32_host if chunk32_enabled else meta.chunk_indices_chunk64_host
        assert kwargs["chunk_indices"] is expected_indices
        for actual, original in zip((q, k, v), qkv):
            assert actual.is_contiguous()
            expected = original.transpose(1, 2) if kind == "head_first" else original
            torch.testing.assert_close(actual, expected)
            if kind == "head_first":
                assert actual.data_ptr() == original.data_ptr()
        torch.testing.assert_close(g, gate)
        torch.testing.assert_close(beta, gate)
        return output, state

    profile = get_hardware_profile(AscendDeviceType.A5)
    if not chunk32_enabled:
        profile = replace(profile, capabilities=profile.capabilities - {HardwareCapability.FLA_GDN_PREFILL_CHUNK32})
    with patch("vllm_ascend.device.device_op.get_current_hardware_profile", return_value=profile):
        result, final_state = A5DeviceAdaptor.fla_gdn_prefill(*qkv, gate, gate, state, dim**-0.5, meta, fused)
    assert result is output
    assert final_state is state


@pytest.mark.parametrize("backend", ["base", "cann"])
@pytest.mark.parametrize("sliced", [False, True])
def test_head_first_l2norm_fallback_accepts_multiple_heads(backend, sliced):
    tokens, nk, nv, dim = 7, 2, 4, 128
    qkv = [torch.randn(1, heads, tokens, dim).transpose(1, 2) for heads in (nk, nk, nv)]
    if sliced:
        qkv = [x[:, :2] for x in qkv]
    count = qkv[0].shape[1]
    state = torch.randn(1, nv, dim, dim)
    gate = torch.zeros(1, count, nv)
    output = torch.randn(1, count, nv, dim)

    def norm(x):
        # Match the real upstream L2Norm's first operation. It raises on
        # head-first BSND views unless the caller packs them before norm.
        x.view(-1, x.shape[-1])
        return torch.nn.functional.normalize(x, dim=-1)

    if backend == "base":
        meta = SimpleNamespace(cu_seqlens_host=(0, count), chunk_indices_chunk64_host=((0, 0),), keep_meta=None)

        def fused(q, k, v, *args, **kwargs):
            # q/k normalization happens inside the fused kernel, so the adaptor
            # forwards the tensors untouched and only picks the layout by
            # contiguity: a sliced head-first view cannot stay contiguous.
            assert kwargs["use_qk_l2norm_in_kernel"] is True
            if sliced:
                assert kwargs["layout"] == "BSND"
                expected = [x.contiguous() for x in qkv]
            else:
                assert kwargs["layout"] == "BNSD"
                expected = [x.transpose(1, 2) for x in qkv]
            for got, want in zip((q, k, v), expected):
                assert got.is_contiguous()
                torch.testing.assert_close(got, want)
            return output, state

        actual, _ = BaseDeviceAdaptor.fla_gdn_prefill(*qkv, gate, gate, state, dim**-0.5, meta, fused)
    else:

        def fused(q, k, v, *args, **kwargs):
            for got, original in zip((q, k), qkv[:2]):
                torch.testing.assert_close(got, torch.nn.functional.normalize(original, dim=-1).squeeze(0))
            torch.testing.assert_close(v, qkv[2].squeeze(0))
            return output.squeeze(0), kwargs["initial_state"]

        with (
            patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=norm),
            patch("vllm_ascend.attention.gdn.torch_npu.npu_chunk_gated_delta_rule", side_effect=fused, create=True),
        ):
            actual, _ = AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
                *qkv, gate, gate, state, torch.tensor([0, count], dtype=torch.int32), dim**-0.5
            )
    torch.testing.assert_close(actual, output)
