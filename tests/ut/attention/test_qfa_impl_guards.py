# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Tests for QFA INT8 startup guards and batch metadata."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    qfa_int8_cache_spec,
    qfa_int8_packet_shapes_and_dtypes,
    qfa_int8_page_size_bytes,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
from vllm_ascend.compilation import updatable_graph
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.triton.qfa_quant_cache import qfa_quant_cache
from vllm_ascend.quantization.methods.kv_cache.kv_c8 import AscendQFAKVCacheAttentionMethod
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

PROFILE_PATCH = "vllm_ascend.attention.attention_int8_gqa.get_current_hardware_profile"


def _profile(supported: bool):
    profile = MagicMock()
    profile.supports.return_value = supported
    return profile


def _impl_with(vllm_config):
    # Bypass the NPU-bound backend initializer.
    impl = object.__new__(AscendQFA3Int8Impl)
    impl.vllm_config = vllm_config
    return impl


def _config(pcp=1, skip_layers=()):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=list(skip_layers)),
    )


def test_supported_config_passes():
    with patch(PROFILE_PATCH, return_value=_profile(True)):
        _impl_with(_config(pcp=2))._validate_supported_config()


@pytest.mark.parametrize("sharded", [False, True], ids=["replicated-decode", "sharded-decode"])
def test_pcp_gathers_kv_before_int8_scatter(sharded):
    impl = _impl_with(_config(pcp=2))
    impl.is_pcp_decode_sharded = sharded
    impl._fused_quant_cache = True
    impl.kv_sharing_target_layer_name = None
    metadata = SimpleNamespace(
        pcp_partitioned=True,
        pcp_local_num_input_tokens=3,
        num_actual_tokens=2,
        num_decode_tokens=1,
        slot_mapping=torch.tensor([1, 2, -1, 131 if sharded else 1, 132, -1]),
    )
    x = torch.arange(4.0).view(4, 1, 1)
    cache = torch.empty(2, 1, 1, 128, 1)
    with (
        patch("vllm.v1.attention.ops.pcp.get_pcp_group") as group,
        patch("torch_npu.npu_dynamic_quant", side_effect=lambda k, **kw: (k * 2, k.squeeze(-1)), create=True),
        patch("torch_npu.npu_quantize", side_effect=lambda v, *a, **kw: v * 3, create=True),
        patch("vllm_ascend.ops.triton.qfa_kv_scatter.scatter_kv_payload") as payload,
        patch("vllm_ascend.ops.triton.qfa_kv_scatter.scatter_k_descale") as descale,
        patch("vllm_ascend.attention.attention_int8_gqa.notify_kv_cache_written") as notify,
    ):
        group.return_value.world_size = 2
        group.return_value.all_gather.side_effect = lambda t, dim: torch.cat((t, t + 10))
        q, scales = impl._prepare_qfa_inputs(x, x, x + 20, (cache,) * 3, metadata, None, torch.ones(1))

    torch.testing.assert_close(q, x[:2] * 2)
    torch.testing.assert_close(scales, x[:2].squeeze(-1).T)
    notify.assert_called_once_with()
    expected = torch.tensor([0.0, 1, 2, 10, 11, 12] if sharded else [0.0, 1, 2, 11, 12])
    slots = torch.tensor([1, 2, 0, 131, 132, 0] if sharded else [1, 2, 0, 132, 0])
    key, value = payload.call_args_list
    for call, data in ((key, expected * 2), (value, (expected + 20) * 3), (descale.call_args, expected)):
        torch.testing.assert_close(call.args[0].flatten(), data)
        pages, offsets = call.args[2]
        torch.testing.assert_close(pages, slots // 128)
        torch.testing.assert_close(offsets, slots % 128)


@pytest.mark.parametrize("partitioned", [True, False])
def test_idle_rank_writes_only_for_pcp(partitioned):
    impl = _impl_with(_config(pcp=2))
    impl._fused_quant_cache = True
    impl.attn_type = AttentionType.DECODER
    impl.sliding_window = None
    impl.kv_sharing_target_layer_name = None
    impl.num_kv_heads = 1
    layer = SimpleNamespace(v_cache_scale=torch.ones(1))
    metadata = SimpleNamespace(pcp_partitioned=partitioned, num_actual_tokens=0)
    x = torch.empty(2, 1, 1)
    output = torch.empty_like(x)
    with (
        patch.object(impl, "reshape_and_cache") as write,
        patch("torch_npu.npu_dynamic_quant", create=True) as quantize,
        patch("vllm_ascend.attention.attention_int8_gqa.attention_transfer_window") as window,
    ):
        assert impl.forward(layer, x, x, x, (x,) * 3, metadata, output) is output
    assert write.call_count == int(partitioned)
    quantize.assert_not_called()
    window.return_value.__enter__.assert_called_once()


def test_rejects_skip_layers():
    with (
        patch(PROFILE_PATCH, return_value=_profile(True)),
        pytest.raises(NotImplementedError, match="skip-layers"),
    ):
        _impl_with(_config(skip_layers=["model.layers.3.self_attn"]))._validate_supported_config()


def test_rejects_unsupported_device():
    with (
        patch(PROFILE_PATCH, return_value=_profile(False)),
        pytest.raises(NotImplementedError, match="A2/A3 hardware"),
    ):
        _impl_with(_config())._validate_supported_config()


def test_static_kernel_plain_graph_capture_isolates_qfa_step_cache():
    impl = _impl_with(_config())
    metadata = SimpleNamespace(
        query_start_loc_gpu=torch.tensor([0, 1]),
        seq_lens_gpu=torch.tensor([1]),
        qfa_int8_step_cache={},
    )

    # Patch the torch.npu object the implementation reads. String-target patch
    # resolves sys.modules["torch.npu"], which another test in this xdist worker
    # may have replaced without updating the attribute on torch.
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True) as is_capturing:
        _, collected = impl._step_lengths(metadata, num_tokens=1)
        assert metadata.qfa_int8_step_cache == {}

        # The live forward uses the same metadata object as the dump graph.
        is_capturing.return_value = False
        metadata.seq_lens_gpu.fill_(5)
        _, live = impl._step_lengths(metadata, num_tokens=1)
        _, next_layer = impl._step_lengths(metadata, num_tokens=1)

    assert collected.tolist() == [1]
    assert live.tolist() == [5]
    assert next_layer is live


def test_updatable_graph_capture_shares_qfa_step_lengths_across_layers():
    impl = _impl_with(_config())
    metadata = SimpleNamespace(
        query_start_loc_gpu=torch.tensor([0, 1]),
        seq_lens_gpu=torch.tensor([1]),
        qfa_int8_step_cache={},
    )
    graph = SimpleNamespace(capture_resources={})
    graph.get_capture_resource = lambda key, factory, use_max_workspace=False: (
        updatable_graph.UpdatableGraph.get_capture_resource(graph, key, factory, use_max_workspace)
    )

    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=True),
        patch.object(updatable_graph, "_ACTIVE_GRAPH", SimpleNamespace(get=lambda: graph)),
    ):
        first = impl._step_lengths(metadata, num_tokens=1)
        second = impl._step_lengths(metadata, num_tokens=1)

    assert second is first
    assert metadata.qfa_int8_step_cache == {}
    assert "lengths" in next(iter(graph.capture_resources.values()))


@dataclass
class _Spec:
    num_kv_heads: int
    block_size: int
    head_size: int
    dtype: torch.dtype = torch.bfloat16
    state_content_bytes: int = 0


def test_cache_spec_pow2_geometry_passes():
    spec = qfa_int8_cache_spec(_Spec(num_kv_heads=4, block_size=128, head_size=256))
    assert spec.dtype == torch.int8
    assert spec.state_content_bytes > 0


@pytest.mark.parametrize(
    ("num_kv_heads", "head_size", "match"),
    [
        (6, 256, "power-of-two"),
        # D192 is six 32-byte fragments: the packet planner used to accept it
        # and the scatter wrappers rejected it only at the first cache write
        # (review finding); planning now fails fast.
        (4, 192, "power-of-two"),
        (4, 130, "multiple-of-32"),
    ],
)
def test_cache_spec_rejects_invalid_geometry_at_planning(num_kv_heads, head_size, match):
    with pytest.raises(ValueError, match=match):
        qfa_int8_cache_spec(_Spec(num_kv_heads=num_kv_heads, block_size=128, head_size=head_size))


class _Layer(torch.nn.Module):
    def __init__(self, num_kv_heads: int):
        super().__init__()
        self.num_kv_heads = num_kv_heads


@pytest.mark.parametrize(
    "cache_dtype,expected_impl", [("auto", AscendAttentionBackendImpl), ("int8", AscendQFA3Int8Impl)]
)
def test_qfa_recipe_selects_impl_without_replacing_backend(cache_dtype, expected_impl):
    config = _config()
    config.cache_config.cache_dtype = cache_dtype
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    method = AscendQFAKVCacheAttentionMethod()
    layer = _Layer(4)
    layer.attn_backend = AscendAttentionBackend
    with patch("vllm_ascend.attention.attention_v1.get_current_vllm_config_or_none", return_value=config):
        layer.impl = object.__new__(layer.attn_backend.get_impl_cls())
    method.create_weights(layer)
    assert layer.attn_backend is AscendAttentionBackend
    assert type(layer.impl) is expected_impl
    assert layer.v_cache_scale.dtype == torch.float32


def test_v_cache_scale_keeps_fp32_calibration_bits():
    # A BF16 parameter would round 0.1 to 0.10009765625 on load, and the
    # lost bits could not be recovered by the later FP32 cast.
    method = AscendQFAKVCacheAttentionMethod()
    layer = _Layer(4)
    method.create_weights(layer)
    calibrated = torch.full((4,), 0.1, dtype=torch.float32)
    layer.v_cache_scale.weight_loader(layer.v_cache_scale, calibrated)
    assert layer.v_cache_scale.dtype == torch.float32
    assert torch.equal(layer.v_cache_scale.data, calibrated)


@pytest.mark.parametrize("device,enabled", [(AscendDeviceType.A3, True), (AscendDeviceType.A2, False)])
def test_qfa_triton_writer_is_a3_only(device, enabled):
    with patch(PROFILE_PATCH, return_value=get_hardware_profile(device)):
        assert AscendQFA3Int8Impl._has_fused_quant_cache() is enabled


@pytest.mark.parametrize("dim", [48, 192])
def test_qfa_writer_rejects_unsupported_head_size(dim):
    x = torch.empty(0, 1, dim, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=f"head_size={dim}"):
        qfa_quant_cache(x, x, x, None, None, None, None, None, None)


@pytest.mark.parametrize("case", ["shared", "no_kv", "disabled"])
def test_qfa_fallback_preserves_cache_ownership(case):
    impl = _impl_with(_config())
    impl._fused_quant_cache = case != "disabled"
    impl.kv_sharing_target_layer_name = "layer.0" if case == "shared" else None
    impl.reshape_and_cache = MagicMock()
    q = torch.empty(4, 16, 256, dtype=torch.bfloat16)
    k = torch.empty(4, 1, 256, dtype=q.dtype)
    if case == "no_kv":
        k = None
    cache = torch.empty(2, 1, 8, 128, 32, dtype=torch.int8)
    scales = torch.arange(64, dtype=torch.float32).view(4, 16)
    module = "vllm_ascend.attention.attention_int8_gqa"
    with patch(f"{module}.torch_npu.npu_dynamic_quant", return_value=(q, scales)):
        _, descale = impl._prepare_qfa_inputs(
            q, k, k, (cache, None, cache), SimpleNamespace(num_actual_tokens=4, pcp_partitioned=False), None, None
        )
    assert torch.equal(descale, scales.T)
    assert descale.is_contiguous()
    assert impl.reshape_and_cache.call_count == int(case not in ("shared", "no_kv"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("heads,kv_heads,dim,block_size", [(1, 1, 32, 17), (6, 2, 128, 64), (12, 4, 512, 256)])
def test_qfa_fusion_uses_packet_geometry(heads, kv_heads, dim, block_size, dtype):
    impl = _impl_with(_config())
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, kv_heads, dim
    impl.kv_sharing_target_layer_name = None
    module = "vllm_ascend.attention.attention_int8_gqa"
    packed = torch.empty(2, heads + 2 * kv_heads, dim, dtype=dtype)
    q, k, v = packed.split([heads, kv_heads, kv_heads], dim=1)
    pitch = qfa_int8_page_size_bytes(kv_heads, block_size, dim)
    raw = torch.empty(2 * pitch, dtype=torch.int8)
    shapes, dtypes = qfa_int8_packet_shapes_and_dtypes(2, kv_heads, dim, block_size)
    cache = create_cache_component_views(raw, shapes, dtypes, pitch)
    v_scale = torch.ones(kv_heads, dtype=torch.float32)
    meta = SimpleNamespace(
        num_actual_tokens=2, pcp_partitioned=False, slot_mapping=torch.tensor([block_size - 1, block_size])
    )
    q_int8 = torch.empty_like(q, dtype=torch.int8)
    q_descale = torch.empty(heads, 2, dtype=torch.float32)
    op = MagicMock(return_value=(q_int8, q_descale))
    impl._fused_quant_cache = True
    with (
        patch(f"{module}.qfa_quant_cache", op),
        patch(f"{module}.notify_kv_cache_written") as notify,
    ):
        quantized, descale = impl._prepare_qfa_inputs(q, k, v, cache, meta, None, v_scale)
        assert quantized is q_int8
        assert descale is q_descale
        op.assert_called_once()
        for original, passed in zip((q, k, v), op.call_args.args[:3]):
            assert passed.data_ptr() == original.data_ptr()
            assert passed.stride() == original.stride()
        scale, pages, offsets, k_cache, k_descale, v_cache = op.call_args.args[3:]
        assert scale is v_scale
        assert k_cache is cache[0]
        assert k_descale is cache[1]
        assert v_cache is cache[2]
        assert torch.equal(pages, torch.tensor([0, 1]))
        assert torch.equal(offsets, torch.tensor([block_size - 1, 0]))
        notify.assert_called_once_with()


def test_qfa_fusion_failure_does_not_notify_or_retry():
    impl = _impl_with(_config())
    impl._fused_quant_cache = True
    impl.kv_sharing_target_layer_name = None
    impl.reshape_and_cache = MagicMock()
    q = torch.empty(1, 1, 32, dtype=torch.bfloat16)
    cache = torch.empty(1, 1, 1, 16, 32, dtype=torch.int8)
    meta = SimpleNamespace(num_actual_tokens=1, pcp_partitioned=False, slot_mapping=torch.tensor([0]))

    op = MagicMock(side_effect=RuntimeError("kernel failed"))
    with (
        patch("vllm_ascend.attention.attention_int8_gqa.qfa_quant_cache", op),
        patch("vllm_ascend.attention.attention_int8_gqa.notify_kv_cache_written") as notify,
        pytest.raises(RuntimeError, match="kernel failed"),
    ):
        impl._prepare_qfa_inputs(q, q, q, (cache, None, cache), meta, None, torch.ones(1))
    op.assert_called_once()
    notify.assert_not_called()
    impl.reshape_and_cache.assert_not_called()
    assert impl._fused_quant_cache
