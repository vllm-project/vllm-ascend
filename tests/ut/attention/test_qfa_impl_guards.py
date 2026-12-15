# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Tests for QFA INT8 startup guards and batch metadata."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    qfa_int8_cache_spec,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
from vllm_ascend.compilation import updatable_graph
from vllm_ascend.quantization.methods.kv_cache.kv_c8 import AscendQFAKVCacheAttentionMethod

PROFILE_PATCH = "vllm_ascend.attention.attention_int8_gqa.get_current_hardware_profile"


def _profile(supported: bool):
    profile = MagicMock()
    profile.supports.return_value = supported
    return profile


def _impl_with(vllm_config):
    # object.__new__ bypasses the full backend __init__ (NPU-bound); the
    # guards only read vllm_config, mirroring the mxfp ut pattern.
    impl = object.__new__(AscendQFA3Int8Impl)
    impl.vllm_config = vllm_config
    return impl


def _config(pcp=1, skip_layers=()):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=list(skip_layers)),
    )


@pytest.mark.parametrize("pcp", [1, 2])
def test_supported_config_passes(pcp):
    with patch(PROFILE_PATCH, return_value=_profile(True)):
        _impl_with(_config(pcp=pcp))._validate_supported_config()


def test_pcp_gathers_kv_before_int8_scatter():
    impl = _impl_with(_config(pcp=2))
    impl.is_pcp_decode_sharded = False
    metadata = SimpleNamespace(
        uses_pcp_sharded_layout=True,
        pcp_local_num_input_tokens=3,
        num_actual_tokens=2,
        num_decode_tokens=1,
        slot_mapping=torch.tensor([1, 2, -1, 1, 3, -1]),
    )
    x = torch.arange(4.0).view(4, 1, 1)
    cache = torch.empty(1, 1, 1, 128, 1)
    with (
        patch("vllm.v1.attention.ops.pcp.get_pcp_group") as group,
        patch("torch_npu.npu_dynamic_quant", side_effect=lambda k, **kw: (k, k.squeeze(-1)), create=True),
        patch("torch_npu.npu_quantize", side_effect=lambda v, *a, **kw: v, create=True),
        patch("vllm_ascend.ops.triton.qfa_kv_scatter.scatter_kv_payload") as payload,
        patch("vllm_ascend.ops.triton.qfa_kv_scatter.scatter_k_descale") as scale,
        patch("vllm_ascend.attention.attention_int8_gqa.notify_kv_cache_written"),
    ):
        group.return_value.world_size = 2
        group.return_value.all_gather.side_effect = lambda t, dim: torch.cat((t, t + 10))
        impl.reshape_and_cache(x, x, x + 20, (cache,) * 3, metadata, v_scale=torch.ones(1))

    expected = torch.tensor([0.0, 1.0, 2.0, 11.0, 12.0])
    torch.testing.assert_close(payload.call_args_list[0].args[0].flatten(), expected)
    torch.testing.assert_close(payload.call_args_list[1].args[0].flatten(), expected + 20)
    torch.testing.assert_close(scale.call_args.args[0].flatten(), expected)
    assert scale.call_args.args[2][1].tolist() == [1, 2, 0, 3, 0]


@pytest.mark.parametrize("tag", ["dflash_head", "dspark_head"])
def test_replicated_draft_allows_physical_pcp(tag):
    from vllm.compilation.backends import set_model_tag

    impl = _impl_with(_config(pcp=4))
    with set_model_tag(tag), patch(PROFILE_PATCH, return_value=_profile(True)):
        impl._validate_supported_config()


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
