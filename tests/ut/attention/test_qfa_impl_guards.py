# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Tests for QFA INT8 startup guards, batch metadata and output handling."""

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


def test_supported_config_passes():
    with patch(PROFILE_PATCH, return_value=_profile(True)):
        _impl_with(_config())._validate_supported_config()


def test_rejects_prefill_context_parallelism():
    with (
        patch(PROFILE_PATCH, return_value=_profile(True)),
        pytest.raises(NotImplementedError, match="prefill context parallelism"),
    ):
        _impl_with(_config(pcp=2))._validate_supported_config()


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


@pytest.mark.parametrize("case", ["direct", "legacy", "fp16", "strided"])
@pytest.mark.parametrize("tokens", [1, 3])
def test_qfa_writes_only_live_rows(case, tokens):
    impl = _impl_with(SimpleNamespace(model_config=SimpleNamespace(max_model_len=128)))
    impl.num_heads, impl.num_kv_heads, impl.head_size = 2, 1, 128
    impl.scale, impl.sliding_window, impl.attn_type = 1.0, None, "decoder"
    impl._p_scale = None
    layer = SimpleNamespace(v_cache_scale=torch.ones(1))
    metadata = SimpleNamespace(
        num_actual_tokens=tokens,
        max_query_len=tokens,
        query_start_loc_gpu=torch.tensor([0, tokens]),
        seq_lens_gpu=torch.tensor([tokens]),
        block_tables=torch.tensor([[0]]),
    )
    query = torch.zeros(tokens + 1, 2, 128, dtype=torch.bfloat16)
    kv_cache = (torch.empty(1),) * 3
    quantized = (query[:tokens].to(torch.int8), torch.ones(tokens, 2))
    flashinfer = MagicMock()

    def legacy_attend(*args, **kwargs):
        assert "out" not in kwargs
        return torch.full_like(query[:tokens], value), None

    def attend(*args, out=None, **kwargs):
        if case == "direct":
            dest, lse = out
            assert dest.data_ptr() == output.data_ptr()
            assert dest.shape == (tokens, 2, 128)
            assert lse.shape == (0,) and lse.dtype == torch.float32
        else:
            assert out is None
            dest = torch.empty_like(query[:tokens])
        return dest.fill_(value), None

    flashinfer.quant_flash_attn = legacy_attend if case == "legacy" else attend
    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
        patch.dict("sys.modules", {"flashinfer": flashinfer}),
        patch("vllm_ascend.attention.attention_int8_gqa.torch_npu.npu_dynamic_quant", return_value=quantized),
    ):
        # Reuse the step metadata across layers with distinct output buffers.
        for value in (1, 2):
            output = torch.full_like(query, -1)
            if case == "fp16":
                output = output.half()
            elif case == "strided":
                output = output.transpose(1, 2).contiguous().transpose(1, 2)
            result = impl.forward(layer, query, None, None, kv_cache, metadata, output=output)
            assert result is output
            assert torch.all(output[:tokens] == value)
            assert torch.all(output[tokens:] == -1)
            assert "out" not in flashinfer.quant_flash_attn_metadata.call_args.kwargs
            assert "out" not in metadata.qfa_int8_step_cache["qfa_options"]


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
