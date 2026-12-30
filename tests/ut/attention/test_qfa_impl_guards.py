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


@pytest.mark.parametrize(
    "pcp,kv_heads,dim,actual,decode,sharded",
    [
        (4, 2, 256, 3, 0, False),
        (4, 1, 256, 3, 1, False),
        (2, 1, 256, 3, 1, True),
        (2, 1, 256, 3, 3, False),
        (8, 4, 128, 0, 0, False),
    ],
)
def test_pcp_cache_rows_preserve_local_query_metadata(pcp, kv_heads, dim, actual, decode, sharded):
    impl = _impl_with(_config(pcp=pcp))
    impl.is_pcp_decode_sharded = sharded
    rows = 3
    prefix = 0 if sharded else decode
    key, value = torch.randn(rows, 2 * kv_heads, dim).chunk(2, dim=1)
    slots = torch.arange(pcp * rows)
    slots[actual:rows] = -1
    meta = SimpleNamespace(
        pcp_partitioned=True,
        pcp_local_num_input_tokens=rows,
        num_actual_tokens=actual,
        num_decode_tokens=decode,
        slot_mapping=slots,
    )
    k8, v8 = key.round().to(torch.int8), value.round().to(torch.int8)
    scales = torch.rand(rows, kv_heads)
    cache = (torch.empty(1, kv_heads, 1, 4, 32), None, None)
    group = MagicMock(world_size=pcp)
    # Give each remote rank distinct rows to catch packet and slot ordering errors.
    remote = torch.arange(1, pcp, dtype=torch.int8).repeat_interleave(rows - prefix)
    group.all_gather.side_effect = lambda x, dim: torch.cat((x, remote[:, None].expand(-1, x.size(1))), dim=dim)
    module = "vllm_ascend.attention.attention_int8_gqa"
    scatter = "vllm_ascend.ops.triton.qfa_kv_scatter"
    with (
        patch("vllm.v1.attention.ops.pcp.get_pcp_group", return_value=group),
        patch(f"{module}.torch_npu.npu_dynamic_quant", return_value=(k8, scales)),
        patch(f"{module}.torch_npu.npu_quantize", return_value=v8),
        patch(f"{scatter}.scatter_kv_payload") as payload,
        patch(f"{scatter}.scatter_k_descale") as descale,
        patch(f"{module}.notify_kv_cache_written") as notify,
    ):
        impl.reshape_and_cache(None, key, value, cache, meta, v_scale=torch.ones(kv_heads))

    assert meta.num_actual_tokens == actual and meta.slot_mapping is slots
    assert group.all_gather.call_count == int(prefix < rows)
    if prefix < rows:
        send = group.all_gather.call_args.args[0]
        assert send.dtype == torch.int8 and send.numel() == (rows - prefix) * kv_heads * (2 * dim + 4)
    notify.assert_called_once_with()
    expected = torch.cat((slots[:prefix], slots.view(pcp, rows)[:, prefix:].flatten())).clamp_min(0)
    assert payload.call_count == 2 and descale.call_count == 1
    for call, source in zip([*payload.call_args_list, descale.call_args], (k8, v8, scales)):
        data, _, (pages, pos) = call.args
        assert torch.equal(data[:rows], source)
        remote_bytes = data[rows:].view(torch.int8).flatten(1)
        assert torch.equal(remote_bytes, remote[:, None].expand_as(remote_bytes))
        assert torch.equal(pages * 4 + pos, expected)


@pytest.mark.parametrize("key_rows,value_rows", [(2, 3), (3, 2)])
def test_pcp_rejects_incomplete_cache_inputs(key_rows, value_rows):
    meta = SimpleNamespace(
        pcp_partitioned=True,
        pcp_local_num_input_tokens=3,
        num_actual_tokens=2,
        num_decode_tokens=0,
        slot_mapping=torch.arange(12),
    )
    impl = _impl_with(_config(pcp=4))
    with pytest.raises(ValueError, match="padded K/V"):
        impl.reshape_and_cache(None, torch.zeros(key_rows, 2), torch.ones(value_rows, 2), (), meta)
