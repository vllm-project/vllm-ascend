# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Startup guard coverage for the QFA INT8 backend (review findings)."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import AscendQFA3Int8Impl, qfa_int8_cache_spec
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


@pytest.mark.parametrize(
    "pcp,dcp,heads,accepted", [(2, 1, 16, True), (4, 1, 16, False), (2, 2, 16, False), (2, 1, 8, False)]
)
def test_qwen_pcp_packet_scope(pcp, dcp, heads, accepted):
    config = _config(pcp=pcp)
    config.parallel_config.decode_context_parallel_size = dcp
    config.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text"))
    impl = _impl_with(config)
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, 1, 256
    with patch(PROFILE_PATCH, return_value=_profile(True)), patch.object(torch.ops.qfa_pcp, "pack", create=True):
        if accepted:
            impl._validate_supported_config()
        else:
            with pytest.raises(NotImplementedError, match="prefill context parallelism"):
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


def test_v_cache_scale_parameter_is_fp32():
    method = AscendQFAKVCacheAttentionMethod()
    layer = _Layer(4)
    method.create_weights(layer)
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


@pytest.mark.parametrize("n,replicated,packed", [(17, 0, True), (4096, 0, True), (4097, 0, False), (17, 1, False)])
def test_pcp_cache_packet_sections(n, replicated, packed):
    impl = _impl_with(_config(pcp=2))
    impl.is_pcp_decode_sharded = False
    impl._layer_v_scale = MagicMock(return_value=torch.ones(1))
    impl._step_slot_index = MagicMock(return_value=(None, None))
    impl.reshape_and_cache = MagicMock()
    group = MagicMock(world_size=2)
    slots = torch.arange(n * 2)
    meta = SimpleNamespace(
        pcp_local_num_input_tokens=n, slot_mapping=slots, num_actual_tokens=n - 1, num_decode_tokens=replicated
    )
    q = torch.empty(n - 1, 16, 256, dtype=torch.bfloat16)
    kv = torch.empty(n, 1, 256, dtype=torch.bfloat16)
    cache = (torch.empty(1, 1, 1, 128), None, None)
    packet = torch.cat(
        (
            torch.ones(n * 256, dtype=torch.int8),
            torch.full((n * 256,), 2, dtype=torch.int8),
            torch.full((n,), 3.0).view(torch.int8),
        )
    ).view(n, 516)
    group.all_gather.return_value = torch.cat([packet, packet])
    with (
        patch("vllm.distributed.parallel_state.get_pcp_group", return_value=group),
        patch(
            "vllm_ascend.attention.context_parallel.common_cp.get_pcp_num_replicated_tokens", return_value=replicated
        ),
        patch("vllm.v1.attention.ops.pcp._gather_prefill_cache_inputs", return_value=((kv, kv), slots[:n])) as gather,
        patch.object(torch.ops.qfa_pcp, "pack", create=True, return_value=(q, torch.ones(16, n), packet)) as pack,
        patch("vllm_ascend.ops.triton.qfa_kv_scatter.scatter_kv_payload") as store,
        patch("vllm_ascend.ops.triton.qfa_kv_scatter.scatter_k_descale") as descale,
        patch("vllm_ascend.attention.attention_int8_gqa.notify_kv_cache_written") as notify,
    ):
        result = impl._write_pcp_packet(None, q, kv, kv, cache, meta, None)
    if not packed:
        pack.assert_not_called()
        gather.assert_called_once()
        impl.reshape_and_cache.assert_called_once()
        assert meta.slot_mapping is slots
        assert result is None
        return
    gather.assert_not_called()
    assert pack.call_args.args[0].shape[0] == n
    assert result[1].shape == (16, n - 1)
    assert store.call_count == 2
    for i, call in enumerate(store.call_args_list):
        assert call.args[0].shape == (2 * n, 1, 256)
        assert torch.all(call.args[0] == i + 1)
    assert torch.all(descale.call_args.args[0] == 3)
    notify.assert_called_once()
