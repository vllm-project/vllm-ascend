from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.dsa_v41 import DeepseekV41AttentionBackend, DeepseekV41CacheLayer
from vllm_ascend.patch.worker import patch_bind_kv_cache


class _TestMambaLayer(MambaBase):
    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return ((2, 3), (4,))

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return (torch.bfloat16, torch.float32)

    @property
    def mamba_type(self):
        return None


class _TensorOnlyAttentionLayer:
    """Models upstream attention hooks that only accept canonical tensors."""

    def __init__(self) -> None:
        self.kv_cache: object = torch.empty(0)
        self.bind_called = False

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.bind_called = True
        self.kv_cache = kv_cache.squeeze(1)


def test_bind_kv_cache_preserves_materialized_attention_tuple() -> None:
    """Tuple K/V views must not enter tensor-only upstream attention hooks."""
    layer_name = "model.layers.0.self_attn"
    layer = _TensorOnlyAttentionLayer()
    key_cache = torch.zeros(2, 16, 1, 8)
    value_cache = torch.zeros(2, 16, 1, 8)
    allocated = (key_cache, value_cache)

    patch_bind_kv_cache.bind_kv_cache_to_layers(
        {layer_name: allocated},
        {layer_name: layer},
    )

    assert layer.bind_called is False
    assert layer.kv_cache is allocated


def test_layer_binding_takes_precedence_over_adapter() -> None:
    layer = SimpleNamespace(binds_materialized_kv_cache=True, bind_kv_cache=Mock(), kv_cache_adapter=Mock())
    cache = (torch.empty(0), torch.empty(0))

    patch_bind_kv_cache.bind_kv_cache_to_layers({"attn": cache}, {"attn": layer})

    layer.bind_kv_cache.assert_called_once_with(cache)
    layer.kv_cache_adapter.assert_not_called()


@pytest.mark.parametrize("container_type", [list, tuple])
def test_bind_kv_cache_accepts_materialized_mamba_states(
    container_type,
) -> None:
    layer_name = "model.layers.1.linear_attn"
    layer = _TestMambaLayer()
    conv_state = torch.zeros(5, 2, 3, dtype=torch.bfloat16)
    temporal_state = torch.zeros(5, 4, dtype=torch.float32)
    allocated = container_type((conv_state, temporal_state))

    patch_bind_kv_cache.bind_kv_cache_to_layers(
        {layer_name: allocated},
        {layer_name: layer},
    )

    assert layer.kv_cache is allocated
    assert layer.kv_cache[0].is_contiguous()
    assert layer.kv_cache[1].is_contiguous()
    assert layer.kv_cache[0].data_ptr() == conv_state.data_ptr()
    assert layer.kv_cache[1].data_ptr() == temporal_state.data_ptr()


def test_bind_kv_cache_to_layers_dispatches_unpacking_layers(monkeypatch) -> None:
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    layer_config = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float32)
    )
    unpacking_layer = DeepseekV41CacheLayer(
        vllm_config, "model.layers.0.self_attn", layer_config, DeepseekV41AttentionBackend
    )
    recorded: list[object] = []
    monkeypatch.setattr(unpacking_layer, "bind_kv_cache", recorded.append)
    plain_layer = _TensorOnlyAttentionLayer()

    unpacking_cache = (torch.zeros(2, 4), torch.zeros(2, 4))
    plain_cache = (torch.zeros(2, 4), torch.zeros(2, 4))
    patch_bind_kv_cache.bind_kv_cache_to_layers(
        {
            "model.layers.0.self_attn": unpacking_cache,
            "model.layers.1.self_attn": plain_cache,
        },
        {
            "model.layers.0.self_attn": unpacking_layer,
            "model.layers.1.self_attn": plain_layer,
        },
    )

    assert recorded == [unpacking_cache]
    assert plain_layer.bind_called is False
    assert plain_layer.kv_cache is plain_cache


def test_bind_kv_cache_to_layers_unpacks_hy4_attention() -> None:
    from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention

    layer = AscendHYV4FlashAttention.__new__(AscendHYV4FlashAttention)
    cache = torch.zeros(2, 1, 4, 8)
    layer_name = "model.layers.0.self_attn"

    patch_bind_kv_cache.bind_kv_cache_to_layers(
        {layer_name: (cache,)},
        {layer_name: layer},
    )

    assert layer.kv_cache is cache


def test_patch_bind_kv_cache_does_not_expose_legacy_bind_kv_cache() -> None:
    assert not hasattr(patch_bind_kv_cache, "bind_kv_cache")


def test_bind_kv_cache_dispatches_single_tensor_to_non_attention_hook() -> None:
    tensor_binder = SimpleNamespace(bind_kv_cache=Mock())
    tuple_binder = SimpleNamespace(bind_kv_cache=Mock())
    tensor_cache = torch.tensor([1.0])
    tuple_cache = (torch.empty(0), torch.empty(0))

    patch_bind_kv_cache.bind_kv_cache_to_layers(
        {"tensor": tensor_cache, "tuple": tuple_cache},
        {"tensor": tensor_binder, "tuple": tuple_binder},
    )

    tensor_binder.bind_kv_cache.assert_called_once_with(tensor_cache)
    tuple_binder.bind_kv_cache.assert_not_called()
    assert tuple_binder.kv_cache is tuple_cache


def test_bind_kv_cache_skips_upstream_attention_layer_base_hook_on_tensor() -> None:
    layer = _TestMambaLayer()
    raw_pages = torch.zeros(5, 1, 1, 32, dtype=torch.int8)

    patch_bind_kv_cache.bind_kv_cache_to_layers({"linear": raw_pages}, {"linear": layer})

    assert layer.kv_cache is raw_pages


def test_kv_cache_adapter_takes_precedence_over_generic_tensor_hook() -> None:
    layer = SimpleNamespace(bind_kv_cache=Mock(), kv_cache_adapter=Mock())
    cache = torch.empty(4)

    patch_bind_kv_cache.bind_kv_cache_to_layers({"attn": cache}, {"attn": layer})

    layer.kv_cache_adapter.assert_called_once_with(layer, cache)
    layer.bind_kv_cache.assert_not_called()
