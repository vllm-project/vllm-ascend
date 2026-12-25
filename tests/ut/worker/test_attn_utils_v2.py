import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention import MLAAttention
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups, get_kv_cache_groups
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    compute_layer_kv_cache_shape_bytes,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu import attn_utils as upstream_attn_utils
from vllm.v1.worker.gpu import model_runner as upstream_model_runner
from vllm.v1.worker.utils import AttentionGroup, customize_layer_config

from tests.kv_cache_utils import (
    allocate_cache,
    create_kv_cache_runtime_views,
    get_kv_cache_layer_configs,
    get_kv_cache_spec,
)
from tests.ut.worker.mxfp_utils import make_mxfp_layer
from vllm_ascend.attention import attention_v1, dsa_attn_kv_plan, dsa_v1
from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPAttentionBackend,
    AscendMXFP8CacheSpec,
    mxfp_cache_spec,
    mxfp_cache_views_for_spec,
    mxfp_paged_cache_views,
)
from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    AscendQFAInt8CacheSpec,
    qfa_int8_paged_cache_views,
)
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionState,
    AscendC8AttentionBackendImpl,
)
from vllm_ascend.attention.dsa_v1 import (
    AscendDSAC4Backend,
    AscendDSAC4StateBackend,
    AscendDSAC128Backend,
    AscendDSAC128StateBackend,
    AscendDSAIndexerBackend,
    AscendDSAMetadataBuilder,
    AscendDSASWABackend,
)
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.attention.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.attention.kv_cache_interface import (
    AscendMiniMaxM3Int8CacheSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    KVCacheViewMixin,
    create_cache_component_views,
)
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAMetadataBuilder
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    _canonicalize_split_cache,
)
from vllm_ascend.models.deepseek_v4 import compressor as deepseek_v4_compressor
from vllm_ascend.models.deepseek_v4 import indexer as deepseek_v4_indexer
from vllm_ascend.models.deepseek_v4 import model as deepseek_v4_model
from vllm_ascend.models.kv_cache_config_builder import _get_kv_cache_config_deepseek_v4_main
from vllm_ascend.patch.worker.patch_model_runner import _init_kv_cache
from vllm_ascend.utils import get_kv_cache_tensor_layers, vllm_version_is
from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes
from vllm_ascend.worker.v2 import attn_metadata as metadata_ops
from vllm_ascend.worker.v2 import kv_cache as cache_storage
from vllm_ascend.worker.v2 import model_runner as v2_model_runner
from vllm_ascend.worker.v2 import utils as v2_utils
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states import default as model_state_module
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator
from vllm_ascend.worker.v2.utils import AscendV2KVBlockZeroer


class SparseAttentionBackend(AscendAttentionBackend):
    get_runtime_shapes_and_dtypes = staticmethod(AscendAttentionBackend.get_runtime_shapes_and_dtypes)
    uses_contiguous_cache_components = True

    @classmethod
    def is_sparse(cls) -> bool:
        return True


def _mock_full_cache(spec, *, is_draft=False):
    config = None if spec is None else replace(FullAttentionManager.layer_config(spec), is_draft=is_draft)
    return {"get_kv_cache_config": lambda _config: config}


def _mock_mla_parent(monkeypatch, spec, *, is_draft=False):
    for name, method in _mock_full_cache(spec, is_draft=is_draft).items():
        monkeypatch.setattr(MLAAttention, name, lambda _self, config, method=method: method(config))


def _metadata_test_group(layer_names, builder):
    return AttentionGroup(
        backend=AscendAttentionBackend,
        layer_names=layer_names,
        kv_cache_spec=cast(Any, object()),
        kv_cache_group_id=0,
        metadata_builders=[builder],
    )


def _empty_kv_cache_config(num_groups: int = 1) -> KVCacheConfig:
    group = KVCacheGroup(kv_cache_specs={}, manager_config=FullAttentionManager.config(), block_size=16)
    return KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[group] * num_groups)


def _make_kv_cache_tensor(size: int, layer_names: list[str], page_size: int = 0) -> KVCacheTensor:
    """Build a KVCacheTensor; vLLM #51718 renamed shared_by -> layers on main."""
    return KVCacheTensor(
        size=size,
        layers=layer_names,
        layer_stride=page_size,
        block_stride=page_size,
        offset=0,
    )


def _make_dsv4_mla_spec(block_size: int, compress_ratio: int) -> AscendMLAAttentionSpec:
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        model_version="deepseek_v4",
        tokens_per_state=compress_ratio,
    )


def _spec_compress_ratio(spec) -> int:
    """Compression ratio of an MLA spec on either vLLM lane."""
    return spec.tokens_per_state


@pytest.fixture(autouse=True)
def default_pa_disabled(monkeypatch):
    monkeypatch.setattr(cache_storage, "requires_contiguous_pa_kv_cache", lambda *_args, **_kwargs: False)


def _configure_pa_allocation_check(monkeypatch, vllm_config, pa_enabled):
    """Exercise PA allocation policy using actual config and Attention implementations."""
    vllm_config.speculative_config = None
    vllm_config.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    monkeypatch.setattr(
        cache_storage, "requires_contiguous_pa_kv_cache", attention_utils.requires_contiguous_pa_kv_cache
    )
    monkeypatch.setattr(
        attention_utils, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(
        attention_utils, "get_ascend_config", lambda: SimpleNamespace(pa_shape_list=[32] if pa_enabled else [])
    )


@pytest.mark.parametrize(("block_size", "kernel_block_size"), [(128, 128), (1152, 128), (2048, 128)])
@pytest.mark.parametrize("kv_transfer", [False, True])
@pytest.mark.parametrize(
    ("cache_kind", "pa_enabled"),
    [
        ("full", False),
        ("full", True),
        ("mixed", False),
        ("mixed", True),
        ("sliding_window", True),
        ("sparse", True),
        ("full_sparse", True),
        ("c8", True),
    ],
)
def test_main_allocator_attention_layout(
    monkeypatch, block_size, kernel_block_size, kv_transfer, cache_kind, pa_enabled
):
    layer_name = "model.layers.0.self_attn.attn"
    second_layer_name = "model.layers.1.self_attn.attn"
    spec_type = SlidingWindowSpec if cache_kind == "sliding_window" else FullAttentionSpec
    extra_args = {"sliding_window": 4096} if cache_kind == "sliding_window" else {}
    spec = spec_type(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
        **extra_args,
    )
    num_blocks = 3
    impl_cls = {
        "c8": AscendC8AttentionBackendImpl,
    }.get(cache_kind, AscendAttentionBackendImpl)
    impl = impl_cls.__new__(impl_cls)
    impl.sliding_window = extra_args.get("sliding_window")
    layer = SimpleNamespace(
        get_attn_backend=lambda: SparseAttentionBackend if cache_kind == "full_sparse" else AscendAttentionBackend,
        kv_sharing_target_layer_name=None,
        num_heads=8,
        impl=impl,
    )
    second_layer = SimpleNamespace(
        get_attn_backend=lambda: SparseAttentionBackend if cache_kind == "mixed" else layer.get_attn_backend(),
        kv_sharing_target_layer_name=None,
        num_heads=8,
        impl=impl,
    )
    for owner in (layer, second_layer):
        owner.bind_kv_cache = cache_storage.AttentionLayerBase.bind_kv_cache.__get__(owner)
    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_layout=None),
        kv_transfer_config=object() if kv_transfer else None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        quant_config=None,
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attention_v1, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {layer_name: layer, second_layer_name: second_layer},
    )
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args, **_kwargs: cache_kind == "sparse")
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda *_args, **_kwargs: False)
    _configure_pa_allocation_check(monkeypatch, vllm_config, pa_enabled)

    if type(spec) is FullAttentionSpec:
        for owner in (layer, second_layer):
            owner.is_draft_layer = False
            owner.get_kv_cache_config = _mock_full_cache(spec)["get_kv_cache_config"]
        spec = get_kv_cache_layer_configs(vllm_config)[layer_name].spec
        assert spec.contiguous_cache_components == (pa_enabled and cache_kind != "c8")
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * num_blocks * spec.page_size_bytes,
                layers=[layer_name, second_layer_name],
                layer_stride=num_blocks * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
                offset=0,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name, second_layer_name], kv_cache_spec=spec)],
    )
    kv_caches = allocate_cache(
        kv_cache_config,
        device=torch.device("cpu"),
        layout=KVCacheLayout.LBNHC,
        kernel_block_sizes=[kernel_block_size],
        context={layer_name: layer, second_layer_name: second_layer},
    )

    for owner, name in ((layer, layer_name), (second_layer, second_layer_name)):
        if isinstance(owner.kv_cache, torch.Tensor):
            assert owner.kv_cache.data_ptr() == kv_caches[name][0].data_ptr()
        else:
            assert owner.kv_cache is kv_caches[name]
    key_cache, value_cache = kv_caches[layer_name]
    expected_shape = (
        num_blocks * block_size // kernel_block_size,
        kernel_block_size,
        spec.num_kv_heads,
        spec.head_size,
    )
    assert key_cache.shape == expected_shape
    assert value_cache.shape == expected_shape
    second_key, second_value = kv_caches[second_layer_name]
    assert second_key.shape == expected_shape
    assert second_value.shape == expected_shape
    block_elements = kernel_block_size * spec.num_kv_heads * spec.head_size
    if not kv_transfer or cache_kind == "c8" or (cache_kind in ("full", "mixed") and not pa_enabled):
        assert not key_cache.is_contiguous()
        assert not value_cache.is_contiguous()
        assert key_cache.stride(0) == value_cache.stride(0) == 2 * block_elements
        assert key_cache.untyped_storage().data_ptr() == value_cache.untyped_storage().data_ptr()
        assert value_cache.storage_offset() - key_cache.storage_offset() == block_elements
        shared_pool = not kv_transfer
        assert (key_cache.untyped_storage().data_ptr() == second_key.untyped_storage().data_ptr()) is shared_pool
        if shared_pool:
            assert second_key.data_ptr() - key_cache.data_ptr() == num_blocks * spec.page_size_bytes
        expected_bytes = (2 if shared_pool else 1) * num_blocks * spec.page_size_bytes + (
            2 * 1024 * 1024 if kv_transfer else 0
        )
        assert key_cache.untyped_storage().nbytes() == expected_bytes
        if kv_transfer:
            assert key_cache.data_ptr() % (2 * 1024 * 1024) == 0
    else:
        assert key_cache.is_contiguous()
        assert value_cache.is_contiguous()
        assert key_cache.untyped_storage().data_ptr() != value_cache.untyped_storage().data_ptr()
    if cache_kind == "mixed":
        assert second_key.is_contiguous() == kv_transfer
        assert second_value.is_contiguous() == kv_transfer
        assert (second_key.untyped_storage().data_ptr() != second_value.untyped_storage().data_ptr()) == kv_transfer

    key_cache[1].fill_(3)
    value_cache[2].fill_(5)
    assert torch.all(key_cache[1] == 3)
    assert torch.count_nonzero(key_cache[0]) == 0
    assert torch.count_nonzero(key_cache[2:]) == 0
    assert torch.all(value_cache[2] == 5)
    assert torch.count_nonzero(value_cache[:2]) == 0
    assert torch.count_nonzero(value_cache[3:]) == 0
    assert torch.count_nonzero(second_key) == 0
    assert torch.count_nonzero(second_value) == 0

    if not vllm_version_is("0.36.0"):
        from vllm.v1.kv_cache_interface import KVCacheViews  # type: ignore[import-not-found]

        assert isinstance(kv_caches, KVCacheViews)
        assert kv_caches.kernel_block_sizes == (kernel_block_size,)
        if cache_kind == "full" and not pa_enabled and block_size == kernel_block_size:
            if kv_transfer:
                with pytest.raises(NotImplementedError, match="unified Ascend KV cache"):
                    _ = kv_caches.memory
            else:
                assert kv_caches.memory.base_tensors[0].data_ptr() == key_cache.data_ptr()
            kv_caches.clear()
            assert not kv_caches
            kv_caches.clear()


def test_sparse_offload_allocator_uses_host_main_cache_and_device_resident_buffer(monkeypatch):
    # This placement test uses miniature pages rather than a real kernel size.
    monkeypatch.setattr(SparseAttentionBackend, "get_supported_kernel_block_sizes", staticmethod(lambda spec=None: [2]))
    name = "model.layers.0.self_attn.attn"
    spec = AscendMLAAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=6,
        dtype=torch.bfloat16,
        store_on_host=True,
    )
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[_make_kv_cache_tensor(3 * spec.page_size_bytes, [name], spec.page_size_bytes)],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    layer = SimpleNamespace(
        get_attn_backend=lambda: SparseAttentionBackend,
        kv_sharing_target_layer_name=None,
        num_heads=8,
    )
    sparse_cfg = SimpleNamespace(keep_device_kv_cache=False)
    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto"),
        kv_transfer_config=object(),
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        parallel_config=SimpleNamespace(),
    )
    calls = []
    raw_cache = (None, None, torch.empty(48, dtype=torch.int8), torch.empty(24, dtype=torch.int8), 72)
    marker = object()

    def allocate(k_size, v_size, alignment, tp_rank, keep_device, allocate_npu):
        calls.append((k_size, v_size, alignment, tp_rank, keep_device))
        return raw_cache

    def reshape(raw, layer_spec, backend, tp_rank, config, offload_config):
        assert raw is raw_cache
        assert layer_spec is spec
        assert backend is SparseAttentionBackend
        assert tp_rank == 0
        assert config is vllm_config
        assert offload_config is sparse_cfg
        return marker

    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: {name: layer})
    monkeypatch.setattr(
        cache_storage, "get_ascend_config", lambda: SimpleNamespace(sparse_kv_offload_config=sparse_cfg)
    )
    monkeypatch.setattr(cache_storage, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(cache_storage, "_get_attention_kv_cache_dims", lambda *_args: (4, 2))
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args: True)
    monkeypatch.setattr(cache_storage, "allocate_kv_cache_tensors_for_sparse_kv_offload", allocate)
    monkeypatch.setattr(cache_storage, "reshape_kv_cache_tensors_for_sparse_kv_offload", reshape)

    assert allocate_cache(config, torch.device("cpu"), KVCacheLayout.LBNHC, [2])[name] is marker
    assert calls == [(48, 24, 2 * 1024 * 1024, 0, False)]


@pytest.mark.parametrize("pa_enabled", [False, True])
def test_hybrid_allocator_keeps_shared_backing_with_pa_configured(monkeypatch, pa_enabled):
    attn_name = "model.layers.0.self_attn.attn"
    mamba_name = "model.layers.1.linear_attn"
    attn_spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float16)
    mamba_spec = MambaSpec(block_size=2, shapes=((2, 4),), dtypes=(torch.float32,))
    assert attn_spec.page_size_bytes == mamba_spec.page_size_bytes
    backing_size = 3 * attn_spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=backing_size,
                layers=[name],
                layer_stride=backing_size,
                block_stride=spec.page_size_bytes,
                offset=0,
            )
            for name, spec in ((attn_name, attn_spec), (mamba_name, mamba_spec))
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)
            for name, spec in ((attn_name, attn_spec), (mamba_name, mamba_spec))
        ],
    )
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.sliding_window = None
    layer = SimpleNamespace(impl=impl)
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        quant_config=None,
    )
    _configure_pa_allocation_check(monkeypatch, vllm_config, pa_enabled)
    assert attention_utils.requires_contiguous_pa_kv_cache(layer, vllm_config, attn_spec) == pa_enabled
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(
        cache_storage, "allocate_split_kv_cache", MagicMock(side_effect=AssertionError("split allocation"))
    )
    caches = allocate_cache(
        config,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [2, 2],
        attn_groups=[
            AttentionGroup(AscendAttentionBackend, [attn_name], attn_spec, 0),
            AttentionGroup(SimpleNamespace(), [mamba_name], mamba_spec, 1),
        ],
    )
    key, value = caches[attn_name]
    (state,) = cache_storage._split_mamba_states(caches[mamba_name], mamba_spec)
    assert key.untyped_storage().nbytes() == state.untyped_storage().nbytes() == backing_size
    assert key.data_ptr() == state.data_ptr()
    assert value.data_ptr() == key.data_ptr() + key[0].nbytes
    state[1].fill_(7)
    key[0].fill_(1)
    value[0].fill_(2)
    assert torch.all(state[1] == 7)


def test_hybrid_attention_layout_preserves_padding(monkeypatch):
    name = "model.layers.0.self_attn.attn"
    spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float16, page_size_padded=64)
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    group = SimpleNamespace(
        kernel_block_size=None,
        kv_cache_group_id=0,
        kv_cache_spec=spec,
        backend=AscendAttentionBackend,
        layer_names=[name],
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_layout=None),
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attention_v1, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args: False)
    raw = torch.full((3 * spec.page_size_bytes,), 7, dtype=torch.int8)
    before = raw.clone()

    def reshape():
        return cache_storage._reshape_kv_cache_v2(
            attn_groups=[group],
            kv_cache_raw_tensors={name: raw},
            cache_dtype="auto",
            kernel_block_sizes=[spec.block_size],
            shared_kv_cache_layers={},
            kv_cache_config=config,
        )

    key, value = reshape()[name]
    assert not key.is_contiguous() and not value.is_contiguous()
    key[1].fill_(3)
    value[1].fill_(5)
    torch.testing.assert_close(raw[: spec.page_size_bytes], before[: spec.page_size_bytes])
    torch.testing.assert_close(raw[2 * spec.page_size_bytes :], before[2 * spec.page_size_bytes :])
    torch.testing.assert_close(
        raw[spec.page_size_bytes + spec.real_page_size_bytes : 2 * spec.page_size_bytes],
        before[spec.page_size_bytes + spec.real_page_size_bytes : 2 * spec.page_size_bytes],
    )


@pytest.mark.parametrize("sparse_backend", [False, True])
def test_padded_full_attention_allocation_preserves_backend_behavior(monkeypatch, sparse_backend):
    name = "model.layers.0.self_attn.attn"
    spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float16, page_size_padded=64)
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * spec.page_size_bytes,
                layers=[name],
                layer_stride=3 * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
                offset=0,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        quant_config=None,
    )
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.sliding_window = None
    layer = SimpleNamespace(
        get_attn_backend=lambda: SparseAttentionBackend if sparse_backend else AscendAttentionBackend,
        impl=impl,
    )
    _configure_pa_allocation_check(monkeypatch, vllm_config, pa_enabled=True)
    assert attention_utils.using_paged_attention(None, vllm_config, spec.head_size)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args: {name: layer})
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args: False)
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda *_args: False)
    if sparse_backend:
        with pytest.raises(ValueError, match="unpadded FullAttention pages"):
            cache_storage._allocate_kv_cache(config, shared_layers={}, device=torch.device("cpu"))
    else:
        raw_caches = cache_storage._allocate_kv_cache(config, shared_layers={}, device=torch.device("cpu"))
        raw_cache = raw_caches[name]
        assert isinstance(raw_cache, torch.Tensor)
        assert raw_cache.numel() == 3 * spec.page_size_bytes


def test_mrv2_mamba_views_skip_physical_page_padding():
    spec = MambaSpec(
        block_size=1,
        shapes=((4,), (2,)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=32,
    )
    raw = torch.zeros(3 * 32, dtype=torch.int8)

    conv_state, ssm_state = cache_storage._single_layer_cache_view(raw, spec, "state", 3)

    assert conv_state.shape == (3, 4)
    assert ssm_state.shape == (3, 2)
    assert conv_state.stride() == (16, 1)
    assert ssm_state.stride() == (8, 1)
    assert not conv_state.is_contiguous()
    assert not ssm_state.is_contiguous()

    conv_state[1].fill_(1)
    ssm_state[2].fill_(2)
    assert torch.count_nonzero(raw[:32]) == 0
    assert torch.count_nonzero(raw[32:40]) > 0
    assert torch.count_nonzero(raw[40:64]) == 0
    assert torch.count_nonzero(raw[64:72]) == 0
    assert torch.count_nonzero(raw[72:80]) > 0
    assert torch.count_nonzero(raw[80:]) == 0


@pytest.mark.skipif(not vllm_version_is("0.35.0"), reason="v0.35 stores state_alignment on MambaSpec")
def test_mamba_state_alignment_preserves_intermediate_padding():
    spec = MambaSpec(
        block_size=1,
        shapes=((4,), (2,)),
        dtypes=(torch.float16, torch.float32),
        state_alignment=16,
        page_size_padded=48,
    )
    raw = torch.zeros(96, dtype=torch.int8)
    conv, ssm = cache_storage._single_layer_cache_view(raw, spec, "state", 2)
    assert ssm.data_ptr() - conv.data_ptr() == 16
    ssm[1].fill_(1)
    assert not raw[:64].any() and raw[64:72].any() and not raw[72:].any()


@pytest.mark.parametrize(
    "padding,planes,transfer", [(0, False, False), (8, False, False), (0, True, False), (0, False, True)]
)
def test_runner_pages_and_layer_views_share_block_copies(monkeypatch, padding, planes, transfer):
    spec = FullAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float16, contiguous_cache_components=planes
    )
    if padding:
        spec = replace(spec, page_size_padded=spec.page_size_bytes + padding)
    group = KVCacheGroupSpec(["target"], spec)
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[group])
    runtime = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC),
        kv_transfer_config=object() if transfer else None,
    )
    storage = torch.zeros((3, spec.page_size_bytes // 2), dtype=torch.float16)
    page = storage.view(6, -1)[:, :16].view(6, 1, 2, 8)
    caches = {"target": page, "native": torch.empty_like(page)}
    context = {name: SimpleNamespace() for name in ("target", "alias", "native")}
    attn_group = AttentionGroup(AscendAttentionBackend, ["target", "alias"], spec, 0, kernel_block_size=2)
    resolve_aliases = MagicMock(return_value={"alias": "target"})
    monkeypatch.setattr(upstream_attn_utils, "get_shared_kv_cache_layers", resolve_aliases)
    for layer in context.values():
        layer.bind_kv_cache = MagicMock(wraps=cache_storage.AttentionLayerBase.bind_kv_cache.__get__(layer))
    runner = SimpleNamespace(
        vllm_config=runtime,
        cache_config=runtime.cache_config,
        compilation_config=SimpleNamespace(static_forward_context=context),
        kv_cache_config=config,
        device=page.device,
        kernel_block_sizes=[2],
    )
    monkeypatch.setattr(upstream_attn_utils, "allocate_kv_cache", lambda *args, **kwargs: caches)
    init = MagicMock(wraps=upstream_attn_utils.init_kv_cache)
    monkeypatch.setattr(upstream_attn_utils, "init_kv_cache", init)
    result = _init_kv_cache(runner, attn_groups=[attn_group])
    init.assert_called_once()
    assert init.call_args.kwargs["attn_groups"][0] is attn_group
    resolve_aliases.assert_called_once_with(runtime)
    assert context["native"].kv_cache is caches["native"]
    assert result["alias"] is result["target"]
    for layer in context.values():
        layer.bind_kv_cache.assert_called_once()
        assert layer.bind_kv_cache.call_args.args[0] is layer.kv_cache
    assert context["target"].kv_cache is context["alias"].kv_cache
    if transfer:
        key, value = context["target"].kv_cache
    else:
        assert init.call_args.args[0] is context
        assert result["target"] is context["target"].kv_cache is page
        key, value = AscendAttentionBackend.split_kv_cache(page, spec.head_size, False)
    assert key.untyped_storage().data_ptr() == value.untyped_storage().data_ptr() == storage.data_ptr()
    key[:2].fill_(3)
    value[:2].fill_(7)
    for component in result["target"] if transfer else [page]:
        blocks = component.unflatten(0, (3, -1))
        blocks[1].copy_(blocks[0])
    assert key[2:4].eq(3).all() and value[2:4].eq(7).all()
    assert key[4:].eq(0).all() and value[4:].eq(0).all()


def test_mrv2_attention_views_interleave_kv_per_physical_page():
    num_blocks = 3
    block_size = 2
    num_heads = 1
    head_size = 4
    logical_page_elements = 2 * block_size * num_heads * head_size
    physical_page_elements = logical_page_elements + 8
    raw = torch.zeros(
        num_blocks * physical_page_elements * torch.float16.itemsize,
        dtype=torch.int8,
    )

    key, value = create_cache_component_views(
        raw,
        ((num_blocks, block_size, num_heads, head_size), (num_blocks, block_size, num_heads, head_size)),
        (torch.float16, torch.float16),
        physical_page_elements * torch.float16.itemsize,
        dense_kv_blocks_per_page=1,
    )

    assert key.stride() == (physical_page_elements, 4, 4, 1)
    assert value.stride() == (physical_page_elements, 4, 4, 1)
    assert not key.is_contiguous()
    assert not value.is_contiguous()

    key[1].fill_(1)
    value[2].fill_(2)
    raw_typed = raw.view(torch.float16)
    assert torch.count_nonzero(raw_typed[:physical_page_elements]) == 0
    assert torch.count_nonzero(raw_typed[physical_page_elements : 2 * physical_page_elements]) == 8
    assert torch.count_nonzero(raw_typed[2 * physical_page_elements :]) == 8


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
def test_v2_mla_single_raw_backing_selects_layout_by_resolved_backend(monkeypatch, connector):
    layer_name = "model.layers.0.self_attn.attn"
    num_blocks = 2
    spec = AscendMLAAttentionSpec(
        block_size=384,
        num_query_heads=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        page_size_padded=488448,
    )
    attn_module = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(attn_module)
    attn_module.kv_lora_rank = 512
    attn_module.qk_rope_head_dim = 64
    attn_module.impl = SimpleNamespace(
        fa_quant_layer=False,
        supports_prolog_v3_writer=lambda: False,
        supports_strided_mla_writer=lambda: True,
        use_flashmla=True,
    )
    backend = MagicMock()
    backend.get_kv_cache_shape.side_effect = lambda num_block_ids, block_size, num_kv_heads, head_size, *_args: (
        num_block_ids,
        block_size,
        num_kv_heads,
        head_size,
    )
    attn_module.get_attn_backend = lambda: backend

    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto"),
        compilation_config=SimpleNamespace(static_forward_context={layer_name: attn_module}),
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        quant_config=None,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[_make_kv_cache_tensor(num_blocks * 488448, [layer_name], 488448)],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)],
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(
        cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: {layer_name: attn_module}
    )
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda *_args, **_kwargs: False)

    raw_caches = cache_storage._allocate_kv_cache(kv_cache_config, shared_layers={}, device=torch.device("cpu"))
    assert isinstance(raw_caches[layer_name], tuple)
    assert len(raw_caches[layer_name]) == 1
    (raw_cache,) = raw_caches[layer_name]
    assert raw_cache.numel() == num_blocks * 488448

    def reshape():
        # Build both consumers from the current spec each time. The reshape
        # path reads the group directly and resolves layer specs through
        # KVCacheConfig, so mutating either object is not a reliable test
        # primitive.
        current_config = replace(
            kv_cache_config,
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec),
            ],
        )
        return cache_storage._reshape_kv_cache_v2(
            attn_groups=[
                AttentionGroup(
                    backend=backend,
                    layer_names=[layer_name],
                    kv_cache_spec=spec,
                    kv_cache_group_id=0,
                )
            ],
            kv_cache_raw_tensors=raw_caches,
            cache_dtype="auto",
            kernel_block_sizes=[128],
            shared_kv_cache_layers={},
            kv_cache_config=current_config,
        )[layer_name]

    for q_heads in (8, 12, 64, 96):
        spec = replace(spec, num_query_heads=q_heads)
        fused = reshape()
        assert isinstance(fused, torch.Tensor)
        assert fused.shape == (6, 128, 1, 576)
        assert fused.stride() == (81408, 576, 576, 1)

    # The resolved backend rejects unsupported query-head counts before cache
    # allocation, so FIA receives the component-major view even on A5.
    spec = replace(spec, num_query_heads=48)
    attn_module.impl.use_flashmla = False
    a5_fallback = reshape()
    assert isinstance(a5_fallback, tuple)

    # Missing FlashMLA APIs in the active CANN package also select the
    # FIA-compatible component-major layout.
    # Backend selection has already resolved missing operator APIs to FIA.
    attn_module.impl.use_flashmla = False
    spec = replace(spec, num_query_heads=64)
    missing_flashmla_ops = reshape()
    assert isinstance(missing_flashmla_ops, tuple)

    # Preserve the external reader's token-fused PD contract. Native FIA
    # still receives component-major pages when FlashMLA is not selected.
    attn_module.impl.use_flashmla = True
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=connector,
        kv_connector_module_path=None,
        kv_connector_extra_config={
            "prefill": {"tp_size": 2},
            "decode": {"tp_size": 1},
        },
    )
    unequal_pd_cache = reshape()
    assert isinstance(unequal_pd_cache, torch.Tensor)
    assert unequal_pd_cache.shape == (6, 128, 1, 576)
    assert unequal_pd_cache.stride() == (81408, 576, 576, 1)

    vllm_config.kv_transfer_config.kv_connector_extra_config["decode"]["tp_size"] = 2
    equal_pd_cache = reshape()
    assert isinstance(equal_pd_cache, torch.Tensor)
    vllm_config.kv_transfer_config = None
    attn_module.impl.use_flashmla = False

    cache = reshape()
    nope, rope = cache
    assert nope.shape == (6, 128, 1, 512)
    assert nope.stride() == (81408, 512, 512, 1)
    assert rope.shape == (6, 128, 1, 64)
    assert rope.stride() == (81408, 64, 64, 1)
    assert rope.storage_offset() - nope.storage_offset() == 65536
    assert nope.untyped_storage() is rope.untyped_storage()


def test_v2_single_raw_mla_path_excludes_unsupported_modes(monkeypatch):
    layer_name = "model.layers.0.self_attn.attn"
    attn_module = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(attn_module)
    attn_module.impl = SimpleNamespace(
        fa_quant_layer=False,
        supports_strided_mla_writer=lambda: True,
    )
    spec = AscendMLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
    )
    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {layer_name: attn_module},
    )
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args, **_kwargs: False)

    assert spec.supports_single_raw_backing
    assert cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)

    vllm_config.kv_transfer_config = object()
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    vllm_config.kv_transfer_config = None

    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args, **_kwargs: True)
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args, **_kwargs: False)

    attn_module.impl.fa_quant_layer = True
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.use_flashmla = True
    assert cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.use_flashmla = False
    attn_module.impl.fa_quant_layer = False

    attn_module.impl.use_pcp = True
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.use_pcp = False

    attn_module.impl.is_pcp_decode_sharded = True
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.is_pcp_decode_sharded = False

    attn_module.impl.use_dcp = True
    attn_module.impl._dcp_current_kv_buffers_are_sufficient = lambda: False
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl._dcp_current_kv_buffers = (
        torch.empty(1, 128, 1, 512),
        torch.empty(1, 128, 1, 64),
        torch.arange(128),
    )
    attn_module.impl._dcp_current_kv_buffers_are_sufficient = lambda: True
    assert cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl._dcp_current_kv_buffers_are_sufficient = lambda: False
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl._dcp_current_kv_buffers_are_sufficient = lambda: True
    attn_module.impl._dcp_current_kv_buffers = None
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.use_dcp = False

    attn_module.impl.enable_kv_nz = True
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.enable_kv_nz = False

    attn_module.impl.supports_strided_mla_writer = lambda: False
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)
    attn_module.impl.supports_strided_mla_writer = lambda: True
    assert cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)

    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {layer_name: SimpleNamespace()},
    )
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, spec)

    blocked_spec = replace(spec, indexes_kv_by_block_stride=True)
    assert not blocked_spec.supports_single_raw_backing
    assert not replace(spec, tokens_per_state=2).supports_single_raw_backing
    assert not replace(spec, model_version="deepseek_v4").supports_single_raw_backing
    assert not cache_storage._uses_single_raw_mla_cache(vllm_config, layer_name, blocked_spec)


@pytest.mark.parametrize("pcp_size", [1, 8])
def test_kimi_a3_multi_connector_allocation_checks_physical_pcp(monkeypatch, pcp_size):
    from vllm.compilation.backends import set_model_tag

    from vllm_ascend.attention import utils

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size, pipeline_parallel_size=1),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31")),
        speculative_config=SimpleNamespace(method="dspark"),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={"connectors": [{"kv_connector": "MooncakeConnectorV2"}]},
        ),
    )
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    with set_model_tag("dspark_head"):
        layer.impl = SimpleNamespace(use_pcp=utils.is_pcp_enabled(config), supports_strided_mla_writer=lambda: True)
    spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    monkeypatch.setattr(utils, "get_ascend_device_type", lambda: utils.AscendDeviceType.A3)
    get_layers = MagicMock(return_value={"layer": layer})
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", get_layers)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _config: False)

    # The replicated draft can write strided pages even if the runner allocates separate caches.
    assert utils.supports_strided_mla_cache(config, layer, spec)
    assert cache_storage._uses_single_raw_mla_cache(config, "layer", spec) is (pcp_size == 1)
    if pcp_size > 1:
        get_layers.assert_not_called()


def test_v2_flashmla_draft_cache_uses_selected_reader_with_sparse_target(monkeypatch):
    layer_name = "draft.model.layers.0.self_attn.attn"
    target_config = SimpleNamespace(kv_transfer_config=None, sparse=True)
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = SimpleNamespace(use_flashmla=True)
    spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args: {layer_name: layer})
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda config: config.sparse)
    assert cache_storage._uses_single_raw_mla_cache(target_config, layer_name, spec)
    layer.impl.use_flashmla = False
    assert not cache_storage._uses_single_raw_mla_cache(target_config, layer_name, spec)


def test_v2_zeroer_constructs_component_zeroers(monkeypatch):
    class RecordingZeroer:
        calls: list[dict[str, Any]] = []

        def __init__(self, device, attn_groups_iter, kernel_block_sizes, **kwargs):
            self.calls = type(self).calls
            self.calls.append(
                {
                    "device": device,
                    "attn_groups": list(attn_groups_iter),
                    "kernel_block_sizes": kernel_block_sizes,
                    **kwargs,
                }
            )

    spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    group = AttentionGroup(
        backend=AscendAttentionBackend,
        layer_names=["layer"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
    )
    context = {
        "layer": SimpleNamespace(kv_cache=(torch.zeros(2, dtype=torch.float16), torch.zeros(2, dtype=torch.float16)))
    }
    monkeypatch.setattr(v2_utils, "KVBlockZeroer", RecordingZeroer)

    RecordingZeroer.calls.clear()
    AscendV2KVBlockZeroer(
        torch.device("cpu"),
        attn_groups_iter=[group],
        kernel_block_sizes=[4],
        static_forward_context=context,
        num_blocks=2,
    )

    assert len(RecordingZeroer.calls) == 2
    assert all(call["kernel_block_sizes"] == [4] for call in RecordingZeroer.calls)
    for call in RecordingZeroer.calls:
        [component_group] = call["attn_groups"]
        # vLLM main made AttentionGroup identity-comparable, so match on
        # the fields the zeroer preserves.
        assert component_group.backend is group.backend
        assert component_group.layer_names == group.layer_names
        assert component_group.kv_cache_spec == group.kv_cache_spec
        assert component_group.kv_cache_group_id == group.kv_cache_group_id
    for component_id, call in enumerate(RecordingZeroer.calls):
        assert call["static_forward_context"] == {
            "layer": SimpleNamespace(kv_cache=context["layer"].kv_cache[component_id])
        }
        assert call["runner_only_attn_layers"] == set()
        assert call["num_blocks"] == 2
        assert set(call) == {
            "device",
            "attn_groups",
            "kernel_block_sizes",
            "static_forward_context",
            "runner_only_attn_layers",
            "num_blocks",
        }


@pytest.mark.parametrize("speculator", [None, SimpleNamespace(), SimpleNamespace(attn_groups=None)])
def test_v2_model_runner_binds_tuple_aware_zeroer(monkeypatch, speculator):
    class RecordingZeroer:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = dict(kwargs)
            self.kwargs["attn_groups_iter"] = list(self.kwargs["attn_groups_iter"])

    spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    group = AttentionGroup(
        backend=AscendAttentionBackend,
        layer_names=["layer"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
    )
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto"))
    runner.speculator = speculator
    runner.attn_groups = [[group]]
    runner.kernel_block_sizes = [4]
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.kv_cache_config = SimpleNamespace(num_blocks=2)
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    monkeypatch.setattr(v2_model_runner, "AscendV2KVBlockZeroer", RecordingZeroer)

    runner._init_kv_zero_meta()

    zeroer = runner.kv_block_zeroer
    assert isinstance(zeroer, RecordingZeroer)
    assert zeroer.kwargs == {
        "attn_groups_iter": [group],
        "kernel_block_sizes": [4],
        "static_forward_context": {},
        "num_blocks": 2,
        "excluded_cache_components": set(),
    }


def test_v2_zeroer_covers_each_mla_component_view():
    raw = torch.zeros(2 * 488448, dtype=torch.uint8)
    typed_raw = raw.view(torch.bfloat16)
    nope = torch.as_strided(
        typed_raw,
        size=(6, 128, 1, 512),
        stride=(81408, 512, 512, 1),
    )
    rope = torch.as_strided(
        typed_raw,
        size=(6, 128, 1, 64),
        stride=(81408, 64, 64, 1),
        storage_offset=65536,
    )
    spec = AscendMLAAttentionSpec(
        block_size=384,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        page_size_padded=488448,
    )
    zeroer = AscendV2KVBlockZeroer(
        torch.device("cpu"),
        attn_groups_iter=[
            AttentionGroup(
                backend=AscendAttentionBackend,
                layer_names=["layer"],
                kv_cache_spec=spec,
                kv_cache_group_id=0,
            )
        ],
        kernel_block_sizes=[128],
        static_forward_context={"layer": SimpleNamespace(kv_cache=(nope, rope))},
        num_blocks=2,
    )

    assert len(zeroer._zeroers) == 2
    assert all(zeroer._meta is not None for zeroer in zeroer._zeroers)
    assert all(zeroer._meta[-1] == 3 for zeroer in zeroer._zeroers)


def _mock_zero_kernel(monkeypatch, raw):
    # Replay the real segment table on CPU, replacing only the Triton launch.
    def launch(seg_addrs, seg_block_strides, seg_page_sizes, block_ids, BLOCK_SIZE):
        buf = raw.view(torch.int32).reshape(-1)
        for addr, stride, page in zip(
            seg_addrs.tolist(), seg_block_strides.tolist(), seg_page_sizes.tolist(), strict=True
        ):
            offset = (addr - raw.data_ptr()) // buf.element_size()
            for block_id in block_ids.tolist():
                start = offset + block_id * stride
                assert 0 <= start < start + page <= buf.numel()
                buf[start : start + page].zero_()

    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr("vllm.v1.worker.utils._zero_kv_blocks_kernel", kernel)
    # vLLM #60766 resolves pin memory lazily. Avoid NPU-pinned allocations on CPU.
    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)


@pytest.mark.parametrize("pages", [1, 9])
@pytest.mark.parametrize("shared", [False, True])
def test_null_block_and_recycled_blocks(monkeypatch, pages, shared):
    # Interleave draft K/V, dynamic K scale, static V scale and target K/V.
    backing = torch.ones(3 * pages, 6, 4, 1, 4, dtype=torch.bfloat16)
    key, value, k_scale, v_scale, target_k, target_v = backing.unbind(dim=1)
    target = (key, value) if shared else (target_k, target_v)
    context = {
        "target": SimpleNamespace(kv_cache=target),
        "draft": SimpleNamespace(
            kv_cache=(key, value, k_scale, v_scale), kv_cache_dtype="mxfp8", static_kv_cache_components=(3,)
        ),
    }
    kwargs = dict(block_size=4 * pages, num_kv_heads=1, head_size=4, dtype=backing.dtype)
    full = FullAttentionSpec(**kwargs)
    swa = SlidingWindowSpec(sliding_window=16, **kwargs)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.kernel_block_sizes = [4]
    runner.kv_cache_config = SimpleNamespace(num_blocks=3)
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.compilation_config = SimpleNamespace(static_forward_context=context)
    runner.attn_groups = [[AttentionGroup(AscendAttentionBackend, ["target"], full, 0)]]
    runner.speculator = SimpleNamespace(attn_groups=[[AttentionGroup(AscendAttentionBackend, ["draft"], swa, 0)]])
    _mock_zero_kernel(monkeypatch, backing)
    runner._init_kv_zero_meta()
    zeroer = runner.kv_block_zeroer

    # Compare every byte, including static scales and NaN/Inf in the live block.
    backing[:pages, :2].fill_(float("nan"))
    key[2 * pages].fill_(float("nan"))
    value[2 * pages].fill_(float("inf"))
    expected = backing.clone()
    expected[:pages, :3].zero_()
    if not shared:
        expected[:pages, 4:].zero_()
    runner._zero_null_block()
    assert runner.kv_block_zeroer is zeroer
    assert torch.equal(backing.view(torch.uint8), expected.view(torch.uint8))

    # Recycle block 1 without clearing block 0 again.
    expected[pages : 2 * pages].copy_(expected[:pages])
    backing[:pages].fill_(2)
    expected[:pages].fill_(2)
    zeroer.zero_block_ids([1])
    assert torch.equal(backing.view(torch.uint8), expected.view(torch.uint8))


def test_v2_zeroer_skips_static_v_scale_for_mxfp8(monkeypatch):
    heads, k_dim, v_dim, block = 2, 64, 64, 512
    num_blocks = 3
    k_bytes = heads * block * k_dim
    ks_bytes = heads * block * k_dim // 32
    v_bytes = heads * block * v_dim
    vs_bytes = heads * block * v_dim // 32
    pitch = k_bytes + ks_bytes + v_bytes + vs_bytes + 256
    raw = torch.full((128 + num_blocks * pitch + 128,), 37, dtype=torch.int8)
    views = mxfp_paged_cache_views(raw[128:-128], num_blocks, heads, k_dim, v_dim, block, page_stride_bytes=pitch)
    spec = mxfp_cache_spec(_plain_full_attention_spec())
    layer = make_mxfp_layer(heads, v_dim)
    layer.v_cache_scale.fill_(37)
    upstream_attn_utils.bind_kv_cache_to_layers({"attn": views}, {"attn": layer})
    zeroer = AscendV2KVBlockZeroer(
        torch.device("cpu"),
        attn_groups_iter=[
            AttentionGroup(
                backend=AscendAttentionBackend,
                layer_names=["attn"],
                kv_cache_spec=spec,
                kv_cache_group_id=0,
            )
        ],
        kernel_block_sizes=[512],
        static_forward_context={"attn": layer},
        num_blocks=num_blocks,
    )

    # The generic zeroer must neither clear nor refill the static V scales.
    assert len(zeroer._zeroers) == 3
    views[3][0].fill_(73)

    _mock_zero_kernel(monkeypatch, raw)
    zeroer.zero_block_ids([0])

    # Block 0 payload: k, k_scale and v are cleared, v_scale is preserved.
    assert torch.all(raw[128 : 128 + k_bytes] == 0)
    assert torch.all(raw[128 + k_bytes : 128 + k_bytes + ks_bytes] == 0)
    assert torch.all(raw[128 + k_bytes + ks_bytes : 128 + k_bytes + ks_bytes + v_bytes] == 0)
    vs_start = k_bytes + ks_bytes + v_bytes
    assert torch.all(raw[128 + vs_start : 128 + vs_start + vs_bytes] == 73)
    # Page padding, later blocks and guard regions are untouched.
    assert torch.all(raw[128 + vs_start + vs_bytes : 128 + pitch] == 37)
    assert torch.all(raw[128 + pitch :] == 37)
    assert torch.all(raw[:128] == 37)


def test_main_dsv4_materializes_real_planner_geometry_once(monkeypatch):
    small_name = "model.layers.0.self_attn.attn"
    large_name = "model.layers.1.self_attn.attn"
    aliased_large_name = "model.layers.2.self_attn.attn"
    mtp_name = "model.mtp.layers.0.self_attn.attn"
    small_spec = AscendMLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        model_version="deepseek_v4",
        tokens_per_state=1,
    )
    large_spec = AscendMLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
        model_version="deepseek_v4",
        tokens_per_state=1,
    )
    full_group_spec = UniformTypeKVCacheSpecs.from_specs(
        {
            small_name: small_spec,
            large_name: large_spec,
            mtp_name: large_spec,
        }
    )
    alias_group_spec = UniformTypeKVCacheSpecs.from_specs({aliased_large_name: large_spec})
    assert full_group_spec is not None
    assert alias_group_spec is not None
    groups = [
        KVCacheGroupSpec(
            layer_names=[small_name, large_name, mtp_name],
            kv_cache_spec=full_group_spec,
        ),
        KVCacheGroupSpec(
            layer_names=[aliased_large_name],
            kv_cache_spec=alias_group_spec,
        ),
    ]
    num_blocks = 3
    tuple_stride = (small_spec.page_size_bytes + large_spec.page_size_bytes) * num_blocks
    backing_size = tuple_stride * 2
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: AscendDSAC4Backend)
        for name in (small_name, large_name, aliased_large_name, mtp_name)
    }
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(static_forward_context=layers),
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4"),
            hf_text_config=SimpleNamespace(model_type="deepseek_v4"),
        ),
    )
    kv_cache_config = _get_kv_cache_config_deepseek_v4_main(vllm_config, groups, num_blocks=num_blocks)
    assert kv_cache_config.num_blocks == num_blocks
    descriptors = kv_cache_config.kv_cache_tensors
    monkeypatch.setattr(
        cache_storage,
        "get_current_vllm_config",
        lambda: vllm_config,
    )
    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: layers,
    )
    allocations = []

    def allocate_once(numel, _device):
        allocations.append(numel)
        return torch.zeros(numel, dtype=torch.int8)

    monkeypatch.setattr(
        "vllm.v1.worker.utils._allocate_kv_cache_buffer",
        allocate_once,
    )

    caches = allocate_cache(
        kv_cache_config,
        device=torch.device("cpu"),
        layout=KVCacheLayout.LBNHC,
        kernel_block_sizes=[8, 8],
    )

    assert allocations == [backing_size]
    if not vllm_version_is("0.36.0"):
        from vllm.v1.kv_cache_interface import KVCacheViews

        assert isinstance(caches, KVCacheViews)
        assert caches.kernel_block_sizes[:2] == (8, 8)
        (base,) = caches.memory.base_tensors
        assert caches.memory.registration_tensors[0][0] is base
        assert base.nbytes == backing_size
        for name, (view,) in caches.items():
            (span,) = caches.memory.layer_spans[name]
            assert caches.memory.address(span) == view.data_ptr()
    cache_views: dict[str, torch.Tensor] = {}
    for layer_name, views in caches.items():
        assert isinstance(views, tuple) and len(views) == 1
        assert isinstance(views[0], torch.Tensor)
        cache_views[layer_name] = views[0]
    assert len({view.untyped_storage().data_ptr() for view in cache_views.values()}) == 1
    descriptors_by_layer = {layer_name: descriptor for descriptor in descriptors for layer_name in descriptor.layers}
    base_offset = min(
        view.storage_offset() * view.element_size() - descriptors_by_layer[name].offset
        for name, view in cache_views.items()
    )
    for layer_name, view in cache_views.items():
        descriptor = descriptors_by_layer[layer_name]
        assert view.storage_offset() * view.element_size() == base_offset + descriptor.offset
    assert (
        cache_views[large_name].storage_offset() * cache_views[large_name].element_size()
        == cache_views[aliased_large_name].storage_offset() * cache_views[aliased_large_name].element_size()
    )
    assert (
        cache_views[small_name].storage_offset() * cache_views[small_name].element_size()
        != cache_views[large_name].storage_offset() * cache_views[large_name].element_size()
    )
    assert cache_views[mtp_name].storage_offset() * cache_views[mtp_name].element_size() == (
        base_offset + tuple_stride + small_spec.page_size_bytes * num_blocks
    )


@pytest.mark.parametrize(
    "state_kwargs", [{}, {"attn_state": None}, {"attn_state": AscendAttentionState.ChunkedPrefill}]
)
@pytest.mark.parametrize("factory_state", [None, AscendAttentionState.ChunkedPrefill])
def test_build_attn_metadata_factory_applies_state(monkeypatch, state_kwargs, factory_state):
    captured_kwargs = {}

    def raw_build_attn_metadata(*_args, **kwargs):
        captured_kwargs.update(kwargs)
        return "metadata"

    monkeypatch.setattr(
        metadata_ops._BUILD_ATTN_METADATA_MODULE,
        "build_attn_metadata",
        raw_build_attn_metadata,
    )
    positions = torch.arange(8, dtype=torch.int32)
    is_prefilling = torch.tensor([False, False])

    with metadata_ops.build_attn_metadata_factory(
        positions,
        pad=5,
        is_prefilling=is_prefilling,
        attn_state=factory_state,
        offload_kwargs={"copy_sfa_draft_index": 2},
        draft_index=1,
    ):
        metadata = metadata_ops._BUILD_ATTN_METADATA_MODULE.build_attn_metadata(**state_kwargs)

    assert metadata == "metadata"
    torch.testing.assert_close(captured_kwargs["positions"], positions[:5])
    assert captured_kwargs["is_prefilling"] is is_prefilling
    assert captured_kwargs["attn_state"] == factory_state
    assert captured_kwargs["copy_sfa_draft_index"] == 2
    assert captured_kwargs["draft_index"] == 1


def test_gqa_pcp_cache_keeps_tp_local_kv_heads(monkeypatch):
    source_spec = FullAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None,
        is_draft_layer=False,
        get_attn_backend=lambda: AscendAttentionBackend,
        **_mock_full_cache(source_spec),
    )
    model_config = SimpleNamespace(
        use_mla=False,
        dtype=torch.bfloat16,
        get_total_num_kv_heads=lambda: 4,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
        ),
        attention_config=AttentionConfig(indexer_kv_dtype="auto"),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128),
    )
    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {"model.layers.0.self_attn.attn": layer},
    )

    specs = get_kv_cache_spec(vllm_config)

    assert specs["model.layers.0.self_attn.attn"].num_kv_heads == 1


@pytest.mark.parametrize("is_draft_layer", [True, False])
def test_draft_layer_specs_keep_ownership_and_sequence_capacity(monkeypatch, is_draft_layer):
    """Draft specs carry ``is_draft`` so EAGLE groups get flagged on main.

    vLLM #42309 annotates ``is_eagle_group`` from ``spec.is_draft``; without the
    tag no group is recognised as the draft model's and the coordinator
    fallback flags every target group as an EAGLE group.
    """
    source_spec = FullAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None,
        is_draft_layer=is_draft_layer,
        get_attn_backend=lambda: AscendAttentionBackend,
        **_mock_full_cache(source_spec),
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=True,
            max_model_len=1024,
            dtype=torch.bfloat16,
            get_total_num_kv_heads=lambda: 4,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
        ),
        attention_config=AttentionConfig(indexer_kv_dtype="auto"),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128, sliding_window_cache_dtype=None),
    )
    # Ascend delegates to the upstream runner, which marks replicated draft
    # groups using the speculator's effective DCP size before cache planning.
    name = "model.layers.0.self_attn.attn"
    speculator = object.__new__(AscendEagleSpeculator)
    speculator.dcp_size = 1
    speculator.draft_attn_layer_names = {name} if is_draft_layer else set()
    layers = {name: layer}
    vllm_config.compilation_config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(upstream_attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.vllm_config = vllm_config
    runner.speculator = speculator
    runner.dcp_size = 2
    runner.ascend_config = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    expected_blocks = 8 if is_draft_layer else 4
    config = runner.get_kv_cache_layer_configs()[name]
    assert config.is_draft is is_draft_layer
    assert config.spec.dcp_sharded is (not is_draft_layer)
    assert (
        config.manager_cls.max_num_blocks_per_req(
            config.manager_config, config.spec.block_size, config.spec.dcp_sharded, vllm_config, 1024
        )
        == expected_blocks
    )


@pytest.mark.parametrize("model_type", ["kimi_linear", "unknown_mla"])
def test_mla_colocated_cache_uses_core_for_block_outermost_layout(model_type):
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
    )
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        mla_cache_layout="component_major",
        contiguous_cache_components=False,
    )
    group = KVCacheGroupSpec(layer_names=["layer"], kv_cache_spec=spec)
    plan = KVCacheConfig(num_blocks=2, kv_cache_tensors=[], kv_cache_groups=[group])
    attn_groups = [AttentionGroup(AscendMLABackend, ["layer"], spec, 0)]
    assert cache_storage.select_kv_cache_layout(config, plan, KVCacheLayout.LBNHC, attn_groups) == "page"
    assert cache_storage.select_kv_cache_layout(config, plan, KVCacheLayout.BLHNC, attn_groups) == "page"
    config.kv_transfer_config = object()
    assert cache_storage.select_kv_cache_layout(config, plan, KVCacheLayout.BLHNC, attn_groups) is None
    plan.kv_cache_groups = [replace(group, kv_cache_spec=replace(spec, store_on_host=True))]
    assert cache_storage.select_kv_cache_layout(config, plan, KVCacheLayout.LBNHC, attn_groups) is None

    # Multi-component planes cannot overlay a different layout, whereas
    # single-component contiguous caches stay block-local at i * block_stride.
    other = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    for mla_layout, expected in (("component_major", False), ("token_interleaved", True)):
        contig_spec = replace(spec, mla_cache_layout=mla_layout, contiguous_cache_components=True)
        overlaid = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=2 * contig_spec.page_size_bytes,
                    layers=[name],
                    offset=0,
                    layer_stride=0,
                    block_stride=contig_spec.page_size_bytes,
                )
                for name in ("layer", "other")
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=["layer"], kv_cache_spec=contig_spec),
                KVCacheGroupSpec(layer_names=["other"], kv_cache_spec=other),
            ],
        )
        overlaid_groups = [
            AttentionGroup(AscendMLABackend, ["layer"], contig_spec, 0),
            AttentionGroup(AscendAttentionBackend, ["other"], other, 1),
        ]
        assert attn_utils._can_use_unified_kv_cache(config, overlaid, KVCacheLayout.LBNHC, overlaid_groups) is expected


@pytest.mark.parametrize("change", ["none", "widths", "dtype", "contiguous", "kernel_size", "block_stride"])
def test_shared_slots_require_matching_contiguous_planes(change):
    spec = AscendMLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, kv_lora_rank=512, qk_rope_head_dim=64
    )
    other = {
        "widths": replace(spec, kv_lora_rank=448, qk_rope_head_dim=128),
        "dtype": replace(spec, dtype=torch.float16),
        "contiguous": replace(spec, contiguous_cache_components=False),
    }.get(change, spec)
    page = spec.page_size_bytes
    # Only the second slot is shared. Its address includes the layer stride.
    plan = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(size=4 * page, layers=["a", "b"], offset=0, layer_stride=2 * page, block_stride=page),
            KVCacheTensor(
                size=4 * page,
                layers=["c"],
                offset=2 * page,
                layer_stride=2 * page,
                block_stride=page + 1 if change == "block_stride" else page,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroup.from_layers(dict.fromkeys(("a", "b"), FullAttentionManager.layer_config(spec))),
            KVCacheGroup.from_layers({"c": SlidingWindowManager.layer_config(other, sliding_window=128)}),
        ],
    )
    groups = [AttentionGroup(AscendSFABackend, ["a", "b"], spec, 0), AttentionGroup(AscendSFABackend, ["c"], other, 1)]
    sizes = [128, 64 if change == "kernel_size" else 128]
    assert attn_utils._has_contiguous_cache_in_cross_group_slot(plan, groups, KVCacheLayout.LBNHC, sizes) == (
        change != "none"
    )


@pytest.mark.parametrize(
    ("model_type", "expected_num_query_heads"),
    [("kimi_linear", 1), ("deepseek_v3", 12), ("glm_moe_dsa", 12)],
)
@pytest.mark.parametrize("dcp_sharded", [False, True])
@pytest.mark.parametrize(("source_is_draft", "is_draft_layer"), [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("non_causal", [False, True])
@pytest.mark.parametrize("dspark_active", [False, True])
def test_mla_cache_spec_uses_physical_heads_for_kimi_k3(
    monkeypatch,
    model_type,
    expected_num_query_heads,
    source_is_draft,
    is_draft_layer,
    non_causal,
    dcp_sharded,
    dspark_active,
):
    spec_type = AscendMLAAttentionSpec
    source_spec = spec_type(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        is_draft=source_is_draft,
        non_causal_multi_token_decode=non_causal,
        dcp_sharded=dcp_sharded,
    )
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = AscendMLAImpl.__new__(AscendMLAImpl)
    layer.impl.fa_quant_layer = False
    layer.impl.store_kv_cache_on_host = True
    layer.num_heads = 12
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 64
    layer.attn_backend = AscendMLABackend
    layer.impl.use_flashmla = True
    layer.model_version = None
    layer.indexes_kv_by_block_stride = False
    layer.is_draft_layer = is_draft_layer
    layer.non_causal_multi_token_decode = non_causal
    _mock_mla_parent(monkeypatch, source_spec, is_draft=source_is_draft)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(model_type=model_type),
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        attention_config=AttentionConfig(indexer_kv_dtype="auto"),
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
    )
    if dspark_active:
        # Only a DSpark draft protocol owns device-resident draft layers.
        vllm_config.speculative_config = SimpleNamespace(method="dspark")
        vllm_config.kv_transfer_config = SimpleNamespace(
            is_kv_producer=False,
            is_kv_consumer=True,
            kv_connector="SfaRemoteD2HConnector",
            kv_connector_extra_config={},
        )
    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {"model.layers.0.self_attn.attn": layer},
    )
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _config: False)

    spec = get_kv_cache_spec(vllm_config)["model.layers.0.self_attn.attn"]

    assert isinstance(spec, AscendMLAAttentionSpec)
    assert spec.num_heads == source_spec.num_heads == 1
    assert spec.num_query_heads == expected_num_query_heads
    assert (spec.kv_lora_rank, spec.qk_rope_head_dim) == (512, 64)
    assert spec.mla_cache_layout == "token_interleaved"
    assert not spec.contiguous_cache_components
    assert spec.dcp_sharded is dcp_sharded
    assert spec.page_size_bytes == source_spec.page_size_bytes
    assert spec.is_draft is (source_is_draft or is_draft_layer)
    if spec.is_draft:
        # Draft layers stay device-resident only under the DSpark protocol;
        # any other draft method must ride the host pipeline (its only PD
        # transfer path, broken by upstream #20878's blanket exclusion).
        assert spec.store_on_host is not dspark_active
    else:
        assert spec.store_on_host is True
    assert spec.non_causal_multi_token_decode is non_causal


@pytest.mark.parametrize(
    "config",
    [SimpleNamespace(), SimpleNamespace(attention_config=None), SimpleNamespace(attention_config=SimpleNamespace())],
    ids=["missing-attention-config", "none-attention-config", "missing-hisparse-config"],
)
def test_get_kv_cache_spec_without_hisparse_config(monkeypatch, config):
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: {})

    assert get_kv_cache_spec(config) == {}


@pytest.mark.parametrize(
    ("hisparse_enabled", "supported_width", "has_state_padding"),
    [(False, True, True), (True, True, True), (True, False, True), (True, True, False)],
)
def test_hybrid_sfa_cache_specs_follow_hisparse_geometry(
    monkeypatch, hisparse_enabled, supported_width, has_state_padding
):
    from vllm.v1.hisparse import binding as upstream_binding

    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
    from vllm_ascend.hisparse import binding as ascend_binding

    block_size = attention_utils.SFA_QSFA_TILE_SIZE
    row_bytes = attention_utils.get_sfa_qsfa_packed_head_dim(512, 64, block_size)
    # The MLA owner has already published the packed layout.
    main = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=row_bytes,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.INDEXER,
        cache_sparse_li_c8=True,
        scale_dim=1,
        scale_dtype=torch.float32,
    )
    state = MambaSpec(block_size=block_size, shapes=((32,),), dtypes=(torch.float32,), page_size_padded=256)

    def layer(spec, backend=None, **kwargs):
        return SimpleNamespace(
            is_draft_layer=False,
            get_attn_backend=lambda: backend,
            get_kv_cache_spec=lambda _: spec,
            get_kv_cache_config=lambda _: make_layer_cache_configs({"layer": spec})["layer"],
            **kwargs,
        )

    layers = {
        "main": layer(
            main,
            AscendSFABackend,
            impl=SimpleNamespace(
                enable_sparse_sfa_c8=True, sfa_qsfa_packed_kv_head_dim=row_bytes if supported_width else 1
            ),
        ),
        "unpacked": layer(main, AscendSFABackend, impl=SimpleNamespace(enable_sparse_sfa_c8=False)),
        "indexer": layer(indexer, AscendHiSparseIndexerBackend),
        "state": layer(state),
    }

    def resolve(_, entries, __):
        # Core can rebuild the recurrent spec when fitting checkpoint blocks.
        resized = replace(state, block_size=64)
        return {**entries, "state": replace(entries["state"], spec=resized)}

    align = MagicMock(wraps=ascend_binding.align_hisparse_indexer_specs)
    monkeypatch.setattr(ascend_binding, "align_hisparse_indexer_specs", align)
    resolved = MagicMock(side_effect=resolve)
    monkeypatch.setattr(upstream_binding, "resolve_hisparse_specs", resolved)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    cache_config = SimpleNamespace()
    if has_state_padding:
        cache_config.mamba_page_size_padded = state.page_size_padded
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object() if hisparse_enabled else None),
        cache_config=cache_config,
    )

    if not supported_width:
        with pytest.raises(ValueError, match="Ascend HiSparse C8 layer main requires"):
            get_kv_cache_spec(config)
        resolved.assert_not_called()
        return

    configs = get_kv_cache_layer_configs(config)
    specs = {name: layer.spec for name, layer in configs.items()}
    assert specs["indexer"].block_size == block_size
    if hisparse_enabled:
        resolved.assert_called_once()
        align.assert_called_once()
        assert align.call_args.args[0]["state"].page_size_padded == state.page_size_padded
        assert specs["main"].state_content_bytes == row_bytes
        assert specs["main"].get_block_stride_alignment() == block_size * row_bytes
        assert specs["unpacked"].block_stride_alignment == MultipleOf(16)
        assert specs["state"].block_size == 64
        expected_padding = None if has_state_padding else state.page_size_padded
        assert specs["state"].page_size_padded == expected_padding
        if configs:
            assert configs["state"].spec is specs["state"]
    else:
        resolved.assert_not_called()
        assert specs["main"].block_stride_alignment == MultipleOf(16)
        assert specs["state"] == state


@pytest.mark.parametrize(
    "is_draft,method,model_type,quantized,expected_dtype",
    [
        (True, "dspark", "k3_dspark", False, torch.bfloat16),
        (True, "dspark", "k3_dspark", True, torch.float8_e4m3fn),
        (False, "dspark", "k3_dspark", False, torch.float8_e4m3fn),
        (True, "eagle3", "k3_dspark", False, torch.float8_e4m3fn),
        (True, "dspark", "other_draft", False, torch.float8_e4m3fn),
    ],
)
def test_k31_dspark_mla_cache_spec_uses_layer_dtype(
    monkeypatch, is_draft, method, model_type, quantized, expected_dtype
):
    source_spec = MLAAttentionSpec(
        block_size=1536,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16 if quantized else torch.float8_e4m3fn,
        cache_dtype_str=None if quantized else "fp8",
        kv_quant_mode=KVQuantMode.NONE if quantized else KVQuantMode.FP8_PER_TENSOR,
    )
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = SimpleNamespace(
        fa_quant_layer=quantized,
        use_flashmla=quantized,
        enable_sparse_sfa_c8=False,
        enable_sparse_sfa_turboquant=False,
        dtype=torch.float8_e4m3fn if quantized else torch.bfloat16,
        head_size=source_spec.head_size,
        store_kv_cache_on_host=False,
    )
    layer.num_heads = 96
    layer.kv_lora_rank = 512
    layer.attn_backend = AscendMLABackend
    layer.qk_rope_head_dim = 64
    layer.model_version = None
    layer.indexes_kv_by_block_stride = False
    layer.is_draft_layer = is_draft
    layer.non_causal_multi_token_decode = True
    layer.kv_sharing_target_layer_name = None
    _mock_mla_parent(monkeypatch, source_spec, is_draft=is_draft)
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method,
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(model_type="kimi_linear"),
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto", hisparse_config=None),
        cache_config=SimpleNamespace(block_size=1536, cache_dtype="fp8"),
    )
    monkeypatch.setattr(
        cache_storage,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {"model.layers.93.self_attn.attn": layer},
    )
    # The surrounding VllmConfig still belongs to the K3.1 SFA target. The
    # layer-local FA quant flag must take precedence for this DSpark draft.
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _config: True)

    monkeypatch.setattr(
        cache_storage,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
    )

    spec = get_kv_cache_spec(vllm_config)["model.layers.93.self_attn.attn"]

    assert isinstance(spec, AscendMLAAttentionSpec)
    assert spec.is_draft is is_draft
    assert spec.num_heads == 1
    assert spec.head_size == (640 if quantized else 576)
    assert spec.dtype == expected_dtype
    assert not spec.contiguous_cache_components
    if quantized:
        assert spec.mla_cache_layout == "token_interleaved"
    if quantized or expected_dtype == torch.bfloat16:
        assert spec.cache_dtype_str is None
        assert spec.kv_quant_mode == KVQuantMode.NONE
    else:
        assert spec.cache_dtype_str == "fp8"
        assert spec.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
    assert not spec.cache_sparse_sfa_c8
    assert not spec.store_on_host
    row_bytes = 640 if quantized else 576 * get_dtype_size(spec.dtype)
    assert spec.page_size_bytes == 1536 * row_bytes
    assert spec.non_causal_multi_token_decode


@pytest.mark.parametrize(
    ("device_type", "cache_dtype", "scale_dtype", "component_dims"),
    [
        (
            AscendDeviceType.A2,
            torch.int8,
            torch.float16,
            (128, 1),
        ),
    ],
)
def test_mrv2_initializes_dsv4_cache_only_layer(
    monkeypatch,
    device_type,
    cache_dtype,
    scale_dtype,
    component_dims,
):
    """Exercise DSV4 discovery, allocation, reshape, and binding as one flow."""
    layer_name = "model.layers.0.self_attn.indexer.k_cache"
    cache_config = SimpleNamespace(
        block_size=32,
        cache_dtype="auto",
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
    )
    hf_config = SimpleNamespace(compress_ratios=[4], model_type="deepseek_v4")
    vllm_config = SimpleNamespace(
        additional_config={},
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_config=hf_config,
            hf_text_config=hf_config,
        ),
        cache_config=cache_config,
        kv_transfer_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )

    cache_layer = deepseek_v4_indexer.AscendDeepseekV4IndexerCache.__new__(
        deepseek_v4_indexer.AscendDeepseekV4IndexerCache
    )
    torch.nn.Module.__init__(cache_layer)
    cache_layer.head_dim = 128
    cache_layer.dtype = torch.int8
    cache_layer.cache_config = cache_config
    cache_layer.compress_ratio = 4
    cache_layer.kv_cache = torch.tensor([])
    vllm_config.compilation_config = SimpleNamespace(static_forward_context={layer_name: cache_layer})

    monkeypatch.setattr(
        deepseek_v4_indexer,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(device_type),
    )
    monkeypatch.setattr(dsa_v1, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(
        cache_storage,
        "get_current_vllm_config",
        lambda: vllm_config,
    )

    discovered_specs = get_kv_cache_spec(vllm_config)
    assert set(discovered_specs) == {layer_name}
    spec = discovered_specs[layer_name]
    assert isinstance(spec, AscendMLAAttentionSpec)
    assert spec.block_size == cache_config.block_size * cache_layer.compress_ratio
    assert spec.num_states == cache_config.block_size
    merged_spec = spec.merge([spec])
    assert merged_spec.tokens_per_state == cache_layer.compress_ratio
    assert merged_spec.num_states == cache_config.block_size

    num_blocks = 2
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * spec.page_size_bytes,
                [layer_name],
                spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[layer_name],
                kv_cache_spec=spec,
            )
        ],
    )
    kv_caches = allocate_cache(
        kv_cache_config, torch.device("cpu"), KVCacheLayout.LBNHC, [spec.block_size], context={layer_name: cache_layer}
    )
    cache_components = kv_caches[layer_name]
    assert cache_layer.kv_cache is cache_components
    assert [component.shape for component in cache_components] == [
        (num_blocks, spec.num_states, 1, dim) for dim in component_dims
    ]
    assert [component.dtype for component in cache_components] == [
        cache_dtype,
        scale_dtype,
    ]
    backing_storage = cache_components[0].untyped_storage().data_ptr()
    assert all(component.untyped_storage().data_ptr() == backing_storage for component in cache_components)


class _RecordingDSAMetadataBuilder(AscendDSAMetadataBuilder):
    def __init__(self, calls: list[dict[str, Any]], compressor_ratio: int):
        self.calls = calls
        self.for_cudagraph_capture = False
        self.tq_group_block_sizes = None
        self.compressor_ratio = compressor_ratio

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata,
        **kwargs,
    ):
        self.for_cudagraph_capture = True
        return super().build_for_cudagraph_capture(
            common_attn_metadata,
            **kwargs,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
        **kwargs,
    ):
        del common_prefix_len, fast_build
        self.common_ratio_to_sas_metadata = kwargs["common_ratio_to_sas_metadata"]
        call = {
            "common_attn_metadata": common_attn_metadata,
            "common_ratio_to_sas_metadata": self.common_ratio_to_sas_metadata,
            "for_cudagraph_capture": self.for_cudagraph_capture,
            "num_actual_reqs": kwargs["num_actual_reqs"],
            "pcp_context": common_attn_metadata.pcp_context,
            "pcp_cache_group_idx": common_attn_metadata.pcp_cache_group_idx,
            "formatted_slot_mapping": kwargs.get("formatted_slot_mapping"),
            "full_graph_mode": kwargs.get("full_graph_mode"),
        }
        assert "block_size" not in kwargs
        self.calls.append(call)
        call["common_ratio_to_sas_metadata"].setdefault("first_group", len(self.calls) == 1)
        return SimpleNamespace(common_attn_metadata=common_attn_metadata)


def _make_dsa_metadata_groups(builder_cls=_RecordingDSAMetadataBuilder):
    layer_names = [
        "model.layers.0.self_attn.compressor",
        "model.layers.0.self_attn.indexer",
    ]
    specs = [
        _make_dsv4_mla_spec(storage_block_size * compress_ratio, compress_ratio)
        for storage_block_size, compress_ratio in ((32, 4), (64, 128))
    ]
    calls: list[dict[str, Any]] = []
    attn_groups = [
        [
            AttentionGroup(
                backend=(AscendDSAC4Backend if _spec_compress_ratio(spec) == 4 else AscendDSAC128Backend),
                layer_names=[layer_name],
                kv_cache_spec=spec,
                kv_cache_group_id=group_id,
                metadata_builders=[builder_cls(calls, _spec_compress_ratio(spec))],
            )
        ]
        for group_id, (layer_name, spec) in enumerate(zip(layer_names, specs))
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[layer_name],
                kv_cache_spec=spec,
            )
            for layer_name, spec in zip(layer_names, specs)
        ],
    )
    return layer_names, specs, calls, attn_groups, kv_cache_config


def test_draft_metadata_uses_per_request_cpu_upper_bounds():
    _, _, calls, attn_groups, kv_cache_config = _make_dsa_metadata_groups()
    upper_bounds = torch.tensor([13, 27], dtype=torch.int32)
    req_ids = torch.tensor([17, 23], dtype=torch.int64)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)

    metadata_ops.build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=2,
        num_tokens=2,
        query_start_loc_gpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_query_len=1,
        seq_lens=torch.tensor([11, 25], dtype=torch.int32),
        max_seq_len=27,
        block_tables=(torch.zeros((2, 1), dtype=torch.int32),) * 2,
        slot_mappings=(torch.zeros(2, dtype=torch.int32),) * 2,
        kv_cache_config=kv_cache_config,
        seq_lens_cpu_upper_bound=upper_bounds,
        req_ids_tensor=req_ids,
        token_to_req=token_to_req,
        offload_dummy=True,
    )

    assert len(calls) == 2
    for call in calls:
        common_metadata = call["common_attn_metadata"]
        torch.testing.assert_close(common_metadata.seq_lens_cpu, upper_bounds)
        torch.testing.assert_close(common_metadata.seq_lens, torch.tensor([11, 25], dtype=torch.int32))
        assert common_metadata.req_ids_tensor is req_ids
        assert common_metadata.token_to_req is token_to_req
        assert common_metadata.offload_dummy


@pytest.mark.parametrize("for_capture", [False, True])
def test_v2_fused_offload_splits_target_and_draft_metadata_in_one_sfa_group(for_capture):
    class RecordingSFABuilder(AscendSFAMetadataBuilder):
        def __init__(self):
            self.calls = []

        def build(self, common_prefix_len, common_attn_metadata, **kwargs):
            self.calls.append(common_attn_metadata)
            return SimpleNamespace(common=common_attn_metadata)

        def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
            return self.build(0, common_attn_metadata, **kwargs)

    builder = RecordingSFABuilder()
    group = _metadata_test_group(["target.layer", "draft.layer"], builder)
    metadata = metadata_ops.build_attn_metadata(
        attn_groups=[[group]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        max_query_len=1,
        seq_lens=torch.tensor([129], dtype=torch.int32),
        max_seq_len=4096,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),),
        slot_mappings=(torch.zeros(1, dtype=torch.int32),),
        kv_cache_config=_empty_kv_cache_config(),
        seq_lens_np=np.array([129], dtype=np.int32),
        draft_layer_names={"draft.layer"},
        copy_sfa_restore_tails=True,
        for_cudagraph_capture=for_capture,
    )

    assert len(builder.calls) == 2
    assert builder.calls[0].copy_sfa_draft_index is None
    assert builder.calls[0].copy_sfa_restore_tails
    assert builder.calls[1].copy_sfa_draft_index == 0
    assert not builder.calls[1].copy_sfa_restore_tails
    assert metadata["target.layer"].common is builder.calls[0]
    assert metadata["draft.layer"].common is builder.calls[1]


def test_v2_fused_offload_prepares_request_ownership_and_restores_tails(monkeypatch):
    state = AscendModelState.__new__(AscendModelState)
    state.decoder_replay = None
    state.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=128),
    )
    # Since vLLM 0.31 (#58149), max_model_len is exposed as a read-only property backed by
    # model_config.
    state.model_config = SimpleNamespace(max_model_len=4096)
    state.pcp_manager = None
    state._offload_live_req_ids = {"request-1": 0}
    state._offload_draft_attn_groups = []
    state._offload_draft_layer_names = {"draft.layer"}
    state._offload_req_ids = SimpleNamespace(gpu=torch.zeros(2, dtype=torch.int64))
    state._offload_request_identity = model_state_module.RequestIdentityRegistry()
    state._offload_token_to_req = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32))
    state._offload_pool_slots = SimpleNamespace(np=np.zeros(4, dtype=np.int32), cpu=torch.zeros(4, dtype=torch.int32))
    state._offload_pool_active = SimpleNamespace(np=np.zeros(4, dtype=np.bool_), cpu=torch.zeros(4, dtype=torch.bool))
    state._offload_request_states = MagicMock()
    state._offload_request_states.prepare.return_value = (True, {0: (0, 128)}, ())
    metadata = SimpleNamespace(copy_sfa_copy_src_offsets=torch.zeros(1, dtype=torch.int32))
    built = {}

    def build_metadata(**kwargs):
        built.update(kwargs)
        return {"main.layer": metadata}

    manager = MagicMock()
    update = MagicMock()
    monkeypatch.setattr(model_state_module, "build_attn_metadata", build_metadata)
    monkeypatch.setattr(model_state_module, "update_sparse_kv_offload_metadata", update)
    monkeypatch.setattr(model_state_module, "get_prebound_copy_sfa_slots", lambda: {"request-1": 0})
    monkeypatch.setattr(model_state_module, "get_sparse_kv_offload_manager", lambda: manager)
    monkeypatch.setattr(
        model_state_module,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(topk_buffer_size=4096)),
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        req_ids=["request-1"],
        num_computed_tokens_np=np.array([128], dtype=np.int32),
        is_prefilling_np=np.array([False]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=torch.tensor([1], dtype=torch.int32),
        max_query_len=None,
        seq_lens=torch.tensor([129], dtype=torch.int32),
        seq_lens_np=np.array([129], dtype=np.int32),
        dcp_local_seq_lens=None,
        positions=torch.tensor([128], dtype=torch.int32),
        attn_state=None,
        is_dummy=False,
    )
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    result = state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        (block_table,),
        torch.zeros((1, 1), dtype=torch.int32),
        [],
        SimpleNamespace(),
    )

    assert result == {"main.layer": metadata}
    update.assert_called_once()
    assert update.call_args.kwargs["request_identity"] is state._offload_request_identity
    assert update.call_args.kwargs["is_dummy"] is False
    prepared = state._offload_request_states.prepare.call_args.kwargs
    assert prepared["prebound_slots"] == {"request-1": 0}
    assert prepared["live_req_ids"] is state._offload_live_req_ids
    assert built["copy_sfa_restore_tails"]
    assert built["draft_layer_names"] == {"draft.layer"}
    assert built["req_topk_buffer_slots"].shape == (1,)
    assert manager.dense_fill_copy_sfa_rows.call_args.kwargs["block_table"] is block_table
    manager.restore_copy_sfa_tails.assert_called_once_with(metadata)


@pytest.mark.parametrize("splits", [1, 9, 16])
def test_combined_attention_kernel_blocks_match_physical_rows(splits):
    shape = (2, 3 * splits, 128, 2, 256)
    block_elements = 128 * 2 * 256
    raw = torch.zeros(2 * shape[1] * block_elements, dtype=torch.float16)
    key, value = create_cache_component_views(
        raw.view(torch.int8),
        (shape[1:], shape[1:]),
        (raw.dtype, raw.dtype),
        splits * 2 * block_elements * 2,
        dense_kv_blocks_per_page=splits,
    )
    physical = raw.view(3, splits, 2, 128, 2, 256)
    for block_id in range(shape[1]):
        key[block_id].fill_(block_id + 1)
        value[block_id].fill_(-block_id - 1)
    torch.testing.assert_close(key, physical[:, :, 0].flatten(0, 1))
    torch.testing.assert_close(value, physical[:, :, 1].flatten(0, 1))
    assert not key.is_contiguous()
    assert key.stride(0) == 2 * block_elements
    assert key.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    with pytest.raises(ValueError, match="dtype-aligned kernel slots"):
        create_cache_component_views(
            raw.view(torch.int8),
            (shape[1:], shape[1:]),
            (raw.dtype, raw.dtype),
            9 * 2 * block_elements * 2 + 64,
            dense_kv_blocks_per_page=9,
        )


def test_mrv2_native_offload_coalesces_reported_interleaved_kv_geometry():
    num_blocks, splits = 3, 4
    kernel_shape = (128, 4, 128)
    component_bytes = 128 * 1024
    page_bytes = splits * 2 * component_bytes
    raw = torch.arange(num_blocks * splits * 2, dtype=torch.int8).repeat_interleave(component_bytes)
    key, value = attn_utils._reshape_combined_attention_kv_cache(
        raw, (2, num_blocks * splits, *kernel_shape), torch.bfloat16, page_bytes, splits
    )
    assert key.stride(0) * key.element_size() == 2 * component_bytes
    assert key[0].numel() * key.element_size() == component_bytes

    ((view, copy_size),) = _canonicalize_split_cache((key, value), num_blocks, page_bytes, coalesce_interleaved=True)

    assert copy_size == page_bytes
    assert view.data_ptr() == raw.data_ptr()
    assert view.stride() == (page_bytes, 1)
    assert torch.equal(view, raw.view(num_blocks, page_bytes))


@pytest.mark.parametrize("splits", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_padded_attention_kernel_writes_preserve_other_pages_and_padding(splits, dtype):
    num_blocks, block_size, heads, dim = 3, 128, 1, 1
    block_elements = block_size * heads * dim
    dtype_size = torch.empty((), dtype=dtype).element_size()
    page_bytes = splits * 2 * block_elements * dtype_size + 64
    kernel_stride_elements = page_bytes // splits // dtype_size
    raw = torch.full((num_blocks, splits, kernel_stride_elements), -7, dtype=dtype)
    shape = (2, num_blocks * splits, block_size, heads, dim)
    key, value = create_cache_component_views(
        raw.view(torch.int8).flatten(),
        (shape[1:], shape[1:]),
        (dtype, dtype),
        page_bytes,
        dense_kv_blocks_per_page=splits,
    )
    assert key.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert value.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert not key.is_contiguous()
    assert not value.is_contiguous()
    assert key.stride(0) * splits * dtype_size == page_bytes

    for block_id in range(num_blocks):
        raw.fill_(-7)
        before = raw.clone()
        start, end = block_id * splits, (block_id + 1) * splits
        key[start:end].fill_(block_id + 1)
        value[start:end].fill_(-block_id - 1)
        torch.testing.assert_close(raw[:block_id], before[:block_id])
        torch.testing.assert_close(raw[block_id + 1 :], before[block_id + 1 :])
        assert torch.all(raw[block_id, :, :block_elements] == block_id + 1)
        assert torch.all(raw[block_id, :, block_elements : 2 * block_elements] == -block_id - 1)
        torch.testing.assert_close(raw[:, :, 2 * block_elements :], before[:, :, 2 * block_elements :])


@pytest.mark.parametrize(
    ("splits", "page_bytes", "message"),
    [(0, 512, "positive"), (2, 1026, "dtype-aligned"), (2, 512, "do not fit")],
)
def test_combined_attention_rejects_invalid_kernel_page_geometry(splits, page_bytes, message):
    raw = torch.zeros(4096, dtype=torch.int8)
    with pytest.raises(ValueError, match=message):
        create_cache_component_views(
            raw,
            ((4, 128, 1, 1), (4, 128, 1, 1)),
            (torch.float16, torch.float16),
            page_bytes,
            dense_kv_blocks_per_page=splits,
        )


def test_combined_attention_kv_cache_uses_v_head_size():
    page_bytes = 128 * (64 + 128) * 2
    raw = torch.zeros(4 * page_bytes, dtype=torch.int8)
    key, value = create_cache_component_views(
        raw, ((4, 128, 1, 64), (4, 128, 1, 128)), (torch.float16, torch.float16), page_bytes, dense_kv_blocks_per_page=1
    )
    assert key.shape == (4, 128, 1, 64)
    assert value.shape == (4, 128, 1, 128)
    assert key.stride(0) == value.stride(0) == page_bytes // 2
    assert value.data_ptr() - key.data_ptr() == 128 * 64 * 2


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_tq_batched_slots_use_builder_config_without_global_context(monkeypatch, for_capture, dtype):
    _, specs, calls, attn_groups, kv_cache_config = _make_dsa_metadata_groups()
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="turboquant_4bit_nc"))
    for group, attn_group in zip(kv_cache_config.kv_cache_groups, attn_groups):
        group.kv_cache_spec = replace(group.kv_cache_spec, cache_dtype_str="turboquant_4bit_nc")
        attn_group[0].get_metadata_builder(0).vllm_config = config
    plan = dsa_attn_kv_plan.get_dsa_attn_kv_plan(config, compress_ratio=4)
    get_plan = MagicMock(return_value=plan)
    get_current = MagicMock(side_effect=AssertionError("No global config during metadata preparation"))
    monkeypatch.setattr(metadata_ops, "get_dsa_attn_kv_plan", get_plan)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", get_current)
    slots = torch.tensor([[0, 65, -1, 111], [1, 130, -2, 222]], dtype=dtype)
    metadata_args = dict(
        attn_groups=attn_groups,
        num_reqs=1,
        num_tokens=3,
        query_start_loc_gpu=torch.tensor([0, 3], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 3], dtype=torch.int32),
        max_query_len=3,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        max_seq_len=3,
        block_tables=tuple(torch.zeros((1, 1), dtype=torch.int32) for _ in specs),
        slot_mappings=slots,
        kv_cache_config=kv_cache_config,
        for_cudagraph_capture=for_capture,
    )
    metadata_ops.build_attn_metadata(**metadata_args)
    get_current.assert_not_called()
    get_plan.assert_called_once_with(config, 4)
    for call, spec, row in zip(calls, specs, slots):
        expected = plan.format_dsa_slot_mapping(row[:3], spec.num_states)
        torch.testing.assert_close(call["formatted_slot_mapping"], expected, rtol=0, atol=0)
        assert call["for_cudagraph_capture"] == for_capture
    cached_sizes = attn_groups[0][0].get_metadata_builder(0).tq_group_block_sizes
    slots.add_(17)
    metadata_ops.build_attn_metadata(**metadata_args)
    assert attn_groups[0][0].get_metadata_builder(0).tq_group_block_sizes is cached_sizes
    for call, spec, row in zip(calls[2:], specs, slots):
        expected = plan.format_dsa_slot_mapping(row[:3], spec.num_states)
        torch.testing.assert_close(call["formatted_slot_mapping"], expected, rtol=0, atol=0)
    get_current.assert_not_called()


def test_tq_batched_slots_handles_empty_pp_projection_with_multiple_distinct_specs(monkeypatch):
    # A PP rank owning only C128 layers can still see an inactive mixed C4+indexer
    # group with empty local kv_cache_specs and two distinct specs.
    _, (base_c4, c128_spec), calls, attn_groups, _ = _make_dsa_metadata_groups()
    lc = FullAttentionManager.layer_config
    c4_spec = replace(base_c4, head_size=258, dtype=torch.uint8, cache_dtype_str="turboquant_4bit_nc")
    indexer_spec = replace(base_c4, head_size=128, dtype=torch.int8, scale_dim=1, cache_dtype_str="turboquant_4bit_nc")
    c128_group = KVCacheGroup.from_layers({"l1": lc(c128_spec)})
    full = KVCacheGroup.from_layers({"l0": lc(c4_spec), "i0": lc(indexer_spec)})
    empty = full.for_layers(set())
    kv_cache_config = KVCacheConfig(2, [], [empty, c128_group], global_kv_cache_groups=(full, c128_group))
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="turboquant_4bit_nc"))
    builder = attn_groups[1][0].get_metadata_builder(0)
    builder.vllm_config = config
    plan = dsa_attn_kv_plan.get_dsa_attn_kv_plan(config, compress_ratio=4)
    monkeypatch.setattr(metadata_ops, "get_dsa_attn_kv_plan", MagicMock(return_value=plan))
    slots = torch.tensor([[0, 65, -1, 111], [1, 130, -2, 222]], dtype=torch.int32)
    qsl = torch.tensor([0, 3], dtype=torch.int32)
    metadata_ops.build_attn_metadata(
        attn_groups=[[], attn_groups[1]],
        num_reqs=1,
        num_tokens=3,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=3,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        max_seq_len=3,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),) * 2,
        slot_mappings=slots,
        kv_cache_config=kv_cache_config,
    )
    expected_sizes = torch.tensor([[c4_spec.num_states], [c128_spec.num_states]], dtype=torch.int32)
    torch.testing.assert_close(builder.tq_group_block_sizes, expected_sizes, rtol=0, atol=0)
    assert len(calls) == 1
    expected = plan.format_dsa_slot_mapping(slots[1, :3], c128_spec.num_states)
    torch.testing.assert_close(calls[0]["formatted_slot_mapping"], expected, rtol=0, atol=0)


def test_prepare_kernel_block_sizes_uses_logical_size_for_dsv4():
    spec = _make_dsv4_mla_spec(128, 4)
    attn_groups = [
        [
            AttentionGroup(
                backend=AscendDSAC4Backend,
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=spec,
                kv_cache_group_id=0,
            )
        ]
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=spec,
            )
        ],
    )

    assert spec.num_states == 32
    assert upstream_attn_utils.prepare_kernel_block_sizes(kv_cache_config, attn_groups) == [spec.block_size]


def test_prepare_ascend_kernel_block_sizes_splits_alias_layouts():
    """Layerwise alias layouts must keep their kernel block split (#57169)."""
    spec = _make_dsv4_mla_spec(256, 4)
    layer_names = ["model.layers.0.self_attn"]
    attn_groups = [
        [
            AttentionGroup(
                backend=AscendSFABackend,
                layer_names=layer_names,
                kv_cache_spec=spec,
                kv_cache_group_id=0,
            )
        ]
    ]
    page_bytes = 4096

    def selected_kernel_block_sizes(layer_stride: int, block_stride: int, *, with_alias: bool = False) -> list[int]:
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=2 * page_bytes,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                )
            ],
            kv_cache_groups=[KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)],
        )
        if with_alias:
            kv_cache_config.kv_cache_tensors.append(
                KVCacheTensor(size=2 * page_bytes, layers=layer_names, layer_stride=0, block_stride=page_bytes)
            )
        sizes = prepare_ascend_kernel_block_sizes(kv_cache_config, attn_groups)
        assert len(kv_cache_config.kv_cache_tensors) == 1 + int(with_alias)
        return sizes

    # Layerwise reuse aliases the layers inside one physical slot
    # (`layer_stride == 0`) while the pages stay dense, so SFA still gets its
    # 128-token kernel blocks instead of the 256-token manager block.
    assert selected_kernel_block_sizes(layer_stride=0, block_stride=page_bytes) == [128]
    # Block-outermost packing interleaves the layers' pages between blocks,
    # which no split can address, so #57169 keeps the manager block size.
    assert selected_kernel_block_sizes(layer_stride=page_bytes, block_stride=2 * page_bytes) == [spec.block_size]
    assert selected_kernel_block_sizes(page_bytes, 2 * page_bytes, with_alias=True) == [spec.block_size]


@pytest.mark.parametrize(
    ("device_type", "expected_c128_state_sizes"),
    [
        (AscendDeviceType.A2, [8, 16, 32]),
        (AscendDeviceType.A5, [4, 8, 16]),
    ],
)
def test_dsv4_backends_declare_role_specific_logical_sizes(
    monkeypatch,
    device_type,
    expected_c128_state_sizes,
):
    monkeypatch.setattr(
        dsa_v1,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(device_type),
    )

    assert AscendDSAC4Backend.get_supported_kernel_block_sizes() == [128, 256, 512]
    assert AscendDSAC128Backend.get_supported_kernel_block_sizes() == [4096, 8192, 16384]
    assert AscendDSASWABackend.get_supported_kernel_block_sizes() == [32, 64, 128]
    assert AscendDSAC4StateBackend.get_supported_kernel_block_sizes() == [2, 4, 8]
    assert AscendDSAC128StateBackend.get_supported_kernel_block_sizes() == expected_c128_state_sizes

    c4_cache = SimpleNamespace(compress_ratio=4)
    c128_cache = SimpleNamespace(compress_ratio=128)
    c4_indexer = cast(deepseek_v4_indexer.AscendDeepseekV4IndexerCache, c4_cache)
    c128_indexer = cast(deepseek_v4_indexer.AscendDeepseekV4IndexerCache, c128_cache)
    swa_cache = cast(deepseek_v4_model.AscendDeepseekV4SWACache, SimpleNamespace())
    c4_state = cast(deepseek_v4_compressor.AscendCompressorStateCache, c4_cache)
    c128_state = cast(deepseek_v4_compressor.AscendCompressorStateCache, c128_cache)
    assert deepseek_v4_indexer.AscendDeepseekV4IndexerCache.get_attn_backend(c4_indexer) is AscendDSAIndexerBackend
    assert deepseek_v4_indexer.AscendDeepseekV4IndexerCache.get_attn_backend(c128_indexer) is AscendDSAC128Backend
    assert deepseek_v4_model.AscendDeepseekV4SWACache.get_attn_backend(swa_cache) is AscendDSASWABackend
    assert deepseek_v4_compressor.AscendCompressorStateCache.get_attn_backend(c4_state) is AscendDSAC4StateBackend
    assert deepseek_v4_compressor.AscendCompressorStateCache.get_attn_backend(c128_state) is AscendDSAC128StateBackend


@pytest.mark.parametrize(
    (
        "caller",
        "cudagraph_mode",
        "for_capture",
        "pcp_size",
        "expected_input_tokens",
    ),
    [
        ("default", None, False, 1, 5),
        ("model_state", CUDAGraphMode.NONE, False, 1, 5),
        ("model_state", CUDAGraphMode.FULL, False, 1, 8),
        ("pcp_capture", CUDAGraphMode.NONE, True, 2, 8),
        ("pcp_runtime", CUDAGraphMode.NONE, False, 2, 8),
    ],
)
@pytest.mark.parametrize("builder_cls", [_RecordingDSAMetadataBuilder])
def test_mrv2_builds_shared_dsa_metadata_for_each_execution_mode(
    monkeypatch,
    caller,
    cudagraph_mode,
    for_capture,
    pcp_size,
    expected_input_tokens,
    builder_cls,
):
    parallel_config = SimpleNamespace(
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=2,
        cp_kv_cache_interleave_size=2,
    )
    monkeypatch.setattr(metadata_ops, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=0))
    layer_names, specs, calls, attn_groups, kv_cache_config = _make_dsa_metadata_groups(builder_cls)
    block_tables = (
        torch.zeros((4, 1), dtype=torch.int32),
        torch.zeros((4, 1), dtype=torch.int32),
    )
    slot_mappings = torch.zeros((2, 8), dtype=torch.int32)
    dcp_local_seq_lens = torch.tensor(
        [2, 2, 0, 0],
        dtype=torch.int32,
    )
    pcp_context = (
        AscendPCPAttentionContext(
            global_batch=MagicMock(),
            global_block_tables=block_tables,
            global_slot_mappings=slot_mappings,
            hidden_restore_idx=torch.arange(5),
        )
        if pcp_size > 1
        else None
    )
    pcp_manager = (
        SimpleNamespace(
            build_attention_context=MagicMock(return_value=pcp_context),
            is_target_attn_groups=MagicMock(return_value=True),
        )
        if pcp_context is not None
        else None
    )

    if caller == "default":
        metadata = metadata_ops.build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=2,
            num_tokens=5,
            query_start_loc_gpu=torch.tensor([0, 2, 5], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 2, 5], dtype=torch.int32),
            max_query_len=3,
            seq_lens=torch.tensor([2, 3], dtype=torch.int32),
            max_seq_len=8,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_np=np.array([2, 3], dtype=np.int32),
            positions=torch.arange(5, dtype=torch.int32),
            dcp_local_seq_lens=dcp_local_seq_lens[:2],
            parallel_config=parallel_config,
        )
    else:
        model_state = AscendModelState.__new__(AscendModelState)
        model_state.model = torch.nn.Module()
        model_state.decoder_replay = None
        # Since vLLM 0.31 (#58149), max_model_len is exposed as a read-only property backed by
        # model_config.
        model_state.model_config = SimpleNamespace(max_model_len=8)
        model_state.vllm_config = SimpleNamespace(
            parallel_config=parallel_config,
        )
        model_state.pcp_manager = pcp_manager
        input_batch = SimpleNamespace(
            num_reqs=2,
            num_reqs_after_padding=4,
            num_tokens=5,
            num_tokens_after_padding=8,
            query_start_loc_np=np.array([0, 2, 5, 5, 5], dtype=np.int32),
            query_start_loc=torch.tensor([0, 2, 5, 5, 5], dtype=torch.int32),
            num_scheduled_tokens=torch.tensor([2, 3, 0, 0], dtype=torch.int32),
            max_query_len=None,
            seq_lens=torch.tensor([2, 3, 0, 0], dtype=torch.int32),
            seq_lens_np=np.array([2, 3, 0, 0], dtype=np.int32),
            is_prefilling_np=np.array([True, True, False, False]),
            prefill_runs_as_decode_np=None,
            dcp_local_seq_lens=dcp_local_seq_lens,
            positions=torch.arange(8, dtype=torch.int32),
            attn_state=None,
        )
        metadata = model_state.prepare_attn(
            input_batch=input_batch,
            cudagraph_mode=cudagraph_mode,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            attn_groups=attn_groups,
            kv_cache_config=kv_cache_config,
            for_capture=for_capture,
        )

    assert set(metadata) == set(layer_names)
    assert len(calls) == 2
    for call in calls:
        common_metadata = call["common_attn_metadata"]
        assert common_metadata.num_actual_tokens == 5
        assert common_metadata.num_input_tokens == expected_input_tokens
        assert call["for_cudagraph_capture"] is for_capture
        assert call["num_actual_reqs"] == 2
        assert call["pcp_context"] is pcp_context
        if caller != "default":
            assert torch.equal(
                common_metadata.is_prefilling,
                torch.tensor([True, True, False, False]),
            )
        expected_dcp_local_seq_lens = dcp_local_seq_lens[:2] if caller == "default" else dcp_local_seq_lens
        torch.testing.assert_close(common_metadata.dcp_local_seq_lens, expected_dcp_local_seq_lens)
        torch.testing.assert_close(
            common_metadata.dcp_local_seq_lens_cpu, expected_dcp_local_seq_lens[: common_metadata.num_reqs]
        )
    cache_name = "common_ratio_to_sas_metadata"
    assert calls[0][cache_name] is calls[1][cache_name]
    assert calls[1][cache_name]["first_group"] is True
    if pcp_context is not None:
        assert [call["pcp_cache_group_idx"] for call in calls] == [0, 1]
        assert pcp_manager is not None
        pcp_manager.build_attention_context.assert_called_once_with(input_batch, block_tables, slot_mappings)
    else:
        assert all(call["pcp_cache_group_idx"] is None for call in calls)


def test_mrv2_allocates_and_reshapes_hidden_state_cache(monkeypatch):
    """Keep private buffers and match the lane's upstream cache-write layout."""
    from vllm.model_executor.models.extract_hidden_states import (
        CacheOnlyAttentionBackend,
    )

    layer_name = "draft.cache_only_layers.36"
    block_size = 16
    num_kv_heads = 3
    head_size = 8
    num_blocks = 4
    dtype = torch.bfloat16
    spec = HiddenStateCacheSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
    )
    page_bytes = spec.page_size_bytes
    tensor_size = num_blocks * page_bytes

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[_make_kv_cache_tensor(tensor_size, [layer_name], page_bytes)],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=[layer_name],
                kv_cache_spec=spec,
            )
        ],
    )

    monkeypatch.setattr(
        cache_storage,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={},
            kv_transfer_config=None,
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")),
            quant_config=None,
            cache_config=SimpleNamespace(cache_dtype="auto"),
        ),
    )
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: False)

    raw = cache_storage._allocate_kv_cache(kv_cache_config, shared_layers={}, device="cpu")
    raw_tensor = raw[layer_name]
    assert isinstance(raw_tensor, torch.Tensor)
    assert raw_tensor.numel() == tensor_size

    attn_groups = [
        AttentionGroup(
            backend=CacheOnlyAttentionBackend,
            layer_names=[layer_name],
            kv_cache_spec=spec,
            kv_cache_group_id=0,
        )
    ]
    reshaped = cache_storage._reshape_kv_cache_v2(
        attn_groups=attn_groups,
        kv_cache_raw_tensors=raw,
        cache_dtype="auto",
        kernel_block_sizes=[block_size],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )
    cache = reshaped[layer_name]
    assert isinstance(cache, torch.Tensor)
    assert cache.shape == (num_blocks, num_kv_heads, block_size, head_size)
    assert cache.dtype == dtype


class _PrefillStateBuilder:
    def __init__(self):
        self.extra_kwargs = None
        self.common_attn_metadata = None

    def build(self, common_prefix_len, common_attn_metadata, **kwargs):
        assert common_prefix_len == 0
        self.extra_kwargs = kwargs
        self.common_attn_metadata = common_attn_metadata
        return common_attn_metadata.is_prefilling


class _CaptureStateBuilder(_PrefillStateBuilder):
    def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
        self.extra_kwargs = kwargs
        self.common_attn_metadata = common_attn_metadata
        return common_attn_metadata.is_prefilling


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("full_graph", [False, True])
def test_v41_capture_keeps_compressed_indexer_branches(monkeypatch, capture, full_graph):
    monkeypatch.setattr(metadata_ops, "AscendDSAV41MetadataBuilder", _CaptureStateBuilder)
    builder = _CaptureStateBuilder()
    group = _metadata_test_group(["layer.0"], builder)
    metadata_ops.build_attn_metadata(
        attn_groups=[[group]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        max_query_len=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_seq_len=1,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),),
        slot_mappings=(torch.zeros(1, dtype=torch.int64),),
        kv_cache_config=_empty_kv_cache_config(),
        seq_lens_np=np.array([1], dtype=np.int32),
        positions=torch.tensor([0], dtype=torch.int64),
        for_cudagraph_capture=capture,
        full_graph_mode=full_graph,
    )
    assert builder.extra_kwargs is not None
    assert builder.extra_kwargs["full_graph_mode"] is (capture or full_graph)


def test_build_attn_metadata_reuses_explicit_slot_mapping_rows():
    from vllm_ascend.worker.v2.block_table import AscendBlockTables
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    tables = AscendBlockTables.__new__(AscendBlockTables)
    tables.slot_mappings = torch.arange(12, dtype=torch.int32).view(2, 6)
    tables._slot_mapping_views = None
    slot_view = tables._get_slot_mapping_view(4)
    other_view = tables._get_slot_mapping_view(6)

    model_state = AscendModelState.__new__(AscendModelState)
    expected_rows = model_state._get_slot_mapping_rows(slot_view)
    assert model_state._get_slot_mapping_rows(slot_view) is expected_rows
    other_rows = model_state._get_slot_mapping_rows(other_view)
    assert other_rows is not expected_rows
    tables.slot_mappings[0, 1] = 99
    torch.testing.assert_close(expected_rows[0], slot_view[0])

    builder_0 = _PrefillStateBuilder()
    builder_1 = _PrefillStateBuilder()
    metadata_ops.build_attn_metadata(
        attn_groups=[
            [_metadata_test_group(["layer.0"], builder_0)],
            [_metadata_test_group(["layer.1"], builder_1)],
        ],
        num_reqs=1,
        num_tokens=4,
        query_start_loc_gpu=torch.tensor([0, 4], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        max_query_len=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        max_seq_len=4,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),) * 2,
        slot_mappings=slot_view,
        slot_mapping_rows=expected_rows,
        kv_cache_config=_empty_kv_cache_config(2),
        seq_lens_np=np.array([4], dtype=np.int32),
        positions=torch.arange(4, dtype=torch.int64),
    )
    assert builder_0.common_attn_metadata is not None
    assert builder_1.common_attn_metadata is not None
    assert builder_0.common_attn_metadata.slot_mapping is expected_rows[0]
    assert builder_1.common_attn_metadata.slot_mapping is expected_rows[1]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("full_graph", [False, True])
def test_dsa_builder_receives_full_graph_mode(capture, full_graph):
    _, _, calls, attn_groups, kv_cache_config = _make_dsa_metadata_groups()
    metadata_ops.build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        max_query_len=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_seq_len=1,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),) * 2,
        slot_mappings=(torch.zeros(1, dtype=torch.int64),) * 2,
        kv_cache_config=kv_cache_config,
        for_cudagraph_capture=capture,
        full_graph_mode=full_graph,
    )
    assert len(calls) == 2
    for call in calls:
        assert call["full_graph_mode"] is (capture or full_graph)


@pytest.mark.parametrize("for_cudagraph_capture", [False, True])
def test_build_attn_metadata_propagates_prefill_and_pcp_context(for_cudagraph_capture):
    builder = _CaptureStateBuilder() if for_cudagraph_capture else _PrefillStateBuilder()
    attn_group = _metadata_test_group(["layer.0"], builder)
    kv_cache_config = _empty_kv_cache_config()
    is_prefilling = torch.tensor([True])
    pcp_context: SimpleNamespace = SimpleNamespace(for_attention_group=lambda _: pcp_context)

    metadata = metadata_ops.build_attn_metadata(
        attn_groups=[[attn_group]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        max_query_len=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_seq_len=1,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),),
        slot_mappings=(torch.zeros(1, dtype=torch.int64),),
        kv_cache_config=kv_cache_config,
        is_prefilling=is_prefilling,
        pcp_context=pcp_context,
        seq_lens_np=np.array([1], dtype=np.int32),
        positions=torch.tensor([0], dtype=torch.int64),
        for_cudagraph_capture=for_cudagraph_capture,
        draft_index=1,
    )

    assert metadata["layer.0"] is is_prefilling
    assert builder.extra_kwargs == {}
    assert builder.common_attn_metadata is not None
    assert builder.common_attn_metadata.pcp_context is pcp_context
    assert builder.common_attn_metadata.pcp_cache_group_idx == 0
    assert builder.common_attn_metadata.draft_index == 1


@pytest.mark.parametrize(
    ("packed", "mla_cache_layout"),
    [
        (False, None),
        (True, None),
        (False, "component_major"),
        (False, "token_interleaved"),
    ],
    ids=["sfa-bf16", "sfa-c8", "dense-mla-component-major", "dense-mla-token-interleaved"],
)
def test_main_entry_allocates_and_reshapes_kvpp_views(monkeypatch, packed, mla_cache_layout):
    from tests.ut.kvpp_utils import indexer_name, layer_name, make_attention_cache_case, make_cache_config
    from vllm_ascend.worker import kv_cache_placement

    dense_mla = mla_cache_layout is not None
    config, specs, layers = make_attention_cache_case(packed, mla_cache_layout=mla_cache_layout)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: layers)
    monkeypatch.setattr(
        cache_storage,
        "_allocate_kv_cache",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("KVPP must use unified allocator")),
    )
    plan = kv_cache_placement.create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs), kvpp_rank=1)
    worker_config = kv_cache_placement.apply_kvpp_kv_cache_plan(make_cache_config(specs), plan)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    config.compilation_config.static_forward_context = layers
    assert upstream_model_runner.get_kv_cache_layer_configs is upstream_attn_utils.get_kv_cache_layer_configs
    assert upstream_attn_utils.init_kv_cache.__globals__ is vars(upstream_attn_utils)
    assert upstream_model_runner.GPUModelRunner.initialize_kv_cache.__globals__ is vars(upstream_model_runner)
    assert upstream_model_runner.init_attn_backend is upstream_attn_utils.init_attn_backend
    assert upstream_attn_utils.bind_kv_caches.__globals__ is vars(upstream_attn_utils)
    assert upstream_attn_utils.bind_kv_cache_to_layers.__module__ == "vllm.v1.worker.utils"
    for layer in layers.values():
        layer.bind_kv_cache = cache_storage.AttentionLayerBase.bind_kv_cache.__get__(layer)
    caches = allocate_cache(worker_config, torch.device("cpu"), KVCacheLayout.LBNHC, [2], context=layers)
    expected_dims: dict[str, tuple[int, ...]]
    if mla_cache_layout == "token_interleaved":
        expected_dims = {
            layer_name(9): (12,),
            layer_name(10): (8,),
            layer_name(11): (12,),
        }
    else:
        expected_dims = {
            layer_name(9): (16,) if packed else (8, 4),
            layer_name(10): (24,) if packed else (4, 4),
            layer_name(11): (16,) if packed else (8, 4),
        }
        if not dense_mla:
            expected_dims[indexer_name(9)] = (4, 1)
    assert set(caches) == set(expected_dims)
    storages = {view.untyped_storage().data_ptr() for views in caches.values() for view in views}
    assert len(storages) == 1
    backing_base = min(view.data_ptr() for views in caches.values() for view in views)
    descriptor_offsets = {
        name: descriptor.offset
        for descriptor in worker_config.kv_cache_tensors
        for name in get_kv_cache_tensor_layers(descriptor)
    }
    for name, dims in expected_dims.items():
        views = caches[name]
        assert len(views) == len(dims)
        expected_offset = descriptor_offsets[name]
        for component, (view, dim) in enumerate(zip(views, dims, strict=True)):
            expected_dtype = torch.int8 if packed else torch.bfloat16
            if name == indexer_name(9):
                expected_dtype = torch.int8 if component == 0 else torch.float16
            assert view.dtype == expected_dtype
            assert view.shape == (3, 2, 1, dim)
            assert view.data_ptr() - backing_base == expected_offset
            expected_offset += view.nbytes
    # Target layers 9 and 11 are foreign on kvpp_rank=1 and alias scratch 0 and 1,
    # whereas layer 10 is persistent and isolated from both scratch buffers.
    assert caches[layer_name(9)][0].data_ptr() != caches[layer_name(10)][0].data_ptr()
    assert caches[layer_name(9)][0].data_ptr() != caches[layer_name(11)][0].data_ptr()
    caches[layer_name(10)][0].view(torch.int8).reshape(-1)[-1] = 23
    assert caches[layer_name(9)][0].view(torch.int8).reshape(-1)[-1].item() == 0
    assert caches[layer_name(11)][0].view(torch.int8).reshape(-1)[-1].item() == 0
    if not dense_mla:
        assert caches[indexer_name(9)][0].view(torch.int8).reshape(-1)[-1].item() == 0
    assert all(layers[name].kv_cache is cache for name, cache in caches.items())


def _make_mla_layer(*, fa_quant: bool = False, sparse_c8: bool = False):
    layer = cache_storage.MLAAttention.__new__(cache_storage.MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.kv_sharing_target_layer_name = None
    layer.attn_backend = AscendSFABackend if sparse_c8 else AscendMLABackend
    layer.num_heads = 64
    layer.head_size = 64
    layer.qk_rope_head_dim = 64
    layer.kv_lora_rank = 128
    layer.impl = SimpleNamespace(
        fa_quant_layer=fa_quant,
        enable_sparse_sfa_c8=sparse_c8,
        enable_sparse_sfa_turboquant=False,
        dtype=torch.bfloat16,
    )
    layer.non_causal_multi_token_decode = False
    spec = AscendMLAAttentionSpec(
        block_size=16,
        # The owner publishes the complete Ascend cache contract.
        num_query_heads=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        model_version=None,
        is_draft=False,
        non_causal_multi_token_decode=False,
        tokens_per_state=1,
        cache_sparse_sfa_c8=sparse_c8,
    )
    for name, getter in _mock_full_cache(spec).items():
        setattr(layer, name, getter)
    return layer


def test_kpool_sfa_c8_main_cache_spec(monkeypatch):
    layer_name = "language_model.model.layers.3.self_attn.attn"
    layer = _make_mla_layer(sparse_c8=True)
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 0
    source_spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=512, dtype=torch.bfloat16)
    _mock_mla_parent(monkeypatch, source_spec)
    layer.__class__ = AscendMLAAttention
    delattr(layer, "get_kv_cache_config")
    layer.attn_backend = AscendSFABackend
    layer.impl.kv_cache_dtype = "int8"
    layer.impl.c8_cache_dtype = torch.int8
    layer.impl.sfa_qsfa_packed_kv_head_dim = 528
    vllm_config = SimpleNamespace(
        additional_config={},
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="int8"),
        kv_transfer_config=None,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(index_topk=2048, index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=0),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
        quant_config=None,
    )
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: {layer_name: layer})
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda _cfg: False)
    monkeypatch.setattr(
        cache_storage,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
    )

    assert cache_storage.enable_sfa(vllm_config)
    spec = get_kv_cache_spec(vllm_config)[layer_name]
    assert isinstance(spec, AscendMLAAttentionSpec)
    assert spec.cache_sparse_sfa_c8
    assert spec.head_size == 528
    assert spec.dtype == torch.int8


def test_v2_sparse_offload_marks_main_mla_cache_host_resident(monkeypatch):
    layer_name = "model.layers.0.self_attn.attn"
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(kv_lora_rank=128, qk_rope_head_dim=64),
        ),
    )
    sparse_cfg = SimpleNamespace(enabled=True)
    layer = _make_mla_layer()
    source_spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=192, dtype=torch.bfloat16)
    _mock_mla_parent(monkeypatch, source_spec)
    layer.__class__ = AscendMLAAttention
    delattr(layer, "get_kv_cache_config")
    layer.attn_backend = AscendSFABackend
    layer.impl.store_kv_cache_on_host = True
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: {layer_name: layer})
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: True)
    monkeypatch.setattr(
        cache_storage, "get_ascend_config", lambda: SimpleNamespace(sparse_kv_offload_config=sparse_cfg)
    )

    assert get_kv_cache_spec(vllm_config)[layer_name].store_on_host
    layer.impl.store_kv_cache_on_host = False
    assert not get_kv_cache_spec(vllm_config)[layer_name].store_on_host


@pytest.mark.parametrize("hybrid_backing", [False, True])
@pytest.mark.parametrize(
    "dtype,scale_dim,scale_dtype,dcp_size",
    [
        (torch.int8, 1, torch.float16, 1),
        (torch.bfloat16, 0, torch.float16, 1),
        (torch.float8_e4m3fn, 1, torch.float32, 1),
        (torch.float8_e4m3fn, 1, torch.float32, 8),
    ],
)
@pytest.mark.parametrize("kernel_parts", [1, 2])
def test_sfa_indexer_allocates_and_reshapes_scale_views(
    monkeypatch, hybrid_backing, dtype, scale_dim, scale_dtype, dcp_size, kernel_parts
):
    layer_name = "model.layers.0.self_attn.indexer.k_cache"
    spec = AscendSFAIndexerCacheSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=4,
        dtype=dtype,
        scale_dim=scale_dim,
        scale_dtype=scale_dtype,
        sfa_dcp_replicated_indexer_size=dcp_size,
    )
    num_blocks = 2
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * spec.page_size_bytes,
                [layer_name],
                spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)],
    )
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: False)

    raw = cache_storage._allocate_kv_cache(kv_cache_config, shared_layers={}, device=torch.device("cpu"))
    raw_parts = raw[layer_name]
    raw_k = raw_parts[0]
    raw_scale = raw_parts[1] if scale_dim else None
    assert raw_k.dtype == torch.int8
    if raw_scale is not None:
        assert raw_scale.dtype == torch.int8
    if hybrid_backing:
        raw[layer_name] = torch.cat(raw_parts)

    backend = SimpleNamespace(
        get_kv_cache_shape=lambda num_blocks_, block_size, num_kv_heads, head_size: (
            num_blocks_,
            block_size,
            num_kv_heads,
            head_size,
        )
    )
    caches = cache_storage._reshape_kv_cache_v2(
        attn_groups=[
            SimpleNamespace(
                kernel_block_size=None,
                kv_cache_group_id=0,
                kv_cache_spec=spec,
                layer_names=[layer_name, "alias"],
                backend=backend,
            ),
            SimpleNamespace(
                kernel_block_size=None, kv_cache_group_id=9, kv_cache_spec=spec, layer_names=[], backend=backend
            ),
        ],
        kv_cache_raw_tensors=raw,
        cache_dtype="auto",
        kernel_block_sizes=[spec.block_size // kernel_parts],
        shared_kv_cache_layers={"alias": layer_name},
        kv_cache_config=kv_cache_config,
    )
    parts = caches[layer_name]
    indexer_k = parts[0]
    assert indexer_k.shape == (
        num_blocks * kernel_parts * dcp_size,
        spec.block_size // kernel_parts,
        spec.num_kv_heads,
        spec.head_size,
    )
    assert indexer_k.dtype == dtype
    assert len(parts) == (2 if scale_dim else 1)
    if scale_dim:
        indexer_scale = parts[1]
        assert indexer_scale.shape == (
            num_blocks * kernel_parts * dcp_size,
            spec.block_size // kernel_parts,
            spec.num_kv_heads,
            spec.scale_dim,
        )
    assert "alias" not in caches
    owner, alias = SimpleNamespace(), SimpleNamespace()
    context = {layer_name: owner, "alias": alias}
    runtime = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))
    monkeypatch.setattr(upstream_attn_utils, "get_shared_kv_cache_layers", lambda _: {"alias": layer_name})
    for layer in context.values():
        layer.bind_kv_cache = cache_storage.AttentionLayerBase.bind_kv_cache.__get__(layer)
    upstream_attn_utils.bind_kv_caches(caches, context, kv_cache_config, runtime)
    assert alias.kv_cache is owner.kv_cache is caches["alias"] is caches[layer_name]
    if hybrid_backing:
        assert indexer_k.data_ptr() == raw[layer_name].data_ptr()
        if scale_dim:
            key_page_bytes = raw_k.numel() // (num_blocks * kernel_parts * dcp_size)
            assert parts[1].data_ptr() == raw[layer_name].data_ptr() + key_page_bytes
            assert parts[1].dtype == scale_dtype
            row_bytes = spec.page_size_bytes // (spec.block_size * dcp_size)
            main = raw[layer_name].view(num_blocks, spec.block_size * dcp_size, 1, row_bytes)
            main_spec = AscendMLAAttentionSpec(
                block_size=spec.block_size * dcp_size, num_kv_heads=1, head_size=row_bytes, dtype=torch.int8
            )
            zeroer = AscendV2KVBlockZeroer(
                torch.device("cpu"),
                attn_groups_iter=[
                    AttentionGroup(backend, [layer_name], spec, 0),
                    AttentionGroup(backend, ["main"], main_spec, 1),
                ],
                kernel_block_sizes=[spec.block_size // kernel_parts, main_spec.block_size],
                static_forward_context={
                    layer_name: SimpleNamespace(kv_cache=parts),
                    "main": SimpleNamespace(kv_cache=(main,)),
                },
                num_blocks=num_blocks,
            )
            # Use the real zeroer's address table and verify that recycling
            # scheduler block 1 never clears the neighboring live block 0.
            backing = raw[layer_name]
            backing.fill_(23)
            for component in zeroer._zeroers:
                addresses, strides, spans, *_ = component._meta
                for address, stride, span in zip(addresses.tolist(), strides.tolist(), spans.tolist()):
                    offset = address - backing.data_ptr() + stride * 4
                    backing[offset : offset + span * 4].zero_()
            assert torch.all(backing[: spec.page_size_bytes] == 23)
            assert torch.all(backing[spec.page_size_bytes :] == 0)


def test_indexer_scale_alignment_preserves_logical_page_size(monkeypatch):
    spec = AscendSFAIndexerCacheSpec(
        block_size=1, num_kv_heads=1, head_size=5, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[_make_kv_cache_tensor(spec.page_size_bytes, ["indexer"], spec.page_size_bytes)],
        kv_cache_groups=[KVCacheGroupSpec(["indexer"], spec)],
    )
    runtime = SimpleNamespace(kv_transfer_config=None, model_config=SimpleNamespace(hf_config=SimpleNamespace()))
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime)
    raw = cache_storage._allocate_kv_cache(config, {}, torch.device("cpu"))["indexer"]
    key, scale = spec.split(raw, 1)
    assert key.nbytes + scale.nbytes == spec.page_size_bytes == 9
    assert scale.data_ptr() - key.data_ptr() == 8
    assert scale.data_ptr() % scale.element_size() == 0
    scale.fill_(1)
    assert not key.any()


def test_sfa_indexer_li_c4_allocates_and_reshapes_scale_views(monkeypatch):
    layer_name = "model.layers.0.self_attn.indexer.k_cache"
    index_head_dim = 128
    spec = AscendSFAIndexerCacheSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=index_head_dim // 2,
        dtype=torch.uint8,
        scale_dim=index_head_dim // 64 * 2,
        scale_dtype=torch.float8_e8m0fnu,
        cache_sparse_li_c4=True,
        cache_sparse_li_c8=False,
        sfa_dcp_replicated_indexer_size=1,
    )
    num_blocks = 2
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            _make_kv_cache_tensor(
                num_blocks * spec.page_size_bytes,
                [layer_name],
                spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)],
    )
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: False)

    raw = cache_storage._allocate_kv_cache(kv_cache_config, shared_layers={}, device=torch.device("cpu"))
    raw_k, raw_scale = raw[layer_name]
    assert raw_k.dtype == torch.int8
    assert raw_scale.dtype == torch.int8

    backend = SimpleNamespace(
        get_kv_cache_shape=lambda num_blocks_, block_size, num_kv_heads, head_size: (
            num_blocks_,
            block_size,
            num_kv_heads,
            head_size,
        )
    )
    caches = cache_storage._reshape_kv_cache_v2(
        attn_groups=[
            SimpleNamespace(
                kernel_block_size=None,
                kv_cache_group_id=0,
                kv_cache_spec=spec,
                layer_names=[layer_name],
                backend=backend,
            ),
        ],
        kv_cache_raw_tensors=raw,
        cache_dtype="auto",
        kernel_block_sizes=[spec.block_size],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )
    indexer_k, indexer_scale = caches[layer_name]
    # indexer k: (num_blocks, block_size, 1, head_size)
    assert indexer_k.shape == (num_blocks, spec.block_size, 1, index_head_dim // 2)
    assert indexer_k.dtype == torch.uint8
    assert indexer_scale.shape == (num_blocks, spec.block_size, 1, 2, 2)
    assert indexer_scale.dtype == torch.float8_e8m0fnu


def test_attn_state_mla_spec_and_metadata_wrappers(monkeypatch):
    pooling_encoder = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="pooling"),
    )
    pooling_other = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="pooling"),
    )
    # Encoder-only models (BERT/BGE) build no KV cache groups at all.
    empty_kv_cache_config = _empty_kv_cache_config(0)
    other_kv_cache_config = _empty_kv_cache_config(1)
    mtp = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate"),
        speculative_config=SimpleNamespace(method="mtp"),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    no_spec = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate"),
        speculative_config=None,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    eagle = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate"),
        speculative_config=SimpleNamespace(method="eagle"),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
    )
    chunked = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate"),
        speculative_config=None,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
    )
    seq = np.array([4, 4], dtype=np.int32)
    ones = np.array([1, 1], dtype=np.int32)
    scheduled = np.array([2, 2], dtype=np.int32)
    state = metadata_ops.AscendAttentionState
    assert (
        metadata_ops.build_attn_state(
            pooling_encoder,
            seq,
            2,
            seq,
            seq,
            kv_cache_config=empty_kv_cache_config,
        )
        is state.PrefillNoCache
    )
    assert (
        metadata_ops.build_attn_state(
            pooling_other,
            seq,
            2,
            seq,
            seq,
            kv_cache_config=other_kv_cache_config,
        )
        is state.PrefillCacheHit
    )
    assert metadata_ops.build_attn_state(no_spec, seq, 2, seq, seq) is state.PrefillNoCache
    assert metadata_ops.build_attn_state(mtp, seq, 2, ones, ones) is state.DecodeOnly
    assert metadata_ops.build_attn_state(no_spec, seq, 2, ones, ones) is state.DecodeOnly
    assert metadata_ops.build_attn_state(mtp, seq, 2, scheduled, ones) is state.ChunkedPrefill
    assert metadata_ops.build_attn_state(eagle, seq, 2, scheduled, ones) is state.ChunkedPrefill
    assert metadata_ops.build_attn_state(chunked, seq, 2, scheduled, scheduled) is state.ChunkedPrefill
    assert metadata_ops.build_attn_state(no_spec, seq, 2, scheduled, scheduled) is state.PrefillCacheHit

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
        attention_config=AttentionConfig(indexer_kv_dtype="int8"),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(kv_lora_rank=128, qk_rope_head_dim=64),
        ),
    )
    layers = {
        "shared": SimpleNamespace(kv_sharing_target_layer_name="fa"),
        "dropped": SimpleNamespace(kv_sharing_target_layer_name=None, **_mock_full_cache(None)),
        "fa": _make_mla_layer(fa_quant=True),
        "sfa": _make_mla_layer(sparse_c8=True),
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: layers)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: True)
    monkeypatch.setattr(
        cache_storage,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
    )
    specs = get_kv_cache_spec(vllm_config)
    assert set(specs) == {"fa", "sfa"}
    assert specs["fa"].head_size == 128
    assert specs["fa"].num_heads == 1
    assert specs["sfa"].num_heads == 1
    assert specs["fa"].num_query_heads == 64
    assert specs["sfa"].num_query_heads == 64
    assert specs["sfa"].cache_sparse_sfa_c8 is True

    mla_spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    assert cache_storage._get_attention_kv_cache_dims("sfa", mla_spec) == (128, 64)
    layers["sfa"] = object()
    with pytest.raises(TypeError):
        cache_storage._get_attention_kv_cache_dims("sfa", mla_spec)

    builder = _PrefillStateBuilder()
    metadata_ops.build_attn_metadata(
        attn_groups=[[_metadata_test_group(["layer.0"], builder)]],
        num_reqs=1,
        num_tokens=2,
        query_start_loc_gpu=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        max_query_len=2,
        seq_lens=torch.tensor([2], dtype=torch.int32),
        max_seq_len=4,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),),
        slot_mappings=(torch.zeros(1, dtype=torch.int64),),
        kv_cache_config=_empty_kv_cache_config(),
    )

    monkeypatch.setattr(
        cache_storage,
        "get_current_vllm_config",
        lambda: SimpleNamespace(kv_transfer_config=object()),
    )
    aligned = cache_storage._allocate_int8_cache_tensor(8, 64, torch.device("cpu"))
    assert aligned.numel() == 8

    with pytest.raises(ValueError, match="requires KVCacheConfig"):
        cache_storage._reshape_kv_cache_v2([], {}, "auto", [], {}, None)

    def stub(**kwargs):
        return kwargs

    module = SimpleNamespace(build_attn_metadata=stub)
    monkeypatch.setattr(metadata_ops, "_BUILD_ATTN_METADATA_MODULE", module)
    with metadata_ops.build_attn_metadata_wrapper():
        assert module.build_attn_metadata is metadata_ops.build_attn_metadata
    with metadata_ops.build_attn_metadata_factory(torch.arange(4), 2, True):
        forwarded = module.build_attn_metadata()
    assert forwarded["positions"].tolist() == [0, 1]
    assert forwarded["is_prefilling"] is True
    assert module.build_attn_metadata is stub


def test_mrv2_binds_v41_cache_views_directly():
    from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer

    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    v41_layer = DeepseekV41CacheLayer(vllm_config, "model.layers.0.self_attn.attn", object())
    v41_indexer = DeepseekV41CacheLayer(vllm_config, "model.layers.2.self_attn.indexer.k_cache", object())
    other_layer = SimpleNamespace(kv_cache=None)
    other_layer.bind_kv_cache = lambda cache: setattr(other_layer, "kv_cache", cache)
    kv_caches = {
        "model.layers.0.self_attn.attn": torch.zeros(4, 2),
        # Non-V4.1 Ascend allocation: a (k, v) tuple.
        "model.layers.1.self_attn.attn": (torch.zeros(2, 2), torch.zeros(2, 2)),
        # The indexer binds its two components as a (kv, scale) tuple.
        "model.layers.2.self_attn.indexer.k_cache": (torch.zeros(2, 2), torch.zeros(2, 1)),
    }
    forward_context = {
        "model.layers.0.self_attn.attn": v41_layer,
        "model.layers.1.self_attn.attn": other_layer,
        "model.layers.2.self_attn.indexer.k_cache": v41_indexer,
    }

    upstream_attn_utils.bind_kv_cache_to_layers(kv_caches, forward_context)

    assert v41_layer.kv_cache is kv_caches["model.layers.0.self_attn.attn"]
    assert other_layer.kv_cache is kv_caches["model.layers.1.self_attn.attn"]
    assert v41_indexer.kv_cache is kv_caches["model.layers.2.self_attn.indexer.k_cache"]


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_tq_groups_without_a_dsa_builder_skip_the_formatted_mapping(for_capture, dtype):
    # Regression: TurboQuant also backs the packed SFA main cache, which has no
    # DSA metadata builder. The DSA-only slot formatting has to be skipped rather
    # than raised on -- and only the is_dsa_builder branch reads a formatted
    # mapping, so nothing on the SFA path loses one.
    layer_names, specs, _, _, kv_cache_config = _make_dsa_metadata_groups()
    for group in kv_cache_config.kv_cache_groups:
        group.kv_cache_spec = replace(group.kv_cache_spec, cache_dtype_str="turboquant_4bit_nc")
    builders = [MagicMock(tq_group_block_sizes=None) for _ in layer_names]
    attn_groups = [
        [
            AttentionGroup(
                backend=AscendDSAC4Backend if _spec_compress_ratio(spec) == 4 else AscendDSAC128Backend,
                layer_names=[layer_name],
                kv_cache_spec=spec,
                kv_cache_group_id=group_id,
                metadata_builders=[builder],
            )
        ]
        for group_id, (layer_name, spec, builder) in enumerate(zip(layer_names, specs, builders))
    ]

    metadata_ops.build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=1,
        num_tokens=3,
        query_start_loc_gpu=torch.tensor([0, 3], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 3], dtype=torch.int32),
        max_query_len=3,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        max_seq_len=3,
        block_tables=tuple(torch.zeros((1, 1), dtype=torch.int32) for _ in specs),
        slot_mappings=torch.tensor([[0, 65, -1, 111], [1, 130, -2, 222]], dtype=dtype),
        kv_cache_config=kv_cache_config,
        for_cudagraph_capture=for_capture,
    )

    for builder in builders:
        build_call = builder.build_for_cudagraph_capture if for_capture else builder.build
        assert "formatted_slot_mapping" not in build_call.call_args.kwargs
        # A group without a DSA builder keeps its lazy geometry untouched.
        assert builder.tq_group_block_sizes is None


def _c8_mxfp_vllm_config(cache_dtype: str = "mxfp8", *, model_type: str = "unlisted") -> SimpleNamespace:
    return SimpleNamespace(
        kv_transfer_config=None,
        cache_config=SimpleNamespace(cache_dtype=cache_dtype, kv_cache_layout=None),
        attention_config=AttentionConfig(indexer_kv_dtype="auto"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
        quant_config=None,
    )


def _plain_full_attention_spec(head_size_v: int = 64) -> AttentionSpec:
    spec_type = AttentionSpec
    return spec_type(
        block_size=512,
        num_kv_heads=2,
        head_size=64,
        head_size_v=head_size_v,
        dtype=torch.bfloat16,
    )


def _packed_c8_layout(head_size_v: int = 64):
    return AscendC8MXFPAttentionBackend.customize_spec(_plain_full_attention_spec(head_size_v))


def _run_get_kv_cache_spec(monkeypatch, vllm_config, spec, backend=AscendAttentionBackend) -> dict:
    attn_module = SimpleNamespace(
        is_draft_layer=False,
        get_attn_backend=lambda: backend,
        **_mock_full_cache(spec),
    )
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda _cfg, _type: {"attn": attn_module})
    return get_kv_cache_spec(vllm_config)


@pytest.mark.parametrize("head_size_v", [64, 128])
def test_get_kv_cache_spec_uses_c8_mxfp_backend(monkeypatch, head_size_v):
    spec = _run_get_kv_cache_spec(
        monkeypatch, _c8_mxfp_vllm_config(), _plain_full_attention_spec(head_size_v), AscendC8MXFPAttentionBackend
    )["attn"]

    assert spec.dtype == torch.float8_e4m3fn
    assert isinstance(spec, AscendMXFP8CacheSpec)
    # Scales are budgeted through state_content_bytes: K + V + E8M0 groups.
    assert spec.state_content_bytes == 64 + head_size_v + (64 + head_size_v) // 32
    assert spec.page_size_bytes == 2 * 512 * spec.state_content_bytes
    assert spec.block_size == 512


def test_mxfp_core_customization_preserves_draft_and_window():
    original = _plain_full_attention_spec()
    backend = AscendC8MXFPAttentionBackend
    full = customize_layer_config(backend, FullAttentionManager.layer_config(original), "full")
    assert isinstance(full.spec, AscendMXFP8CacheSpec)
    assert backend.customize_spec(full.spec) == full.spec
    sliding = customize_layer_config(backend, SlidingWindowManager.layer_config(original, sliding_window=2048), "slide")
    configs = {"full": full, "draft": replace(full, is_draft=True), "slide": sliding}
    config = _c8_mxfp_vllm_config()
    config.compilation_config = SimpleNamespace(static_forward_context=dict.fromkeys(configs, object()))
    planned = cache_storage.adapt_kv_cache_layer_configs(config, configs)
    assert planned["full"] is full
    assert planned["draft"].spec.is_draft
    assert isinstance(planned["slide"].spec, SlidingWindowSpec)
    assert planned["slide"].spec.sliding_window == 2048
    assert planned["slide"].spec.page_size_bytes == full.spec.page_size_bytes


@pytest.mark.parametrize("block_size", [1, 1024])
def test_get_kv_cache_spec_budgets_qfa_int8_descale(monkeypatch, block_size):
    original = replace(
        _plain_full_attention_spec(), block_size=block_size, dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM
    )
    config = _c8_mxfp_vllm_config("int8")
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    spec = _run_get_kv_cache_spec(monkeypatch, config, original)["attn"]
    assert spec.dtype == torch.int8
    assert isinstance(spec, AscendQFAInt8CacheSpec)
    assert spec.state_content_bytes == 2 * original.head_size + 4
    assert spec.page_size_bytes == original.num_kv_heads * block_size * spec.state_content_bytes


def test_qfa_int8_only_packs_plain_full_attention(monkeypatch):
    config = _c8_mxfp_vllm_config("int8")
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    spec = replace(_plain_full_attention_spec(), dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM)
    # Both managers initially expose the same AttentionSpec to the backend.
    layer_configs = {
        "full": FullAttentionManager.layer_config(spec),
        "sliding": SlidingWindowManager.layer_config(spec, sliding_window=2048),
        "hidden": FullAttentionManager.layer_config(
            HiddenStateCacheSpec(block_size=512, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
        ),
    }
    layers = {
        name: SimpleNamespace(
            is_draft_layer=False,
            get_attn_backend=lambda: AscendAttentionBackend,
            get_kv_cache_config=lambda _, cfg=cfg: cfg,
        )
        for name, cfg in layer_configs.items()
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    with set_current_vllm_config(config):
        assert AscendAttentionBackend.customize_spec(spec) == spec
    planned = get_kv_cache_layer_configs(config)
    assert isinstance(planned["full"].spec, AscendQFAInt8CacheSpec)
    assert planned["full"].spec.state_content_bytes == 2 * spec.head_size + 4
    assert isinstance(planned["sliding"].spec, SlidingWindowSpec)
    assert planned["sliding"].spec.state_content_bytes is None
    assert planned["sliding"].spec.page_size_bytes == spec.page_size_bytes
    assert planned["hidden"].spec.dtype == torch.bfloat16
    assert planned["hidden"].spec.state_content_bytes is None


@pytest.mark.parametrize(
    "model_type,layout,draft_dtype",
    [
        ("qwen3_5_text", KVCacheLayout.LBNHC, torch.bfloat16),
        ("qwen3_5_moe_text", KVCacheLayout.LBHNC, torch.float16),
    ],
)
def test_qfa_int8_preserves_dense_draft_cache(monkeypatch, model_type, layout, draft_dtype):
    config = _c8_mxfp_vllm_config("int8", model_type=model_type)
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    config.model_config.use_mla = False
    config.additional_config = {}
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    config.cache_config.prefix_cache_retention_interval = None
    config.cache_config.kv_cache_layout = layout.name

    draft = replace(_plain_full_attention_spec(), dtype=draft_dtype)
    target = replace(draft, dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM)
    layers = {
        name: SimpleNamespace(
            is_draft_layer=name == "draft",
            get_attn_backend=lambda: AscendAttentionBackend,
            **_mock_full_cache(spec),
        )
        for name, spec in (("target", target), ("draft", draft))
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    # The packed target and dense draft can share Core storage on all three models.
    monkeypatch.setattr(
        cache_storage, "allocate_split_kv_cache", MagicMock(side_effect=AssertionError("expected Core allocation"))
    )
    monkeypatch.setattr(cache_storage, "requires_contiguous_pa_kv_cache", lambda *_: True)
    with set_current_vllm_config(config):
        planned = get_kv_cache_layer_configs(config)
        assert isinstance(planned["target"].spec, AscendQFAInt8CacheSpec)
        assert type(planned["draft"].spec) is FullAttentionSpec
        assert planned["draft"].spec.dtype == draft_dtype
        assert planned["draft"].spec.state_content_bytes is None
        assert planned["draft"].spec.page_size_bytes == draft.page_size_bytes
        groups = get_kv_cache_groups(config, planned)
        assert len(groups) == 1
        cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=2)
        caches = allocate_cache(cache_config, torch.device("cpu"), layout, [128])

    key, descale, value = caches["target"]
    assert (key.dtype, descale.dtype, value.dtype) == (torch.int8, torch.float32, torch.int8)
    draft_k, draft_v = caches["draft"]
    assert draft_k.dtype == draft_v.dtype == draft_dtype
    assert draft_k.numel() == draft_v.numel() == 2 * draft.block_size * draft.num_kv_heads * draft.head_size
    assert draft_k.untyped_storage().data_ptr() == draft_v.untyped_storage().data_ptr()
    assert draft_k.untyped_storage().data_ptr() == key.untyped_storage().data_ptr()
    assert draft_k.storage_offset() > 0
    draft_k.fill_(1)
    draft_v.fill_(2)
    assert torch.all(draft_k == 1) and torch.all(draft_v == 2)
    assert all(torch.count_nonzero(tensor) == 0 for tensor in (key, descale, value))


@pytest.mark.parametrize("mxfp", [False, True])
def test_quantized_backend_binds_padded_core_pages(mxfp):
    backing = torch.zeros(3, 64 * 132 + 32, dtype=torch.int8)
    page = backing[:, 16:-16].view(3, 1, 64, 132)
    if mxfp:
        views = AscendC8MXFPAttentionBackend.packet_views(page.view(torch.float8_e4m3fn), 64, 64)
        offsets = [0, 4096, 4224, 8320]
    else:
        impl = SimpleNamespace(head_size=64)
        views = AscendQFA3Int8Impl._packet_views(impl, page)
        assert AscendQFA3Int8Impl._packet_views(impl, page) is views
        offsets = [0, 4096, 4352]
    assert [v.data_ptr() - page.data_ptr() for v in views] == offsets
    for view in views:
        view[1].view(torch.int8).fill_(7)
    assert page[1].eq(7).all()
    assert not backing[0].any() and not backing[2].any()
    assert not backing[1, :16].any() and not backing[1, -16:].any()


def test_qfa_int8_runtime_views_without_current_config(monkeypatch):
    config = _c8_mxfp_vllm_config("int8")
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    original = replace(_plain_full_attention_spec(), dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM)
    spec = _run_get_kv_cache_spec(monkeypatch, config, original)["attn"]
    cache_config, backing, groups, _ = _build_runtime_view_fixture([("attn", spec, AscendAttentionBackend)])

    monkeypatch.setattr(attention_v1, "get_current_vllm_config_or_none", lambda: None)
    key, descale, value = create_kv_cache_runtime_views(
        cache_config, backing, groups, [128], {}, layout=KVCacheLayout.LBNHC
    )["attn"]
    assert key.shape == value.shape == (8, 2, 2, 128, 32)
    assert descale.shape == (8, 2, 128, 1)
    assert (key.dtype, descale.dtype, value.dtype) == (torch.int8, torch.float32, torch.int8)


def test_qfa_int8_rejects_incompatible_packet_geometry(monkeypatch):
    config = _c8_mxfp_vllm_config("int8")
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    original = replace(_plain_full_attention_spec(), dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM)
    spec = _run_get_kv_cache_spec(monkeypatch, config, original)["attn"]
    with pytest.raises(ValueError, match="equal K and V head sizes"):
        AscendAttentionBackend.get_runtime_shapes_and_dtypes(replace(spec, head_size_v=128), 2)
    with pytest.raises(ValueError, match="must divide"):
        AscendAttentionBackend.get_runtime_shapes_and_dtypes(spec, 2, kernel_block_size=192)


@pytest.mark.parametrize("cache_dtype", ["auto", "mxfp8", "int8"])
def test_get_kv_cache_spec_keeps_plain_spec_for_plain_backend(monkeypatch, cache_dtype):
    config = _c8_mxfp_vllm_config(cache_dtype)
    original = _plain_full_attention_spec()
    if cache_dtype == "int8":
        config.quant_config = SimpleNamespace(enable_c8_quant=True)
        original = replace(original, dtype=torch.int8)
    spec = _run_get_kv_cache_spec(monkeypatch, config, original)["attn"]

    assert type(spec) is FullAttentionSpec
    assert spec.dtype == original.dtype
    assert spec.state_content_bytes is None
    with set_current_vllm_config(config):
        shapes, dtypes = AscendAttentionBackend.get_runtime_shapes_and_dtypes(spec, 2)
    assert shapes == ((2, 512, 2, 64),) * 2
    assert dtypes == (original.dtype,) * 2


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe_text"])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
@pytest.mark.parametrize(
    "cache_dtype,backend,kernel_size,v_dim",
    [
        ("auto", AscendAttentionBackend, 128, 128),
        ("mxfp8", AscendC8MXFPAttentionBackend, 512, 128),
        ("int8", AscendAttentionBackend, 128, 256),
    ],
)
def test_main_allocator_builds_qwen_gqa_and_gdn_views(
    monkeypatch, model_type, layout, cache_dtype, backend, kernel_size, v_dim
):
    config = _c8_mxfp_vllm_config(cache_dtype, model_type=model_type)
    config.additional_config = {}
    if cache_dtype == "int8":
        config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    num_blocks, manager_size = 2, 1024
    original = AttentionSpec(
        block_size=manager_size,
        num_kv_heads=2,
        head_size=256,
        head_size_v=v_dim,
        dtype=torch.int8 if cache_dtype == "int8" else torch.bfloat16,
        kv_quant_mode=KVQuantMode.CUSTOM if cache_dtype != "auto" else KVQuantMode.NONE,
    )
    gqa_spec = _run_get_kv_cache_spec(monkeypatch, config, original, backend)["attn"]
    page_bytes = gqa_spec.page_size_bytes + 256
    gqa_spec = replace(gqa_spec, page_size_padded=page_bytes)
    gdn_spec = MambaSpec(
        block_size=manager_size,
        shapes=((3, 32), (4, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page_bytes,
    )
    offset = 256
    gdn_offset = offset + num_blocks * page_bytes
    descriptor = KVCacheTensor(
        size=gdn_offset + num_blocks * page_bytes,
        layers=["gqa"],
        offset=offset,
        layer_stride=0,
        block_stride=page_bytes,
    )
    groups = [
        KVCacheGroup({"gqa": gqa_spec}, FullAttentionManager.config(), manager_size, dcp_sharded=gqa_spec.dcp_sharded),
        KVCacheGroup({"gdn": gdn_spec}, MambaManager.config(), manager_size),
    ]
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[descriptor, replace(descriptor, layers=["gdn"], offset=gdn_offset)],
        kv_cache_groups=groups,
    )
    layers = {
        "gqa": SimpleNamespace(get_attn_backend=lambda: backend),
        "gdn": SimpleNamespace(get_attn_backend=lambda: AscendGDNAttentionBackend),
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args: layers)
    fallback = MagicMock(side_effect=AssertionError("Expected unified allocation"))
    monkeypatch.setattr(cache_storage, "_allocate_kv_cache", fallback)

    with set_current_vllm_config(config):
        caches = allocate_cache(cache_config, torch.device("cpu"), layout, [kernel_size, manager_size])

    fallback.assert_not_called()
    conv, ssm = caches["gdn"]
    assert (conv.shape, ssm.shape) == ((num_blocks, 3, 32), (num_blocks, 4, 8, 8))
    assert (conv.dtype, ssm.dtype) == gdn_spec.dtypes
    assert conv.stride(0) * conv.element_size() == ssm.stride(0) * ssm.element_size() == page_bytes
    assert conv.storage_offset() * conv.element_size() == gdn_offset
    assert ssm.storage_offset() * ssm.element_size() == gdn_offset + 3 * 32 * 2
    gqa = caches["gqa"]
    assert gqa[0].untyped_storage().data_ptr() == conv.untyped_storage().data_ptr()
    ratio = manager_size // kernel_size
    if cache_dtype == "int8":
        key, descale, value = gqa
        assert key.shape == value.shape == (num_blocks * ratio, 2, 8, kernel_size, 32)
        assert descale.shape == (num_blocks * ratio, 2, kernel_size, 1)
        assert (key.dtype, descale.dtype, value.dtype) == (torch.int8, torch.float32, torch.int8)
        # Each padded PA_NZ slot stores K, FP32 K_descale, then V.
        assert [view.storage_offset() * view.element_size() - offset for view in gqa] == [0, 65536, 66560]
        assert [view.stride(0) * view.element_size() for view in gqa] == [132128] * 3
    elif cache_dtype == "mxfp8":
        raw = torch.empty(num_blocks * page_bytes, dtype=torch.int8)
        if cache_dtype == "int8":
            expected = qfa_int8_paged_cache_views(
                raw, num_blocks * ratio, 2, 256, kernel_size, page_stride_bytes=page_bytes // ratio
            )
            key, descale, value = gqa
            assert key.shape == value.shape == (num_blocks * ratio, 2, 8, kernel_size, 32)
            assert descale.shape == (num_blocks * ratio, 2, kernel_size, 1)
            # Check raw byte addresses independently of the legacy binder.
            assert [view.storage_offset() * view.element_size() - offset for view in gqa] == [0, 65536, 66560]
            assert [view.stride(0) * view.element_size() for view in gqa] == [132128] * 3
        else:
            expected = mxfp_cache_views_for_spec(raw, gqa_spec, kernel_size)
            # Independent of the legacy binder: K, K_scale, V, V_scale in each PA_NZ packet.
            assert [view.dtype for view in gqa] == [torch.float8_e4m3fn, torch.uint8, torch.float8_e4m3fn, torch.uint8]
            assert [view.storage_offset() * view.element_size() - offset for view in gqa] == [0, 262144, 270336, 401408]
            assert [view.stride(0) * view.element_size() for view in gqa] == [405632] * 4
        # Independent storage and Core-backed pages must use the same packet offsets.
        separate = gqa_spec.split(raw, kernel_size)
        for view, part, reference in zip(gqa, separate, expected, strict=True):
            assert (part.shape, part.dtype, part.stride(), part.data_ptr()) == (
                reference.shape,
                reference.dtype,
                reference.stride(),
                reference.data_ptr(),
            )
            assert (view.shape, view.dtype, view.stride()) == (reference.shape, reference.dtype, reference.stride())
            assert (view.storage_offset() - reference.storage_offset()) * view.element_size() == offset
    else:
        prefix = (num_blocks * ratio, kernel_size, 2)
        if layout is KVCacheLayout.LBHNC:
            prefix = (num_blocks * ratio, 2, kernel_size)
        key, value = gqa
        assert (key.shape, value.shape) == ((*prefix, 256), (*prefix, 128))
        assert key.dtype == value.dtype == torch.bfloat16
        assert key.storage_offset() * key.element_size() == offset
        assert value.data_ptr() == key.data_ptr() + key[0].nbytes
        assert key.stride(0) == value.stride(0)
        assert key.stride(0) * key.element_size() == page_bytes // ratio


@pytest.mark.parametrize(
    "model_type,pcp_size,dcp_size,use_fa3",
    [
        ("unknown_dense", 1, 2, False),
        ("unknown_dense", 1, 1, True),
        ("qwen3_5_text", 1, 1, False),
        ("qwen3_5_text", 2, 1, False),
        ("qwen3_5_text", 1, 2, False),
        ("qwen3_5_text", 1, 1, True),
        ("qwen3_5_moe_text", 1, 1, True),
    ],
)
def test_colocated_dense_uses_core(monkeypatch, model_type, pcp_size, dcp_size, use_fa3):
    backend = AscendAttentionBackend
    if use_fa3:
        # Only the optional NPU operator is unavailable on CPU.
        with patch.dict(sys.modules, {"flash_attn_npu_v3": SimpleNamespace(flash_attn_with_kvcache=None)}):
            from vllm_ascend.attention.fa3_v1 import AscendFABackend

        backend = AscendFABackend
    config = _c8_mxfp_vllm_config("auto", model_type=model_type)
    config.additional_config = {}
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.parallel_config.decode_context_parallel_size = dcp_size
    spec = _plain_full_attention_spec()
    group = KVCacheGroup({"gqa": spec}, FullAttentionManager.config(), spec.block_size, dcp_sharded=spec.dcp_sharded)
    size = 2 * spec.page_size_bytes
    tensor = KVCacheTensor(size=size, layers=["gqa"], offset=0, layer_stride=size, block_stride=spec.page_size_bytes)
    cache_config = KVCacheConfig(num_blocks=2, kv_cache_tensors=[tensor], kv_cache_groups=[group])
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(cache_storage, "allocate_split_kv_cache", MagicMock(side_effect=AssertionError))
    caches = allocate_cache(
        cache_config,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [spec.block_size],
        attn_groups=[AttentionGroup(backend, ["gqa"], spec, 0)],
        shared_layers={},
    )
    key, value = caches["gqa"]
    assert key.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    assert key.stride(0) * key.element_size() == value.stride(0) * value.element_size() == spec.page_size_bytes
    assert value.data_ptr() == key.data_ptr() + key[0].nbytes


@pytest.mark.parametrize("head_size_v", [64, 128])
def test_reshape_kv_cache_v2_builds_c8_mxfp_views(monkeypatch, head_size_v):
    spec = _packed_c8_layout(head_size_v)
    num_blocks = 3
    layer_name = "attn"
    raw = torch.full((num_blocks * spec.page_size_bytes,), 37, dtype=torch.int8)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[_make_kv_cache_tensor(raw.numel(), [layer_name], spec.page_size_bytes)],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)],
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: _c8_mxfp_vllm_config())
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: False)

    reshaped = cache_storage._reshape_kv_cache_v2(
        attn_groups=[
            AttentionGroup(
                backend=AscendAttentionBackend,
                layer_names=[layer_name],
                kv_cache_spec=spec,
                kv_cache_group_id=0,
            )
        ],
        kv_cache_raw_tensors={layer_name: raw},
        cache_dtype="mxfp8",
        kernel_block_sizes=[512],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )

    k, k_scale, v, v_scale = reshaped[layer_name]
    assert k.shape == (num_blocks, 2, 64 // 32, 512, 32)
    assert v.shape == (num_blocks, 2, head_size_v // 32, 512, 32)
    assert k.dtype == v.dtype == torch.float8_e4m3fn
    # One kernel block per page: the dim-0 stride is the packet pitch.
    assert k.stride(0) == spec.page_size_bytes
    assert k_scale.shape == (num_blocks, 2, 512 // 16, 64 // 64, 16, 2)
    assert v_scale.shape == (num_blocks, 2, head_size_v // 16, 512 // 64, 16, 2)
    assert k_scale.dtype == v_scale.dtype == torch.uint8
    for view in (k, k_scale, v, v_scale):
        assert view.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()


def test_reshape_kv_cache_v2_rejects_split_c8_raw(monkeypatch):
    spec = _packed_c8_layout()
    layer_name = "attn"
    raw = torch.full((spec.page_size_bytes,), 37, dtype=torch.int8)
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[_make_kv_cache_tensor(raw.numel(), [layer_name], spec.page_size_bytes)],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)],
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: _c8_mxfp_vllm_config())
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _cfg: False)

    with pytest.raises(ValueError, match="one combined raw allocation"):
        cache_storage._reshape_kv_cache_v2(
            attn_groups=[
                AttentionGroup(
                    backend=AscendAttentionBackend,
                    layer_names=[layer_name],
                    kv_cache_spec=spec,
                    kv_cache_group_id=0,
                )
            ],
            kv_cache_raw_tensors={layer_name: (raw, raw.clone())},
            cache_dtype="mxfp8",
            kernel_block_sizes=[512],
            shared_kv_cache_layers={},
            kv_cache_config=kv_cache_config,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("manager_block_size", "rope_dim", "page_padding_bytes", "raw_offset_bytes"),
    [(384, 64, 0, 0), (384, 64, 768, 512), (768, 64, 0, 512), (384, 0, 0, 512)],
)
def test_hybrid_mla_manager_pages_do_not_alias_other_mamba_blocks(
    monkeypatch, dtype, manager_block_size, rope_dim, page_padding_bytes, raw_offset_bytes
):
    """Keep MLA manager page 4 isolated from Mamba SSM page 3."""
    mla_name = "model.layers.0.self_attn.attn"
    mamba_name = "model.layers.1.linear_attn"
    num_blocks = 5
    kernel_block_size = 128
    nope_dim = 512
    guard_bytes = 1024
    mla_spec = AscendMLAAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=1,
        head_size=nope_dim + rope_dim,
        dtype=dtype,
        indexes_kv_by_block_stride=True,
    )
    mamba_spec = MambaSpec(
        block_size=manager_block_size,
        shapes=((54, 128), (6, 128, 128)),
        dtypes=(dtype, torch.float32),
    )
    page_bytes = max(mla_spec.page_size_bytes, mamba_spec.page_size_bytes) + page_padding_bytes
    mla_spec = replace(mla_spec, page_size_padded=page_bytes)
    mamba_spec = replace(mamba_spec, page_size_padded=page_bytes)
    layer_bytes = num_blocks * page_bytes
    backing_bytes = raw_offset_bytes + layer_bytes + guard_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            replace(
                _make_kv_cache_tensor(backing_bytes, [name], page_bytes),
                layer_stride=layer_bytes,
                offset=raw_offset_bytes,
            )
            for name in (mla_name, mamba_name)
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)
            for name, spec in ((mla_name, mla_spec), (mamba_name, mamba_spec))
        ],
    )
    layer = _make_mla_layer()
    layer.kv_lora_rank = nope_dim
    layer.qk_rope_head_dim = rope_dim
    layer.impl.dtype = dtype
    vllm_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        quant_config=None,
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_args, **_kwargs: {mla_name: layer})
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda *_args, **_kwargs: False)

    # Use the real allocator's shared backing and retain sentinel regions before
    # and after the original slice.
    raw_caches = cache_storage._allocate_kv_cache(kv_cache_config, shared_layers={}, device=torch.device("cpu"))
    mla_raw, mamba_raw = raw_caches[mla_name], raw_caches[mamba_name]
    assert isinstance(mla_raw, torch.Tensor) and isinstance(mamba_raw, torch.Tensor)
    assert mla_raw.data_ptr() == mamba_raw.data_ptr()
    assert mla_raw.storage_offset() == raw_offset_bytes
    backing = torch.as_strided(mla_raw, size=(backing_bytes,), stride=(1,), storage_offset=0)
    backing.fill_(42)
    nope, rope = cache_storage._reshape_kv_cache_v2(
        attn_groups=[
            AttentionGroup(
                backend=AscendMLABackend,
                layer_names=[mla_name],
                kv_cache_spec=mla_spec,
                kv_cache_group_id=0,
            )
        ],
        kv_cache_raw_tensors=raw_caches,
        cache_dtype="auto",
        kernel_block_sizes=[kernel_block_size],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )[mla_name]
    conv_state, ssm_state = cache_storage._single_layer_cache_view(
        mamba_raw, mamba_spec, mamba_name, kv_cache_config.num_blocks
    )

    kernel_blocks_per_manager = manager_block_size // kernel_block_size
    first_kernel_block = 4 * kernel_blocks_per_manager
    last_kernel_block = first_kernel_block + kernel_blocks_per_manager
    ssm_state[3].fill_(0.125)
    protected_ssm = ssm_state[3].clone()
    before_mla_write = backing.clone()
    nope[first_kernel_block:last_kernel_block].fill_(1.25)
    rope[first_kernel_block:last_kernel_block].fill_(-0.25)
    torch.testing.assert_close(ssm_state[3], protected_ssm, rtol=0, atol=0)
    mla_page_start = raw_offset_bytes + 4 * page_bytes
    mla_page_end = mla_page_start + page_bytes
    torch.testing.assert_close(backing[:mla_page_start], before_mla_write[:mla_page_start], rtol=0, atol=0)
    torch.testing.assert_close(backing[mla_page_end:], before_mla_write[mla_page_end:], rtol=0, atol=0)

    dtype_bytes = nope.element_size()
    slot_bytes = page_bytes // kernel_blocks_per_manager
    nope_block_bytes = kernel_block_size * nope_dim * dtype_bytes
    rope_block_bytes = kernel_block_size * rope_dim * dtype_bytes
    for block_id in range(first_kernel_block, last_kernel_block):
        # Check both components and padding using physical page addresses,
        # without deriving expected values from the cache strides.
        block_start = block_id * slot_bytes
        rope_start = block_start + nope_block_bytes
        padding_start = rope_start + rope_block_bytes
        block_end = block_start + slot_bytes
        assert torch.all(mla_raw[block_start:rope_start].view(dtype) == 1.25)
        assert torch.all(mla_raw[rope_start:padding_start].view(dtype) == -0.25)
        assert torch.all(mla_raw[padding_start:block_end] == 42)

    protected_nope = nope[first_kernel_block:last_kernel_block].clone()
    protected_rope = rope[first_kernel_block:last_kernel_block].clone()
    before_ssm_write = backing.clone()
    ssm_state[3].fill_(0.75)
    torch.testing.assert_close(nope[first_kernel_block:last_kernel_block], protected_nope, rtol=0, atol=0)
    torch.testing.assert_close(rope[first_kernel_block:last_kernel_block], protected_rope, rtol=0, atol=0)
    ssm_start = raw_offset_bytes + 3 * page_bytes + conv_state[0].numel() * conv_state.element_size()
    ssm_end = ssm_start + ssm_state[3].numel() * ssm_state.element_size()
    torch.testing.assert_close(backing[:ssm_start], before_ssm_write[:ssm_start], rtol=0, atol=0)
    torch.testing.assert_close(backing[ssm_end:], before_ssm_write[ssm_end:], rtol=0, atol=0)

    assert nope.shape == (num_blocks * kernel_blocks_per_manager, kernel_block_size, 1, nope_dim)
    assert rope.shape == (num_blocks * kernel_blocks_per_manager, kernel_block_size, 1, rope_dim)
    assert nope.stride(0) * dtype_bytes == rope.stride(0) * dtype_bytes == slot_bytes
    assert nope.storage_offset() * dtype_bytes == raw_offset_bytes
    assert rope.storage_offset() * dtype_bytes == raw_offset_bytes + nope_block_bytes
    assert (
        nope.untyped_storage().data_ptr() == rope.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("num_blocks_per_kv_block", [0, -1])
def test_combined_mla_cache_requires_positive_kernel_block_ratio(num_blocks_per_kv_block):
    with pytest.raises(ValueError, match="positive kernel-block ratio"):
        create_cache_component_views(
            torch.empty(64, dtype=torch.int8),
            ((4, 2, 1, 2), (4, 2, 1, 1)),
            (torch.float16, torch.float16),
            32,
            dense_kv_blocks_per_page=num_blocks_per_kv_block,
        )


@pytest.mark.parametrize("page_stride_bytes", [0, -32, 31, 30])
def test_combined_mla_cache_requires_aligned_kernel_slots(page_stride_bytes):
    # 30 bytes satisfy dtype alignment but cannot form two equally sized,
    # dtype-aligned kernel slots.
    with pytest.raises(ValueError, match="dtype-aligned kernel slots"):
        create_cache_component_views(
            torch.empty(64, dtype=torch.int8),
            ((4, 2, 1, 2), (4, 2, 1, 1)),
            (torch.float16, torch.float16),
            page_stride_bytes,
            dense_kv_blocks_per_page=2,
        )


def test_combined_mla_cache_requires_room_for_both_components():
    with pytest.raises(ValueError, match="do not fit"):
        create_cache_component_views(
            torch.empty(64, dtype=torch.int8),
            ((4, 2, 1, 2), (4, 2, 1, 1)),
            (torch.float16, torch.float16),
            16,
            dense_kv_blocks_per_page=2,
        )


def test_combined_mla_cache_bounds_views_to_raw_slice():
    backing = torch.full((128,), 42, dtype=torch.int8)
    raw_cache = backing[16:78]
    # The backing storage has spare capacity, but the view must stay within
    # the current layer's raw slice.
    with pytest.raises(ValueError, match="exceed the layer's raw cache slice"):
        create_cache_component_views(
            raw_cache, ((4, 2, 1, 2), (4, 2, 1, 1)), (torch.float16, torch.float16), 32, dense_kv_blocks_per_page=2
        )
    assert torch.all(backing == 42)


@pytest.mark.parametrize(
    ("k_shape", "v_shape"),
    [
        ((4, 2, 1, 2), (3, 2, 1, 1)),
        ((4, 2, 1, 2), (4, 3, 1, 1)),
        ((4, 2, 1, 2), (4, 2, 2, 1)),
        ((4, 2, 1), (4, 2, 1, 1)),
        ((4, 2, 1, 2), (4, 2, 1)),
        ((4, 2, 1, 2), (4, 2, 1, 1, 1)),
    ],
)
def test_combined_mla_cache_requires_matching_component_shapes(k_shape, v_shape):
    with pytest.raises(ValueError, match="matching block/token/head dimensions"):
        create_cache_component_views(
            torch.empty(64, dtype=torch.int8),
            (k_shape, v_shape),
            (torch.float16, torch.float16),
            32,
            dense_kv_blocks_per_page=2,
        )


def test_combined_mla_cache_requires_aligned_raw_offset():
    backing = torch.full((128,), 42, dtype=torch.int8)
    with pytest.raises(ValueError, match="not aligned"):
        create_cache_component_views(
            backing[1:65], ((4, 2, 1, 2), (4, 2, 1, 1)), (torch.float16, torch.float16), 32, dense_kv_blocks_per_page=2
        )
    assert torch.all(backing == 42)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_combined_mla_cache_nonzero_offset_preserves_guards_and_slot_padding(dtype):
    num_kernel_blocks = 6
    kernel_blocks_per_manager = 3
    page_stride_bytes = 60
    raw_offset_bytes = 8
    layer_bytes = 2 * page_stride_bytes
    guard_bytes = 12
    backing = torch.full((raw_offset_bytes + layer_bytes + guard_bytes,), 42, dtype=torch.int8)
    raw_cache = backing[raw_offset_bytes : raw_offset_bytes + layer_bytes]
    k_cache, v_cache = create_cache_component_views(
        raw_cache,
        ((num_kernel_blocks, 2, 1, 3), (num_kernel_blocks, 2, 1, 1)),
        (dtype, dtype),
        page_stride_bytes,
        dense_kv_blocks_per_page=kernel_blocks_per_manager,
    )
    k_cache.fill_(1.25)
    v_cache.fill_(-0.25)

    # Each 20-byte slot contains 12 bytes of K and 4 bytes of V; the remaining
    # 4 bytes must retain their sentinel values.
    slot_bytes = page_stride_bytes // kernel_blocks_per_manager
    k_block_bytes = 12
    v_block_bytes = 4
    for block_id in range(num_kernel_blocks):
        block_start = raw_offset_bytes + block_id * slot_bytes
        v_start = block_start + k_block_bytes
        padding_start = v_start + v_block_bytes
        assert torch.all(backing[block_start:v_start].view(dtype) == 1.25)
        assert torch.all(backing[v_start:padding_start].view(dtype) == -0.25)
        assert torch.all(backing[padding_start : block_start + slot_bytes] == 42)
    assert torch.all(backing[:raw_offset_bytes] == 42)
    assert torch.all(backing[raw_offset_bytes + layer_bytes :] == 42)
    assert k_cache.stride(0) * k_cache.element_size() == slot_bytes
    assert v_cache.stride(0) * v_cache.element_size() == slot_bytes
    assert k_cache.storage_offset() * k_cache.element_size() == raw_offset_bytes
    assert v_cache.storage_offset() * v_cache.element_size() == raw_offset_bytes + k_block_bytes
    assert k_cache.untyped_storage().data_ptr() == v_cache.untyped_storage().data_ptr() == backing.data_ptr()


STEP5_BLOCK = 128
# 96 KiB main DSA page: 2 x 4 kv heads x 48 head_size x bf16 x 128 tokens.
STEP5_MAIN_PAGE = 98304
# 4 KiB FP8 sparse summary page: 2 x 1 head x 16 head_size x fp8 x 128.
STEP5_SUMMARY_PAGE = 4096
# The CSA tail-ring page mirrors the main class (96 KiB, capacity 96 rows):
# 1 head x 384 head_size x bf16 x 128.
STEP5_RING_PAGE = STEP5_MAIN_PAGE

STEP5_NUM_BLOCKS = 3

STEP5_L0 = "model.layers.0.self_attn"
STEP5_L2 = "model.layers.2.self_attn"
STEP5_RING = f"{STEP5_L0}.csa_tail_ring"
STEP5_SUMMARY = f"{STEP5_L0}.sparse_summary_cache"


def _step5_main_spec() -> FullAttentionSpec:
    return FullAttentionSpec(block_size=STEP5_BLOCK, num_kv_heads=4, head_size=48, head_size_v=48, dtype=torch.bfloat16)


def _step5_summary_spec() -> FullAttentionSpec:
    return FullAttentionSpec(block_size=STEP5_BLOCK, num_kv_heads=1, head_size=16, dtype=torch.float8_e4m3fn)


def _step5_ring_spec() -> CircularBufferSpec:
    return CircularBufferSpec(
        block_size=STEP5_BLOCK,
        num_kv_heads=1,
        head_size=384,
        head_size_v=0,
        dtype=torch.bfloat16,
        block_stride_alignment=1024,
    )


def _step5_tensors_and_groups():
    """One backing per page-size class: main pages alias one backing, the
    summary and ring pages get their own (the ``step_backings`` contract).

    Each tensor's ``size`` is its backing class; multi-layer tensors hold
    contiguous per-layer slices at ``layer_stride`` spacing.
    """
    groups = [
        KVCacheGroupSpec(
            [STEP5_L0, STEP5_L2, STEP5_SUMMARY],
            UniformTypeKVCacheSpecs.from_specs(
                {
                    STEP5_L0: _step5_main_spec(),
                    STEP5_L2: _step5_main_spec(),
                    STEP5_SUMMARY: _step5_summary_spec(),
                }
            ),
        ),
        KVCacheGroupSpec([STEP5_RING], _step5_ring_spec()),
    ]
    tensors = [
        KVCacheTensor(
            size=2 * STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
            layers=[STEP5_L0, STEP5_L2],
            layer_stride=STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
            block_stride=STEP5_MAIN_PAGE,
            offset=0,
        ),
        KVCacheTensor(
            size=STEP5_SUMMARY_PAGE * STEP5_NUM_BLOCKS,
            layers=[STEP5_SUMMARY],
            layer_stride=STEP5_SUMMARY_PAGE * STEP5_NUM_BLOCKS,
            block_stride=STEP5_SUMMARY_PAGE,
            offset=0,
        ),
        KVCacheTensor(
            size=STEP5_RING_PAGE * STEP5_NUM_BLOCKS,
            layers=[STEP5_RING],
            layer_stride=STEP5_RING_PAGE * STEP5_NUM_BLOCKS,
            block_stride=STEP5_RING_PAGE,
            offset=0,
        ),
    ]
    return tensors, groups


def _step5_vllm_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type),
            hf_text_config=SimpleNamespace(model_type=model_type),
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        additional_config={},
        kv_transfer_config=None,
    )


def _step5_allocate(config, vllm_config, monkeypatch):
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    backend = SimpleNamespace(full_cls_name=lambda: "step5-attn-test")
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: backend, num_heads=1)
        for group in config.kv_cache_groups
        for name in group.layer_names
    }
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: layers)
    return cache_storage._allocate_kv_cache(config, {}, torch.device("cpu"))


def _step5_kv_cache_config(tensors, groups) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=STEP5_NUM_BLOCKS,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )


@pytest.mark.parametrize(
    "model_type",
    ["step5", "step5_vl", "step5_mtp"],
)
def test_step5_allocate_kv_cache_shares_step_backing_by_tensor_size(monkeypatch, model_type) -> None:
    tensors, groups = _step5_tensors_and_groups()
    raw = _step5_allocate(_step5_kv_cache_config(tensors, groups), _step5_vllm_config(model_type), monkeypatch)

    # One backing per distinct tensor size: both main layers slice the same
    # 2 x 96 KiB-class backing, the summary and ring pages get their own.
    assert raw[STEP5_L0].untyped_storage().data_ptr() == raw[STEP5_L2].untyped_storage().data_ptr()
    assert raw[STEP5_L0].numel() == raw[STEP5_L2].numel() == STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in raw.values()}
    assert sorted(storages.values()) == [
        STEP5_SUMMARY_PAGE * STEP5_NUM_BLOCKS,
        STEP5_RING_PAGE * STEP5_NUM_BLOCKS,
        2 * STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
    ]
    # Views are contiguous slices at the planned offsets.
    assert raw[STEP5_L2].data_ptr() == raw[STEP5_L0].data_ptr() + STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS


def test_step5_allocate_kv_cache_rejects_non_contiguous_step_views(monkeypatch) -> None:
    tensors, groups = _step5_tensors_and_groups()
    tensors[0] = KVCacheTensor(
        size=2 * STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
        layers=[STEP5_L0, STEP5_L2],
        layer_stride=2 * STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
        block_stride=STEP5_MAIN_PAGE,
        offset=0,
    )
    with pytest.raises(ValueError, match="contiguous per-layer views"):
        _step5_allocate(_step5_kv_cache_config(tensors, groups), _step5_vllm_config("step5"), monkeypatch)


def test_step5_allocate_kv_cache_rejects_step_view_beyond_backing(monkeypatch) -> None:
    tensors, groups = _step5_tensors_and_groups()
    tensors[0] = KVCacheTensor(
        size=2 * STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
        layers=[STEP5_L0, STEP5_L2],
        layer_stride=STEP5_MAIN_PAGE * STEP5_NUM_BLOCKS,
        block_stride=STEP5_MAIN_PAGE,
        offset=STEP5_SUMMARY_PAGE,
    )
    with pytest.raises(ValueError, match="exceeds the backing allocation"):
        _step5_allocate(_step5_kv_cache_config(tensors, groups), _step5_vllm_config("step5"), monkeypatch)


def _step5_reshape(config, raw, monkeypatch):
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: {})
    backend = SimpleNamespace(
        get_kv_cache_shape=lambda num_blocks, block_size, heads, head_size, *a, **k: (
            2,
            num_blocks,
            block_size,
            heads,
            head_size,
        )
    )
    summary_backend = SimpleNamespace(uses_upstream_cache_view=True)
    groups = [
        SimpleNamespace(
            kernel_block_size=None,
            kv_cache_group_id=index,
            kv_cache_spec=spec,
            layer_names=[name],
            backend=summary_backend if name == STEP5_SUMMARY else backend,
        )
        for index, group in enumerate(config.kv_cache_groups)
        for name, spec in group.kv_cache_specs.items()
    ]
    return cache_storage._reshape_kv_cache_v2(groups, raw, "auto", [STEP5_BLOCK] * len(groups), {}, config)


def test_step5_reshape_aux_views_match_compute_layer_shape(monkeypatch) -> None:
    tensors, groups = _step5_tensors_and_groups()
    config = _step5_kv_cache_config(tensors, groups)
    raw = _step5_allocate(config, _step5_vllm_config("step5"), monkeypatch)
    caches = _step5_reshape(config, raw, monkeypatch)

    # Auxiliary layers get the typed page view straight from
    # compute_layer_kv_cache_shape_bytes: one page per block id. The shape's
    # trailing dim is in bytes, so the typed view halves it for bf16.
    ring_shape = compute_layer_kv_cache_shape_bytes(_step5_ring_spec(), STEP5_NUM_BLOCKS)
    assert tuple(caches[STEP5_RING].shape) == (*ring_shape[:3], ring_shape[3] // torch.bfloat16.itemsize)
    assert caches[STEP5_RING].dtype is torch.bfloat16
    assert caches[STEP5_RING].element_size() * caches[STEP5_RING].numel() == (STEP5_RING_PAGE * STEP5_NUM_BLOCKS)
    summary_shape = compute_layer_kv_cache_shape_bytes(_step5_summary_spec(), STEP5_NUM_BLOCKS)
    assert tuple(caches[STEP5_SUMMARY].shape) == (
        *summary_shape[:3],
        summary_shape[3] // torch.float8_e4m3fn.itemsize,
    )
    assert caches[STEP5_SUMMARY].dtype is torch.float8_e4m3fn
    assert caches[STEP5_SUMMARY].element_size() * caches[STEP5_SUMMARY].numel() == (
        STEP5_SUMMARY_PAGE * STEP5_NUM_BLOCKS
    )
    for aux, page_bytes in ((STEP5_RING, STEP5_RING_PAGE), (STEP5_SUMMARY, STEP5_SUMMARY_PAGE)):
        assert caches[aux].stride(0) * caches[aux].element_size() == page_bytes


def test_step5_reshape_rejects_non_tensor_step_aux_raw(monkeypatch) -> None:
    tensors, groups = _step5_tensors_and_groups()
    config = _step5_kv_cache_config(tensors, groups)
    raw = _step5_allocate(config, _step5_vllm_config("step5"), monkeypatch)
    raw[STEP5_RING] = (raw[STEP5_RING], raw[STEP5_RING])

    with pytest.raises(ValueError, match="must use one raw tensor"):
        _step5_reshape(config, raw, monkeypatch)


@pytest.mark.parametrize(
    "target_dtype,layer_dtype,packed",
    [
        ("int8", torch.bfloat16, False),
        ("int8", torch.bfloat16, True),
        ("int8", torch.int8, True),
    ],
)
def test_sfa_reshape_uses_each_layer_storage_format(monkeypatch, target_dtype, layer_dtype, packed):
    layer_name = "model.layers.78.self_attn.attn"
    num_blocks, block_size = 2, 128
    spec = AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=656 if packed else 576,
        dtype=layer_dtype,
        is_draft=True,
        cache_sparse_sfa_c8=packed,
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=target_dtype),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _: True)
    monkeypatch.setattr(cache_storage, "_uses_single_raw_mla_cache", lambda *_: False)
    monkeypatch.setattr(cache_storage, "_get_attention_kv_cache_dims", lambda *_: (512, 64))
    raw = torch.zeros(num_blocks * spec.page_size_bytes, dtype=torch.int8)
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[_make_kv_cache_tensor(raw.numel(), [layer_name], spec.page_size_bytes)],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=spec)],
    )
    group = AttentionGroup(
        backend=AscendSFABackend,
        layer_names=[layer_name],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
    )
    caches = cache_storage._reshape_kv_cache_v2(
        attn_groups=[group],
        kv_cache_raw_tensors={layer_name: raw},
        cache_dtype=target_dtype,
        kernel_block_sizes=[block_size],
        shared_kv_cache_layers={},
        kv_cache_config=cache_config,
    )[layer_name]
    assert len(caches) == (1 if packed else 2)
    assert all(cache.dtype == layer_dtype for cache in caches)
    assert all(cache.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr() for cache in caches)
    assert sum(cache.numel() * cache.element_size() for cache in caches) == raw.numel()
    assert caches[0].shape == (num_blocks, block_size, 1, 656 if packed else 512)
    if not packed:
        assert caches[1].shape == (num_blocks, block_size, 1, 64)


@pytest.mark.parametrize(
    ("manager_block_size", "common_size"),
    [(128, 128), (512, 128), (512, 512), (640, 128), (640, 640)],
)
@pytest.mark.parametrize("combined", [False, True])
def test_mla_cache_view_matches_group_kernel_pages(monkeypatch, manager_block_size, common_size, combined):
    name = "draft.self_attn"
    num_blocks = 16
    spec = MLAAttentionSpec(block_size=manager_block_size, num_kv_heads=1, head_size=12, dtype=torch.float32)
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    group = AttentionGroup(backend=AscendMLABackend, layer_names=[name], kv_cache_spec=spec, kv_cache_group_id=0)
    raw = torch.zeros(num_blocks * manager_block_size * 12 * 4, dtype=torch.int8)
    if not combined:
        raw = (raw[: num_blocks * manager_block_size * 8 * 4], raw[num_blocks * manager_block_size * 8 * 4 :])
    vllm_config = _c8_mxfp_vllm_config("auto")
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attention_v1, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _: False)
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda _: False)
    monkeypatch.setattr(cache_storage, "_uses_single_raw_mla_cache", lambda *args: False)
    monkeypatch.setattr(cache_storage, "_get_attention_kv_cache_dims", lambda *args: (8, 4))

    monkeypatch.setattr(cache_storage, "_allocate_kv_cache", lambda *args, **kwargs: {name: raw})
    group.kernel_block_size = 128 if manager_block_size != 128 else None
    key, value = allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, [common_size], attn_groups=[group], shared_layers={}
    )[name]

    factor = manager_block_size // 128
    assert key.shape == (num_blocks * factor, 128, 1, 8)
    assert value.shape == (num_blocks * factor, 128, 1, 4)
    # The actual native Group mapper must address the same row as flat slots.
    if factor > 1:
        group.kernel_block_size = 128
        group.kernel_block_offsets = torch.arange(factor, dtype=torch.int32)
        group.kernel_block_table = torch.empty((1, 1, factor), dtype=torch.int32)
    table = group.map_to_kernel_block_table(torch.tensor([[7]], dtype=torch.int32))
    for position in (0, 127, manager_block_size - 1):
        slot = 7 * manager_block_size + position
        payload = torch.arange(8, dtype=key.dtype)
        key[slot // key.shape[1], slot % key.shape[1], 0].copy_(payload)
        read = key[table[0, position // 128], position % 128, 0]
        torch.testing.assert_close(read, payload)
        assert read.data_ptr() == key[slot // 128, slot % 128, 0].data_ptr()


def test_main_allocator_preserves_each_backend_kernel_size(monkeypatch):
    class LargerPageBackend(AscendAttentionBackend):
        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [512]

    names = ["layer.0", "layer.1", "layer.2"]
    manager_block_size = 1024
    num_blocks = 4
    spec = FullAttentionSpec(block_size=manager_block_size, num_kv_heads=1, head_size=8, dtype=torch.float32)
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec)],
    )
    raw = {}
    for name in names:
        component_bytes = num_blocks * manager_block_size * spec.head_size * 4
        raw[name] = (torch.zeros(component_bytes, dtype=torch.int8), torch.zeros(component_bytes, dtype=torch.int8))
    vllm_config = _c8_mxfp_vllm_config("auto")
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attention_v1, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(cache_storage, "_allocate_kv_cache", lambda *args, **kwargs: raw)
    monkeypatch.setattr(cache_storage, "enable_sfa", lambda _: False)
    monkeypatch.setattr(cache_storage, "enable_fa_quant", lambda _: False)
    monkeypatch.setattr(cache_storage, "_uses_single_raw_mla_cache", lambda *args: False)

    selected_groups = [
        AttentionGroup(AscendAttentionBackend, names[:2], spec, 0, kernel_block_size=128),
        AttentionGroup(LargerPageBackend, names[2:], spec, 0, kernel_block_size=512),
    ]
    common_sizes = [manager_block_size]
    monkeypatch.setattr(
        cache_storage, "get_layers_from_vllm_config", MagicMock(side_effect=AssertionError("re-grouped"))
    )
    caches = allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, common_sizes, attn_groups=selected_groups, shared_layers={}
    )

    assert common_sizes == [manager_block_size]
    assert [group.kernel_block_size for group in selected_groups] == [128, 512]
    assert selected_groups[0].layer_names == names[:2]
    for group in selected_groups:
        kernel_size = group.kernel_block_size
        factor = manager_block_size // kernel_size
        group.kernel_block_offsets = torch.arange(factor, dtype=torch.int32)
        group.kernel_block_table = torch.empty((1, 1, factor), dtype=torch.int32)
        table = group.map_to_kernel_block_table(torch.tensor([[2]], dtype=torch.int32))
        for name in group.layer_names:
            for cache in caches[name]:
                assert cache.shape == (num_blocks * factor, kernel_size, 1, spec.head_size)
                for position in (0, 127, 512, manager_block_size - 1):
                    slot = 2 * manager_block_size + position
                    written = cache[slot // kernel_size, slot % kernel_size, 0]
                    written.fill_(position + 1)
                    read = cache[table[0, position // kernel_size], position % kernel_size, 0]
                    assert written.data_ptr() == read.data_ptr()
                    assert torch.all(read == position + 1)


@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("num_builders", [1, 2])
def test_kernel_block_table_covers_local_and_padding_rows(pcp_size, num_builders):
    max_num_seqs = 2
    factor = 5
    spec = MLAAttentionSpec(block_size=640, num_kv_heads=1, head_size=8, dtype=torch.float32)
    groups = [
        AttentionGroup(
            backend=AscendMLABackend,
            layer_names=[name],
            kv_cache_spec=spec,
            kv_cache_group_id=0,
            kernel_block_size=128,
            kernel_block_table=torch.zeros((num_builders, max_num_seqs, 2 * factor), dtype=torch.int32),
            kernel_block_offsets=torch.arange(factor, dtype=torch.int32),
        )
        for name in ("target.layer", "draft.layer")
    ]
    # Leave an unsplit Group alone: it needs no private mapping table.
    unsplit = AttentionGroup(AscendMLABackend, ["unsplit.layer"], spec, 0)
    capacity = max_num_seqs * (2 if pcp_size > 1 else 1) + 1
    metadata_ops.initialize_kernel_block_table_buffers([*groups, unsplit], capacity, [2])
    assert unsplit.kernel_block_table is None
    pointers = [group.kernel_block_table.data_ptr() for group in groups]
    for rows in [max_num_seqs, capacity, 1, capacity]:
        for index, group in enumerate(groups):
            table = torch.arange(rows * 2, dtype=torch.int32).view(rows, 2) + index * 7
            expected = (table.unsqueeze(-1) * factor + torch.arange(factor, dtype=torch.int32)).flatten(1)
            for ubatch_idx in range(num_builders):
                mapped = group.map_to_kernel_block_table(table, ubatch_idx)
                torch.testing.assert_close(mapped, expected)
                assert mapped.shape[0] == rows
            assert group.kernel_block_table.data_ptr() == pointers[index]
    # Repeating initialization at the same capacity must retain graph addresses.
    metadata_ops.initialize_kernel_block_table_buffers(groups, capacity, [2])
    assert [group.kernel_block_table.data_ptr() for group in groups] == pointers


@pytest.mark.parametrize("initial_rows,initial_columns", [(1, 4), (3, 4), (3, 16)])
def test_kernel_block_table_covers_encoder_manager_columns(initial_rows, initial_columns):
    # Decoder length 448 needs four kernel columns, but encoder capacity 1500
    # needs six manager columns, hence twelve kernel columns at 256/128.
    spec = FullAttentionSpec(block_size=256, num_kv_heads=1, head_size=8, dtype=torch.float32)
    original = torch.full((2, initial_rows, initial_columns), -7, dtype=torch.int32)
    group = AttentionGroup(
        backend=AscendAttentionBackend,
        layer_names=["cross_attn.layer"],
        kv_cache_spec=spec,
        kv_cache_group_id=1,
        kernel_block_size=128,
        kernel_block_table=original,
        kernel_block_offsets=torch.arange(2, dtype=torch.int32),
    )
    manager_widths = [2, 6]
    metadata_ops.initialize_kernel_block_table_buffers([group], 3, manager_widths)
    buffer = group.kernel_block_table
    assert buffer is not None
    assert buffer.shape == (2, 3, max(initial_columns, 12))
    torch.testing.assert_close(buffer[:, :initial_rows, :initial_columns], original, rtol=0, atol=0)
    if initial_columns >= 12 and initial_rows >= 3:
        assert buffer is original

    manager_table = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32)
    expected = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]], dtype=torch.int32)
    for ubatch_idx in range(2):
        mapped = group.map_to_kernel_block_table(manager_table, ubatch_idx)
        torch.testing.assert_close(mapped, expected, rtol=0, atol=0)

    metadata_ops.initialize_kernel_block_table_buffers([group], 3, manager_widths)
    assert group.kernel_block_table is buffer


@pytest.mark.parametrize("use_c8", [False, True])
@pytest.mark.parametrize("is_leader", [False, True])
def test_hisparse_get_kv_cache_spec_end_to_end_characterization(monkeypatch, use_c8, is_leader):
    """Pin HiSparse specs, page sizes, and block_stride_alignment across collection."""
    import math

    from vllm.config.attention import HiSparseConfig
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX as device_suffix
    from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX
    from vllm.v1.kv_cache_interface import HiSparseHotPageSpec as HiSparseHotSpec
    from vllm.v1.kv_cache_interface import HiSparsePageSpec as HiSparseResidentSpec
    from vllm.v1.kv_cache_interface import SparseCacheRole

    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.enable_sparse_sfa_c8 = use_c8
    impl.c8_cache_dtype = torch.int8

    source_layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(source_layer)
    source_layer.attn_backend = AscendSFABackend
    source_layer.kv_cache_dtype = "int8" if use_c8 else "bfloat16"
    source_layer.head_size = 576
    source_layer.kv_lora_rank = 512
    source_layer.qk_rope_head_dim = 64
    source_layer.num_heads = 16
    source_layer.sliding_window = None
    source_layer.non_causal_multi_token_decode = False
    source_layer.topk_buffer_width = 2048
    source_layer.indexer = None
    source_layer.impl = impl
    source_layer.is_draft_layer = False
    source_layer.kv_sharing_target_layer_name = None
    source_layer.hisparse_cache = SimpleNamespace(runtime=SimpleNamespace(is_group_leader=is_leader))

    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn if use_c8 else torch.bfloat16,
        scale_dim=1 if use_c8 else 0,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=use_c8,
        cache_role=SparseCacheRole.INDEXER,
    )
    indexer_layer = SimpleNamespace(
        kv_sharing_target_layer_name=None,
        is_draft_layer=False,
        get_kv_cache_spec=lambda _cfg: indexer_spec,
        get_kv_cache_config=lambda _cfg: make_layer_cache_configs({"layer_0.indexer": indexer_spec})["layer_0.indexer"],
        get_attn_backend=lambda: AscendHiSparseIndexerBackend,
    )

    layers = {"layer_0.self_attn": source_layer, "layer_0.indexer": indexer_layer}
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="int8" if use_c8 else "auto", block_size=128),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(model_type="deepseek_v3", kv_lora_rank=512, qk_rope_head_dim=64),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=AttentionConfig(
            indexer_kv_dtype="fp8" if use_c8 else "auto",
            hisparse_config=HiSparseConfig(device_buffer_size=2048),
        ),
    )
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda _cfg, _type: layers)

    resolved_configs = get_kv_cache_layer_configs(config)
    specs = {name: layer.spec for name, layer in resolved_configs.items()}
    assert get_kv_cache_spec(config) == specs
    hot_name = f"layer_0.self_attn{HISPARSE_HOT_SUFFIX}"
    resident_name = f"layer_0.self_attn{device_suffix}"
    assert set(specs) == {"layer_0.self_attn", "layer_0.indexer", hot_name, resident_name}

    src = specs["layer_0.self_attn"]
    assert type(src) is MLAAttentionSpec
    assert src.head_size == (C8_ROW_BYTES if use_c8 else 576)
    assert src.dtype == (torch.int8 if use_c8 else torch.bfloat16)
    assert src.is_index_group_leader is is_leader
    if use_c8:
        assert src.block_stride_alignment == MultipleOf(PA_BLOCK_ALIGNMENT)
        assert src.get_block_stride_alignment() == PA_BLOCK_ALIGNMENT * C8_ROW_BYTES
    else:
        assert src.get_block_stride_alignment() == 1

    idx = specs["layer_0.indexer"]
    assert isinstance(idx, AscendSFAIndexerCacheSpec)
    if use_c8:
        assert idx.page_size_padded == 128 * (128 + 4)
        assert idx.get_block_stride_alignment() == math.lcm(128, 4)
    else:
        assert idx.page_size_padded is None
        assert idx.get_block_stride_alignment() == idx.page_size_bytes

    res = specs[resident_name]
    hot = specs[hot_name]
    assert isinstance(res, HiSparseResidentSpec)
    assert isinstance(hot, HiSparseHotSpec)
    assert res.page_size == hot.page_size == src.page_size_bytes
    assert res.get_block_stride_alignment() == (C8_ROW_BYTES if use_c8 else 1)
    if use_c8:
        expected_hot_stride = PA_BLOCK_ALIGNMENT * C8_ROW_BYTES
    else:
        expected_hot_stride = src.page_size_bytes // src.block_size
    assert hot.get_block_stride_alignment() == expected_hot_stride


def _build_runtime_view_fixture(layer_specs, *, num_blocks: int = 2):
    total_bytes = num_blocks * sum(spec.page_size_bytes for _, spec, _ in layer_specs)
    tensors = []
    groups = []
    offsets: dict[str, int] = {}
    offset = 0
    for idx, (name, spec, backend) in enumerate(layer_specs):
        layer_bytes = num_blocks * spec.page_size_bytes
        offsets[name] = offset
        tensors.append(
            KVCacheTensor(
                size=total_bytes,
                layers=[name],
                offset=offset,
                layer_stride=layer_bytes,
                block_stride=spec.page_size_bytes,
            )
        )
        groups.append(AttentionGroup(backend, [name], spec, idx))
        offset += layer_bytes
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec) for name, spec, _ in layer_specs],
    )
    backing = torch.zeros(total_bytes, dtype=torch.int8)
    return config, backing, groups, offsets


def _assert_runtime_views_isolated(backing: torch.Tensor, views) -> None:
    for idx, target in enumerate(views):
        backing.zero_()
        target.fill_(idx + 1)
        assert torch.all(target == idx + 1)
        for other_idx, other in enumerate(views):
            if other_idx != idx:
                assert torch.count_nonzero(other) == 0


def test_packed_spec_binds_without_a_backend_layout_or_model_name(monkeypatch):
    spec = AscendMiniMaxM3Int8CacheSpec(block_size=256, num_kv_heads=2, head_size=64, dtype=torch.int8)
    config, _, groups, _ = _build_runtime_view_fixture([("packed", spec, object)])
    runtime = SimpleNamespace(model_config=SimpleNamespace(), kv_transfer_config=None)
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime)
    layer = SimpleNamespace(cache_spec=spec, get_attn_backend=lambda: KVCacheViewMixin)
    layer.bind_kv_cache = KVCacheViewMixin.bind_kv_cache.__get__(layer)
    caches = allocate_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, [128], attn_groups=groups, context={"packed": layer}
    )
    assert caches["packed"] is layer.kv_cache
    key, value, scale = layer.kv_cache
    assert key.shape == value.shape == (4, 128, 2, 64)
    assert scale.shape == (4, 2, 128, 1)
    assert scale.dtype == torch.float32
    assert value.data_ptr() == key.data_ptr() + key[0].nbytes
    assert scale.data_ptr() == value.data_ptr() + value[0].nbytes
    assert key[1].data_ptr() == scale.data_ptr() + scale[0].nbytes


def test_indexer_spec_counts_only_local_replicated_kernel_pages():
    spec = AscendSFAIndexerCacheSpec(
        block_size=512,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.int8,
        indexer_cp_size=2,
        sfa_dcp_replicated_indexer_size=3,
        scale_dim=4,
        scale_dtype=torch.float16,
        cache_sparse_li_c4=True,
    )
    assert spec.num_states == 256
    assert spec.get_num_kernel_states(128) == 64
    shapes, dtypes = spec.get_runtime_shapes_and_dtypes(2, 128)
    assert shapes == ((12, 128, 1, 64), (12, 128, 1, 2, 2))
    assert dtypes == (torch.int8, torch.float16)
    with pytest.raises(ValueError, match="local block size"):
        spec.get_runtime_shapes_and_dtypes(2, 512)


def test_create_kv_cache_runtime_views_mamba_and_single_tensor_specs():
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

    mamba_spec = MambaSpec(
        block_size=128,
        shapes=((4, 16), (8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    ring_spec = CircularBufferSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    mla_single_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    hidden_spec = HiddenStateCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    config, backing, groups, offsets = _build_runtime_view_fixture(
        [
            ("mamba.0", mamba_spec, GDNAttentionBackend),
            ("ring.0", ring_spec, GDNAttentionBackend),
            ("hidden.0", hidden_spec, GDNAttentionBackend),
        ]
    )
    caches = create_kv_cache_runtime_views(
        config,
        backing,
        groups,
        [128, 4, 128],
        {},
        layout=KVCacheLayout.LBNHC,
    )
    conv, ssm = cache_storage._split_mamba_states(caches["mamba.0"], mamba_spec)
    ring = caches["ring.0"]
    hidden = caches["hidden.0"]
    assert conv.shape == (2, 4, 16) and conv.dtype == torch.bfloat16
    assert ssm.shape == (2, 8, 8) and ssm.dtype == torch.float32
    assert isinstance(ring, torch.Tensor) and ring.shape == (2, 1, 4, 32)
    assert isinstance(hidden, torch.Tensor) and hidden.shape == (2, 1, 128, 64)
    base = backing.data_ptr()
    assert conv.data_ptr() - base == offsets["mamba.0"]
    assert ssm.data_ptr() - base == offsets["mamba.0"] + conv[0].nbytes
    assert ring.data_ptr() - base == offsets["ring.0"]
    assert hidden.data_ptr() - base == offsets["hidden.0"]
    _assert_runtime_views_isolated(backing, (conv, ssm, ring, hidden))

    mla_cfg, mla_backing, mla_groups, _ = _build_runtime_view_fixture(
        [("mla_single.0", mla_single_spec, GDNAttentionBackend)]
    )
    # Backends without a custom binding hook retain Core's compressed page.
    pages = create_kv_cache_runtime_views(mla_cfg, mla_backing, mla_groups, [128], {})
    assert pages["mla_single.0"].shape == (2, 1, 32, 32)
    assert pages["mla_single.0"].untyped_storage().data_ptr() == mla_backing.untyped_storage().data_ptr()


def test_create_kv_cache_runtime_views_layouts_custom_quant_and_padded_split():
    quant_spec = FullAttentionSpec(
        block_size=128,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.int8,
        kv_quant_mode=KVQuantMode.CUSTOM,
    )
    quant_cfg, quant_backing, quant_groups, _ = _build_runtime_view_fixture(
        [("layer.0", quant_spec, AscendAttentionBackend)]
    )
    k, v = create_kv_cache_runtime_views(
        quant_cfg,
        quant_backing,
        quant_groups,
        [128],
        {},
        layout=KVCacheLayout.LBHNC,
    )["layer.0"]
    assert k.shape == (2, 2, 128, 64) and v.shape == (2, 2, 128, 64)
    assert k.data_ptr() == quant_backing.data_ptr()
    assert v.data_ptr() == quant_backing.data_ptr() + k[0].nbytes
    _assert_runtime_views_isolated(quant_backing, (k, v))

    padded_spec = FullAttentionSpec(
        block_size=256,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        page_size_padded=256 * 2 * 64 * 2 * 2 + 128,
    )
    padded_cfg, padded_backing, padded_groups, _ = _build_runtime_view_fixture(
        [("layer.0", padded_spec, AscendAttentionBackend)]
    )
    pk, pv = create_kv_cache_runtime_views(
        padded_cfg,
        padded_backing,
        padded_groups,
        [128],
        {},
    )["layer.0"]
    assert pk.shape == (4, 128, 2, 64) and pv.shape == (4, 128, 2, 64)
    assert pk.stride(0) * pk.element_size() == padded_spec.page_size_bytes // 2
    assert pk.data_ptr() == padded_backing.data_ptr()
    assert pv.data_ptr() == padded_backing.data_ptr() + pk[0].nbytes
    _assert_runtime_views_isolated(padded_backing, (pk, pv))


def test_create_kv_cache_runtime_views_padded_hybrid_and_sfa():
    """Verify that hybrid and SFA components stay within their physical pages."""
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

    full_spec = FullAttentionSpec(block_size=128, num_kv_heads=2, head_size=64, dtype=torch.float16)
    padded_full_spec = replace(full_spec, page_size_padded=full_spec.page_size_bytes + 128)
    mamba_spec = MambaSpec(block_size=128, shapes=((4, 16),), dtypes=(torch.bfloat16,))

    hybrid_cfg, hybrid_backing, hybrid_groups, hybrid_offsets = _build_runtime_view_fixture(
        [
            ("full.0", padded_full_spec, AscendAttentionBackend),
            ("mamba.0", mamba_spec, GDNAttentionBackend),
        ]
    )
    hybrid_caches = create_kv_cache_runtime_views(
        hybrid_cfg,
        hybrid_backing,
        hybrid_groups,
        [128, 128],
        {},
    )
    hk, hv = hybrid_caches["full.0"]
    (conv,) = cache_storage._split_mamba_states(hybrid_caches["mamba.0"], mamba_spec)
    assert not hk.is_contiguous()
    assert hk[0].is_contiguous() and hv[0].is_contiguous()
    assert hk.stride(0) * hk.element_size() == padded_full_spec.page_size_bytes
    base = hybrid_backing.data_ptr()
    assert hk.data_ptr() - base == hybrid_offsets["full.0"]
    assert hv.data_ptr() == hk.data_ptr() + hk[0].nbytes
    assert conv.shape == (2, 4, 16) and conv.dtype == torch.bfloat16
    assert conv.data_ptr() - base == hybrid_offsets["mamba.0"]
    _assert_runtime_views_isolated(hybrid_backing, (hk, hv, conv))

    sfa_padded_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
        page_size_padded=128 * 576 * 2 + 128,
    )
    sfa_cfg, sfa_backing, sfa_groups, _ = _build_runtime_view_fixture([("sfa.0", sfa_padded_spec, AscendSFABackend)])
    nope, rope = create_kv_cache_runtime_views(sfa_cfg, sfa_backing, sfa_groups, [128], {})["sfa.0"]
    assert nope.stride(0) * nope.element_size() == sfa_padded_spec.page_size_bytes
    assert rope.stride(0) == nope.stride(0)
    assert rope.data_ptr() == nope.data_ptr() + nope[0].nbytes
    _assert_runtime_views_isolated(sfa_backing, (nope, rope))
