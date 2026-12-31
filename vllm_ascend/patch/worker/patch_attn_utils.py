from functools import cache

import torch
import vllm
import vllm.v1.worker.utils as v1_worker_utils
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
from vllm.config import get_current_vllm_config
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend, AscendSFAIndexerBackend
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_placement import get_kvpp_allocation_plan
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers, bind_kv_caches
from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes
from vllm_ascend.worker.v2 import attn_utils as ascend_attn_utils
from vllm_ascend.worker.v2.attn_utils import get_kv_cache_layer_configs


def _get_ascend_sfa_indexer_backend(self):
    backend = getattr(self, "_ascend_indexer_backend", None)
    if backend is None:
        # IndexerWrapper first queries this while constructing the layer.
        # Post-load platform discovery also queries it, outside that config
        # context. Keep the choice on this cache rather than consulting a
        # temporary global context again.
        backend = (
            AscendHiSparseIndexerBackend
            if get_current_vllm_config().attention_config.hisparse_config is not None
            else AscendSFAIndexerBackend
        )
        self._ascend_indexer_backend = backend
    return backend


# vLLM #63384 moved OLMoE to the Transformers backend, whose
# `vllm_attention_forward` bakes a layout-dependent `aten.view`.
_VLLM_ATTENTION_IMPL = "vllm"


@cache
def _materialize_attention_layout(forward):
    """Wrap a Transformers attention forward so q/k/v arrive with a concrete layout.

    `vllm_attention_forward` rewrites q/k/v as `transpose(1, 2)` followed by
    `reshape(hidden, -1)`, and whether that reshape stays a view is decided
    at trace time from the *meta* strides of the RoPE output. ATen's meta
    for elementwise ops keeps the first operand's strides, while the
    AscendC kernels always return a contiguous tensor, so the traced layout
    can differ from the runtime layout and the baked `aten.view` then
    raises "view size is not compatible with input tensor's size and
    stride" (OLMoE LoRA with graph mode, vLLM #63384). An unconditional
    contiguous clone makes both layouts identical; `.contiguous()` cannot
    be used because it is a no-op for the already-"contiguous" fake tensor
    and disappears from the traced graph.
    """

    def forward_with_contiguous_layout(module, query, key, value, attention_mask, **kwargs):
        query, key, value = (
            x.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2) for x in (query, key, value)
        )
        return forward(module, query, key, value, attention_mask, **kwargs)

    return forward_with_contiguous_layout


_assign_attention_impl = AttentionInterface.register.__func__


def _register_attention_impl(cls, name, forward):
    # vLLM imports its Transformers backend lazily while loading the model,
    # so intercept the registration instead of importing the backend (and
    # with it `transformers.models`) in every worker.
    if name == _VLLM_ATTENTION_IMPL:
        forward = _materialize_attention_layout(forward)
    _assign_attention_impl(cls, name, forward)


AttentionInterface.register = classmethod(_register_attention_impl)

# Cover the case where the Transformers backend was imported before this
# patch: registering again goes through the hook and replaces vLLM's
# forward in place.
if _VLLM_ATTENTION_IMPL in ALL_ATTENTION_FUNCTIONS:
    ALL_ATTENTION_FUNCTIONS.register(_VLLM_ATTENTION_IMPL, ALL_ATTENTION_FUNCTIONS[_VLLM_ATTENTION_IMPL])

DeepseekV32IndexerCache.get_attn_backend = _get_ascend_sfa_indexer_backend

# QSA cache groups can contain backends with different exact page sizes; pass
# their manager block size through so each AttentionGroup selects its own.
vllm.v1.worker.gpu.attn_utils.prepare_kernel_block_sizes = prepare_ascend_kernel_block_sizes

# Materialize Ascend backend runtime views during bind_kv_caches while letting
# upstream layers (e.g. Mamba/GDN/KDA, CircularBuffer) run upstream bind_kv_cache.
vllm.v1.worker.gpu.attn_utils.bind_kv_caches = bind_kv_caches
vllm.v1.worker.gpu.attn_utils.bind_kv_cache_to_layers = bind_kv_cache_to_layers


def _has_sparse_kv_offload_layers(kv_cache_config) -> bool:
    return any(
        getattr(spec, "store_on_host", False)
        for group in kv_cache_config.kv_cache_groups
        for spec in get_group_layer_layouts(group).values()
    )


def _validate_ascend_kv_cache_config(kv_cache_config, layout) -> None:
    """Fail fast on unsupported Ascend layout/plan combinations before HBM allocation."""
    if not kv_cache_config.kv_cache_tensors:
        return
    if not layout.is_block_compact:
        raise ValueError(
            "Unified KV cache requires a block-compact layout (LBNHC, LBHNC, BLNHC, or BLHNC), "
            f"got {layout.name}."
        )
    if layout.is_block_outermost and any(t.layer_stride == 0 for t in kv_cache_config.kv_cache_tensors):
        raise ValueError("Block-outermost KV cache descriptors require a positive layer_stride.")
    if layout.is_block_outermost and get_kvpp_allocation_plan(kv_cache_config) is not None:
        raise ValueError("KVPP does not support block-outermost KV cache layouts.")
    if get_layerwise_reuse_layout(kv_cache_config) is not None and (
        not layout.is_layer_compact
        or any(
            not getattr(spec, "supports_layerwise_reuse", True)
            for group in kv_cache_config.kv_cache_groups
            for spec in get_group_layer_layouts(group).values()
        )
    ):
        raise ValueError("The requested cache layout does not support layerwise cache reuse.")


_original_init_kv_cache = vllm.v1.worker.gpu.attn_utils.init_kv_cache


def init_kv_cache_ascend(
    forward_context,
    kv_cache_config,
    device,
    kernel_block_sizes,
    vllm_config,
    kv_cache_allocation_context=None,
    *,
    block_tables=None,
    attn_groups=(),
    allocate=None,
):
    hisparse_config = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None)
    if hisparse_config is None and allocate is None:
        allocate = ascend_attn_utils.make_aligned_kv_cache_allocator(device)

    if _has_sparse_kv_offload_layers(kv_cache_config):
        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
            init_sparse_kv_offload_kv_cache,
        )

        return init_sparse_kv_offload_kv_cache(
            forward_context,
            kv_cache_config,
            device,
            kernel_block_sizes,
            vllm_config,
            kv_cache_allocation_context=kv_cache_allocation_context,
            block_tables=block_tables,
            attn_groups=attn_groups,
            allocate=allocate,
            init_device_kv_cache=_original_init_kv_cache,
        )
    if hisparse_config is None:
        _validate_ascend_kv_cache_config(kv_cache_config, vllm_config.cache_config.get_resolved_kv_cache_layout())

    return _original_init_kv_cache(
        forward_context,
        kv_cache_config,
        device,
        kernel_block_sizes,
        vllm_config,
        kv_cache_allocation_context=kv_cache_allocation_context,
        block_tables=block_tables,
        attn_groups=attn_groups,
        allocate=allocate,
    )


# Pass Ascend's 2 MiB-aligned allocator callback and opt-in sparse KV offload
# directly through init_kv_cache without patching allocate_kv_cache.
vllm.v1.worker.gpu.attn_utils.init_kv_cache = init_kv_cache_ascend
vllm.v1.worker.gpu.model_runner.init_kv_cache = init_kv_cache_ascend


vllm.v1.worker.gpu.model_runner.get_kv_cache_layer_configs = get_kv_cache_layer_configs


if hasattr(v1_worker_utils.AttentionGroup, "_with_kernel_block_table"):
    _original_with_kernel_block_table = v1_worker_utils.AttentionGroup._with_kernel_block_table

    def _with_kernel_block_table(
        self: v1_worker_utils.AttentionGroup,
        common_attn_metadata: CommonAttentionMetadata,
        ubatch_idx: int = 0,
    ) -> CommonAttentionMetadata:
        # 310P supplies kernel block IDs to the metadata builder already.
        if (
            self.kernel_block_size is not None
            and getattr(self.get_metadata_builder(ubatch_idx), "block_table_is_kernel_granular", False) is True
        ):
            return common_attn_metadata
        return _original_with_kernel_block_table(self, common_attn_metadata, ubatch_idx)

    v1_worker_utils.AttentionGroup._with_kernel_block_table = _with_kernel_block_table  # type: ignore[method-assign]
