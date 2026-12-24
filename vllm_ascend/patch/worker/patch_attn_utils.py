from collections.abc import Iterable
from functools import cache
from typing import Any

import torch
import vllm
import vllm.v1.worker.utils as v1_worker_utils
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import attn_utils as core_attn

from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend, AscendSFAIndexerBackend
from vllm_ascend.hisparse.binding import resolve_ascend_hisparse_specs
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes
from vllm_ascend.worker.v2.kv_cache import (
    _ascend_cache_view,
    _runtime_cache_groups,
    can_share_full_and_sliding_kv_cache,
)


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

# vLLM #57169's packed-KV heuristic reads Ascend layerwise alias layouts
# (`layer_stride == 0`) as block-outermost packing and drops the kernel-block
# split, so correct the selection before `init_attn_backend` consumes it.
vllm.v1.worker.gpu.attn_utils.prepare_kernel_block_sizes = prepare_ascend_kernel_block_sizes


_core_bind_kv_caches = core_attn.bind_kv_caches


def bind_kv_caches(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    attn_groups: Iterable[v1_worker_utils.AttentionGroup] = (),
) -> dict[str, Any]:
    """Expose the same component views to Ascend layers and KV connectors."""
    hisparse = vllm_config.attention_config.hisparse_config is not None
    if not hisparse and attn_groups:
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        shared_planes = can_share_full_and_sliding_kv_cache(
            vllm_config, (spec for group in kv_cache_config.kv_cache_groups for spec in group.kv_cache_specs.values())
        )
        sizes = getattr(kv_caches, "kernel_block_sizes", None)
        if sizes is None:  # v0.35 returns a plain dictionary.
            sizes = [group.block_size for group in kv_cache_config.kv_cache_groups]
        for group, kernel_size in _runtime_cache_groups(attn_groups, sizes):
            specs = kv_cache_config.kv_cache_groups[group.kv_cache_group_id].kv_cache_specs
            for name in group.layer_names:
                if name not in kv_caches:
                    continue
                kv_caches[name] = _ascend_cache_view(
                    kv_caches[name],
                    specs[name],
                    group.backend,
                    layout,
                    kv_cache_config.num_blocks,
                    kernel_size,
                    single_group=len(kv_cache_config.kv_cache_groups) == 1,
                    shared_planes=shared_planes,
                )
        # The component views already use kernel blocks. HiSparse still
        # supplies manager views and needs Core's normal group mapping.
        attn_groups = ()
    return _core_bind_kv_caches(kv_caches, forward_context, kv_cache_config, vllm_config, attn_groups)


core_attn.bind_kv_cache_to_layers = bind_kv_cache_to_layers
core_attn.bind_kv_caches = bind_kv_caches
# Keep Core's canonical resolver intact for the Ascend layout to delegate to.
core_attn.resolve_hisparse_specs = resolve_ascend_hisparse_specs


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
