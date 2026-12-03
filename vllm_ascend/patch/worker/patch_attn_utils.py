from functools import cache

import torch
import vllm
import vllm.v1.worker.utils as v1_worker_utils
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
from vllm.config import get_current_vllm_config
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend, AscendSFAIndexerBackend
from vllm_ascend.patch.worker.patch_bind_kv_cache import (
    bind_kv_cache,
    bind_kv_cache_to_layers,
)
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes
from vllm_ascend.worker.v2.attn_utils import (
    allocate_kv_cache_main,
    get_kv_cache_spec,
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
# vLLM #51718 made this the live allocation symbol used by init_kv_cache.
vllm.v1.worker.gpu.attn_utils.allocate_kv_cache = allocate_kv_cache_main

# vLLM #57169's packed-KV heuristic reads Ascend layerwise alias layouts
# (`layer_stride == 0`) as block-outermost packing and drops the kernel-block
# split, so correct the selection before `init_attn_backend` consumes it.
vllm.v1.worker.gpu.attn_utils.prepare_kernel_block_sizes = prepare_ascend_kernel_block_sizes

# vLLM main (#53781) routes init_kv_cache through bind_kv_cache_to_layers,
# which Ascend overrides with direct raw-allocation binding.
vllm.v1.worker.gpu.attn_utils.bind_kv_cache_to_layers = bind_kv_cache_to_layers

# ``vllm.v1.worker.utils`` is the binding source for the 310P V2 model runner
# (``vllm_ascend/_310p/worker/v2/model_runner.py``, which imports
# ``bind_kv_cache`` by name from it). Installing the shared Ascend
# implementations here keeps it working without a runner-specific patch package.
v1_worker_utils.bind_kv_cache = bind_kv_cache
v1_worker_utils.bind_kv_cache_to_layers = bind_kv_cache_to_layers

if vllm_version_is("0.34.0"):
    vllm.v1.worker.gpu.model_runner.get_kv_cache_spec = get_kv_cache_spec
else:
    from vllm_ascend.worker.v2.attn_utils import get_kv_cache_layer_configs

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


if hasattr(v1_worker_utils.AttentionGroup, "map_kv_cache_to_kernel_blocks"):
    _original_map_kv_cache_to_kernel_blocks = v1_worker_utils.AttentionGroup.map_kv_cache_to_kernel_blocks

    def _map_kv_cache_to_kernel_blocks(
        self: v1_worker_utils.AttentionGroup,
        kv_cache: torch.Tensor,
    ):
        # Ascend HiSparse prepare_kv_cache_views converts C8 indexers to
        # (key, scale), Mamba caches to [conv, ssm], and single-layer DSpark
        # draft caches to kernel-granular strided views before bind_kv_caches.
        if not isinstance(kv_cache, torch.Tensor):
            return kv_cache
        if (
            getattr(self.kv_cache_spec, "is_draft", False)
            and self.kernel_block_size is not None
            and kv_cache.ndim >= 2
            and kv_cache.shape[1] == self.kernel_block_size
        ):
            return kv_cache
        return _original_map_kv_cache_to_kernel_blocks(self, kv_cache)

    v1_worker_utils.AttentionGroup.map_kv_cache_to_kernel_blocks = _map_kv_cache_to_kernel_blocks  # type: ignore[method-assign]


try:
    import vllm.v1.hisparse.binding as _hisparse_binding

    if not getattr(_hisparse_binding.allocate_hisparse_kv_caches, "_ascend_draft_slab_wrapped", False):
        _original_allocate_hisparse_kv_caches = _hisparse_binding.allocate_hisparse_kv_caches

        def _allocate_hisparse_kv_caches(
            kv_cache_config,
            device,
            layout,
            kernel_block_sizes,
            host_pool,
            allocate=None,
        ):
            # Single-layer DSpark draft groups pack p kernel slots evenly across
            # the shared BLHNC slab (slot_stride = block_stride // p). Core's
            # create_kv_cache_views rejects ratio > 1 when block_stride !=
            # dense_page_size, so view at manager granularity here and let
            # AscendHiSparseBackend.prepare_kv_cache_views emit the kernel views.
            alloc_kernel_sizes = list(kernel_block_sizes)
            for gid, group in enumerate(kv_cache_config.kv_cache_groups):
                if (
                    gid < len(alloc_kernel_sizes)
                    and not group.host_resident
                    and len(group.layer_names) == 1
                    and getattr(group.kv_cache_spec, "is_draft", False)
                    and alloc_kernel_sizes[gid] != group.kv_cache_spec.block_size
                ):
                    alloc_kernel_sizes[gid] = group.kv_cache_spec.block_size
            return _original_allocate_hisparse_kv_caches(
                kv_cache_config,
                device,
                layout,
                alloc_kernel_sizes,
                host_pool,
                allocate=allocate,
            )

        _allocate_hisparse_kv_caches._ascend_draft_slab_wrapped = True  # type: ignore[attr-defined]
        _hisparse_binding.allocate_hisparse_kv_caches = _allocate_hisparse_kv_caches
except ImportError:
    pass
