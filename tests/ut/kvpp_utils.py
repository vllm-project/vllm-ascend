# SPDX-License-Identifier: Apache-2.0
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from vllm.config import ParallelConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.cache_fixtures import fixture_policy
from vllm_ascend.attention.kv_cache_binding import KVCacheViewMixin
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.worker.kv_cache_placement import (
    apply_kvpp_kv_cache_plan,
    create_kvpp_cache_allocation_plan,
    register_kvpp_draft_layers,
)


def layer_name(index):
    return f"model.layers.{index}.self_attn.attn"


def indexer_name(index):
    return f"model.layers.{index}.self_attn.indexer.k_cache"


def _register_layers(config, specs, drafts):
    context = {name: SimpleNamespace(impl=SimpleNamespace()) for name in specs}
    config.compilation_config.static_forward_context = context
    runner = SimpleNamespace(speculator=SimpleNamespace(draft_attn_layer_names=set(drafts)))
    register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=True)


def make_kvpp_config(tp=3, pcp=1):
    speculative_config = SimpleNamespace(
        method="mtp",
        num_speculative_tokens_per_batch_size=None,
    )
    speculative_config.use_eagle = lambda: speculative_config.method in ("eagle", "eagle3", "mtp", "dflash", "dspark")
    speculative_config.uses_target_hidden_states = speculative_config.use_eagle()
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(),
        additional_config={"enable_kvpp": True},
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_hidden_layers=17, num_nextn_predict_layers=1, model_type="glm_moe_dsa"),
            hf_text_config=SimpleNamespace(num_hidden_layers=17, num_nextn_predict_layers=1, model_type="glm_moe_dsa"),
            enforce_eager=True,
            use_mla=True,
            is_hybrid=False,
        ),
        speculative_config=speculative_config,
        kv_transfer_config=None,
        quant_config=None,
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    _register_layers(config, make_kvpp_specs(), [layer_name(17)])
    return config


def make_kvpp_specs():
    # PP-local targets have uneven sizes; MTP is larger than every target.
    specs = {
        layer_name(index): AscendMLAAttentionSpec(
            block_size=2, num_kv_heads=1, head_size=size // 2, dtype=torch.int8, cache_sparse_sfa_c8=True
        )
        for index, size in zip(range(9, 18), (32, 48, 64, 32, 48, 64, 32, 48, 96))
    }
    specs[indexer_name(11)] = AscendSFAIndexerCacheSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    return specs


def make_dspark_kvpp_case(tp=3, draft_names=None):
    config = make_kvpp_config(tp)
    config.speculative_config.method = "dspark"
    config.speculative_config.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=3))
    config.speculative_config.num_speculative_tokens = 7
    config.model_config.get_total_num_hidden_layers = lambda: 17
    specs = make_kvpp_specs()
    del specs[layer_name(17)]
    # Qwen3 DSpark numbers its layers after the target. Its layer count is
    # independent of the target's one MTP layer and of the draft token count.
    drafts = tuple(draft_names) if draft_names is not None else tuple(layer_name(i) for i in range(17, 20))
    for name in drafts:
        specs[name] = AttentionSpec(block_size=2, num_kv_heads=2, head_size=8, dtype=torch.float16)
    _register_layers(config, specs, drafts)
    return config, specs, drafts


def make_layer_cache_configs(specs, draft_names=(), manager_config=None):
    if manager_config is not None:
        return {
            name: KVCacheLayerConfig(manager_config, spec, is_draft=name in draft_names) for name, spec in specs.items()
        }

    return {
        name: KVCacheLayerConfig(
            fixture_policy(spec), spec, is_draft=name in draft_names or getattr(spec, "is_draft", False)
        )
        for name, spec in specs.items()
    }


def project_cache_groups(groups, local_names):
    """Apply the same pipeline projection as Core on both supported vLLM versions."""
    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.35.0"):
        from vllm.v1.core.kv_cache_planning import _project_kv_cache_groups_to_worker

        return _project_kv_cache_groups_to_worker(groups, dict.fromkeys(local_names))
    names = set(local_names)
    return [group.for_layers(names) for group in groups]


def cache_block_bytes(runtime, groups):
    from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder

    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    return _pool_bytes_per_block_from_builder(AscendKVCacheConfigBuilder(), runtime, groups)


def make_cache_config(specs, num_blocks=3, manager_config=None):
    kv_cache_tensors = [
        KVCacheTensor(
            size=num_blocks * spec.page_size_bytes,
            layers=[name],
            offset=0,
            layer_stride=spec.page_size_bytes,
            block_stride=spec.page_size_bytes,
        )
        for name, spec in specs.items()
    ]
    first = next(iter(specs.values()))
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs=dict(specs),
                manager_config=manager_config or FullAttentionManager.config(),
                block_size=first.block_size,
                dcp_sharded=first.dcp_sharded,
            )
        ],
    )


class ManualExecutor:
    """Execute submitted work explicitly, without threads or fake Future.result."""

    def __init__(self, **_kwargs):
        self.pending: deque[tuple[Future[None], Callable[..., None], tuple[Any, ...]]] = deque()
        self.submitted = []

    def submit(self, fn, *args):
        future: Future[None] = Future()
        self.pending.append((future, fn, args))
        self.submitted.append((future, args))
        return future

    def run_next(self):
        future, fn, args = self.pending.popleft()
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)


def attach_kvpp_backends(layers, specs, *, drafts=()):
    for name, spec in specs.items():
        layer = layers.get(name)
        if layer is None:
            layer = SimpleNamespace(prefix=name)
            layers[name] = layer
        if not hasattr(layer, "get_attn_backend"):

            def _bind_view(layer, page, s, config=None, *, size=None, sp=spec):
                del size
                num_blocks = (
                    config.num_blocks if config is not None and hasattr(config, "num_blocks") else page.shape[0]
                )
                layer.bind_kv_cache((page.view(torch.int8).reshape(num_blocks, sp.page_size_bytes),))

            def make_backend(**attrs):
                return type("KVPPBackend", (KVCacheViewMixin,), attrs)

            common_backend_attrs = dict(
                get_supported_kernel_block_sizes=lambda _spec=None: [2],
                get_supported_kernel_block_sizes_for_layers=lambda _spec=None, _names=None: [2],
                uses_contiguous_cache_components=True,
            )
            if name in drafts:

                def _draft_bind(layer, page, s, config=None, *, size=None, sp=spec):
                    del size
                    num_blocks = (
                        config.num_blocks if config is not None and hasattr(config, "num_blocks") else page.shape[0]
                    )
                    half = sp.page_size_bytes // 2
                    # Core exposes BHNC over LBNHC storage. Flatten in physical
                    # order so the draft writes always target the allocated pool.
                    flat = page.transpose(1, 2).view(torch.int8).view(num_blocks, sp.page_size_bytes)
                    layer.bind_kv_cache((flat[:, :half], flat[:, half:]))

                backend = make_backend(
                    full_cls_name=lambda n=name: f"mock.KVPPDraftBackend.{n}",
                    bind_kv_cache=staticmethod(_draft_bind),
                    **common_backend_attrs,
                )
            elif name.endswith("indexer.k_cache"):

                def _indexer_bind(layer, page, s, config=None, *, size=None, sp=spec):
                    del size
                    num_blocks = (
                        config.num_blocks if config is not None and hasattr(config, "num_blocks") else page.shape[0]
                    )
                    key_bytes = sp.head_size * sp.block_size
                    scale_bytes = sp.scale_dim * sp.block_size * 2
                    flat = page.view(torch.int8).reshape(num_blocks, sp.page_size_bytes)
                    layer.bind_kv_cache((flat[:, :key_bytes], flat[:, key_bytes : key_bytes + scale_bytes]))

                backend = make_backend(
                    full_cls_name=lambda n=name: f"mock.KVPPIndexerBackend.{n}",
                    bind_kv_cache=staticmethod(_indexer_bind),
                    **common_backend_attrs,
                )
            else:
                backend = make_backend(
                    full_cls_name=lambda n=name: f"mock.KVPPMainBackend.{n}",
                    bind_kv_cache=staticmethod(_bind_view),
                    **common_backend_attrs,
                )
            layer.get_attn_backend = lambda b=backend: b


def allocate_kvpp_test_cache(config, specs, rank, *, num_blocks=3, drafts=()):
    """Bind the physical plan to CPU tensors using the worker's native allocator."""
    from tests import kv_cache_utils as cache_storage

    context = config.compilation_config.static_forward_context
    attach_kvpp_backends(context, specs, drafts=drafts)
    plan = create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs, drafts), rank)
    cache = apply_kvpp_kv_cache_plan(make_cache_config(specs, num_blocks), plan)
    with (
        patch.object(cache_storage, "get_current_vllm_config", return_value=config),
        patch.object(cache_storage, "get_layers_from_vllm_config", return_value=context),
    ):
        tensors = cache_storage.allocate_cache(cache, torch.device("cpu"), KVCacheLayout.LBNHC, [2])
    return plan, cache, tensors


def make_attention_cache_case(packed, *, mla_cache_layout: str | None = None):
    from vllm.model_executor.layers.attention import MLAAttention

    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
    from vllm_ascend.attention.mla_v1 import AscendMLABackend
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend

    dense_mla = mla_cache_layout is not None
    backend = AscendMLABackend if dense_mla else AscendSFABackend
    specs, layers = {}, {}
    for index, dims, packed_dim in ((9, (8, 4), 16), (10, (4, 4), 24), (11, (8, 4), 16)):
        name = layer_name(index)
        specs[name] = AscendMLAAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=packed_dim if packed else sum(dims),
            dtype=torch.int8 if packed else torch.bfloat16,
            kv_lora_rank=dims[0],
            qk_rope_head_dim=dims[1],
            cache_sparse_sfa_c8=packed,
            mla_cache_layout=mla_cache_layout,
            contiguous_cache_components=mla_cache_layout != "token_interleaved",
        )
        layer = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(layer)
        layer.kv_lora_rank, layer.qk_rope_head_dim = dims
        layer.num_heads = 1
        layer.kv_sharing_target_layer_name = None
        layer.get_attn_backend = lambda b=backend: b
        layers[name] = layer
    if not dense_mla:
        name = indexer_name(9)
        specs[name] = AscendSFAIndexerCacheSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
        )
        layers[name] = SimpleNamespace(
            num_heads=1, kv_sharing_target_layer_name=None, get_attn_backend=lambda: AscendSFAIndexerBackend
        )
    config = make_kvpp_config(2)
    config.speculative_config = None
    # The sparse-SFA-C8 reshape resolves the cache dtype from cache_config,
    # and the packed MLA caches are int8; "auto" would fall back to the model
    # dtype and fail on this fake config.
    config.cache_config.cache_dtype = "int8" if packed else "auto"
    model_type = "deepseek_v3" if dense_mla else "glm_moe_dsa"
    config.model_config.hf_config.model_type = model_type
    config.model_config.hf_text_config.model_type = model_type
    return config, specs, layers


def cache_model_config(model_cls, **kwargs):
    """Expose a model's real grouping hooks through Core's registry interface."""
    from vllm.model_executor.models.interfaces import supports_kv_cache_grouping

    return SimpleNamespace(
        supports_kv_cache_grouping=supports_kv_cache_grouping(model_cls),
        architectures=[model_cls.__name__],
        registry=SimpleNamespace(resolve_model_cls=lambda *_: (model_cls, model_cls.__name__)),
        **kwargs,
    )
