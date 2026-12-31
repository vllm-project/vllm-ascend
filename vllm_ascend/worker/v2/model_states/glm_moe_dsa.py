# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata

from vllm_ascend.attention.tree_attention.dsa_layout import PAGE, IndexerCacheTensors, indexer_scratch_blocks
from vllm_ascend.attention.tree_attention.sfa_tree import SFATreeMetadataBuilder, SFATreeStep
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.worker.utils import iter_kv_cache_copy_tensors
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import AscendKeyValueCommit


class GlmTreeState:
    def __init__(self) -> None:
        self.path: torch.Tensor | None = None
        self.slot_mappings: torch.Tensor | None = None
        self.kv = AscendKeyValueCommit(self)
        self.indexer_caches: dict[str, IndexerCacheTensors] = {}
        self._indexer_views: dict[int, tuple[IndexerCacheTensors, IndexerCacheTensors]] = {}

    def bind_kv_caches(self, vllm_config, kv_cache_config, model):
        # A single group can contain the target MLA, indexer and draft.
        # Select the target modules before looking at per-layer cache roles.
        layers = vllm_config.compilation_config.static_forward_context
        targets = {id(module): module for module in model.modules()}
        caches = {}
        logical = kv_cache_config.num_blocks
        total = logical + indexer_scratch_blocks(vllm_config)
        indexers = {}
        views = {}
        for group in kv_cache_config.kv_cache_groups:
            for name, spec in get_group_layer_layouts(group).items():
                owner = id(layers.get(name))
                if owner not in targets or getattr(spec, "is_draft", False):
                    continue
                if not isinstance(spec, MLAAttentionSpec) or spec.tokens_per_state != 1:
                    continue
                if spec.cache_role not in (None, SparseCacheRole.SPARSE, SparseCacheRole.INDEXER):
                    continue
                raw = targets[owner].kv_cache
                # Packed MLA can have an empty value plane.
                cache = tuple(t for t in iter_kv_cache_copy_tensors((raw,)) if t.numel())
                if not cache:
                    raise ValueError(f"{name}: missing sparse cache storage")
                if isinstance(spec, AscendSFAIndexerCacheSpec) or spec.cache_role == SparseCacheRole.INDEXER:
                    # Recover this owner's full allocation only for its previously published pair.
                    previous = self._indexer_views.get(owner)
                    if previous is not None and raw is previous[1] and len(cache) == 2:
                        cache = previous[0]
                    # Only tree selection can address private pages. The ordinary
                    # writer, zeroer and commit share the scheduler-owned prefix.
                    if (
                        len(cache) != 2
                        or cache[0].shape != (total, PAGE, 1, 128)
                        or cache[1].shape != (total, PAGE, 1, 1)
                        or cache[0].dtype != torch.float8_e4m3fn
                        or cache[1].dtype != torch.float32
                        or not all(t.is_contiguous() for t in cache)
                    ):
                        raise ValueError(f"{name}: expected {total} contiguous FP8 key and FP32 scale pages")
                    if owner not in views:
                        views[owner] = cache, (cache[0][:logical], cache[1][:logical])
                    indexers[name], cache = views[owner]
                if any(t.ndim < 3 or group.block_size % t.shape[1] for t in cache):
                    raise ValueError(f"{name}: invalid sparse cache page size")
                if any(t.shape[0] * t.shape[1] < logical * group.block_size for t in cache):
                    raise ValueError(f"{name}: sparse cache does not cover the scheduler's pages")
                # Reinterpret FP8, embedded RoPE bytes and scales without conversion.
                caches[name] = [t.view(torch.int32) for t in cache]

        config = vllm_config.model_config.hf_text_config
        expected = getattr(config, "indexer_types", None)
        if not indexers or len(caches) - len(indexers) != config.num_hidden_layers:
            raise ValueError("Incomplete GLM target or indexer cache bindings")
        if expected and len(indexers) != expected.count("full"):
            raise ValueError("GLM cache bindings do not match the configured full indexers")
        self.kv.bind_kv_caches(kv_cache_config, caches)
        for owner, (_, view) in views.items():
            targets[owner].kv_cache = view
        self.indexer_caches = indexers
        self._indexer_views = views
        self.path = self.slot_mappings = None


@dataclass
class _TreeAttnMetadata(ModelSpecificAttnMetadata):
    base: ModelSpecificAttnMetadata | None
    step: SFATreeStep

    def get_extra_common_attn_kwargs(self, kv_cache_group_id, num_reqs):
        kwargs = self.base.get_extra_common_attn_kwargs(kv_cache_group_id, num_reqs) if self.base is not None else {}
        return {**kwargs, "prepare_qli": self.step.prepare_qli}

    def get_extra_attn_kwargs(self, attn_metadata_builder, num_reqs):
        return self.base.get_extra_attn_kwargs(attn_metadata_builder, num_reqs) if self.base is not None else {}


class AscendTreeDSAModelState(AscendModelState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tree = GlmTreeState()
        self._sfa_tree = SFATreeMetadataBuilder(self.vllm_config, self.device)

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self.tree.bind_kv_caches(self.vllm_config, kv_cache_config, self.model)
        self._first_slot = block_tables.block_sizes_tensor[:, None]
        self._end_slot = self._first_slot * kv_cache_config.num_blocks
        self._sfa_tree.reset()

    def commit_tree_step(self, input_batch, num_sampled):
        self.tree.path = input_batch.spec_tree_path
        if self.tree.path is None:
            return
        # Exclude null and private pages without modifying the runner's graph buffers.
        slots = self.slot_mappings
        self.tree.slot_mappings = torch.where((slots >= self._first_slot) & (slots < self._end_slot), slots, -1)
        self.tree.kv.commit(input_batch, num_sampled)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ) -> dict[str, Any]:
        # The next proposal must only consume a path accepted in this step.
        self.tree.path = self.tree.slot_mappings = None
        step = self._sfa_tree.prepare_step(
            input_batch, cudagraph_mode, kv_cache_config.num_blocks, self.tree.indexer_caches, for_capture=for_capture
        )
        if step is not None:
            model_specific_attn_metadata = _TreeAttnMetadata(model_specific_attn_metadata, step)

        result = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if step is not None:
            step.apply_sfa_views(result)
        return result
