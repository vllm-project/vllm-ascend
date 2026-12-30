# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM DSA target state for DFlash2 tree verification on Model Runner V2."""

from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.attention.indexer import (
    INDEXER_K_CACHE_SLOT,
    INDEXER_SCALE_CACHE_SLOT,
    AscendSFAIndexerMetadata,
    QLIMetadata,
    QLIMetadataBuffers,
    get_qli_metadata,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.tree_attention.common_tree import max_decode_width
from vllm_ascend.attention.tree_attention.dsa_layout import (
    PAGE,
    TreeIndexPlan,
    TreeSFARows,
    index_rows,
    short_tree_possible,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.spec_decode.tree.dsa_tree import (
    fill_index_plan,
    restore_topk_,
    short_tree_topk_,
    stage_index_keys_,
)
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.tree_spec_manager import TreeCommitCoordinator


@dataclass
class TreeTopKSelector:
    """Read only branch-visible keys, then publish indices for the ordinary MLA cache."""

    plan: TreeIndexPlan
    first_page: int
    qli_inputs: QLIMetadata

    @property
    def block_table(self) -> torch.Tensor:
        return self.plan.block_table

    def __call__(self, q_li, weights, indexer, metadata, q_li_scale):
        if q_li_scale is None or not indexer.enable_sparse_li_c8 or indexer.enable_sparse_li_c4:
            raise ValueError("GLM DSA MegaTree requires the A5 FP8 lightning indexer")
        cache = indexer.k_cache.kv_cache
        stage_index_keys_(cache, self.plan, self.first_page)
        shape = (-1, indexer.n_head, indexer.head_dim)
        indices = DeviceOperator.indexer_select_post_process(
            q_li,
            q_li_scale,
            shape,
            weights,
            cache,
            INDEXER_K_CACHE_SLOT,
            INDEXER_SCALE_CACHE_SLOT,
            self,
            self.plan.ends,
            self.plan.lengths,
            True,
            False,
            indexer.use_torch_npu_lightning_indexer,
            topk=indexer.topk_tokens,
        )
        return restore_topk_(indices, self.plan)


@dataclass(frozen=True)
class ShortIndexGraph(BatchExecutionDescriptor):
    """Disjoint graph key for the same tree input and output shapes."""


class AscendTreeDSAModelState(AscendModelState):
    """Keep standard RoPE and KV writes with branch-aware sparse selection and attention."""

    supports_sharded_verify = True

    def bind_tree_commit(self, runner):
        self.tree_commit = TreeCommitCoordinator(runner)
        return self.tree_commit.sampling

    def commit_tree_step(self, input_batch, num_sampled):
        """Commit the accepted sparse cache rows before vLLM advances the KV cursor."""
        self.tree_commit.commit(input_batch)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Eight FP32 rows per vocabulary shard occupy 619,520 bytes for
        # GLM-5.3 TP8. Keep prompt-logprob gathers on the small-message path.
        self.model.logits_processor.max_gather_rows = 8
        self._plans: dict[tuple[str, int | None], TreeIndexPlan] = {}
        self._qli_buffers: dict[str, QLIMetadataBuffers] = {}
        self._mla_tables: dict[tuple[str, int | None], torch.Tensor] = {}
        self._uniform_rows: dict[tuple[int, int], torch.Tensor] = {}
        self._reported_shards = False
        config = self.vllm_config
        self._tree_width = max_decode_width(config)
        self._max_index_rows = self.max_num_reqs * self._tree_width
        parallel = config.parallel_config
        # TreeSpecConfig validates the common request, scheduling and parallelism limits.
        self._short_enabled = (
            parallel.tensor_parallel_size == 8
            and parallel.data_parallel_size == 1
            and config.cache_config.cache_dtype == "fp8"
            and config.lora_config is None
            and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and not self.full_graph_returns_outputs()
        )
        self._short_keys: dict[BatchExecutionDescriptor, ShortIndexGraph] = {}
        self._short_indices: torch.Tensor | None = None
        self._capturing_short = False
        self._short_replay = None
        self._reported_direct = set()

    def capture_tree_index_graphs(self, manager, capture_pass):
        """Capture one alternative per tree bucket with the existing graph pool.

        The first pass retains the original graph for the Top-K boundary and
        long contexts. Keep ordinary dispatch tables and scheduler sizes intact.
        """
        self._short_keys.clear()
        if not self._short_enabled or manager._max_full_descs_to_capture is not None:
            return
        original = manager._capture_descs
        keys = {
            d: ShortIndexGraph(**vars(d))
            for d in original.get(CUDAGraphMode.FULL, ())
            if d.uniform_token_count == self._tree_width
            and d.num_tokens <= self._max_index_rows
            and d.num_ubatches == 1
        }
        if not keys:
            return
        try:
            self._capturing_short = True
            manager._capture_descs = {CUDAGraphMode.FULL: list(keys.values())}
            capture_pass()
        finally:
            manager._capture_descs = original
            self._capturing_short = False
        self._short_keys.update(keys)
        logger.info("GLM tree short-index variants captured: %d", len(keys))

    def select_tree_index_graph(self, desc):
        expected, self._short_replay = self._short_replay, None
        if expected is None:
            return desc
        if desc != expected:
            raise RuntimeError("GLM short index graph does not match the prepared batch")
        return self._short_keys[desc]

    def _short_indices_for_step(self, batch, plan, full, for_capture):
        if not self._short_enabled:
            return None
        if not (self._capturing_short if for_capture else short_tree_possible(batch)):
            return None
        if full and not for_capture:
            if batch.tree_target_graph_desc not in self._short_keys:
                return None
            self._short_replay = batch.tree_target_graph_desc
        total = batch.num_tokens_after_padding
        # Only one target step is in flight. Graph variants share the
        # largest input buffer; a large eager prefill must not rebind it.
        if for_capture or full:
            if self._short_indices is None:
                self._short_indices = plan.ends.new_empty((self._max_index_rows, 1, 2048))
            if total > self._short_indices.shape[0]:
                raise RuntimeError("GLM short index graph exceeds its capture capacity")
            slots = self._short_indices[:total]
        else:
            slots = plan.ends.new_empty((total, 1, 2048))
        return short_tree_topk_(slots, plan)

    def sample_sharded_verify(self, hidden_states, input_batch, tree_sampler):
        """Run the GLM head with its normal processor and exchange only winners."""
        from vllm.distributed import tensor_model_parallel_all_gather

        from vllm_ascend.ops.triton.spec_decode.tree.target_sample import merge_vocab_winners, tree_target_sample
        from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode

        head = self.model.lm_head
        if head.parallel_mode != VocabParallelMode.STANDARD or head.tp_size != 8 or head.org_vocab_size > 2**24:
            raise RuntimeError("GLM distributed tree verification requires standard TP8 vocabulary sharding")
        selected = self.select_sample_hidden_states(hidden_states, input_batch)
        logits = self.model.logits_processor(head, selected, skip_gather=True)
        shard = head.shard_indices
        valid = shard.org_vocab_end_index - shard.org_vocab_start_index
        if not self._reported_shards:
            logger.info("GLM tree sharded target sampling active: %d valid vocabulary columns per local shard", valid)
            self._reported_shards = True
        sampling = tree_sampler.sampler.sampling_states
        local = tree_target_sample(
            logits[:, :valid],
            input_batch.expanded_idx_mapping,
            input_batch.positions[input_batch.logits_indices],
            sampling.temperature.gpu,
            sampling.seeds.gpu,
            first_token=shard.org_vocab_start_index,
        )
        pairs = tensor_model_parallel_all_gather(local, dim=0)
        return tree_sampler.verify(input_batch, merge_vocab_winners(pairs.view(-1, logits.shape[0], 2)))

    def _rows(self, batch, stable: bool, for_capture: bool):
        count = batch.num_reqs
        padded = batch.num_tokens_after_padding if stable else 0
        if for_capture or batch.is_dummy:
            if not padded:
                return None  # Profile runs have no live tree or decode graph.
            # CANN may reject an empty QLI launch at capture time. Create
            # one query per padded token, sharing the first dummy sequence.
            # Replay refreshes every tensor before any real target execution.
            dummy = index_rows((1,) * padded, (False,) * padded, padded, self.device, tree_width=self._tree_width)
            dummy[:, 0] = 0
            return dummy
        widths = tuple(int(x) for x in batch.num_scheduled_tokens[:count])
        prefills = tuple(bool(x) for x in batch.is_prefilling_np[:count])
        if not padded and not any(n > 1 and not p for n, p in zip(widths, prefills, strict=True)):
            return None
        uniform = not any(prefills) and widths == (self._tree_width,) * count
        key = (count, padded)
        if uniform and key in self._uniform_rows:
            return self._uniform_rows[key]
        rows = index_rows(widths, prefills, padded, self.device, tree_width=self._tree_width)
        if uniform:
            self._uniform_rows[key] = rows
        return rows

    def _selector(self, name, meta, rows, visibility, first_page, *, stable: bool):
        if meta.block_size != PAGE or meta.qli_inputs is None or meta.qli_inputs.config.quant_mode != 1:
            raise ValueError("Expected A5 FP8 QLI metadata for GLM tree verification")
        if rows.shape[0] > self._max_index_rows:
            raise ValueError("GLM tree verification exceeds its private index page reservation")
        # Eager row counts vary with truncated trees and mixed prefill. Keep
        # one reusable table per group so 1M page tables do not accumulate.
        key = (name, rows.shape[0] if stable else None)
        plan = self._plans.get(key)
        if not stable and plan is not None and plan.block_table.shape != (rows.shape[0], meta.block_table.shape[1]):
            plan = None
        plan = fill_index_plan(rows, visibility, meta.seq_lens, meta.block_table, first_page, plan)
        self._plans[key] = plan
        config = meta.qli_inputs.config
        op = DeviceOperator.get_indexer_metadata_op()
        if stable:
            if name not in self._qli_buffers:
                self._qli_buffers[name] = QLIMetadataBuffers(config, self._max_index_rows)
            inputs = self._qli_buffers[name].build(key, F.pad(plan.ends, (1, 0)), plan.lengths, op)
        else:
            # There are no replay addresses to preserve for eager attention.
            inputs = get_qli_metadata(None, config, plan.ends, plan.lengths, op)
        return TreeTopKSelector(plan, first_page, inputs)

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
        self._short_replay = None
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
        full = cudagraph_mode == CUDAGraphMode.FULL
        # vLLM prepares FULL capture metadata with runtime mode NONE.
        stable = full or for_capture
        rows = self._rows(input_batch, stable, for_capture)
        if rows is None or rows.shape[0] == 0:
            return result
        visibility = input_batch.spec_tree_visibility
        if visibility is None:
            if not (for_capture or input_batch.is_dummy):
                raise RuntimeError("Missing GLM tree layout for verification")
            budget = self._tree_width - 1
            visibility = rows.new_zeros((self.max_num_reqs, budget, budget), dtype=torch.bool)

        seen = set()
        mla = {}
        plan = None
        eligible = True
        for name, meta in result.items():
            if isinstance(meta, AscendSFAMetadata):
                mla.setdefault(id(meta), (name, meta))
                continue
            if not isinstance(meta, AscendSFAIndexerMetadata) or id(meta) in seen:
                continue
            seen.add(id(meta))
            selector = self._selector(name, meta, rows, visibility, kv_cache_config.num_blocks, stable=stable)
            meta.topk_selector = selector
            eligible = eligible and selector.qli_inputs.config.topk == 2048 and not meta.pcp_partitioned
            if plan is None:
                plan = selector.plan
        if plan is None or not mla:
            raise RuntimeError("GLM tree verification requires both indexer and sparse MLA metadata")
        direct = None
        if eligible and all(not m.pcp_partitioned and m.block_size == PAGE for _, m in mla.values()):
            direct = self._short_indices_for_step(input_batch, plan, full, for_capture)
        if self._capturing_short and direct is None:
            raise RuntimeError("GLM short-index graph capture requires the standard C8 QLI layout")
        if direct is not None and not for_capture and full not in self._reported_direct:
            logger.info("GLM tree ordered W%d slots active: FULL=%s", self._tree_width, full)
            self._reported_direct.add(full)
        for name, meta in mla.values():
            key = (name, rows.shape[0] if stable else None)
            if self.vllm_config.cache_config.cache_dtype != "fp8" or meta.pcp_partitioned or meta.block_size != PAGE:
                meta.trim_tree_padding = True
                meta.tree_sfa_rows = None
                continue
            # TND causal length is now prefix + depth + 1 for every node.
            # No sibling or trailing sentinel participates in softmax.
            table = self._mla_tables.get(key)
            if not stable and table is not None and table.shape != (rows.shape[0], meta.block_table.shape[1]):
                table = None
            view = TreeSFARows.build(rows, plan, meta.block_table, table, ordered_slots=direct)
            self._mla_tables[key] = view.block_table
            meta.tree_sfa_rows = view
            # The plugin's A5 MIX implementation can merge ordered KV reads
            # when the tree slots are known. Retain the SDK route for the
            # scored Top-K path. Both consume the same per-node page view.
            meta.trim_tree_padding = direct is not None
        return result
