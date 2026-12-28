# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM DSA target state for DFlash2 tree verification on Model Runner V2."""

from dataclasses import dataclass, replace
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
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.tree_attention.dsa_layout import (
    PAGE,
    WIDTH,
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
from vllm_ascend.worker.v2.model_states.tree_sampling import TreeSamplingMixin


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
    """Disjoint graph key for the same W16 input and output shapes."""


class AscendTreeDSAModelState(TreeSamplingMixin, AscendModelState):
    """Keep standard RoPE and KV writes with branch-aware sparse selection and attention."""

    supports_sharded_verify = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Eight FP32 rows per vocabulary shard occupy 619,520 bytes for
        # GLM-5.3 TP8. Keep prompt-logprob gathers on the small-message path.
        self.model.logits_processor.max_gather_rows = 8
        self._plans: dict[tuple[str, int], TreeIndexPlan] = {}
        self._qli_buffers: dict[str, QLIMetadataBuffers] = {}
        self._mla_tables: dict[tuple[str, int], torch.Tensor] = {}
        self._uniform_rows: dict[tuple[int, int], torch.Tensor] = {}
        self._reported_widths: set[tuple[int, bool]] = set()
        self._reported_shards = False
        config = self.vllm_config
        parallel = config.parallel_config
        self._short_enabled = (
            self.max_num_reqs <= 8
            and parallel.tensor_parallel_size == 8
            and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
            and parallel.decode_context_parallel_size == parallel.prefill_context_parallel_size == 1
            and config.cache_config.cache_dtype == "fp8"
            and config.lora_config is None
            and not config.scheduler_config.async_scheduling
            and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and not self.full_graph_returns_outputs()
        )
        self._short_keys: dict[BatchExecutionDescriptor, ShortIndexGraph] = {}
        self._short_indices: torch.Tensor | None = None
        self._capturing_short = False
        self._short_replay = None
        self._reported_direct = set()

    def capture_tree_index_graphs(self, manager, capture_pass):
        """Capture one alternative per W16 bucket with the existing graph pool.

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
            if d.uniform_token_count == WIDTH and d.num_tokens <= 128 and d.num_ubatches == 1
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
            raise RuntimeError("W16 short index graph does not match the prepared batch")
        return self._short_keys[desc]

    def _short_indices_for_step(self, batch, plan, full, for_capture):
        if not self._short_enabled:
            return None
        if for_capture:
            if not self._capturing_short:
                return None
        else:
            if not short_tree_possible(batch):
                return None
            if full:
                if batch.tree_target_graph_desc not in self._short_keys:
                    return None
                self._short_replay = batch.tree_target_graph_desc
        total = batch.num_tokens_after_padding
        # Only one target step is in flight. Graph variants share the
        # largest input buffer; a large eager prefill must not rebind it.
        if for_capture or full:
            if self._short_indices is None:
                self._short_indices = plan.ends.new_empty((self.max_num_reqs * WIDTH, 1, 2048))
            if total > self._short_indices.shape[0]:
                raise RuntimeError("W16 short index graph exceeds its capture capacity")
            slots = self._short_indices[:total]
        else:
            slots = plan.ends.new_empty((total, 1, 2048))
        return short_tree_topk_(slots, plan)

    def sample_sharded_verify(self, hidden_states, input_batch, sampler):
        """Run the GLM head with its normal processor and exchange only winners."""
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
        return sampler(logits[:, :valid], input_batch, first_token=shard.org_vocab_start_index)

    def _rows(self, batch, full: bool, for_capture: bool):
        count = batch.num_reqs
        padded = batch.num_tokens_after_padding if full or for_capture else 0
        if for_capture or batch.is_dummy:
            if not padded:
                return None  # Profile runs have no live tree or decode graph.
            # CANN may reject an empty QLI launch at capture time. Create
            # one query per padded token, sharing the first dummy sequence.
            # Replay refreshes every tensor before any real target execution.
            dummy = index_rows((1,) * padded, (False,) * padded, padded, self.device)
            dummy[:, 0] = 0
            return dummy
        widths = tuple(int(x) for x in batch.num_scheduled_tokens[:count])
        prefills = tuple(bool(x) for x in batch.is_prefilling_np[:count])
        if not padded and not any(n > 1 and not p for n, p in zip(widths, prefills, strict=True)):
            return None
        if not any(prefills) and widths == (WIDTH,) * count:
            key = (count, padded)
            if key not in self._uniform_rows:
                self._uniform_rows[key] = index_rows(widths, prefills, padded, self.device)
            return self._uniform_rows[key]
        return index_rows(widths, prefills, padded, self.device)

    def _selector(self, name, meta, rows, visibility, first_page):
        if meta.block_size != PAGE or meta.qli_inputs is None or meta.qli_inputs.config.quant_mode != 1:
            raise ValueError("Expected A5 FP8 QLI metadata for GLM tree verification")
        if rows.shape[0] > WIDTH * self.max_num_reqs:
            raise ValueError("GLM tree verification exceeds its private index page reservation")
        key = (name, rows.shape[0])
        plan = fill_index_plan(rows, visibility, meta.seq_lens, meta.block_table, first_page, self._plans.get(key))
        self._plans[key] = plan
        if name not in self._qli_buffers:
            self._qli_buffers[name] = QLIMetadataBuffers(meta.qli_inputs.config, WIDTH * self.max_num_reqs)
        inputs = self._qli_buffers[name].build(
            key, F.pad(plan.ends, (1, 0)), plan.lengths, DeviceOperator.get_indexer_metadata_op()
        )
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
        rows = self._rows(input_batch, full, for_capture)
        if rows is None or rows.shape[0] == 0:
            return result
        tree = input_batch.tree_layout
        if tree is None:
            if not (for_capture or input_batch.is_dummy):
                raise RuntimeError("Missing GLM tree layout for verification")
            visibility = rows.new_zeros((self.max_num_reqs, WIDTH - 1, WIDTH - 1), dtype=torch.bool)
        else:
            visibility = tree.visibility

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
            selector = self._selector(name, meta, rows, visibility, kv_cache_config.num_blocks)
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
            logger.info("GLM tree ordered W16 slots active: FULL=%s", full)
            self._reported_direct.add(full)
        for name, meta in mla.values():
            key = (name, rows.shape[0])
            if self.vllm_config.cache_config.cache_dtype != "fp8" or meta.pcp_partitioned or meta.block_size != PAGE:
                meta.trim_tree_padding = True
                meta.tree_sfa_rows = None
                continue
            # TND causal length is now prefix + depth + 1 for every node.
            # No sibling or trailing sentinel participates in softmax.
            view = TreeSFARows.build(rows, plan, meta.block_table, self._mla_tables.get(key))
            self._mla_tables[key] = view.block_table
            meta.tree_sfa_rows = view if direct is None else replace(view, ordered_slots=direct)
            # The plugin's A5 MIX implementation can merge ordered KV reads
            # when the tree slots are known. Retain the SDK route for the
            # scored Top-K path. Both consume the same per-node page view.
            meta.trim_tree_padding = direct is not None
        if not (for_capture or input_batch.is_dummy) and input_batch.num_draft_tokens:
            count = input_batch.num_reqs
            if (count, full) not in self._reported_widths:
                logger.info(
                    "GLM DSA tree verification: %d requests, %d QLI sequences, FULL=%s, QSFA row views=%s",
                    count,
                    len(rows),
                    full,
                    all(m.tree_sfa_rows is not None for _, m in mla.values()),
                )
                self._reported_widths.add((count, full))
        return result
