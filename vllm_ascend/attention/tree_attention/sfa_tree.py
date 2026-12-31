# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention.indexer import (
    AscendSFAIndexerMetadata,
    QLIMetadata,
    QLIMetadataBuffers,
    QLIMetadataConfig,
    get_qli_metadata,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.tree_attention.common_tree import ancestor_mask, max_decode_width
from vllm_ascend.attention.tree_attention.dsa_layout import PAGE, IndexerCacheTensors, TreeIndexPlan, index_rows
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.spec_decode.tree.dsa_tree import (
    fill_index_plan,
    restore_topk_,
    stage_index_keys_,
)


@dataclass
class TreeTopKSelector:
    plan: TreeIndexPlan
    first_page: int
    scratch_rows: int
    view: AscendSFAIndexerMetadata
    indexer_caches: dict[str, IndexerCacheTensors]

    def __call__(self, q_li, weights, indexer, metadata, q_li_scale):
        if q_li_scale is None or not indexer.enable_sparse_li_c8 or indexer.enable_sparse_li_c4:
            raise ValueError("GLM DSA MegaTree requires the A5 FP8 lightning indexer")
        cache = self.indexer_caches[indexer.k_cache.prefix]
        stage_index_keys_(cache, self.plan, self.first_page, self.scratch_rows)
        shape = (-1, indexer.n_head, indexer.head_dim)
        indices = indexer.select_local_topk(q_li, q_li_scale, shape, weights, cache, self.view)
        return restore_topk_(indices, self.plan)


class SFATreeMetadataBuilder:
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.device = device
        self._tree_width = max_decode_width(vllm_config)
        self._nodes = torch.arange(self._tree_width, device=device)
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.plans: dict[tuple[str, int | None], TreeIndexPlan] = {}
        self.qli_buffers: dict[tuple[str, int | None], QLIMetadataBuffers] = {}
        self.mla_tables: dict[tuple[str, int | None], torch.Tensor] = {}
        self._uniform_rows: dict[tuple[int, int], torch.Tensor] = {}

    def reset(self) -> None:
        self.plans.clear()
        self.qli_buffers.clear()
        self.mla_tables.clear()

    def _rows(self, batch, padded: int, dummy: bool) -> torch.Tensor | None:
        if dummy:
            if not padded:
                return None
            # Capture needs nonempty QLI queries, all owned by dummy request zero.
            return torch.tensor([(0, -1, i + 1, 1) for i in range(padded)], dtype=torch.int32, device=self.device)
        count = batch.num_reqs
        if count > self.max_num_reqs:
            raise ValueError("GLM tree verification exceeds its private index page reservation")
        widths = batch.num_scheduled_tokens[:count]
        uniform = not batch.has_prefill and (widths == self._tree_width).all()
        # Unpadded eager and graph steps have the same immutable row coordinates.
        key = (count, padded or count * self._tree_width)
        if uniform and key in self._uniform_rows:
            return self._uniform_rows[key]
        prefills = batch.is_prefilling_np[:count]
        if not padded and not ((widths > 1) & ~prefills).any():
            return None
        rows = index_rows(map(int, widths), map(bool, prefills), padded, self.device, tree_width=self._tree_width)
        if uniform:
            self._uniform_rows[key] = rows
        return rows

    def prepare_step(
        self,
        batch,
        cudagraph_mode: CUDAGraphMode,
        first_page: int,
        indexer_caches: dict[str, IndexerCacheTensors],
        *,
        for_capture: bool,
    ) -> "SFATreeStep | None":
        # FULL capture uses runtime mode NONE. Eager steps share one slot per group.
        stable = for_capture or cudagraph_mode == CUDAGraphMode.FULL
        padded = batch.num_tokens_after_padding if stable else 0
        dummy = for_capture or batch.is_dummy
        rows = self._rows(batch, padded, dummy)
        if rows is None:
            return None
        if dummy:
            visibility = batch.seq_lens.new_zeros((1, self._tree_width, self._tree_width), dtype=torch.bool)
        else:
            parents = batch.spec_tree_parents
            if parents is None or parents[: batch.num_reqs].shape != (batch.num_reqs, self._tree_width):
                raise ValueError("Missing or inconsistent tree parents for GLM verification")
            visibility = ancestor_mask(parents[: batch.num_reqs], self._nodes)
        bucket = rows.shape[0] if stable else None
        return SFATreeStep(self, rows, visibility, first_page, indexer_caches, bucket)


@dataclass
class SFATreeStep:
    builder: SFATreeMetadataBuilder
    rows: torch.Tensor
    visibility: torch.Tensor
    first_page: int
    indexer_caches: dict[str, IndexerCacheTensors]
    bucket: int | None
    inputs: QLIMetadata | None = None

    def prepare_qli(self, name: str, meta: AscendSFAIndexerMetadata, config: QLIMetadataConfig) -> None:
        if meta.block_size != PAGE or config.quant_mode != 1:
            raise ValueError("Expected A5 FP8 QLI metadata for GLM tree verification")
        rows, builder = self.rows, self.builder
        # Eager row counts vary with truncated trees and mixed prefill. Keep
        # one reusable table per group so 1M page tables do not accumulate.
        key = (name, self.bucket)
        plan = builder.plans.get(key)
        shape = (rows.shape[0], meta.block_table.shape[1])
        if self.bucket is None and plan is not None and plan.block_table.shape != shape:
            plan = None
        # Capture must stage every row that can become live on replay. Rows beyond
        # the request limit times tree width are always padding and need no pages.
        scratch_rows = min(rows.shape[0], builder.max_num_reqs * self.visibility.shape[1])
        plan = fill_index_plan(
            rows, self.visibility, meta.seq_lens, meta.block_table, self.first_page, plan, scratch_rows=scratch_rows
        )
        builder.plans[key] = plan
        op = DeviceOperator.get_indexer_metadata_op()
        if self.bucket is not None:
            # QLI includes the entire padded capture bucket, even for a single request.
            if key not in builder.qli_buffers:
                builder.qli_buffers[key] = QLIMetadataBuffers(config, self.bucket)
            inputs = builder.qli_buffers[key].build(key, F.pad(plan.ends, (1, 0)), plan.lengths, op)
        else:
            # There are no replay addresses to preserve for eager attention.
            inputs = get_qli_metadata(None, config, plan.ends, plan.lengths, op)
        # Cache writes retain their request-level slots and metadata. Only QLI
        # reads the private pages through this group-local selection view.
        view = replace(
            meta,
            block_table=plan.block_table,
            actual_seq_lengths_query=plan.ends,
            actual_seq_lengths_key=plan.lengths,
            qli_inputs=inputs,
        )
        meta.topk_selector = TreeTopKSelector(plan, self.first_page, scratch_rows, view, self.indexer_caches)
        # All groups share the logical row order. Their physical pages and QLI outputs stay separate.
        if self.inputs is None:
            self.inputs = inputs

    def apply_sfa_views(self, result: dict[str, Any]) -> None:
        rows, inputs = self.rows, self.inputs
        if inputs is None:
            raise RuntimeError("GLM tree verification requires FP8 indexer metadata")

        # IndexShare publishes packed offsets. SFA therefore needs the original
        # MLA page IDs, with the same per-branch lengths for BF16 and FP8 KV.
        owners = rows[:, 0].to(torch.int64).contiguous()
        views = {}
        for name, meta in result.items():
            if not isinstance(meta, AscendSFAMetadata):
                continue
            if id(meta) not in views:
                key = (name, self.bucket)
                shape = (rows.shape[0], meta.block_table.shape[1])
                table = self.builder.mla_tables.get(key)
                if table is None or (self.bucket is None and table.shape != shape):
                    table = self.builder.mla_tables[key] = meta.block_table.new_empty(shape)
                if table.shape != shape:
                    raise RuntimeError("GLM tree page table changed within a capture bucket")
                torch.index_select(meta.block_table, 0, owners, out=table)
                views[id(meta)] = replace(
                    meta,
                    block_table=table,
                    query_start_loc=inputs.query_start_loc,
                    cum_query_lens=inputs.query_start_loc[1:],
                    seq_lens=inputs.seq_lens,
                    seq_lens_cpu=None,
                )
            result[name] = views[id(meta)]
        if not views:
            raise RuntimeError("GLM tree verification requires sparse MLA metadata")
