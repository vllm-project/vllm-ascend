# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Qwen4-specific tree verification state; PLE is not a GDN layer."""

from copy import copy

import numpy as np
import torch

from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import AscendMambaCommit
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendTreeState


class Qwen4TreeState(AscendTreeState):
    def __init__(self, config, device, slots, depth):
        super().__init__(config, device, slots)
        self.mode = config.speculative_config.method
        if self.mode not in ("mtp", "dflash"):
            raise ValueError("Qwen4 tree state supports only MTP or DFlash trees")
        # DFlash proposals have per-request, per-step device parents. Never
        # substitute MTP's static terminal-fork geometry for those parents.
        self.parents_host = None
        self.depths_host = None
        self.max_depth = slots - 1
        if self.mode == "mtp":
            self.parents_host = tuple([-1] + list(range(depth)) + [depth - 1] * (slots - depth - 1))
            self.depths_host = tuple(range(depth + 1)) + (depth,) * (slots - depth - 1)
        self.batch = None
        self.positions = None
        self.counts_host = ()
        self.ple_transactions = []
        self.qsa_layers = []
        self.gdn_commit = AscendMambaCommit(self)
        self.prefix_caching = config.cache_config.enable_prefix_caching
        self.gdn_layers = []
        self.gdn_metadata = {}
        self.accepted_before = None
        self.spec_accepted_before = None
        from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config

        tree_config = get_tree_spec_config(config)
        self.gdn_batched_apc = bool(tree_config and tree_config.gdn_batched_apc_linearization)
        self.gdn_strided_page_copy = bool(tree_config and tree_config.gdn_strided_page_copy)
        self.gdn_apc_canonical_mode = tree_config.gdn_apc_canonical_skip if tree_config else "off"
        self.gdn_apc_canonical_rows = ()
        self.gdn_apc_results = []
        self.gdn_apc_group_key = None
        self.gdn_apc_groups = []
        self.qsa_chain_mode = tree_config.qsa_chain_segments if tree_config else "off"
        self.qsa_canonical_mode = tree_config.qsa_canonical_no_journal if tree_config else "off"
        self.qsa_deferred_state = bool(tree_config and tree_config.qsa_deferred_state)
        self.qsa_chain_plan = None
        self.qsa_chain_results = []
        self.qsa_canonical_results = []

    def record(self, batch, prefill, num_reqs, capture, slots):
        if capture:
            raise ValueError("Qwen4 tree reference verification requires eager execution")
        parents = batch.spec_tree_parents
        if (
            parents is None
            or parents.ndim != 2
            or parents.shape[0] < batch.num_reqs
            or parents.shape[1] != self.slots
            or parents.dtype not in (torch.int32, torch.int64)
            or parents.device != batch.positions.device
        ):
            raise ValueError("Qwen4 tree verification requires one fixed-width integer parent row per request")
        counts = np.diff(batch.query_start_loc_np[: num_reqs + 1]).astype(np.int32) - 1
        counts[: batch.num_reqs][prefill] = -1
        if np.any(counts[: batch.num_reqs] >= self.slots):
            raise ValueError("Qwen4 tree query width exceeds the allocated node budget")
        self.batch = batch
        self.positions = batch.positions
        self.counts_host = tuple(int(x) for x in counts[: batch.num_reqs])
        # Exactly one bounded parents transfer per forward, shared by every
        # QSA layer. Never cache a plan across a new record() on the same tensor.
        self.qsa_chain_plan = None
        self.qsa_chain_results = []
        self.qsa_canonical_results = []
        self.gdn_apc_canonical_rows = ()
        self.gdn_apc_results = []
        if (
            self.mode == "dflash"
            and (self.qsa_chain_mode != "off" or self.qsa_canonical_mode != "off")
            and batch.num_draft_tokens
            and all(count >= 0 for count in self.counts_host)
        ):
            from .tree_qsa_chain import QSAChainPlan

            parents_host = parents[: batch.num_reqs].detach().cpu().tolist()
            self.qsa_chain_plan = QSAChainPlan.from_host(
                parents_host, np.diff(batch.query_start_loc_np[: batch.num_reqs + 1])
            )
            self.gdn_apc_canonical_rows = tuple(
                count > 0 and self.qsa_chain_plan.parents[row] == tuple(range(-1, count))
                for row, count in enumerate(self.counts_host)
            )
        self.prepare_step(batch, counts, slots if batch.num_draft_tokens else None)
        for layer in self.qsa_layers:
            layer.prepare_tree_step(batch)
        return torch.from_numpy(counts)

    def commit(self, batch, num_sampled):
        path = batch.spec_tree_path
        if path is None:
            return
        self.path = path
        for transaction in self.ple_transactions:
            transaction.commit(path, num_sampled)
        for layer in self.qsa_layers:
            layer.commit_tree_step(batch, num_sampled)
        if self.prefix_caching:
            self._linearize_gdn_state(batch, path, num_sampled)
        elif self.slot_mappings is None:
            self.history[batch.idx_mapping[: batch.num_reqs]] = self.initial
        else:
            # A padded runner mapping may contain dummy owners after real
            # requests. The sampler's path/count rows contain real requests only.
            active = copy(batch)
            active.idx_mapping = batch.idx_mapping[: batch.num_reqs]
            self.gdn_commit.commit(active, num_sampled[: batch.num_reqs])

    def _linearize_gdn_state(self, batch, path, num_sampled=None):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        from .tree_apc import linearize_gdn_tree_batch, linearize_gdn_tree_state

        mode = getattr(self, "gdn_apc_canonical_mode", "off")
        skip, accepted_host = (), None
        if mode != "off" and self.mode == "dflash" and self.prefix_caching and all(c >= 0 for c in self.counts_host):
            if num_sampled is None:
                raise ValueError("GDN APC identity-prefix skip requires accepted counts")
            # One bounded batched transfer per commit, shared by every GDN
            # layer. Enabled mode also reads the actual accepted path: a
            # branched tree may still accept only an identity spine prefix.
            packed = (
                torch.cat(
                    (num_sampled[: len(self.counts_host), None].to(path.dtype), path[: len(self.counts_host)]), dim=1
                )
                .detach()
                .cpu()
                .tolist()
            )
            from .tree_apc import gdn_identity_prefix_rows

            skip = gdn_identity_prefix_rows(self.counts_host, packed)
            accepted_host = [int(row[0]) for row in packed]
        self.gdn_apc_identity_rows = skip
        batched = self.gdn_batched_apc and len(self.counts_host) > 1 and all(c > 0 for c in self.counts_host)
        if batched and self.gdn_apc_group_key != self.counts_host:
            grouped = {}
            for row, count in enumerate(self.counts_host):
                grouped.setdefault(count, []).append(row)
            self.gdn_apc_groups = [
                (count, torch.tensor(rows, device=path.device, dtype=torch.long)) for count, rows in grouped.items()
            ]
            self.gdn_apc_group_key = self.counts_host

        for layer in self.gdn_layers:
            metadata = self.gdn_metadata.get(layer.prefix)
            if metadata is None or metadata.spec_state_indices_tensor is None:
                continue
            if batched:
                conv, temporal = layer.kv_cache
                state_elements = int(np.prod(temporal.shape[1:]))
                for count, rows in self.gdn_apc_groups:
                    # Bound the largest recurrent source copy to 32 MiB (or one
                    # request if that request alone exceeds the scratch budget).
                    row_bytes = (count + 1) * state_elements * temporal.element_size()
                    group_size = max(1, min(8, (32 * 1024 * 1024) // row_bytes))
                    for start in range(0, rows.numel(), group_size):
                        group = rows[start : start + group_size]
                        pages = metadata.spec_state_indices_tensor.index_select(0, group)[:, : count + 1]
                        paths = path.index_select(0, group)[:, : count + 1]
                        linearize_gdn_tree_batch(
                            conv,
                            temporal,
                            pages,
                            paths,
                            self.width,
                            is_conv_state_dim_first(),
                            use_strided_page_copy=getattr(self, "gdn_strided_page_copy", False),
                        )
                continue
            spec_row = 0
            for row, count in enumerate(self.counts_host):
                if count < 0:
                    continue
                current = spec_row
                spec_row += 1
                if count == 0:
                    continue
                if row < len(skip) and skip[row]:
                    if mode == "validate":
                        from .tree_apc import validate_gdn_canonical_skip

                        pages = metadata.spec_state_indices_tensor[current, : count + 1]
                        result = validate_gdn_canonical_skip(
                            *layer.kv_cache,
                            pages,
                            path[row, : count + 1],
                            self.width,
                            is_conv_state_dim_first(),
                            int(accepted_host[row]),
                        )
                        result.update(layer=layer.prefix, request_index=row)
                        self.gdn_apc_results.append(result)
                        import json

                        from vllm.logger import logger

                        logger.info("GDN_APC_CANONICAL_VALIDATION %s", json.dumps(result))
                    continue
                pages = metadata.spec_state_indices_tensor[current, : count + 1]
                # The convolution is stored wholly in the request's first page.
                # index_select/index_copy avoid advanced-index views on padded NPU pages.
                conv, temporal = layer.kv_cache
                index = pages[:1].long()
                strided_conv = getattr(self, "gdn_strided_page_copy", False)
                if strided_conv:
                    from vllm_ascend.ops.triton.strided_page_copy import (
                        can_copy_strided_pages,
                        gather_strided_pages,
                        scatter_strided_pages,
                    )

                    strided_conv = can_copy_strided_pages(conv, index)
                page = gather_strided_pages(conv, index) if strided_conv else conv.index_select(0, index)
                canonical = page[0].transpose(0, 1) if is_conv_state_dim_first() else page[0]
                linearize_gdn_tree_state(
                    canonical,
                    temporal,
                    pages,
                    path[row, : count + 1],
                    self.width,
                    use_strided_page_copy=getattr(self, "gdn_strided_page_copy", False),
                )
                if strided_conv:
                    scatter_strided_pages(conv, index, page)
                else:
                    conv.index_copy_(0, index, page)
