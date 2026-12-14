# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Test-only async KV import for the native HiSparse source layout."""

from itertools import groupby

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector as KimiDecodeBenchConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnectorMetadata
from vllm.v1.kv_cache_interface import KVCacheGroupRole

from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views


def _zero_blocks(cache: torch.Tensor, block_ids: set[int], rows_per_block: int) -> None:
    """Zero only requested manager blocks, including every native Indexer subpage."""
    for _, run in groupby(enumerate(sorted(block_ids)), key=lambda pair: pair[1] - pair[0]):
        ids = [block for _, block in run]
        cache[ids[0] * rows_per_block : (ids[-1] + 1) * rows_per_block].zero_()


class DecodeBenchConnector(KimiDecodeBenchConnector):
    """Signal completion after all synthetic host and device pages are ready."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self._forward_context = vllm_config.compilation_config.static_forward_context
        self._completed_imports = set()

    def may_load_async(self, request):
        return True

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        tokens, _ = super().get_num_new_matched_tokens(request, num_computed_tokens)
        return tokens, bool(tokens)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._connector_metadata
        assert isinstance(metadata, DecodeBenchConnectorMetadata)
        if not metadata.reqs_to_fill:
            return
        worker = self.connector_worker
        config = self._kv_cache_config
        assert worker is not None and worker.kv_caches is not None

        for index, group in enumerate(config.kv_cache_groups):
            block_ids = {block for per_group, _ in metadata.reqs_to_fill.values() for block in per_group[index]}
            if not block_ids:
                continue
            count = config.hisparse_host_num_blocks if group.host_resident else config.num_blocks
            if count is None or min(block_ids) <= 0 or max(block_ids) >= count:
                raise ValueError(f"Synthetic import exceeds the block pool for group {index}")
            for name in group.layer_names:
                view = worker.kv_caches[name]
                caches = (view,) if isinstance(view, torch.Tensor) else tuple(view)
                if group.role == KVCacheGroupRole.HISPARSE_INDEXER:
                    caches = hisparse_indexer_transfer_views(caches, self._forward_context[name])
                for cache in caches:
                    rows, remainder = divmod(cache.shape[0], count)
                    if rows < 1 or remainder:
                        raise ValueError(f"Invalid synthetic import view for {name}: {cache.shape}, blocks={count}")
                    _zero_blocks(cache, block_ids, rows)
        torch.npu.current_stream().synchronize()
        self._completed_imports.update(metadata.reqs_to_fill)

    def get_finished(self, finished_req_ids):
        completed, self._completed_imports = self._completed_imports, set()
        return None, completed or None
