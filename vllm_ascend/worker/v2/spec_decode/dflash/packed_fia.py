# SPDX-License-Identifier: Apache-2.0
"""Bind packed, paged DFlash FIA inputs without rebuilding host metadata."""

from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.attention.attention_v1 import FIAParamProvider
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.worker.v2.spec_decode.draft_metadata import active_draft_request_count


def supports_packed_replay(spec, desc, graph) -> bool:
    """Only a uniform, unpadded local batch has implicit query boundaries."""
    n = desc.num_reqs
    width = spec.num_query_per_req
    return (
        isinstance(graph, UpdatableGraph)
        and bool(graph.provider_sizes)
        and spec.pcp_manager is None
        and spec.dcp_size == 1
        and width > 1
        and bool(n)
        and active_draft_request_count(spec) == n
        and desc.num_tokens == n * width
        and all(
            type(provider) is FIAParamProvider
            and provider.packed_draft in (2, 3)
            and not provider.is_non_pa
            and count == 1
            for provider, count in graph.provider_sizes.items()
        )
    )


class PackedFIAReplay:
    """One plan per captured graph. Never cache a request's lengths or page IDs."""

    def __init__(self, spec, desc, graph):
        self.n = desc.num_reqs
        self.width = spec.num_query_per_req
        self.ends = list(range(self.width, desc.num_tokens + 1, self.width))
        groups = {name: group for row in spec.attn_groups for group in row for name in group.layer_names}
        self.groups = {}
        self.keys = {}
        for provider in graph.provider_sizes:
            group = groups[provider.layer_name]
            key = (id(group), provider.packed_draft)
            self.groups[key] = group
            self.keys[provider] = key
        self.host = torch.empty(self.n, dtype=spec.input_buffers.seq_lens.dtype, device="cpu", pin_memory=True)
        self.ready = torch.npu.Event()
        self.tables: dict[tuple[int, int], torch.Tensor] = {}
        self.lengths: list[int] = []

    def prepare(self, spec):
        # Copy the actual rejection-adjusted local lengths. Record the event
        # before any graph operation that might wait for the host update.
        self.host.copy_(spec.input_buffers.seq_lens[: self.n], non_blocking=True)
        self.ready.record()
        for key, group in self.groups.items():
            raw = spec.block_tables.input_block_tables[group.kv_cache_group_id][: self.n]
            mapped = group.map_to_kernel_block_table(raw)
            if key not in self.tables:
                self.tables[key] = torch.empty_like(mapped, memory_format=torch.contiguous_format)
            torch.mul(mapped, key[1], out=self.tables[key])

    def finish(self):
        self.ready.synchronize()
        self.lengths = self.host.tolist()

    def get(self, provider):
        # Multi-token FIA keeps the graph's captured mask and window per layer.
        return (
            {
                "actual_seq_lengths": self.ends,
                "actual_seq_lengths_kv": self.lengths,
                "block_table": self.tables[self.keys[provider]],
            },
        )

    def matches(self, metadata: dict[str, Any]) -> bool:
        """Check the first replay of each layout against the normal builder."""
        self.finish()
        for provider in self.keys:
            ref = provider.resolve(metadata)
            fast = self.get(provider)[0]
            if ref.keys() != fast.keys() or any(
                not torch.equal(ref[k], value) if k == "block_table" else ref[k] != value for k, value in fast.items()
            ):
                logger.warning("Unexpected packed FIA layout for %s, keeping regular replay", provider.layer_name)
                return False
        logger.info("Verified packed FIA replay, rows=%d layers=%d tables=%d", self.n, len(self.keys), len(self.tables))
        return True
