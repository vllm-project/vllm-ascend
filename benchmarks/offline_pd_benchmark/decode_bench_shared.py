#!/usr/bin/env python3
"""DecodeBenchSharedConnector: DecodeBenchConnector with intra-wave prefix
sharing for hybrid (FA + Mamba/KDA-align) KV layouts, e.g. Kimi K3.

Problem (root cause of the bs45/ISL131072 wave-split, 2026-11-25):
  DecodeBenchConnector's synchronous dummy-fill hash-registers the
  full-attention group's blocks, but the align-mode mamba (KDA) group's
  prompt blocks stay NULL and are never hash-registered. For hybrid models
  the scheduler's default lookup (get_computed_blocks) requires ALL groups
  to hit at a common boundary, so the hit collapses to
  min(FA_hit, mamba_hit=0) = 0. Identical concurrent requests therefore
  cannot share the FA prefix; each request holds a full ISL copy of the KV,
  the pool (18.59x of 132,608 tokens on the 0.91 run) cannot fit bs=45, and
  the run splits into waves -- with the tail requests preempted and then
  REALLY re-prefilled (the connector never re-fills after preemption),
  costing ~140 s of chunked prefill at 512-token chunks.

Fix:
  * supports_divergent_local_hybrid_hits = True -- the same capability
    MooncakeConnectorV2 exposes online. The scheduler then takes the
    FA-group local hit as-is (get_computed_blocks_for_connector) and lets
    this connector fill the suffix plus the (dummy) recurrent state, so
    identical requests share ONE prefix copy -- matching the online decode
    service where all requests hit the same externally-loaded prefix.
  * Re-fill (instead of really re-prefilling) requests that come back
    after preemption.

Verified on a CPU scheduler repro (hybrid FA + MambaSpec align):
  without fix: 6 identical reqs -> 6 disjoint block sets, 0% hit, wave split
  with fix:    6 identical reqs -> admitted in one step, 82% hit, 9 shared
               blocks of a 15-block union (dcp=1); 1 shared of 7 (dcp=8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request


class DecodeBenchSharedConnector(DecodeBenchConnector):
    """DecodeBenchConnector that supports hybrid prefix sharing."""

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        sched = self.connector_scheduler
        if (
            sched is not None
            and num_computed_tokens == 0
            and getattr(request, "num_preemptions", 0) > 0
            and request.request_id in sched._filled_requests
        ):
            # Preempted request: its KV blocks were freed. Upstream returns 0
            # here, which forces a REAL full-length chunked prefill (~140 s
            # for ISL=131k at 512-token chunks). Drop the once-only guard so
            # the request is dummy-refilled instead.
            sched._filled_requests.discard(request.request_id)
        return super().get_num_new_matched_tokens(request, num_computed_tokens)
