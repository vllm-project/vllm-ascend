# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 fused Engram lookup using the shared MemFabric pool."""

from typing import TYPE_CHECKING

import torch
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import logger

if TYPE_CHECKING:
    from .offload import EngramOffloadPool


class A5FusedLookup:
    """Prepare immutable hash metadata and per-layer registered workspaces outside capture."""

    def __init__(self, pool: "EngramOffloadPool", state, tables, config, max_tokens: int):
        if state.use_slot_cache:
            raise ValueError("Fused A5 Engram requires slotless MRV2 lookback")
        self.pool = pool
        self.verify = pool.config.lookup == "verify_a5"
        self.layers = []
        self.verified = False
        for layer_id, table in tables:
            slot = table.layer_hash_index
            layout = pool.tables[slot]
            spans = []
            for index, rank in enumerate(pool.owner_ranks):
                start, end = layout.owner_range(index)
                if start < end:
                    spans.append((start, end, rank, layout.offset))
            heads = table.part_n_hash_cols
            plan = pool.pool.prepare_engram_gather_a5(
                token_map=state.token_map,
                multipliers=state.multipliers[slot].contiguous(),
                primes=state.primes[slot].contiguous(),
                offsets=state.offsets[slot].contiguous(),
                spans=spans,
                head_start=table.head_start,
                local_heads=heads,
                max_tokens=max_tokens,
                tile_tokens=min(max_tokens, 8190 // heads),
                chunk_rows=pool.config.chunk_rows,
                pad_id=state.pad_id,
                image_token_id=config.image_token_id,
                image_pad_token_id=getattr(config, "image_pad_token_id", config.image_token_id + 1),
            )
            # MemFabric borrows the staging registration until uninitialize, even on init failure.
            pool.plans.append(plan)
            self.layers.append((layer_id, table, plan))
            logger.info(
                "Engram %s rank=%d layer=%d heads=%d:%d chunk_rows=%d tile_rows=%d segment_rows=%d spans=%s",
                pool.config.lookup,
                pool.rank,
                layer_id,
                table.head_start,
                table.head_start + heads,
                plan.chunk_rows,
                plan.tile_rows,
                pool.config.segment_rows,
                spans,
            )

    def __call__(
        self,
        input_ids,
        positions,
        query_start_loc,
        lookback,
        *,
        valid_tokens,
        token_indices,
        output_buffers,
        output_tokens,
        ready_events,
        reference_hashes,
    ):
        """Hash the full request before PCP selection and TP head gathering."""
        tokens = input_ids.shape[0]
        ids = input_ids.to(torch.int32).contiguous()
        positions = positions.to(torch.int64).contiguous()
        query = query_start_loc.to(torch.int32).contiguous()
        # Eager passes the full persistent window but only the active query boundaries.
        history = lookback[: query.numel() - 1].contiguous()
        pool = self.pool
        caller = torch.npu.current_stream(pool.device)
        lookups = {}
        for layer_id, table, plan in self.layers:
            target = None if output_buffers is None else output_buffers[layer_id]
            shape = (tokens, table.part_n_hash_cols, table.dim)
            if target is not None and table.tp_size == 1 and token_indices is None:
                local = target[:tokens].view(shape)
            else:
                local = torch.empty(shape, dtype=torch.bfloat16, device=pool.device)
            pool.stream.wait_stream(caller)
            try:
                with torch.npu.stream(pool.stream):
                    pool._check(
                        pool.pool.engram_entry_gather_a5(
                            ids,
                            positions,
                            query,
                            history,
                            plan,
                            local,
                            valid_tokens=valid_tokens,
                            segment_rows=pool.config.segment_rows,
                        ),
                        "engram_entry_gather_a5",
                    )
            finally:
                caller.wait_stream(pool.stream)
            if self.verify:
                reference = torch.empty_like(local)
                slot = table.layer_hash_index
                pool.lookup(
                    slot,
                    reference_hashes[:, slot],
                    reference,
                    table.head_start,
                    table.part_n_hash_cols,
                    table.vocab_start_idx,
                    table.vocab_end_idx,
                )
                if valid_tokens is not None:
                    # The original hash substitutes pad IDs outside the active batch while fused lookup writes zero.
                    reference.masked_fill_((torch.arange(tokens, device=pool.device) >= valid_tokens)[:, None, None], 0)
                torch.testing.assert_close(
                    local,
                    reference,
                    rtol=0,
                    atol=0,
                    msg=lambda error, layer=layer_id: f"A5 Engram mismatch rank={pool.rank} layer={layer}: {error}",
                )
            if token_indices is not None:
                local = local.index_select(0, token_indices)
            if table.tp_size > 1:
                local = tensor_model_parallel_all_gather(local, dim=1)
            values = local.flatten(1)
            if target is not None:
                if table.tp_size > 1 or token_indices is not None:
                    target[: values.shape[0]].copy_(values)
                target[values.shape[0] : output_tokens].zero_()
            lookups[layer_id] = values if target is None else target
            if ready_events is not None:
                ready_events[layer_id].record(caller)
        if self.verify and not self.verified and tokens:
            logger.info(
                "Engram verify_a5 exact BF16 match: rank=%d layers=%d tokens=%d", pool.rank, len(self.layers), tokens
            )
            self.verified = True
        return lookups
