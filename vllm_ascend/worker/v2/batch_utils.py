# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU request-state preparation before attention inputs and graph dispatch."""

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState


def prepare_cp_batch_req_state(batch_state: "BatchReqState | None") -> "BatchReqState | None":
    """Route eligible one-token prompts through CP decode without changing lifecycle.

    Draft lookahead slots do not count as prompt tokens. A single prompt token
    needs either a computed prefix or a complete one-token prompt; the first
    chunk of a longer uncached prompt must still use prefill.
    """
    if batch_state is None or not batch_state.has_prefill:
        return batch_state

    num_prompt_tokens = batch_state.num_scheduled_tokens
    num_draft_tokens = getattr(batch_state, "num_draft_tokens_np", None)
    if num_draft_tokens is not None:
        num_prompt_tokens = num_prompt_tokens - num_draft_tokens
    eligible = (
        batch_state.is_prefilling_np
        & (num_prompt_tokens == 1)
        & ((batch_state.num_computed_prefill_tokens_np > 0) | (batch_state.prefill_len_np == 1))
    )
    existing = batch_state.prefill_runs_as_decode_np
    if existing is not None:
        eligible &= ~existing
    if not eligible.any():
        # No new execution override: retain upstream graph restrictions too.
        return batch_state

    prefill_runs_as_decode = eligible if existing is None else eligible | existing
    return batch_state._replace(
        prefill_runs_as_decode_np=prefill_runs_as_decode,
        decode_graph_eligible=bool((prefill_runs_as_decode | ~batch_state.is_prefilling_np).all()),
    )


def prepare_attention_batch_req_state(
    batch_state: "BatchReqState", uniform_token_count: int | None
) -> tuple["BatchReqState", int | None]:
    """Put effective decodes before prefills for phase-based metadata builders.

    Preserve upstream order within each phase and permute every per-request
    field together, before positions, KV slots and sampling indices are built.
    Already ordered batches keep their arrays, including the decode hot path.
    """
    is_prefilling = batch_state.is_prefilling_np
    override = getattr(batch_state, "prefill_runs_as_decode_np", None)
    if override is not None:
        is_prefilling = is_prefilling & ~override

    if np.any(is_prefilling[:-1] & ~is_prefilling[1:]):
        order = np.argsort(is_prefilling, kind="stable")
        reordered_fields: dict[str, Any] = dict(
            req_ids=[batch_state.req_ids[index] for index in order],
            num_scheduled_tokens=batch_state.num_scheduled_tokens[order],
            idx_mapping_np=batch_state.idx_mapping_np[order],
            prefill_len_np=batch_state.prefill_len_np[order],
            num_computed_prefill_tokens_np=batch_state.num_computed_prefill_tokens_np[order],
            is_prefilling_np=batch_state.is_prefilling_np[order],
        )
        # These fields are absent from some supported vLLM release lanes.
        for field in ("num_draft_tokens_np", "prefill_runs_as_decode_np", "max_seq_len_np"):
            if field in batch_state._fields:
                values = getattr(batch_state, field)
                reordered_fields[field] = values[order] if values is not None else None
        batch_state = batch_state._replace(**reordered_fields)

    if is_prefilling.any():
        if getattr(batch_state, "decode_graph_eligible", False):
            batch_state = batch_state._replace(decode_graph_eligible=False)
        uniform_token_count = None
    elif not getattr(batch_state, "decode_graph_eligible", True):
        uniform_token_count = None
    return batch_state, uniform_token_count
