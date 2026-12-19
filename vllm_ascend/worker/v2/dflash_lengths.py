# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Length snapshots for full-graph DFlash target verification."""

import numpy as np


def _can_reuse_dflash_lengths(req_ids: list[str], scheduler_output, num_drafts: int) -> bool:
    """Require cached, non-resumed rows with a full seven-token proposal."""
    return (
        num_drafts == 7
        and bool(req_ids)
        and set(req_ids) == set(scheduler_output.scheduled_cached_reqs.req_ids)
        and not getattr(scheduler_output.scheduled_cached_reqs, "resumed_req_ids", None)
        and all(
            scheduler_output.num_scheduled_tokens[i] == num_drafts + 1
            and len(scheduler_output.scheduled_spec_decode_tokens.get(i, ())) == num_drafts
            for i in req_ids
        )
    )


def _refresh_dflash_lengths(runner, req_ids: list[str], scheduled: np.ndarray) -> None:
    """Consume the same D2H snapshot as the runner, in current batch order."""
    states = runner.req_states
    slots = np.fromiter((states.req_id_to_index[i] for i in req_ids), dtype=np.intp)
    runner.num_computed_tokens_event.synchronize()
    counts = runner.num_computed_tokens_cpu.numpy()[slots]
    states.num_computed_tokens_np[slots] = counts
    np.add(counts, scheduled[: len(req_ids)], out=runner.input_buffers.seq_lens_np[: len(req_ids)])
