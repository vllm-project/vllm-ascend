# SPDX-License-Identifier: Apache-2.0
"""Split one GLM-5.4 SFA batch into at most two complete-request slots."""

from copy import copy

import torch


def _host_boundaries(groups: list, actual: int) -> torch.Tensor:
    for group in groups:
        starts = getattr(group, "query_start_loc_cpu", None)
        if starts is not None:
            return starts
    raise ValueError("Missing query_start_loc_cpu in SFA metadata")


def _slice_group(group, host: torch.Tensor, reqs: slice, tokens: slice):
    """Preserve the group's own physical addresses and rebase only batch-local coordinates."""
    if (
        getattr(group, "pcp_partitioned", False)
        or getattr(group, "qli_dcp_args", None) is not None
        or getattr(group, "kv_gather_block_ids", None) is not None
        or getattr(group, "qli_metadata_group_id", None) is not None
        or getattr(group, "smla_metadata", None) is not None
    ):
        raise ValueError("GLM-5.4 ping-pong requires replicated SFA without context parallelism or NoPE")
    if group.slot_mapping.size(0) < tokens.stop or group.block_table.size(0) < reqs.stop:
        raise ValueError("SFA group does not cover the live token and request range")
    view = copy(group)
    size = tokens.stop - tokens.start
    count = reqs.stop - reqs.start
    boundaries = slice(reqs.start, reqs.stop + 1)
    view.num_actual_tokens = size
    if hasattr(group, "num_input_tokens"):
        view.num_input_tokens = size
    # Slot and scatter values are cache-group specific. Do not shift the
    # physical page IDs, the history lengths or the absolute RoPE positions.
    for name in ("slot_mapping", "pcp_slot_mapping", "positions", "cos", "sin", "cache_scatter_indices"):
        value = getattr(group, name, None)
        if value is not None:
            setattr(view, name, value[tokens])
    for name in ("block_table", "seq_lens", "seq_lens_cpu", "actual_seq_lengths_key", "req_ids_tensor"):
        value = getattr(group, name, None)
        if value is not None:
            setattr(view, name, value[reqs])
    if getattr(group, "token_to_req", None) is not None:
        view.token_to_req = group.token_to_req[tokens] - reqs.start

    local_host = host[boundaries] - tokens.start
    if hasattr(group, "query_start_loc_cpu"):
        view.query_start_loc_cpu = local_host
    starts = group.query_start_loc[boundaries]
    view.query_start_loc = starts - tokens.start if tokens.start else starts
    view.cum_query_lens = view.query_start_loc[1:]
    if hasattr(group, "actual_seq_lengths_query"):
        view.actual_seq_lengths_query = view.cum_query_lens
    if hasattr(group, "max_query_len"):
        view.max_query_len = int(local_host.diff().max())
    cpu_lens = getattr(view, "seq_lens_cpu", None)
    if cpu_lens is not None and cpu_lens.device.type == "cpu":
        view.max_seq_len = int(cpu_lens.max())

    # The original builder orders decode rows before prefill rows. Indexer
    # decode counts may differ from main SFA, so trim each group's own count.
    if hasattr(group, "num_decode_tokens"):
        view.num_decode_tokens = min(size, max(0, group.num_decode_tokens - tokens.start))
    if hasattr(group, "num_decodes"):
        view.num_decodes = min(count, max(0, group.num_decodes - reqs.start))
        view.num_prefills = count - view.num_decodes

    # Never consume addresses, events or a precomputed QLI plan for the full
    # batch. The indexer can build an inline plan from the new query ends.
    for name in ("kv_slots_i64", "reshape_cache_event", "qli_inputs", "qli_metadata"):
        if hasattr(view, name):
            setattr(view, name, None)
    return view


def split_batch(metadata: dict, positions: torch.Tensor, num_tokens: int) -> list[tuple[dict, slice]]:
    """Return request 0 and requests 1..N-1. Ignore trailing graph padding.

    Each slot gets its own metadata objects. Layers sharing one builder
    still share a single view within a slot. For MRoPE the caller must use
    positions[..., token_slice] to refresh the model's position_rope.
    """
    if positions.ndim not in (1, 2) or not 0 <= num_tokens <= positions.size(-1):
        raise ValueError("token count does not fit the position buffer")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("expected one SFA metadata dictionary per forward")
    if not metadata or all(group is None for group in metadata.values()):
        return [(metadata, slice(0, num_tokens))]
    groups = {id(group): group for group in metadata.values() if group is not None}
    actual = next(iter(groups.values())).num_actual_tokens
    if not 0 < actual <= num_tokens or any(group.num_actual_tokens != actual for group in groups.values()):
        raise ValueError("inconsistent live token counts across SFA groups")
    host = _host_boundaries(list(groups.values()), actual)
    starts = host.tolist()
    if not starts or starts[0] != 0 or actual not in starts:
        raise ValueError("live SFA tokens must end at a request boundary")
    # The runner may append one or more dummy requests to a padded shape.
    count = starts.index(actual)
    if any(starts[i + 1] <= starts[i] for i in range(count)):
        raise ValueError("invalid SFA query boundaries")
    slots = []
    for begin, end in ((0, 1), (1, count)):
        if begin == end:
            continue
        tokens = slice(starts[begin], starts[end])
        views = {key: _slice_group(group, host, slice(begin, end), tokens) for key, group in groups.items()}
        slots.append(({name: views.get(id(group)) for name, group in metadata.items()}, tokens))
    return slots
