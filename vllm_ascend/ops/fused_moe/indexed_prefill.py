# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in BF16 SP prefill dispatch through exact row IDs.

There are no tensor-value-dependent collective decisions. The initial rollout
requires TP=EP=4, DP=PCP=DCP=PP=1 and exact, unpadded pure-prefill metadata.
"""


def has_exact_prefill_rows(metadata, global_rows: int) -> bool:
    """Only trust host metadata, never infer Prefill from a tensor shape."""
    todo, seen, request_counts = [metadata], set(), []
    while todo:
        item = todo.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, dict):
            todo.extend(item.values())
            continue
        if isinstance(item, (tuple, list)):
            todo.extend(item)
            continue
        common = getattr(item, "common_metadata", None)
        if common is not None:
            todo.append(common)
        if hasattr(item, "num_prefills") and hasattr(item, "num_decode_tokens"):
            prefills, decode = item.num_prefills, item.num_decode_tokens
            if type(prefills) is not int or type(decode) is not int or prefills < 1 or decode != 0:
                return False
            rows = [getattr(item, name, None) for name in ("num_prefill_tokens", "num_actual_tokens")]
            rows = [value for value in rows if type(value) is int]
            if not rows or any(value != global_rows for value in rows):
                return False
            request_counts.append(prefills)
    return bool(request_counts) and len(set(request_counts)) == 1


def supports_topology(parallel, is_sequence_parallel: bool, ep_size: int) -> bool:
    return (
        is_sequence_parallel
        and ep_size == parallel.tensor_parallel_size == 4
        and parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and parallel.enable_expert_parallel
        and not getattr(parallel, "enable_eplb", False)
    )


def dispatch_indexed_prefill(dispatcher, dispatch_input):
    """Keep native routing/combining maps while sending row IDs, not BF16 rows."""
    import torch
    import torch.distributed as dist

    from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
        MoEAllToAllCombineMetadata,
        MoETokenDispatchOutput,
    )
    from vllm_ascend.ops.fused_moe.moe_utils import async_all_to_all

    x, ids = dispatch_input.hidden_states, dispatch_input.topk_ids
    rows = x.shape[0]
    global_rows = rows * dispatcher.ep_size
    # Eight FP32 columns retain the permutation kernel's aligned row payload.
    # Every integer below 2**24 is exactly representable in FP32.
    carrier = torch.arange(global_rows, dtype=torch.float32, device=x.device)
    carrier = carrier.reshape(-1, 1).expand(-1, 8).contiguous()
    local_ids = carrier[dispatcher.ep_rank * rows : (dispatcher.ep_rank + 1) * rows]

    # Metadata counts and asynchronous pinned D2H splits precede the large AG.
    metadata = dispatcher._preprocess(ids)
    all_hidden = x.new_empty((global_rows, x.shape[1]))
    gather = dist.all_gather_into_tensor(all_hidden, x, group=dispatcher.ep_group, async_op=True)
    waited = False
    try:
        permuted, reverse_local, counts, send, receive, labels, _, _ = dispatcher._dispatch_preprocess(
            local_ids, ids, metadata=metadata
        )
        _, received, exchange = async_all_to_all(permuted, receive, send, dispatcher.ep_group)
        exchange.wait()
        sorted_ids, _, reverse_global = dispatcher._dispatch_postprocess(
            received, None, labels, False, dispatch_input.quant.get_dst_type
        )
        indices = sorted_ids[:, 0].to(torch.int32)
        gather.wait()
        waited = True
        packed = torch.embedding(all_hidden, indices)
        return MoETokenDispatchOutput(
            hidden_states=packed,
            dynamic_scale=None,
            group_list=counts,
            group_list_type=1,
            combine_metadata=MoEAllToAllCombineMetadata(
                input_splits=send,
                output_splits=receive,
                topk_weights=dispatch_input.topk_weights,
                reversed_local_input_permutation_mapping=reverse_local,
                reversed_global_input_permutation_mapping=reverse_global,
                hidden_shape=x.shape,
                hidden_shape_before_permute=x.shape,
            ),
        )
    finally:
        # Work and its activation storage must outlive an exceptional dispatch.
        if not waited:
            gather.wait()
