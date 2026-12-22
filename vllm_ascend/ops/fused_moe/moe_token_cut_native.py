# SPDX-License-Identifier: Apache-2.0
"""Contracts for the user's in-place native operators; no kernel substitutes."""

from collections.abc import Mapping
from functools import lru_cache
from time import perf_counter_ns

import torch

NATIVE_TOKEN_CUT_CAPACITY = 96

# Match the supplied ops.def, including names, order and mutation annotations.
MOE_TOKEN_CUT_SCHEMA = (
    "moe_token_cut(Tensor topk_ids, Tensor topk_weights, Tensor hidden, Tensor! cutidx, "
    "Tensor! new_topk, Tensor! new_topkweight, Tensor! new_hidden, Tensor! new_residuals, "
    "Tensor! actual_bs, Tensor! prefix_index, Tensor! no_cut_rank_num, Tensor! active_mask, "
    "Tensor local_cut_count, Tensor batch_size, Tensor enable_cut, Tensor! residuals, "
    "Tensor! discard_label, Tensor discard_tokens, Tensor discard_moe_req_id, Tensor! req_id_list, "
    "Tensor discard_residuals, Tensor discard_topk, Tensor discard_topk_weight, Tensor! moe_cnt, "
    "Tensor! history_bs, Tensor original_bs, str group_ep, int topk, int rank_id, int layer_idx, "
    "int rank_num, int expert_num, int expert_per_rank, int level_limit, int cut_count_threshold, "
    "int small_expert_token_threshold, int send_aiv_num, int recv_aiv_num) -> ()"
)
ATTN_METADATA_UPDATE_SCHEMA = (
    "attn_metadata_update(Tensor req_ids, Tensor discard_label, Tensor positions, Tensor slot_mapping, "
    "Tensor block_table, Tensor seq_lens, Tensor discard_positions, Tensor discard_slot_mapping, "
    "Tensor discard_context_lens, Tensor discard_block_tables, Tensor discard_attn_cnt, "
    "Tensor discard_req_ids, Tensor original_bs, int max_bs, int layer_idx, Tensor! out_positions, "
    "Tensor! out_slots, Tensor! out_seq_lens, Tensor! out_block_table) -> ()"
)
COMBINE_AND_DISPATCH_REBATCH_SCHEMA = (
    "combine_and_dispatch_rebatch(Tensor! batch_before_dispatch, Tensor! residuals_before_dispatch, "
    "Tensor cut_idx, Tensor! discard_label, Tensor! discard_tokens, Tensor! discard_moe_req_id_tensor, "
    "Tensor! req_id_list, Tensor! discard_residuals, Tensor! running_topk, Tensor! discard_topk, "
    "Tensor! running_topk_weight, Tensor! discard_topk_weight, Tensor! moe_cnt_input, Tensor actual_bs, "
    "Tensor! history_bs, Tensor! running_bs, Tensor original_bs, int is_combine_rebatch, int max_bs, "
    "int k) -> ()"
)
REBATCH_AND_UPDATE_SCHEMA = (
    "rebatch_and_update(Tensor! batch_before_dispatch, Tensor! residuals_before_dispatch, "
    "Tensor cut_idx, Tensor prefix_index, Tensor! discard_label, Tensor! discard_tokens, "
    "Tensor! discard_moe_req_id_tensor, Tensor! req_id_list, Tensor! discard_residuals, "
    "Tensor! running_topk, Tensor! discard_topk, Tensor! running_topk_weight, Tensor! discard_topk_weight, "
    "Tensor! moe_cnt_input, Tensor actual_bs, Tensor! history_bs, Tensor! running_bs, Tensor original_bs, "
    "Tensor positions, Tensor slot_mapping, Tensor block_table, Tensor seq_lens, Tensor discard_positions, "
    "Tensor discard_slot_mapping, Tensor discard_context_lens, Tensor discard_block_tables, "
    "Tensor! discard_attn_cnt, Tensor! discard_req_ids, int is_combine_rebatch, int max_bs, int k, "
    "int layer_idx, Tensor! out_rebatch_residuals, Tensor! out_positions, Tensor! out_slots, "
    "Tensor! out_seq_lens, Tensor! out_block_table) -> ()"
)


class _NativeContract:
    def __init__(self, schema):
        self.reference = torch._C.parse_schema(schema)
        self.arguments = tuple((arg.name, str(arg.type)) for arg in self.reference.arguments)
        self.names = frozenset(name for name, _ in self.arguments)
        self.validated_schema = None


@lru_cache(maxsize=4)
def _native_contract(schema):
    # Cache binding metadata only. Each replay supplies its own buffers and scalar attributes.
    return _NativeContract(schema)


def validate_native_schema(actual, expected=MOE_TOKEN_CUT_SCHEMA):
    """Reject mismatched ABI before launching a kernel, not just by a substring."""
    reference = _native_contract(expected).reference

    def arguments(schema):
        return tuple(
            (arg.name, str(arg.type), bool(arg.alias_info and arg.alias_info.is_write), arg.kwarg_only)
            for arg in schema.arguments
        )

    if actual.name.rsplit("::", 1)[-1] != reference.name or arguments(actual) != arguments(reference) or actual.returns:
        raise RuntimeError(f"native token-cut binding mismatch; expected {reference}; loaded {actual}")


def invoke_native_op(schema: str, values: Mapping, *, op=None, timing_sample=None) -> None:
    """Pass caller-owned buffers in binding order. Does not allocate state."""
    contract = _native_contract(schema)
    name = contract.reference.name
    provided = set(values)
    if provided != contract.names:
        raise ValueError(
            f"{name} arguments: missing={sorted(contract.names - provided)}, "
            f"unexpected={sorted(provided - contract.names)}"
        )
    args = []
    for arg_name, kind in contract.arguments:
        value = values[arg_name]
        valid = (
            isinstance(value, torch.Tensor)
            if kind == "Tensor"
            else type(value) is int
            if kind == "int"
            else isinstance(value, str)
        )
        if not valid:
            raise TypeError(f"{name}.{arg_name} must be {kind}")
        args.append(value)
    if op is None:
        op = getattr(torch.ops._C_ascend, name).default
    if hasattr(op, "_schema"):
        actual = op._schema
        # Only a previously checked, immutable PyTorch schema may skip the ABI walk.
        if actual is None or actual is not contract.validated_schema:
            validate_native_schema(actual, schema)
            if type(actual) is torch._C.FunctionSchema:
                contract.validated_schema = actual
    if timing_sample is not None:
        call_start = perf_counter_ns()
    result = op(*args)
    if timing_sample is not None:
        # Host call duration, excluding argument checks. The dispatcher may
        # submit asynchronous device work; do not add a stream wait here.
        timing_sample["cut_op_call_ns"] += perf_counter_ns() - call_start
    if result is not None:
        raise RuntimeError(f"{name} must return None; outputs are in-place tensors")