#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Ascend MoE LoRA wrapper and routed-token mapping helpers.

The wrapper reuses upstream weight allocation, loading, and TP/EP slicing but
publishes the resulting LoRA context through Ascend's MoERunner pipeline rather
than the GPU modular kernel. Unquantized LoRA keeps the existing AllGather and
AlltoAll implementations. Quantized backends inject deltas at their floating
point GMM boundaries; the first implementation supports W8A8_DYNAMIC with
AllGather TP and AlltoAll EP execution.

Shared experts remain ordinary dense LoRA layers. This module preserves their
module hierarchy and selects a compatible NPU dense expand implementation when
the MoE wrapper is mapped.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm import envs
from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none
from vllm.distributed import get_ep_group, tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.device_config import is_310p
from vllm_ascend.lora.dsa import layer_has_active_lora_delta
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import LoRAConfig

_MOE_LORA_INDEX_FIELDS = (
    "split_lora_indices",
    "permuted_lora_indices",
    "exchanged_lora_indices",
    "gathered_lora_indices",
)


def has_lora(lora_context) -> bool:
    """Return whether the current batch contains at least one LoRA token."""
    return lora_context is not None and not lora_context.punica_wrapper.no_lora


def assert_moe_lora_dp1_supported(dp_size: int, *, matched_keys: list[str] | None = None) -> None:
    if dp_size > 1:
        hint = f" Matched expert adapter key(s): {matched_keys[:3]}." if matched_keys else ""
        raise NotImplementedError(
            "Ascend MoE LoRA does not support data_parallel_size > 1. "
            f"Set data_parallel_size=1 (TP and EP remain supported).{hint}"
        )


def _assert_replicated_moe_lora_batch(lora_context) -> None:
    if getattr(lora_context, "replicated_batch", True) is False:
        assert_moe_lora_dp1_supported(2)


def _collective_lora_slots(lora_context):
    ep_slots = getattr(lora_context, "ep_lora_slots", None)
    return ep_slots if ep_slots is not None else getattr(lora_context, "layer_lora_slots", None)


def _is_lora_graph_capturing() -> bool:
    if not is_forward_context_available():
        return False
    ctx = get_forward_context()
    extra = getattr(ctx, "additional_kwargs", None)
    return bool(getattr(ctx, "capturing", False) or (isinstance(extra, dict) and extra.get("capturing", False)))


def has_moe_lora(lora_context, *, collective: bool = False) -> bool:
    """Return whether this rank (or any EP rank when ``collective=True``) has an active expert adapter."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    slots = _collective_lora_slots(lora_context) if collective else getattr(lora_context, "layer_lora_slots", None)
    if (slots is not None and not slots) or not has_lora(lora_context):
        return False
    active = getattr(getattr(lora_context, "punica_wrapper", None), "active_lora_slots", None)
    return slots is None or active is None or bool(slots.intersection(active))


def has_collective_moe_lora(lora_context) -> bool:
    return has_moe_lora(lora_context, collective=True)


def should_exchange_all2all_lora_indices(lora_context, quant_type=None) -> bool:
    """Return whether AlltoAll dispatch must exchange per-token adapter slots."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    if quant_type is not None:
        from vllm_ascend.lora.quant_moe import has_quant_moe_lora_impl
        from vllm_ascend.quantization.quant_type import QuantType

        if quant_type != QuantType.NONE and not has_quant_moe_lora_impl(quant_type):
            return False
    return has_collective_moe_lora(lora_context)


def should_gather_allgather_lora_indices(lora_context) -> bool:
    return has_collective_moe_lora(lora_context)


def should_use_unfused_quant_moe_for_lora(lora_context, quant_type) -> bool:
    """Keep wrapped quantized MoE layers on their unfused BF16 boundary across capture and eager."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    from vllm_ascend.lora.quant_moe import has_quant_moe_lora_impl

    return has_quant_moe_lora_impl(quant_type)


def reset_lora_indices(lora_context) -> None:
    for field in _MOE_LORA_INDEX_FIELDS:
        if hasattr(lora_context, field):
            delattr(lora_context, field)


def slice_local_lora_indices(
    lora_context, *, num_tokens: int, pad_size: int = 0, device: torch.device | None = None
) -> torch.Tensor:
    """Slice and right-pad local per-token adapter slots with ``-1`` sentinels."""
    _assert_replicated_moe_lora_batch(lora_context)
    pw = getattr(lora_context, "punica_wrapper", None)
    token_indices, slots = getattr(pw, "token_lora_indices", None), _collective_lora_slots(lora_context)
    total_tokens = max(num_tokens, 0) + max(pad_size, 0)
    target_device = device or (token_indices.device if isinstance(token_indices, torch.Tensor) else torch.device("cpu"))
    if not _is_lora_graph_capturing() and (
        token_indices is None or getattr(pw, "no_lora", False) or (slots is not None and not slots)
    ):
        return torch.full((total_tokens,), -1, dtype=torch.long, device=target_device)
    assert token_indices is not None
    sliced = token_indices[:num_tokens]
    if (missing := total_tokens - sliced.numel()) > 0:
        sliced = torch.nn.functional.pad(sliced, (0, missing), value=-1)
    return sliced.to(dtype=torch.long, device=target_device)


def slice_ep_sp_lora_indices(
    lora_context, local_sp_tokens: int, tp_size: int, tp_rank: int, device: torch.device
) -> torch.Tensor:
    """Slice local SP-shard per-token LoRA indices respecting uneven EP SP layouts."""
    total_sp_tokens, sp_offset = local_sp_tokens * tp_size, tp_rank * local_sp_tokens
    dp_metadata = get_forward_context().dp_metadata if tp_size > 1 and is_forward_context_available() else None
    if dp_metadata is not None:
        from vllm_ascend.ops.register_custom_ops import _get_ep_local_sizes

        ep_group = get_ep_group()
        local_sizes = _get_ep_local_sizes(dp_metadata, ep_group)
        if local_sizes is not None:
            start = (ep_group.rank_in_group // tp_size) * tp_size
            sp_sizes = local_sizes[start : start + tp_size]
            if len(sp_sizes) == tp_size and 0 <= tp_rank < tp_size and sp_sizes[tp_rank] == local_sp_tokens:
                total_sp_tokens, sp_offset = sum(sp_sizes), sum(sp_sizes[:tp_rank])
    lora_indices = slice_local_lora_indices(lora_context, num_tokens=total_sp_tokens, device=device)
    return (lora_indices[sp_offset : sp_offset + local_sp_tokens] if tp_size > 1 else lora_indices).contiguous()


def is_uneven_ep_experts(vllm_config, ep_size: int, is_draft_model: bool = False) -> bool:
    draft_cfg = getattr(getattr(vllm_config, "speculative_config", None), "draft_model_config", None)
    model_config = (
        draft_cfg if (is_draft_model and draft_cfg is not None) else getattr(vllm_config, "model_config", None)
    )
    get_num = getattr(model_config, "get_num_experts", None)
    num_experts = get_num() if callable(get_num) else 0
    return isinstance(ep_size, int) and isinstance(num_experts, int) and ep_size > 1 and num_experts % ep_size != 0


def select_lora_moe_comm_method(
    vllm_config, ep_size: int, *, cudagraph_runtime_mode: CUDAGraphMode | None, is_draft_model: bool = False
) -> MoECommType | None:
    """Select the LoRA-compatible EP MoE communication method, or None to defer to hardware policy."""
    if is_uneven_ep_experts(vllm_config, ep_size, is_draft_model):
        return MoECommType.ALLGATHER
    if getattr(vllm_config.parallel_config, "data_parallel_size", 1) != 1:
        return None
    full_graph = cudagraph_runtime_mode == CUDAGraphMode.FULL or (
        cudagraph_runtime_mode == CUDAGraphMode.NONE and (torch.npu.is_current_stream_capturing() is True)
    )
    return MoECommType.ALLGATHER if full_graph else MoECommType.ALLTOALL


def should_dispatch_with_quant_for_lora(lora_context, inputs, with_quant: bool) -> bool:
    """Keep EP ranks aligned: quantized LoRA/unfused batches stay floating-point across dispatch."""
    quant_type = inputs.quant.quant_type
    if inputs.quant.is_quant and (
        has_collective_moe_lora(lora_context) or should_use_unfused_quant_moe_for_lora(lora_context, quant_type)
    ):
        from vllm_ascend.lora.quant_moe import validate_quant_moe_lora_activation_input

        validate_quant_moe_lora_activation_input(
            quant_type=quant_type, hidden_states=inputs.hidden_states, dynamic_scale=inputs.routing.pertoken_scale
        )
        return False
    return with_quant


def uses_precast_router_weight(gate: nn.Module) -> bool:
    return hasattr(gate, "weight_fp32") and not isinstance(gate, BaseLayerWithLoRA)


def forward_router_gate_with_lora(
    gate: nn.Module, router_input: torch.Tensor, *, moe_config=None, gathered_input: torch.Tensor | None = None
) -> torch.Tensor:
    """Run router gate, gathering SP shards only when an active LoRA gate needs full-batch Punica rows."""
    if (
        isinstance(gate, BaseLayerWithLoRA)
        and getattr(moe_config, "is_sequence_parallel", False)
        and moe_config.tp_group.world_size > 1
    ):
        # Punica token_lora_indices addresses the full unsharded batch [0..num_tokens), so TP > 0
        # SP shards cannot run the LoRA wrapper locally without misrouting rank 0's adapter IDs.
        # When no LoRA delta applies to gate (e.g. pure-base graph/batch), run base_layer locally.
        if not layer_has_active_lora_delta(gate, default_without_punica=True) and callable(
            getattr(gate, "base_layer", None)
        ):
            out = gate.base_layer(router_input)
            return out[0] if isinstance(out, tuple) else out
        tp_group = moe_config.tp_group
        full_in = (
            gathered_input if gathered_input is not None else tensor_model_parallel_all_gather(router_input, dim=0)
        )
        total = full_in.shape[0]
        ntok = getattr(_EXTRA_CTX, "num_tokens", None)
        active = ntok if isinstance(ntok, int) and 0 < ntok <= total else total
        out = gate(full_in[:active])
        logits = out[0] if isinstance(out, tuple) else out
        if active < total:
            logits = torch.cat((logits, logits.new_zeros((total - active, logits.shape[-1]))), dim=0)
        return torch.tensor_split(logits, tp_group.world_size, dim=0)[tp_group.rank_in_group][: router_input.shape[0]]
    out = gate(router_input)
    return out[0] if isinstance(out, tuple) else out


def has_wrapped_shared_expert_lora(layer: Any) -> bool:
    return layer is not None and any(
        isinstance(getattr(layer, attr, None), BaseLayerWithLoRA)
        for attr in ("gate_up_proj", "down_proj", "expert_gate")
    )


def prepare_lora_indices(
    lora_context,
    *,
    num_tokens: int,
    pad_size: int,
    tp_size: int,
    tp_rank: int,
) -> None:
    """Truncate, pad, and TP-split the per-token LoRA index tensor,
    storing the result in ``lora_context.split_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None``.
    """
    token_indices = slice_local_lora_indices(lora_context, num_tokens=num_tokens, pad_size=pad_size)
    if tp_size > 1:
        lora_context.split_lora_indices = torch.tensor_split(token_indices, tp_size, dim=0)[tp_rank]
    else:
        # use ep for dp without tp.
        lora_context.split_lora_indices = token_indices


def preprocess_lora_indices(
    lora_context,
    *,
    topk_ids: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Expand and permute LoRA token indices for the AlltoAll dispatch path.

    Reads ``lora_context.split_lora_indices``, repeats each entry by
    ``topk``, applies the token permutation to align with the dispatched
    hidden states, and stores the result in
    ``lora_context.permuted_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``split_lora_indices`` has been populated.
    """
    split_indices = getattr(lora_context, "split_lora_indices", None)
    if split_indices is None:
        return
    if split_indices.numel() == 0 or reversed_permutation_mapping.numel() == 0:
        lora_context.permuted_lora_indices = split_indices.new_empty((0,))
        return
    expanded = split_indices.repeat_interleave(topk_ids.shape[1])
    permutation = torch.argsort(reversed_permutation_mapping.reshape(-1).long())
    lora_context.permuted_lora_indices = expanded[permutation]


def postprocess_lora_indices(
    lora_context,
    *,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Re-permute exchanged LoRA indices to align with the global token
    ordering after ``npu_moe_token_permute`` in the AlltoAll dispatch
    postprocess.

    Reads ``lora_context.exchanged_lora_indices``, applies the
    global permutation, and writes the result back.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``exchanged_lora_indices`` has been populated.
    """
    exchanged = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged is None:
        return
    if exchanged.numel() == 0 or reversed_permutation_mapping.numel() == 0:
        lora_context.exchanged_lora_indices = exchanged.reshape(-1)
        return
    permutation = torch.argsort(reversed_permutation_mapping.reshape(-1).long())
    lora_context.exchanged_lora_indices = exchanged[permutation]


def all2all_lora_indices(
    lora_context,
    *,
    output_splits,
    input_splits,
    ep_group,
) -> None:
    """Exchange permuted LoRA indices across EP ranks via all_to_all.

    Reads ``lora_context.permuted_lora_indices``, performs the all_to_all
    exchange with the given splits and group, and stores the result in
    ``lora_context.exchanged_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``permuted_lora_indices`` has been populated.
    """
    permuted = getattr(lora_context, "permuted_lora_indices", None)
    if permuted is None:
        return
    from vllm_ascend.ops.fused_moe.moe_utils import async_all_to_all

    lora_dtype = permuted.dtype
    _, exchanged, handle = async_all_to_all(permuted, output_splits, input_splits, ep_group)
    handle.wait()
    lora_context.exchanged_lora_indices = exchanged.to(lora_dtype)


def sync_lora_context(quant_method, lora_context):
    """Push ``lora_context`` onto MoE communication singletons, or clear
    them when ``lora_context`` is ``None``.

    Encapsulates the ``hasattr``/``set_lora_context`` pattern shared by
    setup and teardown so callers just pass the target value.
    """
    if hasattr(_EXTRA_CTX.moe_comm_method, "set_lora_context"):
        _EXTRA_CTX.moe_comm_method.set_lora_context(lora_context)
    if hasattr(quant_method, "set_lora_context"):
        quant_method.set_lora_context(lora_context)


def sync_ep_flags(flags: list[int], device: torch.device | str | None = None) -> list[int]:
    """Element-wise MAX reduce int flags across the EP group when distributed EP > 1."""
    if not flags or not torch.distributed.is_initialized():
        return list(flags)
    try:
        ep_group = get_ep_group()
    except (AssertionError, RuntimeError):
        return list(flags)
    if ep_group is None or ep_group.world_size <= 1:
        return list(flags)
    cpu_group = getattr(ep_group, "cpu_group", None)
    group = cpu_group or getattr(ep_group, "device_group", None)
    if group is None:
        return list(flags)
    tensor = torch.tensor(flags, dtype=torch.int32, device="cpu" if cpu_group is not None else (device or "cpu"))
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX, group=group)
    return [int(v) for v in tensor.tolist()]


def get_moe_lora_unsupported_reason(moe_config, lora_config=None) -> str | None:
    """Return an error reason when a MoE topology or device cannot wrap routed experts for LoRA."""
    if moe_config is not None and getattr(moe_config, "dp_size", 1) > 1:
        return (
            "Ascend MoE LoRA does not support data_parallel_size > 1. "
            "Set data_parallel_size=1 (TP and EP remain supported)."
        )
    if is_310p():
        return (
            "Ascend routed-expert MoE LoRA is not supported on Atlas 300I Duo. "
            "Use Atlas A2 or Atlas A3 for routed-expert MoE LoRA, or drop routed-expert weights from the adapter."
        )
    if moe_config is None:
        return None
    moe_parallel = getattr(moe_config, "moe_parallel_config", None)
    if bool(getattr(moe_config, "use_ep", getattr(moe_parallel, "use_ep", False))):
        ep_size, num_experts = getattr(moe_parallel, "ep_size", 1), getattr(moe_config, "num_experts", 0)
        if isinstance(ep_size, int) and isinstance(num_experts, int) and ep_size > 1 and num_experts % ep_size != 0:
            return (
                "Ascend routed-expert MoE LoRA requires global_num_experts to be evenly "
                f"divisible by ep_size (got num_experts={num_experts}, ep_size={ep_size}). "
                "Adjust --tensor-parallel-size / --enable-expert-parallel or drop routed-expert weights."
            )
    elif lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
        moe_tp_size = getattr(moe_parallel, "tp_size", getattr(moe_config, "tp_size", 1))
        if moe_tp_size > 1:
            return (
                "Ascend routed-expert MoE LoRA does not support --fully-sharded-loras "
                f"with MoE tensor parallelism (tp_size={moe_tp_size}). "
                "Disable --fully-sharded-loras or drop routed-expert weights from the adapter."
            )
    return None


def _assert_ascend_moe_lora_supported(base_layer: nn.Module) -> None:
    moe_config = getattr(base_layer, "moe_config", None)
    reason = get_moe_lora_unsupported_reason(moe_config)
    if reason is not None:
        raise NotImplementedError(reason)
    vllm_config = get_current_vllm_config_or_none()
    enable_eplb = bool(
        (vllm_config is not None and vllm_config.parallel_config.enable_eplb)
        or getattr(moe_config, "enable_eplb", False)
    )
    if enable_eplb:
        raise AssertionError(
            "Ascend MoE LoRA is incompatible with EPLB "
            "(expert placement and migration do not rearrange per-expert LoRA weights). "
            "Disable --enable-eplb when using MoE LoRA."
        )
    if get_ascend_config().enable_fused_mc2 != 0:
        raise AssertionError(
            "Ascend MoE LoRA cannot patch FusedMC2 path "
            "(dispatch_ffn_combine/mega_moe is a single fused C++ op). "
            "Set additional_config.enable_fused_mc2 to 0."
        )
    if getattr(base_layer, "_shared_experts", None) is not None:
        logger.warning_once(
            "Ascend MoE LoRA: shared_experts detected. Routed-expert LoRA "
            "uses the MoE path; shared-expert LoRA uses dense wrappers with "
            "the compatible NPU expand-slice implementation."
        )


def _recover_ep_allgather_rows(lora_context, expanded_row_idx, topk_ids):
    """Align rank-local expert IDs and adapter slots with the fixed-size dispatch buffer."""
    num_tokens = topk_ids.shape[0]
    slots = getattr(lora_context, "gathered_lora_indices", None)
    dp_size = getattr(lora_context, "dp_size", 1 if getattr(lora_context, "replicated_batch", True) else 2)
    if dp_size > 1 and (slots is None or getattr(lora_context.punica_wrapper, "moe_lora_slot_ids", None) is None):
        raise ValueError("AllGather EP LoRA with DP > 1 requires cross-DP adapter coordination and gathered slots.")
    if slots is None:
        slots = lora_context.punica_wrapper.token_lora_indices[:num_tokens]
        if slots.numel() < num_tokens:
            slots = torch.nn.functional.pad(slots, (0, num_tokens - slots.numel()), value=-1)
    elif slots.numel() != num_tokens:
        raise ValueError("AllGather EP LoRA requires one adapter slot per gathered token.")

    # A shorter replay only overwrites the live prefix of the captured slot
    # buffer. The runner's mask is local; cross-DP slots are padded before gather.
    if dp_size == 1 and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None and padding.shape == slots.shape:
            slots = slots.masked_fill(padding, -1)

    # Match the contiguous active_expert_range used by AllGather dispatch.
    count = lora_context.local_num_experts
    flat_topk = topk_ids.reshape(-1)
    expert_map = getattr(lora_context, "expert_map", None)
    if expert_map is not None:
        expert_map = expert_map.to(flat_topk.device) if expert_map.device != flat_topk.device else expert_map
        valid = (flat_topk >= 0) & (flat_topk < expert_map.numel())
        mapped = expert_map[flat_topk.clamp(0, expert_map.numel() - 1)].to(torch.long)
        experts = torch.where(valid, mapped, torch.full_like(mapped, -1))
    else:
        ep_rank, ep_size = getattr(lora_context, "ep_rank", 0), getattr(lora_context, "ep_size", 1)
        global_n = getattr(lora_context, "global_num_experts", 0)
        if ep_size > 1 and global_n > 0:
            base_e, rem = divmod(global_n, ep_size)
            ep_offset = ep_rank * base_e + min(ep_rank, rem)
        else:
            ep_offset = ep_rank * count
        experts = flat_topk.to(torch.long) - ep_offset
    expanded = expanded_row_idx.reshape(-1)
    # Sort remote and dropped routes last without changing the graph shape.
    local = (expanded >= 0) & (experts >= 0) & (experts < count)
    order = torch.where(local, expanded, expanded.numel())
    perm = torch.argsort(order.to(torch.float32))
    active = local[perm]
    expert_ids = torch.where(active, experts[perm].long(), 0)
    adapter_slots = torch.where(active, slots[perm // lora_context.top_k], -1)
    return expert_ids, adapter_slots


def _recover_moe_lora_routing_allgather(lora_context, expanded_row_idx, topk_ids):
    """Recover per-permuted-row (expert_id, lora_slot) for AllGather dispatched rows.

    Sends ``-1`` (off-rank EP experts) past all valid indices so inactive tail rows
    cannot collide with sorted row 1 while keeping ``argsort`` graph-capturable.
    """
    if getattr(lora_context, "use_ep", False):
        return _recover_ep_allgather_rows(lora_context, expanded_row_idx, topk_ids)

    _assert_replicated_moe_lora_batch(lora_context)
    flat_expanded = expanded_row_idx.reshape(-1)
    expanded = torch.where(flat_expanded >= 0, flat_expanded, torch.full_like(flat_expanded, flat_expanded.numel())).to(
        torch.float32
    )
    inv_perm = torch.argsort(expanded)
    active_row = flat_expanded[inv_perm] >= 0
    expert_per_row = topk_ids.reshape(-1)[inv_perm].to(torch.long)

    gathered = getattr(lora_context, "gathered_lora_indices", None)
    token_lora_indices = (
        gathered.reshape(-1).to(torch.long) if gathered is not None else lora_context.punica_wrapper.token_lora_indices
    )
    orig_token = inv_perm // lora_context.top_k
    if token_lora_indices.numel() == 0:
        lora_per_row = torch.full_like(orig_token, -1, dtype=torch.long)
    else:
        lora_per_row = token_lora_indices[orig_token.clamp(max=token_lora_indices.numel() - 1)]
    return expert_per_row, torch.where(active_row, lora_per_row, torch.full_like(lora_per_row, -1))


def _recover_moe_lora_routing_all2all(
    lora_context,
    group_list: torch.Tensor,
):
    """Recover per-row (expert_id, lora_id) for the AlltoAll dispatched tokens.

    In the AlltoAll + EP path, tokens have already been exchanged via
    all_to_all and sorted by local expert.  ``group_list`` tells us how
    many tokens belong to each local expert. The LoRA indices for those
    dispatched rows are stored on ``lora_context.exchanged_lora_indices``.

    Returns:
        expert_per_row: [num_dispatched_tokens] local expert id (0..E-1)
        lora_per_row:   [num_dispatched_tokens] lora adapter id (-1 = none)
    """
    _assert_replicated_moe_lora_batch(lora_context)
    num_local_experts = lora_context.local_num_experts
    exchanged_lora_indices = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged_lora_indices is None:
        raise AssertionError("AlltoAll MoE LoRA requires exchanged_lora_indices in lora_context.")

    # Build per-token expert IDs
    expert_per_row = torch.repeat_interleave(
        torch.arange(num_local_experts, device=group_list.device),
        group_list,
    )

    lora_per_row = exchanged_lora_indices.reshape(-1).to(torch.long)
    if expert_per_row.numel() != lora_per_row.numel():
        raise AssertionError(
            "AlltoAll MoE LoRA routing metadata is misaligned: "
            f"group_list describes {expert_per_row.numel()} rows, but "
            f"received {lora_per_row.numel()} LoRA indices."
        )

    return expert_per_row, lora_per_row


def moe_lora_apply_w13(lora_context, *, gate_up_out, hidden_states, lora_routing):
    """Add the w13 LoRA delta into ``gate_up_out`` (in place), before activation.

    Called from ``unquant_apply_mlp`` right after the base gate_up GMM.

    Args:
        lora_routing: (expert_per_row, lora_per_row) pre-computed by the
            caller via _recover_moe_lora_routing (AllGather) or
            _recover_moe_lora_routing_all2all (AlltoAll).
    """
    expert_per_row, lora_per_row = lora_routing
    # EP rank may receive 0 dispatched tokens when all tokens route to
    # experts on other ranks. Skip LoRA to avoid passing empty tensors
    # to add_lora_fused_moe (which can trigger NPU kernel crashes).
    if expert_per_row.numel() == 0:
        return
    lora_context.punica_wrapper.add_lora_fused_moe(
        y=gate_up_out,
        x=hidden_states,
        lora_a_stacked=lora_context.w13_lora_a_stacked,
        lora_b_stacked=lora_context.w13_lora_b_stacked,
        expert_ids=expert_per_row,
        adapter_enabled=lora_context.adapter_enabled,
        fully_sharded=bool(getattr(lora_context, "fully_sharded", False) and getattr(lora_context, "tp_size", 1) > 1),
        token_lora_mapping=lora_per_row,
    )


def moe_lora_apply_w2(lora_context, *, down_out, silu_out, lora_routing):
    """Add the w2 LoRA delta into ``down_out`` (in place), after the down GMM.

    Reuses the per-row routing computed by ``moe_lora_apply_w13``; ``silu_out``
    is the activation output that fed the base down GMM.
    """
    expert_per_row, lora_per_row = lora_routing
    # EP rank may receive 0 dispatched tokens; skip LoRA to avoid NPU
    # kernel crashes with empty tensors, but still clear per-forward indices.
    try:
        if expert_per_row.numel() == 0:
            return
        lora_context.punica_wrapper.add_lora_fused_moe(
            y=down_out,
            x=silu_out,
            lora_a_stacked=lora_context.w2_lora_a_stacked,
            lora_b_stacked=lora_context.w2_lora_b_stacked,
            expert_ids=expert_per_row,
            adapter_enabled=lora_context.adapter_enabled,
            fully_sharded=bool(
                getattr(lora_context, "fully_sharded", False) and getattr(lora_context, "tp_size", 1) > 1
            ),
            token_lora_mapping=lora_per_row,
        )
    finally:
        # Clear per-forward intermediate indices now that the LoRA delta
        # for this layer has been fully applied — they are not needed for
        # the remaining combine/finalize stages.
        reset_lora_indices(lora_context)


@dataclass(slots=True)
class AscendMoELoRAContext(MoELoRAContext):
    use_ep: bool = False
    ep_rank: int = 0
    ep_size: int = 1
    global_num_experts: int = 0
    expert_map: torch.Tensor | None = None
    layer_lora_slots: set[int] | None = None
    ep_lora_slots: set[int] | None = None
    replicated_batch: bool = True
    split_lora_indices: torch.Tensor | None = None
    permuted_lora_indices: torch.Tensor | None = None
    exchanged_lora_indices: torch.Tensor | None = None
    dp_size: int = 1
    gathered_lora_indices: torch.Tensor | None = None


class AscendFusedMoEWithLoRA(FusedMoEWithLoRA):
    """Ascend-native MoE-LoRA wrapper.

    Reuses upstream weight allocation, set_lora, reset_lora, and slicing.
    Instead of the GPU modular-kernel injection, it publishes a per-layer
    ``MoELoRAContext`` onto the base layer (``_ascend_moe_lora_context``).
    The Ascend unquant MoE path threads that context through
    ``MoEFusedExpertsInput`` -> ``MoEMlpComputeInput`` and applies the LoRA
    delta natively inside ``unquant_apply_mlp`` (see
    ``moe_lora_apply_w13`` / ``moe_lora_apply_w2`` below) -- no runtime
    monkey-patch of ``comm._apply_mlp``.
    """

    def __init__(self, base_layer: nn.Module) -> None:
        # Skip FusedMoEWithLoRA.__init__: it immediately asserts Triton
        # internals and calls _inject_lora_into_fused_moe which is GPU-only.
        BaseLayerWithLoRA.__init__(self)
        self.base_layer = base_layer
        _assert_ascend_moe_lora_supported(base_layer)
        self.moe_config = base_layer.moe_config
        self._validate_expert_placement()
        # Match upstream FusedMoEWithLoRA: EP collapses the MoE TP dimension
        # to one and shards experts across the original TP group.  Using the
        # global TP rank/size here would incorrectly TP-slice every local
        # expert's LoRA weights a second time.
        moe_parallel_config = self.moe_config.moe_parallel_config
        self.tp_size = moe_parallel_config.tp_size
        self.tp_rank = moe_parallel_config.tp_rank
        self.device = _get_lora_device(base_layer)
        if vllm_version_is("0.35.0"):
            self._enable_aux_cuda_stream = envs.VLLM_LORA_ENABLE_DUAL_STREAM
        else:
            self._enable_aux_cuda_stream = False
        # _build_lora_context is inherited from vLLM, whose GPU constructor
        # normally initializes these fields. Ascend deliberately skips it.
        self._lora_stream = None
        self._events = None
        self.enable_moe_shared_loras = False
        self._w13_slices = 2 if base_layer.moe_config.is_act_and_mul else 1
        # Mirrors per-(lora_id) layout of `self.lora_a_stacked` (built in
        # `create_lora_weights`) so `create_dummy_lora`'s n_slices fallback
        # matches `lora_a_stacked` length under EP.
        self.n_slices = self.local_num_experts * (self._w13_slices + 1)
        self._lora_slots: set[int] = set()
        self._ep_lora_slots: set[int] = set()
        # Preserve the model-manager-visible module path used to discover and
        # wrap shared_experts.{gate_up,down}_proj as ordinary dense LoRA.
        shared_experts = getattr(base_layer, "_shared_experts", None)
        if shared_experts is not None:
            self._shared_experts = shared_experts

    def _verify_lora_config(self, lora_config: LoRAConfig) -> None:
        super()._verify_lora_config(lora_config)
        if self.fully_sharded and self.tp_size > 1:
            reason = get_moe_lora_unsupported_reason(self.moe_config, lora_config)
            raise NotImplementedError(
                reason or f"Ascend MoE LoRA does not support --fully-sharded-loras (tp={self.tp_size})."
            )

    def _validate_expert_placement(self) -> None:
        # Match upstream FusedMoEWithLoRA._ep_check for expert placement while
        # skipping its GPU-only all2all_backend assertion: Ascend uses its own
        # MoECommType.ALLTOALL path and defaults all2all_backend to
        # "flashinfer_all2allv" when FlashComm1 is disabled.
        if self.use_ep:
            placement = self.base_layer.expert_placement_strategy
            # Current MoE LoRA weight loading assumes each EP rank owns a
            # contiguous range of global experts, which only holds under linear
            # placement.
            if placement != "linear":
                raise ValueError(
                    "Fused MoE LoRA with EP requires linear expert placement: "
                    "adapter loading assumes a contiguous range of experts "
                    f"on each rank, got '{placement}'. "
                    "Set expert_placement_strategy='linear' "
                    "(--expert-placement-strategy linear) to use MoE LoRA "
                    "with expert parallelism."
                )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self._lora_slots.discard(index)
        self._ep_lora_slots.discard(index)

    def set_lora(self, index: int, lora_a, lora_b) -> None:
        super().set_lora(index, lora_a, lora_b)
        self._lora_slots.add(index)
        self._ep_lora_slots.add(index)

    def _build_lora_context(self):
        ctx = super()._build_lora_context()
        re_mod = getattr(self.base_layer, "routed_experts", None)
        expert_map = getattr(re_mod, "ascend_expert_map", None)
        if expert_map is None:
            expert_map = getattr(self.base_layer, "expert_map", None)
        ep_cfg = getattr(self.moe_config, "moe_parallel_config", None)
        dp_size = int(getattr(ep_cfg, "dp_size", getattr(self.moe_config, "dp_size", 1)))
        return AscendMoELoRAContext(
            **{f.name: getattr(ctx, f.name) for f in fields(MoELoRAContext)},
            use_ep=bool(getattr(ep_cfg, "use_ep", self.use_ep)),
            ep_rank=int(getattr(ep_cfg, "ep_rank", 0)),
            ep_size=int(getattr(ep_cfg, "ep_size", 1)),
            dp_size=dp_size,
            global_num_experts=int(getattr(self.moe_config, "num_experts", 0)),
            expert_map=expert_map,
            layer_lora_slots=self._lora_slots,
            ep_lora_slots=self._ep_lora_slots,
            replicated_batch=dp_size == 1,
        )

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    def set_mapping(self, punica_wrapper):
        # Publish per-layer MoELoRAContext through the Ascend MoE runner once punica_wrapper is bound.
        BaseLayerWithLoRA.set_mapping(self, punica_wrapper)
        self.base_layer.set_lora_context(self._build_lora_context())

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if not super().can_replace_layer(source_layer, lora_config, packed_modules_list, model_config):
            return False
        reason = get_moe_lora_unsupported_reason(getattr(source_layer, "moe_config", None), lora_config)
        if reason is not None:
            logger.warning_once("%s", reason)
            return False
        return True


class AscendFusedMoE3DWithLoRA(AscendFusedMoEWithLoRA, FusedMoE3DWithLoRA):
    """For checkpoints that already fuse w1+w3 into a 3D weight (single slice)."""

    def __init__(self, base_layer: nn.Module) -> None:
        AscendFusedMoEWithLoRA.__init__(self, base_layer)
        # Override: 3D MoE LoRA uses a single w13 slice.
        self._w13_slices = 1


# ----------------------------------------------------------------------
# Upstream compatibility shim: vllm/lora/model_manager.py:create_dummy_lora
# branches on `module.__class__.__name__ == "FusedMoEWithLoRA"` (and the
# 3D variant). Without this override, our subclasses would skip the
# pack_moe path and hit the generic pack() fallback, which produces a
# flat list of N_experts * 3 sub-LoRAs -- `set_lora` then fails with
# "too many values to unpack (expected 3)".
#
# Overriding only __name__ keeps the actual class object distinct (so
# isinstance / type identity / debugging are unaffected) but lets the
# upstream string compare hit our objects.
# ----------------------------------------------------------------------
AscendFusedMoEWithLoRA.__name__ = "FusedMoEWithLoRA"
AscendFusedMoE3DWithLoRA.__name__ = "FusedMoE3DWithLoRA"
