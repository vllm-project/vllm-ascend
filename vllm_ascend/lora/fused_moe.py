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

import torch
from torch import nn
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.lora.lora_ops import _slice_sp_lora_rows
from vllm_ascend.utils import vllm_version_is

_MOE_LORA_INDEX_FIELDS = (
    "split_lora_indices",
    "permuted_lora_indices",
    "exchanged_lora_indices",
)


def has_lora(lora_context) -> bool:
    """Return whether the current batch contains at least one LoRA token."""
    return lora_context is not None and not lora_context.punica_wrapper.no_lora


def reset_lora_indices(lora_context) -> None:
    for field in _MOE_LORA_INDEX_FIELDS:
        if hasattr(lora_context, field):
            delattr(lora_context, field)


def prepare_lora_indices(
    lora_context,
    *,
    num_tokens: int,
    pad_size: int,
    tp_size: int,
    tp_rank: int,
    already_sharded: bool = False,
) -> None:
    """Truncate, pad, and TP-split the per-token LoRA index tensor,
    storing the result in ``lora_context.split_lora_indices``.

    When ``already_sharded=True`` (sequence-parallel MoE where inputs are
    already TP-sharded to ``num_tokens`` local rows), slice global rows
    ``[tp_rank * num_tokens, (tp_rank + 1) * num_tokens)`` and pad any
    trailing rows beyond the batch's valid tokens with ``-1``.

    Caller must ensure ``lora_context`` is not ``None``.
    """
    pw = lora_context.punica_wrapper
    if already_sharded:
        start = tp_rank * num_tokens if tp_size > 1 else 0
        full_indices = getattr(pw, "_token_lora_indices", None)
        indices_len = getattr(pw, "indices_len", None)
        valid_tokens = int(indices_len[0]) if indices_len and indices_len[0] is not None else None
        if isinstance(full_indices, torch.Tensor) and valid_tokens is not None and start + num_tokens <= valid_tokens:
            lora_context.split_lora_indices = torch.narrow(full_indices, 0, start, num_tokens)
        else:
            lora_context.split_lora_indices = _slice_sp_lora_rows(pw.token_lora_indices, start, num_tokens)
        return

    target_tokens = num_tokens + max(pad_size, 0)
    token_indices = pw.token_lora_indices[:num_tokens]
    if token_indices.size(0) < target_tokens:
        token_indices = torch.nn.functional.pad(token_indices, (0, target_tokens - token_indices.size(0)), value=-1)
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
    slot_to_id = getattr(getattr(lora_context, "punica_wrapper", None), "_slot_to_lora_id", None)
    if isinstance(slot_to_id, torch.Tensor) and slot_to_id.numel() > 0:
        slot_to_id_dev = slot_to_id if slot_to_id.device == permuted.device else slot_to_id.to(permuted.device)
        safe_slots = permuted.clamp(min=0, max=slot_to_id_dev.size(0) - 1).to(torch.long)
        # Exchange globally stable lora_int_id rather than process-local slot indices
        # so differing per-worker hash/set activation orders still resolve to the
        # sender's exact adapter on the receiving EP worker (static-shape, graph-safe).
        send_tensor = torch.where(
            permuted >= 0,
            slot_to_id_dev[safe_slots],
            torch.full_like(safe_slots, -1),
        )
        _, exchanged_ids, handle = async_all_to_all(send_tensor, output_splits, input_splits, ep_group)
        handle.wait()
        exchanged_ids = exchanged_ids.to(torch.long)
        matches = (exchanged_ids.unsqueeze(-1) == slot_to_id_dev.unsqueeze(0)) & (exchanged_ids.unsqueeze(-1) > 0)
        local_slots = torch.where(
            matches.any(dim=-1),
            matches.to(torch.int64).argmax(dim=-1),
            torch.full_like(exchanged_ids, -1),
        )
        lora_context.exchanged_lora_indices = local_slots.to(lora_dtype)
        return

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


def _get_moe_dp_size(base_layer: nn.Module) -> int:
    vllm_config = get_current_vllm_config_or_none()
    return max(
        int(getattr(getattr(vllm_config, "parallel_config", None), "data_parallel_size", 1) or 1),
        int(getattr(getattr(base_layer, "moe_config", None), "dp_size", 1) or 1),
    )


def _is_fully_sharded_lora_enabled() -> bool:
    vllm_config = get_current_vllm_config_or_none()
    return bool(getattr(getattr(vllm_config, "lora_config", None), "fully_sharded_loras", False))


def _has_nonzero_lora_weights(tensors: torch.Tensor | list[torch.Tensor | None] | None) -> bool:
    if tensors is None:
        return False
    if isinstance(tensors, torch.Tensor):
        return bool(tensors.any())
    return any(isinstance(t, torch.Tensor) and bool(t.any()) for t in tensors)


def routed_moe_lora_unsupported_reason(moe_layer: nn.Module, lora_config=None) -> str | None:
    base = moe_layer.base_layer if isinstance(moe_layer, BaseLayerWithLoRA) else moe_layer
    moe_cfg = getattr(base, "moe_config", None)
    mpc = getattr(moe_cfg, "moe_parallel_config", None)
    dp_size = max(
        int(getattr(moe_layer, "_dp_size", 1) or 1),
        _get_moe_dp_size(base),
        int(getattr(mpc, "dp_size", 1) or 1),
    )
    if dp_size > 1:
        return (
            "Ascend routed-expert MoE LoRA is incompatible with data_parallel_size > 1 "
            "(each DP worker manages LoRA adapter slots and weight residency independently). "
            "Use attention/dense-only adapters under DP > 1 or set --data-parallel-size 1."
        )
    fully_sharded = (
        bool(getattr(lora_config, "fully_sharded_loras", False))
        if lora_config is not None
        else (bool(getattr(moe_layer, "_fully_sharded", False)) or _is_fully_sharded_lora_enabled())
    )
    p_cfg = getattr(get_current_vllm_config_or_none(), "parallel_config", None)
    use_ep = (
        bool(getattr(mpc, "use_ep", False))
        if mpc is not None
        else bool(getattr(moe_layer, "use_ep", False) or getattr(p_cfg, "enable_expert_parallel", False))
    )
    if fully_sharded and use_ep:
        return (
            "Ascend routed-expert MoE LoRA is incompatible with --fully-sharded-loras when enable_expert_parallel=True."
        )
    if mpc is not None:
        moe_tp_size = int(getattr(mpc, "tp_size", 1) or 1)
    elif hasattr(moe_layer, "tp_size"):
        moe_tp_size = int(getattr(moe_layer, "tp_size", 1) or 1)
    else:
        moe_tp_size = int(getattr(p_cfg, "tensor_parallel_size", 1) or 1)
    if fully_sharded and moe_tp_size > 1:
        return (
            "Ascend routed-expert MoE LoRA is incompatible with --fully-sharded-loras when TP > 1 "
            "(TP-sharded routed A/B ranks and shard offsets are not implemented). "
            "Disable --fully-sharded-loras or use attention/dense-only adapters."
        )
    return None


def _assert_ascend_moe_lora_supported(base_layer: nn.Module) -> None:
    vllm_config = get_current_vllm_config_or_none()
    enable_eplb = bool(
        (vllm_config is not None and vllm_config.parallel_config.enable_eplb)
        or getattr(getattr(base_layer, "moe_config", None), "enable_eplb", False)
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
    if lora_context.dp_size > 1 and (
        slots is None or getattr(lora_context.punica_wrapper, "moe_lora_slot_ids", None) is None
    ):
        raise ValueError("AllGather EP LoRA with DP > 1 requires cross-DP adapter coordination and gathered slots.")
    if slots is None:
        slots = lora_context.punica_wrapper.token_lora_indices[:num_tokens]
        if slots.numel() < num_tokens:
            slots = torch.nn.functional.pad(slots, (0, num_tokens - slots.numel()), value=-1)
    elif slots.numel() != num_tokens:
        raise ValueError("AllGather EP LoRA requires one adapter slot per gathered token.")

    # A shorter replay only overwrites the live prefix of the captured slot
    # buffer. The runner's mask is local; cross-DP slots are padded before gather.
    if lora_context.dp_size == 1 and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None and padding.shape == slots.shape:
            slots = slots.masked_fill(padding, -1)

    # Match the contiguous active_expert_range used by AllGather dispatch.
    count = lora_context.local_num_experts
    experts = topk_ids.reshape(-1) - lora_context.ep_rank * count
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
    """Recover per-permuted-row (expert_id, lora_slot) for the dispatched rows.

    npu_moe_init_routing semantics (verified empirically): ``expanded_row_idx``
    is indexed by the ORIGINAL flat (token, k) position and gives where that
    pair landed in the expert-sorted array -- not the reverse. So recovering
    "which (token, k) pair does sorted row i hold" needs the inverse permutation
    of ``expanded``, not a direct gather by it. ``argsort`` output shape ==
    input shape (value-independent), so this stays graph-capturable -- no
    ``.item()``/data-dependent host sync.
    """
    if getattr(lora_context, "use_ep", False):
        return _recover_ep_allgather_rows(lora_context, expanded_row_idx, topk_ids)

    top_k = lora_context.top_k
    expanded = torch.abs(expanded_row_idx).to(torch.float32)
    inv_perm = torch.argsort(expanded)
    expert_per_row = topk_ids.reshape(-1)[inv_perm].to(torch.long)

    # token_lora_indices is a 1D LongTensor sized to max_num_batched_tokens
    # (host-known constant). Clamping defensively to the last index is a no-op
    # in normal operation but keeps the gather graph-safe.
    orig_token = inv_perm // top_k
    token_lora_indices = lora_context.punica_wrapper.token_lora_indices
    orig_token = orig_token.clamp_(max=token_lora_indices.numel() - 1)
    lora_per_row = token_lora_indices[orig_token]
    return expert_per_row, lora_per_row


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
        token_lora_mapping=lora_per_row,
    )


def moe_lora_apply_w2(lora_context, *, down_out, silu_out, lora_routing):
    """Add the w2 LoRA delta into ``down_out`` (in place), after the down GMM.

    Reuses the per-row routing computed by ``moe_lora_apply_w13``; ``silu_out``
    is the activation output that fed the base down GMM.
    """
    expert_per_row, lora_per_row = lora_routing
    # EP rank may receive 0 dispatched tokens; skip LoRA to avoid NPU
    # kernel crashes with empty tensors.
    if expert_per_row.numel() == 0:
        return
    lora_context.punica_wrapper.add_lora_fused_moe(
        y=down_out,
        x=silu_out,
        lora_a_stacked=lora_context.w2_lora_a_stacked,
        lora_b_stacked=lora_context.w2_lora_b_stacked,
        expert_ids=expert_per_row,
        adapter_enabled=lora_context.adapter_enabled,
        token_lora_mapping=lora_per_row,
    )
    # Clear per-forward intermediate indices now that the LoRA delta
    # for this layer has been fully applied — they are not needed for
    # the remaining combine/finalize stages.
    reset_lora_indices(lora_context)


@dataclass(slots=True)
class AscendMoELoRAContext(MoELoRAContext):
    use_ep: bool = False
    split_lora_indices: torch.Tensor | None = None
    permuted_lora_indices: torch.Tensor | None = None
    exchanged_lora_indices: torch.Tensor | None = None
    ep_rank: int = 0
    dp_size: int = 1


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
        self._dp_size = _get_moe_dp_size(base_layer)
        self._validate_expert_placement()
        # Match upstream FusedMoEWithLoRA: EP collapses the MoE TP dimension
        # to one and shards experts across the original TP group.  Using the
        # global TP rank/size here would incorrectly TP-slice every local
        # expert's LoRA weights a second time.
        moe_parallel_config = self.moe_config.moe_parallel_config
        self.tp_size = moe_parallel_config.tp_size
        self.tp_rank = moe_parallel_config.tp_rank
        self._fully_sharded = _is_fully_sharded_lora_enabled()
        self.device = _get_lora_device(base_layer)
        if vllm_version_is("0.35.0"):
            self._enable_aux_cuda_stream = envs.VLLM_LORA_ENABLE_DUAL_STREAM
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
        # Preserve the model-manager-visible module path used to discover and
        # wrap shared_experts.{gate_up,down}_proj as ordinary dense LoRA.
        shared_experts = getattr(base_layer, "_shared_experts", None)
        if shared_experts is not None:
            self._shared_experts = shared_experts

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

    def _build_lora_context(self):
        lora_context = super()._build_lora_context()
        # Keep the LoRA weight tensors and Punica wrapper shared with the upstream
        # context. dataclasses.asdict() would deep-copy them.
        upstream_fields = {field.name: getattr(lora_context, field.name) for field in fields(MoELoRAContext)}
        parallel = self.moe_config.moe_parallel_config
        return AscendMoELoRAContext(
            **upstream_fields, use_ep=parallel.use_ep, ep_rank=parallel.ep_rank, dp_size=parallel.dp_size
        )

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        # vLLM LoRAModelManager rewires aliases (e.g. mlp.experts.gate) onto
        # the outer MoERunner LoRA wrapper without unwrapping base_layer.
        # Forward gate aliases into the inner runner so router execution sees LoRA.
        if name in ("gate", "shared_expert_gate") and isinstance(value, BaseLayerWithLoRA):
            base_layer = self._modules.get("base_layer")
            if base_layer is not None and name in base_layer._modules:
                setattr(base_layer, name, value)

    def _routed_lora_unsupported_reason(self) -> str | None:
        return routed_moe_lora_unsupported_reason(self)

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ):
        # Upstream FusedMoEWithLoRA.create_lora_weights rejects EP + fully_sharded_loras
        # during initialization; keep set_lora as defense-in-depth alongside load-time rejection.
        reason = self._routed_lora_unsupported_reason()
        if reason is not None:
            # Allow zero-initialized dummy warmup weights so default target_modules=None
            # attention-only LoRA deployments keep working, while explicitly rejecting
            # real routed-expert LoRA adapter weights.
            if _has_nonzero_lora_weights(lora_a) or _has_nonzero_lora_weights(lora_b):
                raise ValueError(reason)
            return
        super().set_lora(index, lora_a, lora_b)

    def set_mapping(self, punica_wrapper):
        # Upstream FusedMoEWithLoRA.set_mapping (vllm v0.22.0+) chains into
        # ``self._moe_kernel.fused_experts.set_lora_context(...)``, but
        # ``_moe_kernel`` is only set by the GPU modular-kernel path that we
        # deliberately skip in __init__. We instead build the per-layer
        # MoELoRAContext (now that punica_wrapper is available) and publish it
        # on the module that ``AscendUnquantizedFusedMoEMethod.apply`` reads via
        # ``getattr(layer, "_ascend_moe_lora_context", None)``
        # Build the per-layer MoELoRAContext once punica_wrapper is available and
        # publish it through the Ascend MoE runner. The runner stores it on
        # routed_experts; batch-local LoRA indices are refreshed before each forward.
        BaseLayerWithLoRA.set_mapping(self, punica_wrapper)
        if self._routed_lora_unsupported_reason() is not None:
            # Routed-expert LoRA is disabled for this topology (attention-only LoRA remains
            # supported), so leave the MoE runner on its native non-LoRA path.
            self.base_layer.set_lora_context(None)
            return
        self.base_layer.set_lora_context(self._build_lora_context())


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
