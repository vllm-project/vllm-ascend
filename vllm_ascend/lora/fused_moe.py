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
from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm import envs
from vllm.config import CUDAGraphMode, LoRAConfig, ParallelConfig, VllmConfig, get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.device.device_config import is_310p
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import LoRAConfig

_MOE_LORA_INDEX_FIELDS = (
    "gathered_lora_indices",
    "split_lora_indices",
    "permuted_lora_indices",
    "exchanged_lora_indices",
)


def has_lora(lora_context) -> bool:
    """Return whether the current batch contains at least one LoRA token."""
    return lora_context is not None and not lora_context.punica_wrapper.no_lora


def should_use_unfused_quant_moe_for_lora(lora_context, quant_type) -> bool:
    """Keep wrapped quantized MoE layers on their unfused BF16 boundary across capture and eager."""
    if lora_context is None:
        return False
    from vllm_ascend.lora.quant_moe import has_quant_moe_lora_impl

    return has_quant_moe_lora_impl(quant_type)


def has_wrapped_shared_expert_lora(layer: Any) -> bool:
    return layer is not None and any(
        isinstance(getattr(layer, attr, None), BaseLayerWithLoRA)
        for attr in ("gate_up_proj", "down_proj", "expert_gate")
    )


def reset_lora_indices(lora_context) -> None:
    for field in _MOE_LORA_INDEX_FIELDS:
        if hasattr(lora_context, field):
            delattr(lora_context, field)
    if hasattr(lora_context, "skip_lora"):
        lora_context.skip_lora = False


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
    token_indices = lora_context.punica_wrapper.token_lora_indices
    token_indices = token_indices[:num_tokens]
    if pad_size > 0:
        token_indices = torch.nn.functional.pad(token_indices, (0, pad_size), value=-1)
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


def _check_cross_dp_ep_lora(config: VllmConfig | None, quant_type: QuantType = QuantType.NONE) -> None:
    """Reject unsafe quantized dispatch in all modes, then check full graph replay."""
    if config is None or config.lora_config is None:
        raise ValueError("Cross-DP EP LoRA requires a LoRA configuration.")

    model = config.model_config
    # A base-only peer may receive LoRA tokens. Local activation flags can
    # disagree on scale exchange in AllToAllV and on LoRA deltas in the MLP.
    if model.quantization is not None or quant_type != QuantType.NONE:
        raise ValueError("Cross-DP EP LoRA does not support quantized models or quantized experts.")

    mode = config.compilation_config.cudagraph_mode
    if model.enforce_eager or not mode.has_full_cudagraphs():
        return
    if mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("Cross-DP EP LoRA graph replay requires FULL_DECODE_ONLY.")

    lora, parallel = config.lora_config, config.parallel_config
    if model.dtype != torch.bfloat16:
        raise ValueError("Cross-DP EP LoRA AllGather requires an unquantized BF16 model.")
    if lora.max_loras != 1:
        raise ValueError("Cross-DP EP LoRA AllGather requires --max-loras 1.")

    _check_static_dp_lora_coordination(lora, parallel, require_single_adapter_on_035=False)


def _check_static_dp_lora_coordination(
    lora: LoRAConfig,
    parallel_config: ParallelConfig,
    *,
    require_single_adapter_on_035: bool = True,
    context_label: str = "Cross-DP EP LoRA",
) -> None:
    """Ensure a gathered slot identifies the same adapter on every DP rank."""
    if vllm_version_is("0.35.0"):
        # TODO: Remove this fixed-adapter fallback when vLLM 0.35.0 is no
        # longer supported. Only its frontend can coordinate --lora-modules.
        if require_single_adapter_on_035 and lora.max_loras != 1:
            raise ValueError(f"{context_label} requires --max-loras 1 on vLLM 0.35.0.")
        if parallel_config.local_engines_only or envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING or lora.default_mm_loras:
            raise ValueError(f"{context_label} requires internal DP balancing and one fixed adapter with updates off.")
        return

    # AsyncLLM coordinates loading on main. Fail closed on versions without that API.
    try:
        resolve = import_module("vllm.lora.dp_manager").resolve_dp_lora_mode
    except (ImportError, AttributeError) as exc:
        raise ValueError("This vLLM version lacks static DP LoRA coordination.") from exc
    if resolve(lora, parallel_config) != "static":
        raise ValueError(f"{context_label} requires upstream static DP coordination.")


def _check_cross_dp_non_ep_lora(
    config: VllmConfig | None, moe_config: FusedMoEConfig | None, quant_type: QuantType
) -> None:
    """Validate AllGather for experts tensor-parallelized across DP ranks."""
    if config is None or config.lora_config is None:
        raise ValueError("Cross-DP non-EP LoRA requires a LoRA configuration.")

    model = config.model_config
    # Quantized dispatch needs agreement on LoRA activation even on base-only peers.
    if model.quantization is not None or quant_type != QuantType.NONE:
        raise ValueError("Cross-DP non-EP LoRA does not support quantized models or quantized experts.")

    parallel = config.parallel_config
    moe_parallel = getattr(moe_config, "moe_parallel_config", None)
    # The effective MoE layout drives prepare(), even when the global SP flag is gated on EP.
    if (
        getattr(moe_config, "is_sequence_parallel", False)
        or getattr(moe_parallel, "is_sequence_parallel", False)
        or getattr(parallel, "use_sequence_parallel_moe", False)
    ):
        raise ValueError("Cross-DP non-EP LoRA does not support sequence parallelism.")
    # PCP adds another gather dimension beyond the supported DP token layout.
    if getattr(moe_parallel, "pcp_size", 1) > 1 or getattr(parallel, "prefill_context_parallel_size", 1) > 1:
        raise ValueError("Cross-DP non-EP LoRA does not support prefill context parallelism (PCP).")

    # Flattened TP uses AllGather even for prefill. Keep full-graph
    # prefill out of the supported set until its mixed batches are validated.
    if not model.enforce_eager and config.compilation_config.cudagraph_mode not in (
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.PIECEWISE,
    ):
        raise ValueError("Cross-DP non-EP LoRA requires --enforce-eager, FULL_DECODE_ONLY or PIECEWISE.")
    if model.dtype != torch.bfloat16:
        raise ValueError("Cross-DP non-EP LoRA requires an unquantized BF16 model.")
    lora_dtype = getattr(config.lora_config, "lora_dtype", "auto")
    if lora_dtype not in (None, "auto", "bfloat16", torch.bfloat16):
        raise ValueError("Cross-DP non-EP LoRA requires BF16 or auto LoRA weights.")
    if getattr(get_ascend_config(), "mix_placement", False):
        raise ValueError("Cross-DP non-EP LoRA does not support mix_placement.")
    _check_static_dp_lora_coordination(config.lora_config, parallel, context_label="Cross-DP non-EP LoRA")


def get_moe_lora_unsupported_reason(
    moe_config,
    lora_config=None,
    *,
    quant_type: QuantType = QuantType.NONE,
    check_dp: bool = True,
) -> str | None:
    """Return an error reason when a MoE topology or device cannot wrap routed experts for LoRA."""
    if is_310p():
        return (
            "Ascend routed-expert MoE LoRA is not supported on Atlas 300I Duo. "
            "Use Atlas A2 or Atlas A3 for routed-expert MoE LoRA, or drop routed-expert weights from the adapter."
        )
    if moe_config is None:
        return None
    moe_parallel = getattr(moe_config, "moe_parallel_config", None)
    use_ep = bool(getattr(moe_config, "use_ep", getattr(moe_parallel, "use_ep", False)))
    dp_size = int(getattr(moe_parallel, "dp_size", getattr(moe_config, "dp_size", 1)) or 1)
    if check_dp and dp_size > 1:
        if not use_ep:
            return (
                "Ascend MoE LoRA does not support data_parallel_size > 1 without --enable-expert-parallel. "
                "Set data_parallel_size=1 (TP and EP remain supported)."
            )
        try:
            _check_cross_dp_ep_lora(get_current_vllm_config_or_none(), quant_type)
        except ValueError as exc:
            return str(exc)
    if bool(getattr(moe_parallel, "is_sequence_parallel", False)):
        return (
            "Ascend routed-expert MoE LoRA does not yet support MoE sequence parallelism "
            "(use_sequence_parallel_moe / enable_flashcomm1). "
            "Disable sequence parallelism or drop routed-expert weights from the adapter."
        )
    if not use_ep and lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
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
    reason = get_moe_lora_unsupported_reason(moe_config, check_dp=False)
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
    parallel = getattr(moe_config, "moe_parallel_config", None)
    # Punica reshapes B using the full LoRA rank. A TP-sharded rank would
    # silently mix expert weights, including when DP is folded into MoE TP.
    if (
        parallel is not None
        and getattr(parallel, "tp_size", 1) > 1
        and vllm_config is not None
        and vllm_config.lora_config is not None
        and getattr(vllm_config.lora_config, "fully_sharded_loras", False)
    ):
        raise ValueError("Ascend MoE LoRA does not support fully_sharded_loras with TP > 1, including flattened TP.")
    if parallel is not None and parallel.dp_size > 1:
        quant_type = getattr(base_layer, "quant_type", QuantType.NONE)
        if parallel.use_ep:
            _check_cross_dp_ep_lora(vllm_config, quant_type)
        else:
            _check_cross_dp_non_ep_lora(vllm_config, moe_config, quant_type)
    if getattr(base_layer, "_shared_experts", None) is not None:
        logger.warning_once(
            "Ascend MoE LoRA: shared_experts detected. Routed-expert LoRA "
            "uses the MoE path; shared-expert LoRA uses dense wrappers with "
            "the compatible NPU expand-slice implementation."
        )


def local_token_slots(lora_context, num_tokens: int) -> torch.Tensor:
    """Keep padding inactive even when the graph bucket exceeds the live mapping."""
    slots = lora_context.punica_wrapper.token_lora_indices[:num_tokens]
    if slots.numel() < num_tokens:
        slots = torch.nn.functional.pad(slots, (0, num_tokens - slots.numel()), value=-1)

    # Replay can overwrite only the live prefix of a fixed-size bucket.
    # Apply the rank-local mask before AllGather changes the row layout.
    if is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None and padding.shape == slots.shape:
            slots = slots.masked_fill(padding, -1)
    return slots


def _recover_ep_allgather_rows(lora_context, expanded_row_idx, topk_ids):
    """Align rank-local expert IDs and adapter slots with the fixed-size dispatch buffer."""
    num_tokens = topk_ids.shape[0]
    if lora_context.dp_size > 1:
        slots = getattr(lora_context, "gathered_lora_indices", None)
        if slots is None or slots.numel() != num_tokens:
            raise ValueError("AllGather EP LoRA requires one cross-DP adapter slot per gathered token.")
    else:
        slots = local_token_slots(lora_context, num_tokens)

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
    if expanded_row_idx.ndim != 1:
        expanded_row_idx = expanded_row_idx.reshape(-1)
    expanded = torch.abs(expanded_row_idx).to(torch.float32)
    inv_perm = torch.argsort(expanded)
    expert_per_row = topk_ids.reshape(-1)[inv_perm].to(torch.long)

    orig_token = inv_perm // top_k
    if getattr(lora_context, "dp_size", 1) > 1:
        num_tokens = topk_ids.shape[0]
        # Global token positions cannot index a rank-local adapter table.
        token_lora_indices = getattr(lora_context, "gathered_lora_indices", None)
        if token_lora_indices is None or token_lora_indices.numel() != num_tokens:
            raise ValueError("AllGather MoE LoRA requires one cross-DP adapter slot per gathered token.")
        token_lora_indices = token_lora_indices.reshape(-1).to(torch.long)
        return expert_per_row, token_lora_indices[orig_token]

    # token_lora_indices is a 1D LongTensor sized to max_num_batched_tokens
    # (host-known constant). Clamping defensively to the last index is a no-op
    # in normal operation but keeps the gather graph-safe.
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
        reset_lora_indices(lora_context)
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
    gathered_lora_indices: torch.Tensor | None = None
    split_lora_indices: torch.Tensor | None = None
    permuted_lora_indices: torch.Tensor | None = None
    exchanged_lora_indices: torch.Tensor | None = None
    ep_rank: int = 0
    dp_size: int = 1
    skip_lora: bool = False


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
        if vllm_version_is("0.36.0"):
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
        reason = get_moe_lora_unsupported_reason(
            getattr(source_layer, "moe_config", None),
            lora_config,
            quant_type=getattr(source_layer, "quant_type", QuantType.NONE),
        )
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
