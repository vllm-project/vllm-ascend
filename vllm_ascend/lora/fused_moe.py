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
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.device.device_config import is_310p
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora.lora_ops import (
    can_pack_fused_moe_2slice_w13,
    compute_moe_lora_workspace_rows,
    estimate_moe_lora_workspace_bytes,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type, vllm_version_is

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import LoRAConfig

_MOE_LORA_INDEX_FIELDS = (
    "gathered_lora_indices",
    "split_lora_indices",
    "permuted_lora_indices",
    "exchanged_lora_indices",
    "precomputed_moe_lora_indices",
)


def _is_a3_triton_moe_lora_ready(tensor: torch.Tensor) -> bool:
    """Restrict pure-Triton MoE LoRA fast paths strictly to verified Atlas A3 NPUs."""
    return HAS_TRITON and tensor.device.type == "npu" and get_ascend_device_type() == AscendDeviceType.A3


def _ensure_moe_lora_triton_ops() -> None:
    if not hasattr(torch.ops.vllm, "build_allgather_moe_lora_indices"):
        import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401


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
    if get_ascend_device_type() == AscendDeviceType.A3:
        total_pad = max(num_tokens - token_indices.numel(), 0) + max(pad_size, 0)
        if total_pad > 0:
            token_indices = torch.nn.functional.pad(token_indices, (0, total_pad), value=-1)
    elif pad_size > 0:
        token_indices = torch.nn.functional.pad(token_indices, (0, pad_size), value=-1)
    if tp_size > 1:
        lora_context.split_lora_indices = torch.tensor_split(token_indices, tp_size, dim=0)[tp_rank]
    else:
        # use ep for dp without tp.
        lora_context.split_lora_indices = token_indices


def _scatter_permute_torch(
    src_indices: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
    *,
    top_k: int = 1,
) -> torch.Tensor:
    """Collision-free O(N) scatter replacing argsort for permutation recovery."""
    rev_perm = reversed_permutation_mapping.reshape(-1).to(torch.long)
    num_rows = rev_perm.numel()
    src = src_indices.reshape(-1)
    if num_rows == 0:
        return src.new_empty((0,))
    if src.numel() == 0:
        return torch.full((num_rows,), -1, dtype=src.dtype, device=src.device)
    expanded = src.repeat_interleave(top_k) if top_k > 1 else src
    if expanded.numel() > num_rows:
        expanded = expanded[:num_rows]
    elif expanded.numel() < num_rows:
        expanded = torch.nn.functional.pad(expanded, (0, num_rows - expanded.numel()), value=-1)
    # Append one trash slot at index ``num_rows`` so out-of-range / negative
    # destinations cannot clobber valid row 0 while keeping static graph shape.
    out = torch.full((num_rows + 1,), -1, dtype=src.dtype, device=src.device)
    valid = (rev_perm >= 0) & (rev_perm < num_rows)
    safe_dst = torch.where(valid, rev_perm, num_rows)
    out.scatter_(0, safe_dst, expanded)
    return out[:num_rows]


def _permute_lora_indices(
    src: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
    *,
    top_k: int,
    empty_returns_flat_src: bool = False,
) -> torch.Tensor:
    num_rows = reversed_permutation_mapping.numel()
    if get_ascend_device_type() == AscendDeviceType.A3:
        if num_rows == 0:
            return src.new_empty((0,))
        if src.numel() == 0:
            return torch.full((num_rows,), -1, dtype=src.dtype, device=src.device)
        if _is_a3_triton_moe_lora_ready(src):
            _ensure_moe_lora_triton_ops()
            return torch.ops.vllm.scatter_permute_lora_indices(src, reversed_permutation_mapping, top_k)
    if src.numel() == 0 or num_rows == 0:
        return src.reshape(-1) if empty_returns_flat_src else src.new_empty((0,))
    return _scatter_permute_torch(src, reversed_permutation_mapping, top_k=top_k)


def preprocess_lora_indices(
    lora_context,
    *,
    topk_ids: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Expand and permute LoRA token indices for the AlltoAll dispatch path."""
    split_indices = getattr(lora_context, "split_lora_indices", None)
    if split_indices is None:
        return
    lora_context.permuted_lora_indices = _permute_lora_indices(
        split_indices, reversed_permutation_mapping, top_k=int(topk_ids.shape[1])
    )


def postprocess_lora_indices(
    lora_context,
    *,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Re-permute exchanged LoRA indices after ``npu_moe_token_permute`` in AlltoAll dispatch."""
    exchanged = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged is None:
        return
    lora_context.exchanged_lora_indices = _permute_lora_indices(
        exchanged, reversed_permutation_mapping, top_k=1, empty_returns_flat_src=True
    )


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

    if vllm_version_is("0.35.0"):
        # Only the frontend sees --lora-modules. It must preload the same
        # fixed adapter on all internal DP engines before accepting traffic.
        if parallel.local_engines_only or envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING or lora.default_mm_loras:
            raise ValueError("Cross-DP EP LoRA requires internal DP balancing and one fixed adapter with updates off.")
        return

    # AsyncLLM coordinates loading on main. Fail closed on versions without that API.
    try:
        resolve = import_module("vllm.lora.dp_manager").resolve_dp_lora_mode
    except (ImportError, AttributeError) as exc:
        raise ValueError("This vLLM version lacks static DP LoRA coordination.") from exc
    if resolve(lora, parallel) != "static":
        raise ValueError("Cross-DP EP LoRA requires upstream static DP coordination.")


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
    if parallel is not None and parallel.dp_size > 1:
        # Flattened TP gathers remote activations but only has a local token-to-slot mapping.
        if not parallel.use_ep:
            raise ValueError("Cross-DP MoE expert LoRA requires --enable-expert-parallel or --data-parallel-size 1.")
        _check_cross_dp_ep_lora(vllm_config, getattr(base_layer, "quant_type", QuantType.NONE))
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


def _raw_local_token_slots_and_padding(
    lora_context,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Return raw fixed-address local token slots, optional padding mask, and fusion eligibility."""
    slots = lora_context.punica_wrapper.token_lora_indices[:num_tokens]
    padding = None
    if is_forward_context_available():
        cand = get_forward_context().is_padding
        if cand is not None and getattr(cand, "shape", None) == (num_tokens,):
            if (
                isinstance(cand, torch.Tensor)
                and cand.device == slots.device
                and cand.dtype in (torch.bool, torch.int32, torch.int64)
            ):
                padding = cand
            else:
                return slots, None, False
    return slots, padding, True


def _try_fused_allgather_moe_lora_indices(
    lora_context,
    flat_expanded: torch.Tensor,
    topk_flat: torch.Tensor,
    token_lora_indices: torch.Tensor,
    ep_offset: int,
    *,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
    padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse AllGather scatter + MoE combined/shared/2x-expand indices into 1 Triton launch on Atlas A3."""
    if hasattr(lora_context, "precomputed_moe_lora_indices"):
        lora_context.precomputed_moe_lora_indices = None
    if not _is_a3_triton_moe_lora_ready(flat_expanded):
        return None
    punica_wrapper = getattr(lora_context, "punica_wrapper", None)
    adapter_enabled = getattr(lora_context, "adapter_enabled", None)
    w13_a = getattr(lora_context, "w13_lora_a_stacked", None)
    w13_b = getattr(lora_context, "w13_lora_b_stacked", None)
    if (
        punica_wrapper is None
        or not hasattr(punica_wrapper, "_get_moe_lora_meta_buffer")
        or not isinstance(adapter_enabled, torch.Tensor)
        or not isinstance(w13_a, tuple)
        or not isinstance(w13_b, tuple)
        or not w13_a
        or not w13_b
    ):
        return None

    _ensure_moe_lora_triton_ops()
    num_rows = flat_expanded.numel()
    cached_num_experts = getattr(lora_context, "moe_lora_num_experts", 0)
    if cached_num_experts > 0:
        num_experts = int(cached_num_experts)
        write_expert_lora = bool(getattr(lora_context, "moe_lora_write_expert_lora", False))
        write_shared = bool(getattr(lora_context, "moe_lora_write_shared", False))
    else:
        w2_a = getattr(lora_context, "w2_lora_a_stacked", ()) or ()
        w2_b = getattr(lora_context, "w2_lora_b_stacked", ()) or ()
        w13_w = (*w13_a, *w13_b)
        w2_w = (*w2_a, *w2_b)
        all_w = (*w13_w, *w2_w)
        num_experts = max(w.shape[1] for w in all_w)
        w13_exp = max(w.shape[1] for w in w13_w)
        w2_exp = max(w.shape[1] for w in w2_w) if w2_w else num_experts
        write_expert_lora = w13_exp != num_experts or w2_exp != num_experts
        write_shared = num_experts > 1 and any(w.shape[1] == 1 for w in all_w)

    local_num_experts = getattr(lora_context, "local_num_experts", None)
    if local_num_experts is not None and num_experts != int(local_num_experts):
        return None

    write_expand_2x = (
        len(w13_a) == 2
        and w13_a[0].shape[-2] <= 32
        and getattr(lora_context, "w13_lora_a_packed", None) is not None
        and getattr(lora_context, "w13_lora_b_packed", None) is not None
    )
    expand_2x_shared = write_expand_2x and w13_b[0].shape[1] == 1

    slots_needed = (2 if write_expert_lora else 0) + 1 + int(write_shared) + (2 if write_expand_2x else 0)
    meta_buf = punica_wrapper._get_moe_lora_meta_buffer(num_rows * slots_needed, flat_expanded.device)
    can_tail_clear = (
        isinstance(group_list, torch.Tensor)
        and group_list.ndim == 1
        and group_list.is_contiguous()
        and group_list.device == flat_expanded.device
        and group_list.dtype in (torch.int32, torch.int64)
        and group_list_type in (0, 1)
        and 0 < group_list.numel() == num_experts <= 512
    )
    if not can_tail_clear:
        meta_buf.fill_(-1)
    cursor = 0
    if write_expert_lora:
        expert_out = meta_buf[cursor : cursor + num_rows]
        cursor += num_rows
        lora_out = meta_buf[cursor : cursor + num_rows]
        cursor += num_rows
    per_expert_out = meta_buf[cursor : cursor + num_rows]
    cursor += num_rows
    if not write_expert_lora:
        expert_out = per_expert_out
        lora_out = per_expert_out
    if write_shared:
        shared_out: torch.Tensor | None = meta_buf[cursor : cursor + num_rows]
        shared_arg = shared_out
        cursor += num_rows
    else:
        shared_out = None
        shared_arg = per_expert_out
    if write_expand_2x:
        expand_2x_out: torch.Tensor | None = meta_buf[cursor : cursor + 2 * num_rows]
        expand_2x_arg = expand_2x_out
    else:
        expand_2x_out = None
        expand_2x_arg = per_expert_out

    top_k = int(lora_context.top_k)

    raw_token_lora = token_lora_indices.reshape(-1)
    if raw_token_lora.dtype not in (torch.int32, torch.int64):
        raw_token_lora = raw_token_lora.to(torch.long)

    torch.ops.vllm.build_allgather_moe_lora_indices(
        flat_expanded,
        topk_flat,
        raw_token_lora,
        adapter_enabled,
        expert_out,
        lora_out,
        per_expert_out,
        shared_arg,
        expand_2x_arg,
        top_k,
        ep_offset,
        num_experts,
        write_shared,
        write_expand_2x,
        expand_2x_shared,
        write_expert_lora,
        group_list if can_tail_clear else None,
        group_list_type,
        padding_mask,
    )
    lora_context.precomputed_moe_lora_indices = (per_expert_out, shared_out, expand_2x_out, num_experts)
    return expert_out, lora_out


def _recover_ep_allgather_rows(
    lora_context,
    expanded_row_idx,
    topk_ids,
    *,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
):
    """Align rank-local expert IDs and adapter slots with the fixed-size dispatch buffer."""
    num_tokens = topk_ids.shape[0]
    use_gathered = lora_context.dp_size > 1 or getattr(lora_context, "pcp_size", 1) > 1
    gathered_slots: torch.Tensor | None = None
    can_fuse_slots = True
    if use_gathered:
        gathered_slots = getattr(lora_context, "gathered_lora_indices", None)
        if gathered_slots is None or gathered_slots.numel() != num_tokens:
            raise ValueError("AllGather EP LoRA requires one cross-DP/PCP adapter slot per gathered token.")
        fused_slots, padding_mask = gathered_slots, None
    else:
        fused_slots, padding_mask, can_fuse_slots = _raw_local_token_slots_and_padding(lora_context, num_tokens)

    # Match the contiguous active_expert_range used by AllGather dispatch.
    count = lora_context.local_num_experts
    ep_offset = lora_context.ep_rank * count
    expanded = expanded_row_idx.reshape(-1)
    num_rows = expanded.numel()
    if num_rows == 0:
        empty = expanded.new_empty((0,), dtype=torch.long)
        return empty, empty.clone()
    flat_topk = topk_ids.reshape(-1)
    fused = (
        _try_fused_allgather_moe_lora_indices(
            lora_context,
            expanded,
            flat_topk,
            fused_slots,
            ep_offset,
            group_list=group_list,
            group_list_type=group_list_type,
            padding_mask=padding_mask,
        )
        if can_fuse_slots
        else None
    )
    if fused is not None:
        return fused
    slots = gathered_slots if gathered_slots is not None else local_token_slots(lora_context, num_tokens)
    experts = flat_topk.to(torch.long) - ep_offset
    # Scatter active local routes into their dense destination rows without argsort.
    dst = expanded.to(torch.long)
    local = (dst >= 0) & (dst < num_rows) & (experts >= 0) & (experts < count)
    safe_dst = torch.where(local, dst, num_rows)
    expert_buf = torch.zeros((num_rows + 1,), dtype=torch.long, device=expanded.device)
    expert_buf.scatter_(0, safe_dst, experts)
    lora_buf = torch.full((num_rows + 1,), -1, dtype=torch.long, device=expanded.device)
    if slots.numel() > 0:
        flat_slots = slots.reshape(-1)
        if flat_slots.dtype != torch.long:
            flat_slots = flat_slots.to(torch.long)
        orig_tok = torch.arange(num_rows, dtype=torch.long, device=expanded.device) // int(lora_context.top_k)
        lora_src = flat_slots[orig_tok.clamp(max=flat_slots.numel() - 1)]
        lora_buf.scatter_(0, safe_dst, lora_src)
    return expert_buf[:num_rows], lora_buf[:num_rows]


def _recover_moe_lora_routing_allgather(
    lora_context,
    expanded_row_idx,
    topk_ids,
    *,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
):
    """Recover per-permuted-row (expert_id, lora_slot) for AllGather dispatched rows.

    On Atlas A3 with Triton enabled, fuses the O(N) scatter and MoE index build
    into one launch. Otherwise uses a collision-free O(N) PyTorch scatter (no
    ``argsort``) with a trailing trash slot to preserve static graph shapes.
    """
    if hasattr(lora_context, "precomputed_moe_lora_indices"):
        lora_context.precomputed_moe_lora_indices = None
    if getattr(lora_context, "use_ep", False):
        return _recover_ep_allgather_rows(
            lora_context,
            expanded_row_idx,
            topk_ids,
            group_list=group_list,
            group_list_type=group_list_type,
        )

    flat_expanded = expanded_row_idx.reshape(-1)
    num_rows = flat_expanded.numel()
    if num_rows == 0:
        empty = flat_expanded.new_empty((0,), dtype=torch.long)
        return empty, empty.clone()

    raw_slots, padding_mask, can_fuse_slots = _raw_local_token_slots_and_padding(lora_context, topk_ids.shape[0])
    fused = (
        _try_fused_allgather_moe_lora_indices(
            lora_context,
            flat_expanded,
            topk_ids.reshape(-1),
            raw_slots,
            0,
            group_list=group_list,
            group_list_type=group_list_type,
            padding_mask=padding_mask,
        )
        if can_fuse_slots
        else None
    )
    if fused is not None:
        return fused
    slots = local_token_slots(lora_context, topk_ids.shape[0])

    dst = flat_expanded.to(torch.long)
    valid = (dst >= 0) & (dst < num_rows)
    safe_dst = torch.where(valid, dst, num_rows)

    expert_buf = torch.full((num_rows + 1,), -1, dtype=torch.long, device=flat_expanded.device)
    expert_buf.scatter_(0, safe_dst, topk_ids.reshape(-1).to(torch.long))

    lora_buf = torch.full((num_rows + 1,), -1, dtype=torch.long, device=flat_expanded.device)
    if slots.numel() > 0:
        flat_slots = slots.reshape(-1)
        if flat_slots.dtype != torch.long:
            flat_slots = flat_slots.to(torch.long)
        orig_tok = torch.arange(num_rows, dtype=torch.long, device=flat_expanded.device) // int(lora_context.top_k)
        lora_src = flat_slots[orig_tok.clamp(max=flat_slots.numel() - 1)]
        lora_buf.scatter_(0, safe_dst, lora_src)
    return expert_buf[:num_rows], lora_buf[:num_rows]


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
    if hasattr(lora_context, "precomputed_moe_lora_indices"):
        lora_context.precomputed_moe_lora_indices = None
    num_local_experts = lora_context.local_num_experts
    exchanged_lora_indices = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged_lora_indices is None:
        raise AssertionError("AlltoAll MoE LoRA requires exchanged_lora_indices in lora_context.")

    lora_per_row = exchanged_lora_indices.reshape(-1).to(torch.long)
    # Supply explicit host-known output_size to avoid a device->host stream sync inside repeat_interleave.
    try:
        expert_per_row = torch.repeat_interleave(
            torch.arange(num_local_experts, device=group_list.device),
            group_list,
            output_size=lora_per_row.numel(),
        )
    except RuntimeError as exc:
        raise AssertionError(
            "AlltoAll MoE LoRA routing metadata is misaligned: "
            f"group_list does not match {lora_per_row.numel()} LoRA indices."
        ) from exc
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
    extra_kwargs: dict[str, object] = {}
    w13_a_packed = getattr(lora_context, "w13_lora_a_packed", None)
    w13_b_packed = getattr(lora_context, "w13_lora_b_packed", None)
    if isinstance(w13_a_packed, torch.Tensor) and isinstance(w13_b_packed, torch.Tensor):
        extra_kwargs["lora_a_packed"] = w13_a_packed
        extra_kwargs["lora_b_packed"] = w13_b_packed
    w13_a_flat = getattr(lora_context, "w13_lora_a_flat", None)
    w13_b_flat = getattr(lora_context, "w13_lora_b_flat", None)
    if isinstance(w13_a_flat, tuple) and isinstance(w13_b_flat, tuple):
        extra_kwargs["lora_a_flat"] = w13_a_flat
        extra_kwargs["lora_b_flat"] = w13_b_flat
    precomputed = getattr(lora_context, "precomputed_moe_lora_indices", None)
    if precomputed is not None:
        extra_kwargs["precomputed_indices"] = precomputed
    built = lora_context.punica_wrapper.add_lora_fused_moe(
        y=gate_up_out,
        x=hidden_states,
        lora_a_stacked=lora_context.w13_lora_a_stacked,
        lora_b_stacked=lora_context.w13_lora_b_stacked,
        expert_ids=expert_per_row,
        adapter_enabled=lora_context.adapter_enabled,
        token_lora_mapping=lora_per_row,
        **extra_kwargs,
    )
    if precomputed is None:
        lora_context.precomputed_moe_lora_indices = built if isinstance(built, tuple) else None


def moe_lora_apply_w2(lora_context, *, down_out, silu_out, lora_routing):
    """Add the w2 LoRA delta into ``down_out`` (in place), after the down GMM.

    Reuses the per-row routing and precomputed combined indices from
    ``moe_lora_apply_w13``; ``silu_out`` is the activation output that fed the
    base down GMM.
    """
    expert_per_row, lora_per_row = lora_routing
    # EP rank may receive 0 dispatched tokens; skip LoRA to avoid NPU
    # kernel crashes with empty tensors.
    try:
        if expert_per_row.numel() == 0:
            return
        precomputed = getattr(lora_context, "precomputed_moe_lora_indices", None)
        extra_kwargs: dict[str, object] = {"precomputed_indices": precomputed} if precomputed is not None else {}
        w2_a_flat = getattr(lora_context, "w2_lora_a_flat", None)
        w2_b_flat = getattr(lora_context, "w2_lora_b_flat", None)
        if isinstance(w2_a_flat, tuple) and isinstance(w2_b_flat, tuple):
            extra_kwargs["lora_a_flat"] = w2_a_flat
            extra_kwargs["lora_b_flat"] = w2_b_flat
        lora_context.punica_wrapper.add_lora_fused_moe(
            y=down_out,
            x=silu_out,
            lora_a_stacked=lora_context.w2_lora_a_stacked,
            lora_b_stacked=lora_context.w2_lora_b_stacked,
            expert_ids=expert_per_row,
            adapter_enabled=lora_context.adapter_enabled,
            token_lora_mapping=lora_per_row,
            **extra_kwargs,
        )
    finally:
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
    pcp_size: int = 1
    w13_lora_a_packed: torch.Tensor | None = None
    w13_lora_b_packed: torch.Tensor | None = None
    moe_lora_num_experts: int = 0
    moe_lora_write_shared: bool = False
    moe_lora_write_expert_lora: bool = False
    w13_lora_a_flat: tuple[torch.Tensor, ...] | None = None
    w13_lora_b_flat: tuple[torch.Tensor, ...] | None = None
    w2_lora_a_flat: tuple[torch.Tensor, ...] | None = None
    w2_lora_b_flat: tuple[torch.Tensor, ...] | None = None
    precomputed_moe_lora_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None = None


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

    w13_lora_a_stacked: tuple[torch.Tensor, ...]
    w13_lora_b_stacked: tuple[torch.Tensor, ...]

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
        self._w13_lora_a_packed: torch.Tensor | None = None
        self._w13_lora_b_packed: torch.Tensor | None = None
        # Preserve the model-manager-visible module path used to discover and
        # wrap shared_experts.{gate_up,down}_proj as ordinary dense LoRA.
        shared_experts = getattr(base_layer, "_shared_experts", None)
        if shared_experts is not None:
            self._shared_experts = shared_experts

    def _backend_supports_2slice_w13_pack(
        self,
        lora_config: LoRAConfig,
        *,
        rank: int,
        hidden_in: int,
        dtype: torch.dtype,
        out_size: int | None = None,
    ) -> bool:
        device_type = get_ascend_device_type()
        use_triton_lora = device_type in (AscendDeviceType.A3, AscendDeviceType.A5)
        use_torch_ops = not use_triton_lora and (
            not get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
            or getattr(lora_config, "max_lora_rank", rank) >= 128
        )
        return can_pack_fused_moe_2slice_w13(
            rank,
            hidden_in,
            dtype,
            use_triton_lora=use_triton_lora,
            use_torch_ops=use_torch_ops,
            out_size=out_size,
        )

    def _expected_w13_output_dtype(self) -> torch.dtype | None:
        moe_cfg = getattr(self, "moe_config", None)
        in_dtype = getattr(moe_cfg, "in_dtype", None)
        if isinstance(in_dtype, torch.dtype):
            return in_dtype
        base_layer = getattr(self, "base_layer", None)
        params_dtype = getattr(base_layer, "params_dtype", None)
        if isinstance(params_dtype, torch.dtype):
            return params_dtype
        vllm_cfg = get_current_vllm_config_or_none()
        model_dtype = getattr(getattr(vllm_cfg, "model_config", None), "dtype", None)
        if isinstance(model_dtype, torch.dtype):
            return model_dtype
        return None

    def _create_lora_b_weights(self, max_loras: int, lora_config: LoRAConfig) -> None:
        super()._create_lora_b_weights(max_loras, lora_config)
        self._w13_lora_a_packed = None
        self._w13_lora_b_packed = None
        w13_a: tuple[torch.Tensor, ...] = getattr(self, "w13_lora_a_stacked", ())
        w13_b: tuple[torch.Tensor, ...] = self.w13_lora_b_stacked
        if self._w13_slices != 2 or len(w13_a) != 2 or len(w13_b) != 2:
            return
        a0, a1 = w13_a
        b0, b1 = w13_b
        if (
            a0.shape != a1.shape
            or b0.shape != b1.shape
            or a0.dtype != b0.dtype
            or a0.shape[-2] != b0.shape[-1]
            or self._expected_w13_output_dtype() != b0.dtype
            or not self._backend_supports_2slice_w13_pack(
                lora_config,
                rank=int(a0.shape[-2]),
                hidden_in=int(a0.shape[-1]),
                dtype=b0.dtype,
                out_size=int(b0.shape[-2]),
            )
        ):
            return
        # Zero-duplication interleaved backings [L, E, 2, rank, hidden_in] and
        # [L, E, 2, out_size, rank] so w13_lora_{a,b}_stacked[0/1] stay direct
        # views for set_lora/reset_lora while fused 2-slice BGMV avoids copies.
        a_shape = (a0.shape[0], a0.shape[1], 2, a0.shape[2], a0.shape[3])
        a_dtype, a_device = a0.dtype, a0.device
        del a0, a1, w13_a
        self.w13_lora_a_stacked = ()
        packed_a = torch.zeros(a_shape, dtype=a_dtype, device=a_device)
        self._w13_lora_a_packed = packed_a
        self.w13_lora_a_stacked = (packed_a[:, :, 0], packed_a[:, :, 1])

        b_shape = (b0.shape[0], b0.shape[1], 2, b0.shape[2], b0.shape[3])
        b_dtype, b_device = b0.dtype, b0.device
        del b0, b1, w13_b
        self.w13_lora_b_stacked = ()
        packed_b = torch.zeros(b_shape, dtype=b_dtype, device=b_device)
        self._w13_lora_b_packed = packed_b
        self.w13_lora_b_stacked = (packed_b[:, :, 0], packed_b[:, :, 1])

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

        def _flat_contiguous(tensors: object, *, single_only: bool = False) -> tuple[torch.Tensor, ...] | None:
            if not isinstance(tensors, tuple) or not tensors or (single_only and len(tensors) != 1):
                return None
            if not all(isinstance(t, torch.Tensor) and t.ndim >= 3 and t.is_contiguous() for t in tensors):
                return None
            return tuple(t.view(-1, t.shape[-2], t.shape[-1]) for t in tensors)

        # Keep the LoRA weight tensors and Punica wrapper shared with the upstream
        # context. dataclasses.asdict() would deep-copy them.
        upstream_fields = {field.name: getattr(lora_context, field.name) for field in fields(MoELoRAContext)}
        parallel = self.moe_config.moe_parallel_config
        is_a3 = get_ascend_device_type() == AscendDeviceType.A3
        w13_a_packed = getattr(self, "_w13_lora_a_packed", None)
        w13_b_packed = getattr(self, "_w13_lora_b_packed", None)
        w2_a_flat = _flat_contiguous(lora_context.w2_lora_a_stacked)
        w2_b_flat = _flat_contiguous(lora_context.w2_lora_b_stacked)
        w13_a_tup = lora_context.w13_lora_a_stacked if isinstance(lora_context.w13_lora_a_stacked, tuple) else ()
        w13_b_tup = lora_context.w13_lora_b_stacked if isinstance(lora_context.w13_lora_b_stacked, tuple) else ()
        w2_a_tup = lora_context.w2_lora_a_stacked if isinstance(lora_context.w2_lora_a_stacked, tuple) else ()
        w2_b_tup = lora_context.w2_lora_b_stacked if isinstance(lora_context.w2_lora_b_stacked, tuple) else ()
        w13_w = (*w13_a_tup, *w13_b_tup)
        w2_w = (*w2_a_tup, *w2_b_tup)
        all_w = (*w13_w, *w2_w)
        moe_num_experts = max((int(w.shape[1]) for w in all_w), default=0) if is_a3 else 0
        w13_exp = max((int(w.shape[1]) for w in w13_w), default=0)
        w2_exp = max((int(w.shape[1]) for w in w2_w), default=moe_num_experts) if w2_w else moe_num_experts
        return AscendMoELoRAContext(
            **upstream_fields,
            use_ep=parallel.use_ep,
            ep_rank=parallel.ep_rank,
            dp_size=parallel.dp_size,
            pcp_size=int(getattr(self.moe_config, "pcp_size", 1)),
            w13_lora_a_packed=w13_a_packed,
            w13_lora_b_packed=w13_b_packed,
            moe_lora_num_experts=moe_num_experts,
            moe_lora_write_shared=is_a3 and moe_num_experts > 1 and any(int(w.shape[1]) == 1 for w in all_w),
            moe_lora_write_expert_lora=is_a3 and (w13_exp != moe_num_experts or w2_exp != moe_num_experts),
            w13_lora_a_flat=_flat_contiguous(lora_context.w13_lora_a_stacked),
            w13_lora_b_flat=_flat_contiguous(lora_context.w13_lora_b_stacked),
            w2_lora_a_flat=w2_a_flat,
            w2_lora_b_flat=w2_b_flat,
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
        preallocate = getattr(punica_wrapper, "preallocate_moe_lora_workspace", None)
        w13_a = getattr(self, "w13_lora_a_stacked", None)
        if callable(preallocate) and isinstance(w13_a, tuple) and w13_a:
            rank = int(w13_a[0].shape[-2])
            moe_parallel = getattr(self.moe_config, "moe_parallel_config", None)
            max_rows = compute_moe_lora_workspace_rows(
                getattr(punica_wrapper, "_max_num_batched_tokens", 1),
                getattr(self.moe_config, "experts_per_token", getattr(self.base_layer, "top_k", 1)),
                getattr(self, "local_num_experts", getattr(self.base_layer, "local_num_experts", 1)),
                tp_size=getattr(moe_parallel, "tp_size", getattr(self, "tp_size", 1)),
                ep_size=getattr(moe_parallel, "ep_size", 1),
                dp_size=getattr(moe_parallel, "dp_size", getattr(self.moe_config, "dp_size", 1)),
                pcp_size=getattr(self.moe_config, "pcp_size", 1),
                rank=rank,
                num_slices=self._w13_slices,
            )
            shrink_bytes, _ = preallocate(
                max_rows=max_rows,
                rank=rank,
                num_slices=self._w13_slices,
                device=self.device,
            )
            if shrink_bytes:
                est_shrink, _ = estimate_moe_lora_workspace_bytes(max_rows, rank, self._w13_slices)
                logger.info_once(
                    "Ascend MoE LoRA fixed-address workspace preallocated: max_rows=%d, rank=%d, "
                    "slices=%d, shrink=%.2f MiB (bound %.2f MiB).",
                    max_rows,
                    rank,
                    self._w13_slices,
                    shrink_bytes / (1024 * 1024),
                    est_shrink / (1024 * 1024),
                )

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
