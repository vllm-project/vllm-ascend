# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend runtime adaptation for Qwen4Exp PLE short convolution."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import replace
from functools import wraps
from typing import Any, Literal

import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_pp_group
from vllm.logger import logger
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_prefill_checkpoint_alignment,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin, pcp_gather_tokens, pcp_scatter_tokens
from vllm_ascend.ops.triton_ple import (
    ple_conv_decode,
    ple_conv_prefill,
    ple_conv_spec,
)
from vllm_ascend.utils import get_mamba_cache_mode


class AscendQwen4ExpPLELayer(Qwen4ExpPLELayer):
    # The window can only be exported at offsets large enough to cover its history.
    requires_grid_checkpoint_alignment = True

    def get_cache_checkpoint_alignment(self) -> int | None:
        return self.get_prefill_checkpoint_alignment()

    def get_prefill_checkpoint_alignment(self) -> int | None:
        if (
            self.cache_config.enable_prefix_caching
            and get_mamba_cache_mode(self.cache_config) == "align"
            and getattr(get_ascend_config(), "gdn_internal_prefill_checkpoints", False)
            # Model-wide alignment is resolved from the layers on this worker.
            and get_pp_group().world_size == 1
            and self.conv_state_len > 0
            # Resuming from the cache must preserve the input history exactly.
            and self.get_state_dtype()[0] in (self.model_config.dtype, torch.float32)
        ):
            return 1
        return None

    def get_kv_cache_checkpoint_alignment(self, vllm_config: VllmConfig) -> int | None:
        if (
            self.get_prefill_checkpoint_alignment() is None
            or get_mamba_prefill_checkpoint_alignment(vllm_config) is None
        ):
            return None
        grid = get_mamba_prefill_checkpoint_grid(vllm_config)
        # Every positive offset must cover a full window of this step's inputs.
        if grid is None or grid < self.conv_state_len:
            return None
        return grid

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        # vLLM v0.34 stores the checkpoint policy on MambaSpec. Main resolves
        # the model-wide policy in MambaBase.get_kv_cache_config.
        spec = super().get_kv_cache_spec(vllm_config)
        if not isinstance(spec, MambaSpec) or "num_prefill_checkpoint_blocks" not in MambaSpec.__dataclass_fields__:
            return spec
        grid = self.get_kv_cache_checkpoint_alignment(vllm_config)
        if grid is None:
            return spec
        return replace(spec, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=grid)


class _AscendPLECheckpointExporter(MambaPrefillCheckpointExporter):
    def export(self, checkpoint, *, conv_state, **kwargs) -> None:
        # The Ascend convolution uses [slot, history, channel]. The exporter
        # addresses channels first and accepts the transposed view's strides.
        super().export(checkpoint, conv_state=conv_state.transpose(-1, -2), **kwargs)


def _ple_conv_ascend(*args: Any, mode: Literal["decode", "spec", "prefill"], **kwargs: Any) -> None:
    if mode == "prefill":
        if getattr(kwargs.get("conv_state"), "_ple_skip_writeback", False):
            kwargs["write_back"] = False
        ple_conv_prefill(*args, **kwargs)
    elif mode == "decode":
        ple_conv_decode(*args, **kwargs)
    else:
        ple_conv_spec(*args, **kwargs)


def _get_allow_internal_format() -> bool:
    raw_value = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    # Ascend worker initialization enables this option before model construction. Preserve
    # the torch-npu default when the model is instantiated in isolation.
    return raw_value is None or raw_value.decode() == "enable"


def _set_allow_internal_format(enabled: bool) -> None:
    # Prefer the high-level config sugar where torch_npu provides it.
    config = getattr(torch.npu, "config", None)
    if config is not None and hasattr(config, "allow_internal_format"):
        config.allow_internal_format = enabled
        return
    # torch_npu 2.10 (910B) ships an empty torch.npu.config module: assigning
    # the attribute would succeed silently without toggling anything. Fall
    # back to the low-level option API, which is present there.
    set_option = getattr(torch_npu._C, "_npu_setOption", None)  # noqa: SLF001
    if set_option is not None:
        set_option({"ALLOW_INTERNAL_FORMAT": "enable" if enabled else "disable"})
        return
    logger.warning_once(
        "No ALLOW_INTERNAL_FORMAT setter available on this torch_npu version; "
        "the PLE short convolution follows the process-wide setting."
    )


_PLE_PREFILL_CONV_CHUNK_SIZE = 4


def _accumulate_compact_prefill_output(
    conv_output: torch.Tensor,
    output: torch.Tensor,
    req_indices: torch.Tensor,
    col_indices: torch.Tensor,
    valid_state: torch.Tensor,
    request_start: int,
) -> None:
    """Activate and accumulate real tokens from one prefill request chunk.

    Requests outside this chunk gather from a clamped row and are masked to
    zero.  Each token therefore contributes exactly once across all chunks.
    """
    F.silu(conv_output, inplace=True)
    local_req_indices = req_indices - request_start
    in_chunk = (local_req_indices >= 0) & (local_req_indices < conv_output.shape[0])
    safe_req_indices = local_req_indices.clamp(0, conv_output.shape[0] - 1)
    compact_output = conv_output[safe_req_indices, :, col_indices]
    valid_tokens = in_chunk & valid_state.to(device=output.device)[req_indices]
    output.add_(compact_output * valid_tokens.view(-1, 1).to(output.dtype))


def _short_conv_dilated_prefill_batched(
    self: Any,
    x_p: torch.Tensor,
    metadata: Any,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices_tensor_p: torch.Tensor,
    num_prefills: int,
    num_decode_tokens: int,
    num_prefill_tokens: int,
) -> torch.Tensor:
    """Ascend PLE prefill path with compact post-convolution gathering.

    Keep the upstream state/cache semantics, but bound peak memory by running
    the padded depthwise convolution over a few requests at a time.  Each
    chunk is activated in place and gathered directly into the compact output.
    """
    query_start_loc_p = getattr(metadata, "query_start_loc_p", None)
    if query_start_loc_p is None:
        non_spec_query_start_loc = getattr(metadata, "non_spec_query_start_loc", None)
        if non_spec_query_start_loc is not None:
            query_start_loc_p = non_spec_query_start_loc[-num_prefills - 1 :] - num_decode_tokens
    if query_start_loc_p is None:
        raise ValueError("query_start_loc is required for prefill short-conv")
    has_initial_states_p = metadata.has_initial_states_p
    if has_initial_states_p is None:
        raise ValueError("has_initial_states_p is required for prefill short-conv")

    output = torch.empty_like(x_p)
    q_starts = query_start_loc_p.to(torch.int64)
    if state_indices_tensor_p.numel() < num_prefills:
        raise ValueError(
            f"state_indices_tensor_p size mismatch: got {state_indices_tensor_p.numel()}, need >= {num_prefills}."
        )
    if has_initial_states_p.numel() < num_prefills:
        raise ValueError(
            f"has_initial_states_p size mismatch: got {has_initial_states_p.numel()}, need >= {num_prefills}."
        )
    if num_prefills == 0 or x_p.numel() == 0:
        return output
    lengths = q_starts[1:] - q_starts[:-1]
    max_len = metadata.max_prefill_query_len
    if max_len <= 0:
        return output

    hidden_size = x_p.shape[1]
    positions = torch.arange(num_prefill_tokens, device=x_p.device, dtype=torch.int64)
    req_indices = torch.searchsorted(q_starts[1:], positions, right=True)
    col_indices = positions - q_starts[req_indices]

    packed_tokens = x_p.new_zeros((num_prefills, max_len, hidden_size))
    packed_tokens[req_indices, col_indices] = x_p
    packed_tokens = packed_tokens.transpose(1, 2).contiguous()

    state_indices = state_indices_tensor_p[:num_prefills].to(device=conv_state.device, dtype=torch.int64)
    valid_state = state_indices != NULL_BLOCK_ID
    state_indices = torch.where(valid_state, state_indices, torch.zeros_like(state_indices))
    has_initial = has_initial_states_p[:num_prefills].to(device=conv_state.device, dtype=torch.bool)
    if self.conv_state_len > 0:
        if conv_state.shape[0] == 0:
            state = conv_state.new_zeros(
                (num_prefills, hidden_size, self.conv_state_len),
                dtype=x_p.dtype,
            )
        else:
            state = conv_state.index_select(0, state_indices)[..., : self.conv_state_len].to(x_p.dtype)
        use_initial_mask = (valid_state & has_initial).view(num_prefills, 1, 1)
        initial_state = torch.where(
            use_initial_mask,
            state,
            torch.zeros_like(state),
        )
        history = torch.cat((initial_state, packed_tokens), dim=-1)
    else:
        history = packed_tokens

    output.zero_()
    conv_filter = conv_weights.unsqueeze(1).contiguous()
    for request_start in range(0, num_prefills, _PLE_PREFILL_CONV_CHUNK_SIZE):
        request_end = min(
            request_start + _PLE_PREFILL_CONV_CHUNK_SIZE,
            num_prefills,
        )
        conv_output = F.conv1d(
            history[request_start:request_end],
            conv_filter,
            groups=history.size(1),
            dilation=self.short_conv_dilation,
        )
        _accumulate_compact_prefill_output(
            conv_output,
            output,
            req_indices,
            col_indices,
            valid_state,
            request_start,
        )

    if self.conv_state_len > 0 and conv_state.shape[0] > 0:
        state_starts = lengths.to(device=history.device, dtype=torch.int64).view(num_prefills, 1, 1)
        state_offsets = torch.arange(self.conv_state_len, device=history.device, dtype=torch.int64).view(
            1, 1, self.conv_state_len
        )
        next_state = history.gather(
            dim=2,
            index=(state_starts + state_offsets).expand(-1, history.size(1), -1),
        )
        existing_state = conv_state.index_select(0, state_indices)
        existing_base_state = existing_state[..., : self.conv_state_len]
        update_mask = valid_state & (lengths.to(device=conv_state.device) > 0)
        safe_next_state = torch.where(
            update_mask.view(num_prefills, 1, 1),
            next_state.to(conv_state.dtype),
            existing_base_state,
        )
        existing_state[..., : self.conv_state_len] = safe_next_state
        conv_state.index_copy_(0, state_indices, existing_state)
    return output


def _pcp_prefill_state(inputs: torch.Tensor, metadata: Any, conv_state: torch.Tensor) -> torch.Tensor:
    tails = get_pcp_group().all_gather(inputs.index_select(0, metadata.pcp_send_rows), dim=0)
    rows = metadata.pcp_window_rows
    slots = metadata.state_indices_tensor.long()
    # Slicing off the MTP extension before indexing can copy the entire cache on NPU.
    state = conv_state.index_select(0, slots)
    base_state = state[:, : rows.size(1)]
    history = torch.where(metadata.has_initial_states_p[:, None, None], base_state, 0)
    sources = torch.cat((history.flatten(0, 1), tails), dim=0)
    windows = sources.index_select(0, rows.flatten()).view(*rows.shape, inputs.size(-1))

    # All segments now have private copies of the old history. Commit the
    # same request suffix on every rank without touching the MTP extension.
    update = (slots != NULL_BLOCK_ID) & (metadata.query_start_loc_p.diff() > 0)
    final = windows[: metadata.num_prefills].to(state.dtype)
    base_state.copy_(torch.where(update[:, None, None], final, base_state))
    conv_state.index_copy_(0, slots, state)
    # Upstream passes these temporary windows through as conv_state without copying.
    windows._ple_skip_writeback = True
    return windows


def _wrap_ple_short_conv(original: Callable[..., Any]) -> Callable[..., Any]:
    """Replace the upstream PLE short convolution with the Ascend SD path.

    Upstream canonicalizes the conv-state cache to the DS layout
    ``[slot, channel, window]`` (window innermost) before dispatch. On Ascend
    the triton kernels expect the SD layout ``[slot, window, channel]``
    (channel innermost), so transposing there is wasted work. This override
    keeps the cache in SD and dispatches directly to
    ``_short_conv_dilated_dispatch``, whose ``ple_conv`` is already replaced
    by ``_ple_conv_ascend``. It also disables internal formats so torch-npu
    does not lower PLE's dilated depthwise ``F.conv1d`` to the ACLop Conv2D
    path, which cannot run during NPU graph capture. The option is restored
    even when convolution raises so the process-wide value is preserved.
    """

    @wraps(original)
    def wrapped(
        self: Any,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        outer_residual: torch.Tensor | None,
    ) -> None:
        # PLE runs before attention in the same decoder layer.
        wait_for_kv_layer_from_connector(self.prefix)
        previous = _get_allow_internal_format()
        _set_allow_internal_format(False)
        try:
            from vllm.forward_context import get_forward_context
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )
            from vllm.v1.attention.backends.short_conv_attn import (
                PleShortConvAttentionMetadata,
            )

            forward_context = get_forward_context()
            attn_metadata = forward_context.attn_metadata
            # Profiling omits all metadata or this Mamba entry. Short
            # convolution is a no-op there, but preserve the outer residual.
            if attn_metadata is None:
                if outer_residual is not None:
                    residual.add_(outer_residual)
                return None
            if not isinstance(attn_metadata, dict):
                raise RuntimeError(
                    "PLE short-conv expects per-layer attention metadata dict "
                    f"during inference, got {type(attn_metadata).__name__}."
                )

            layer_attn_metadata = attn_metadata.get(self.prefix)
            if layer_attn_metadata is None:
                if outer_residual is not None:
                    residual.add_(outer_residual)
                return None
            if not isinstance(layer_attn_metadata, PleShortConvAttentionMetadata):
                raise TypeError(
                    "Expected PleShortConvAttentionMetadata for layer "
                    f"'{self.prefix}', got "
                    f"{type(layer_attn_metadata).__name__}."
                )

            conv_state = self.kv_cache[0]
            # Canonicalize both backend cache layouts to [slot, window,
            # channel], keeping the channel as the innermost contiguous
            # dimension so the triton kernels index it without a transpose.
            if is_conv_state_dim_first():
                conv_state = conv_state.transpose(-1, -2)
            conv_weights = self.conv1d.weight.squeeze(1)

            state_capacity = self.conv_state_len + self.num_spec_tokens
            if state_capacity > 0:
                if conv_state.size(1) < state_capacity:
                    raise RuntimeError(
                        "PLE short-conv cache is smaller than expected for "
                        f"dilated convolution: got {conv_state.size(1)}, "
                        f"expect at least {state_capacity}."
                    )
                conv_state = conv_state[:, -state_capacity:, :]
            local_metadata = getattr(layer_attn_metadata, "pcp_local", None)
            if local_metadata is not None:
                conv_state = _pcp_prefill_state(inputs, layer_attn_metadata, conv_state)
                layer_attn_metadata = local_metadata
            global_pcp = hasattr(layer_attn_metadata, "pcp_restore_idx")
            conv_inputs = inputs
            if global_pcp:
                pcp_size = get_pcp_group().world_size
                conv_inputs = pcp_gather_tokens(inputs, pcp_size, self.prefix)
            # Both PCP paths round to BF16 between the two residual additions.
            use_pcp = local_metadata is not None or global_pcp
            conv_residual = torch.zeros_like(conv_inputs) if use_pcp else residual
            checkpoint = layer_attn_metadata.checkpoint
            # Upstream main can export inside its dispatcher, which expects DS
            # state. Ascend dispatches with SD state and exports the DS view below.
            dispatch_metadata = (
                layer_attn_metadata if checkpoint is None else replace(layer_attn_metadata, checkpoint=None)
            )
            self._short_conv_dilated_dispatch(
                inputs=conv_inputs,
                residual=conv_residual,
                outer_residual=None if use_pcp else outer_residual,
                metadata=dispatch_metadata,
                conv_state=conv_state,
                conv_weights=conv_weights.to(dtype=inputs.dtype),
            )
            if global_pcp:
                conv_residual = pcp_scatter_tokens(conv_residual, pcp_size, self.prefix)
            if use_pcp:
                residual.add_(conv_residual)
                if outer_residual is not None:
                    residual.add_(outer_residual)
            if not use_pcp and checkpoint is not None:
                # Checkpoint rows include regular decodes but exclude spec
                # decodes. Use the whole non-spec token map, including decodes.
                cu_seqlens = layer_attn_metadata.non_spec_query_start_loc
                if cu_seqlens is None:
                    raise ValueError("non_spec_query_start_loc is required for PLE checkpoints")
                MambaPrefillCheckpointExporter().export(
                    checkpoint,
                    raw_qkv=inputs,
                    conv_state=conv_state[:, : self.conv_state_len, :].transpose(-1, -2),
                    cu_seqlens=cu_seqlens,
                    token_indices=layer_attn_metadata.non_spec_token_indx,
                )
            return None
        finally:
            _set_allow_internal_format(previous)

    return wrapped


class AscendPLEMetadataBuilder(PleShortConvAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        if vllm_config.cache_config.use_replayssm:
            # PLE keeps speculative convolution history inside its one state
            # page. It has neither Mamba2 replay rings nor GDN replay records.
            # Isolate metadata flags without changing the target/scheduler's
            # cache geometry or speculative acceptance buffers.
            vllm_config = copy(vllm_config)
            vllm_config.cache_config = copy(vllm_config.cache_config)
            vllm_config.cache_config.use_replayssm = False
            vllm_config.cache_config.use_kda_recoverssm = False
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)


class AscendPLEBackend(PleShortConvAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[AscendPLEMetadataBuilder]:
        return AscendPLEMetadataBuilder


class AscendPLELayer(Qwen4ExpPLELayer):
    def get_attn_backend(self) -> type[AscendPLEBackend]:
        return AscendPLEBackend


class AscendPCPPLEMetadataBuilder(PCPRecurrentMetadataBuilderMixin, AscendPLEMetadataBuilder):
    def _attach_pcp(self, metadata, context):
        # All ranks must take the same path when any rank has no work.
        segments = context.segments_by_rank if context is not None else None
        if not segments or not all(segments):
            return super()._attach_pcp(metadata, context)

        # Checkpoints can require interior rows that the exchanged tails omit.
        num_reqs = metadata.num_prefills
        prefill_only = num_reqs > 0 and metadata.num_decodes == 0 and metadata.spec_sequence_masks is None
        if not prefill_only or metadata.checkpoint is not None:
            return super()._attach_pcp(metadata, context)

        width = self.compilation_config.static_forward_context[self.layer_names[0]].conv_state_len
        # Count one final window per request and one initial window per local segment.
        # Use the largest rank so every peer makes the same collective choice.
        window_rows = (num_reqs + max(map(len, segments))) * width
        if window_rows >= context.global_batch.num_tokens:
            return super()._attach_pcp(metadata, context)

        # Rank 0 owns all its replicated rows. If it sends every row without
        # padding, the all-gather cannot shrink on any rank.
        first_rank = segments[0]
        if first_rank[-1].rank_local_batch_slice.stop == context.local_num_tokens and all(
            s.num_tokens <= width for s in first_rank
        ):
            return super()._attach_pcp(metadata, context)

        # Only a segment's last W inputs can occur in a later window. Keep
        # the first copy of replicated tokens, just like hidden_restore_idx.
        send_rows: list[list[int]] = [[] for _ in segments]
        owners: dict[int, tuple[int, int]] = {}
        for rank, chunks in enumerate(segments):
            for chunk in chunks:
                start, end = chunk.global_batch_slice.start, chunk.global_batch_slice.stop
                for row in range(max(start, end - width), end):
                    if row not in owners:
                        owners[row] = (rank, len(send_rows[rank]))
                        send_rows[rank].append(chunk.rank_local_batch_slice.start + row - start)

        stride = max(map(len, send_rows))
        if not stride or stride >= context.local_num_tokens:
            return super()._attach_pcp(metadata, context)

        # Index [old request windows, rank-major gathered tails]. A window
        # can span several short chunks, but never crosses a request boundary.
        starts = context.global_batch.query_start_loc_np

        def window(req, end):
            start = int(starts[req])
            rows = []
            for row in range(end - width, end):
                if row < start:
                    rows.append((req + 1) * width + row - start)
                else:
                    rank, offset = owners[row]
                    rows.append(num_reqs * width + rank * stride + offset)
            return rows

        local = segments[self.pcp_rank]
        send = send_rows[self.pcp_rank]
        windows = [window(req, int(starts[req + 1])) for req in range(num_reqs)]
        windows.extend(window(s.global_batch_req_idx, s.global_batch_slice.start) for s in local)
        metadata.pcp_send_rows = async_tensor_h2d(send + [0] * (stride - len(send)), device=self.device)
        metadata.pcp_window_rows = async_tensor_h2d(windows, device=self.device)

        # Segment history follows the final request windows, leaving slot 0 for nulls.
        requests = async_tensor_h2d([s.global_batch_req_idx for s in local], device=self.device)
        valid = metadata.state_indices_tensor.index_select(0, requests) != NULL_BLOCK_ID
        slots = torch.arange(num_reqs, len(windows), device=self.device, dtype=torch.int32)
        metadata.pcp_local = replace(
            metadata,
            num_prefills=len(local),
            num_actual_tokens=context.local_num_tokens,
            num_prefill_tokens=context.local_num_tokens,
            state_indices_tensor=torch.where(valid, slots, NULL_BLOCK_ID),
            has_initial_states_p=valid,
            query_start_loc_p=async_tensor_h2d(
                [0] + [s.rank_local_batch_slice.stop for s in local], device=self.device, dtype=torch.int32
            ),
        )
        return metadata


class AscendPCPPLEBackend(PleShortConvAttentionBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendPCPPLEMetadataBuilder]:
        return AscendPCPPLEMetadataBuilder


class AscendPCPPLELayer(AscendPLELayer):
    def get_cache_checkpoint_alignment(self) -> int | None:
        return None

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return None

    def get_attn_backend(self) -> type[AscendPCPPLEBackend]:
        return AscendPCPPLEBackend


def _patch_legacy_prefill(ple_layer_cls: type[Any]) -> None:
    """Install the bounded legacy prefill path when upstream still exposes it.

    Newer vLLM revisions route prefill through the fused ``ple_conv``
    dispatcher and no longer define ``_short_conv_dilated_prefill_batched``.
    Keep the override for older supported revisions without making a removed
    private method an import-time requirement.
    """
    method_name = "_short_conv_dilated_prefill_batched"
    original_attr = "_ascend_original_short_conv_dilated_prefill_batched"
    original_prefill = getattr(ple_layer_cls, method_name, None)
    if original_prefill is None or hasattr(ple_layer_cls, original_attr):
        return
    setattr(ple_layer_cls, original_attr, original_prefill)
    setattr(ple_layer_cls, method_name, _short_conv_dilated_prefill_batched)


def patch_upstream_ple_short_conv() -> None:
    """Install Ascend PLE runtime adaptations on the upstream classes."""
    from vllm.models.qwen4_exp.amd import ple_layer as upstream_ple_layer

    from vllm_ascend.models.qwen4_exp.ple_quant import patch_modelslim_ple

    # The AMD PLE class binds this function at module import time.  Replace
    # only that model-local binding; other platforms keep the upstream kernel.
    upstream_ple_layer.ple_conv = _ple_conv_ascend
    upstream_ple_layer.MambaPrefillCheckpointExporter = _AscendPLECheckpointExporter

    original_attr = "_ascend_original_short_conv"
    if not hasattr(Qwen4ExpPLELayer, original_attr):
        original = Qwen4ExpPLELayer._short_conv
        setattr(Qwen4ExpPLELayer, original_attr, original)
        Qwen4ExpPLELayer._short_conv = _wrap_ple_short_conv(original)

    patch_modelslim_ple()

    _patch_legacy_prefill(Qwen4ExpPLELayer)


__all__ = ["AscendQwen4ExpPLELayer", "patch_upstream_ple_short_conv"]
