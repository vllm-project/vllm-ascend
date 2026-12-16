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
from functools import wraps
from typing import Any, Literal

import torch
import torch.nn.functional as F
import torch_npu
from vllm.distributed import get_pcp_group
from vllm.logger import logger
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin, pcp_gather_tokens, pcp_scatter_tokens
from vllm_ascend.ops.triton_ple import (
    ple_conv_decode,
    ple_conv_prefill,
    ple_conv_spec,
)


def _silu_cast(acc: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # Match _store_ple_conv_output: cast conv result to the residual dtype
    # before SiLU (mirrors F.conv1d materialization), then fuse.
    conv = acc.to(dtype).to(torch.float32)
    y = (conv * torch.sigmoid(conv)).to(dtype)  # conv_output materializes fp16
    return y


def _ple_conv_torch_generic(
    inputs,
    conv_weights,
    conv_state,
    residual,
    outer_residual,
    state_indices,
    query_start_loc=None,
    num_accepted_tokens=None,
    has_initial_states=None,
    spec_query_len=1,
    token_indices=None,
    dilation=1,
    activation=0,
    mode="decode",
) -> None:
    del activation  # the Triton kernels apply SiLU unconditionally
    T, C = inputs.shape
    # The wrapper passes the raw conv1d weight of shape [C, K]; the kernels
    # index it as w[k, c] (weights_by_tap). Normalize to [K, C] here.
    if conv_weights.shape[0] == C and conv_weights.shape[0] != conv_weights.shape[1]:
        conv_weights = conv_weights.transpose(0, 1).contiguous()
    K, _ = conv_weights.shape
    state_len = (K - 1) * dilation
    num_slots = conv_state.shape[0]
    dev = inputs.device
    dt = residual.dtype if residual is not None else inputs.dtype

    if token_indices is not None:
        eff_rows = token_indices.numel()
        inputs = inputs[torch.as_tensor(token_indices, device=dev).long()] \
            if False else inputs
        T = eff_rows

    if mode == "decode":
        _decode(inputs, conv_weights, conv_state, residual, outer_residual,
                state_indices, has_initial_states, token_indices,
                dilation, state_len, dt)
        return

    # prefill / spec: token -> request via query_start_loc
    qsl = query_start_loc.to(torch.int64)
    num_reqs = state_indices.numel()
    toks = torch.arange(T, device=dev, dtype=torch.int64)
    req = torch.searchsorted(qsl[1:], toks, right=True).clamp(max=num_reqs - 1)
    q_start = qsl[req]
    j = toks - q_start
    total_real = int(qsl[num_reqs])
    in_range = toks < total_real

    sid = state_indices.to(torch.int64).clamp_(max=num_slots - 1)  # per-req slot
    sid_r = sid[req]
    state_ok = sid_r >= 0
    sid_safe = torch.where(state_ok, sid_r, torch.zeros_like(sid_r))

    if mode == "spec":
        acc_per_tok = num_accepted_tokens.to(torch.int64)[req]
        slot_off = acc_per_tok.sub(1).clamp_(0, spec_query_len - 1)
    else:
        slot_off = torch.zeros_like(req)
    has_init = (has_initial_states.to(torch.int64)[req] != 0) \
        if has_initial_states is not None else torch.ones_like(req, dtype=torch.bool)
    read_state = state_ok & has_init
    out_ok = in_range & state_ok if mode == "prefill" else in_range

    base = conv_state[sid_safe]  # (T, window, C) view copy; rows reused below
    acc = torch.zeros(T, C, dtype=torch.float32, device=dev)
    for k in range(K):
        h = j + dilation * k
        from_state = h <= state_len - 1
        state_tap = torch.where(
            (from_state & read_state)[:, None],
            base[torch.arange(T, device=dev), (h + slot_off).clamp_(max=conv_state.shape[1] - 1)],
            torch.zeros(1, device=dev, dtype=base.dtype),
        )
        input_pos = q_start + h - state_len
        safe_pos = input_pos.clamp_(min=0, max=T - 1)
        input_tap = torch.where(
            (~from_state & out_ok)[:, None],
            inputs[safe_pos],
            torch.zeros(1, device=dev, dtype=inputs.dtype),
        )
        tap = torch.where(from_state[:, None], state_tap, input_tap).to(torch.float32)
        acc += conv_weights[k].to(torch.float32)[None, :] * tap

    y = _silu_cast(acc, dt)
    y = torch.where(out_ok[:, None], y, torch.zeros_like(y))
    if residual is not None:
        # Triton: (residual + conv_output) cast to dtype, then + outer in fp32.
        y = (residual[:T].to(torch.float32) + y.to(torch.float32)).to(dt)
    if outer_residual is not None:
        y = (outer_residual[:T].to(torch.float32) + y.to(torch.float32)).to(dt)
    if residual is not None:
        residual[:T] = y
    elif outer_residual is not None:
        outer_residual[:T] = y

    _writeback_prefill(inputs, conv_state, state_indices, qsl,
                       has_initial_states, state_len, num_slots, mode,
                       slot_off, spec_query_len)


def _writeback_prefill(inputs, conv_state, state_indices, qsl,
                       has_initial_states, state_len, num_slots, mode,
                       slot_off, spec_query_len) -> None:
    num_reqs = state_indices.numel()
    sid = state_indices.to(torch.int64).clamp_(max=num_slots - 1)
    for r in range(num_reqs):
        q_start, q_end = int(qsl[r]), int(qsl[r + 1])
        qlen = q_end - q_start
        if qlen <= 0:
            continue
        slot = int(sid[r])
        src_ok = slot >= 0
        if not src_ok:
            continue
        off = int(slot_off[r]) if mode == "spec" else 0
        width = state_len + (qlen - 1 if mode == "spec" else qlen)
        src = conv_state[slot].clone()
        for i in range(width):
            if i >= conv_state.shape[1]:
                break
            m = (1 + i) if mode == "spec" else (qlen + i)
            from_state = m <= state_len - 1
            pos = q_start + m - state_len
            if from_state:
                value = src[min(off + m, src.shape[0] - 1)]
            elif 0 <= int(pos) < inputs.shape[0]:
                value = inputs[int(pos)]
            else:
                break  # beyond this request's tokens: nothing to append
            conv_state[slot, i] = value


def _decode(inputs, conv_weights, conv_state, residual, outer_residual,
            state_indices, has_initial_states, token_indices,
            dilation, state_len, dt) -> None:
    T, C = inputs.shape
    if conv_weights.shape[0] == C and conv_weights.shape[0] != conv_weights.shape[1]:
        conv_weights = conv_weights.transpose(0, 1).contiguous()
    K = conv_weights.shape[0]
    num_slots = conv_state.shape[0]
    dev = inputs.device
    rows = token_indices if token_indices is not None else torch.arange(
        T, device=dev, dtype=torch.int64)
    n = int(rows.numel())
    sid = state_indices[:n].to(torch.int64).clamp_(max=num_slots - 1) \
        if state_indices.numel() >= n else state_indices.to(torch.int64)
    state_ok = sid >= 0
    has_init = (has_initial_states[:n].to(torch.int64) != 0) \
        if has_initial_states is not None else state_ok

    acc = torch.zeros(n, C, dtype=torch.float32, device=dev)
    for k in range(K):
        h = dilation * k
        if h < state_len:
            tap = torch.where(
                (state_ok & has_init)[:, None],
                conv_state[sid, h],
                torch.zeros(1, device=dev, dtype=conv_state.dtype),
            )
        else:
            tap = inputs[rows.long()]
        acc += conv_weights[k].to(torch.float32)[None, :] * tap.to(torch.float32)

    y = _silu_cast(acc, dt)
    y = torch.where(state_ok[:, None], y, torch.zeros_like(y))
    if residual is not None:
        y = (residual[:n].to(torch.float32) + y).to(dt)
    if outer_residual is not None:
        y = (outer_residual[:n].to(torch.float32) + y.to(torch.float32)).to(dt)
    if residual is not None:
        residual[rows.long()] = y
    elif outer_residual is not None:
        outer_residual[rows.long()] = y

    # fused state writeback: shift by one, append current token. The Triton
    # kernel writes rows 0..STATE_LEN-1 unconditionally for state_ok slots
    # (new rows come from state when has_init, else zeros via masked load).
    tok_vals = inputs[rows.long()]
    old = conv_state[sid].clone()  # (n, WIN, C) pre-update snapshot
    for i in range(state_len):
        if i < state_len - 1:
            src = old[:, i + 1]
        else:
            src = tok_vals
        src = torch.where((state_ok & has_init)[:, None], src,
                          torch.zeros_like(src))
        dst = torch.where(state_ok[:, None], src, old[:, i])
        conv_state[sid, i] = dst.to(conv_state.dtype)


def _ple_conv_ascend(*args: Any, mode: Literal["decode", "spec", "prefill"], **kwargs: Any) -> None:
    # 310P bring-up: triton kernels unavailable; route through a torch mirror.
    from vllm.platforms import current_platform as _cp
    if not _cp.is_cuda_alike():
        _ple_conv_torch_generic(*args, mode=mode, **kwargs)
        return
    if mode == "prefill":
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
            use_pcp = hasattr(layer_attn_metadata, "pcp_restore_idx")
            conv_inputs = inputs
            conv_residual = residual
            if use_pcp:
                pcp_size = get_pcp_group().world_size
                conv_inputs = pcp_gather_tokens(inputs, pcp_size, self.prefix)
                conv_residual = torch.zeros_like(conv_inputs)
            self._short_conv_dilated_dispatch(
                inputs=conv_inputs,
                residual=conv_residual,
                outer_residual=None if use_pcp else outer_residual,
                metadata=layer_attn_metadata,
                conv_state=conv_state,
                conv_weights=conv_weights.to(dtype=inputs.dtype),
            )
            if use_pcp:
                residual.add_(pcp_scatter_tokens(conv_residual, pcp_size, self.prefix))
                if outer_residual is not None:
                    residual.add_(outer_residual)
            return None
        finally:
            _set_allow_internal_format(previous)

    return wrapped


class AscendPCPPLEMetadataBuilder(PCPRecurrentMetadataBuilderMixin, PleShortConvAttentionMetadataBuilder):
    pass


class AscendPCPPLEBackend(PleShortConvAttentionBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendPCPPLEMetadataBuilder]:
        return AscendPCPPLEMetadataBuilder


class AscendPCPPLELayer(Qwen4ExpPLELayer):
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
    from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer

    from vllm_ascend.models.qwen4_exp.ple_quant import patch_modelslim_ple

    # The AMD PLE class binds this function at module import time.  Replace
    # only that model-local binding; other platforms keep the upstream kernel.
    upstream_ple_layer.ple_conv = _ple_conv_ascend

    original_attr = "_ascend_original_short_conv"
    if not hasattr(Qwen4ExpPLELayer, original_attr):
        original = Qwen4ExpPLELayer._short_conv
        setattr(Qwen4ExpPLELayer, original_attr, original)
        Qwen4ExpPLELayer._short_conv = _wrap_ple_short_conv(original)

    patch_modelslim_ple()

    _patch_legacy_prefill(Qwen4ExpPLELayer)


__all__ = ["patch_upstream_ple_short_conv"]
