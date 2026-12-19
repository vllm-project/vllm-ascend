# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 8-rank fused GLM KDA mega-operator binding (DynamicMxQuant -> AG -> in_proj -> A2A -> Verify -> o_proj)."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

if TYPE_CHECKING:
    from .kda import Glm5NextLinearAttention

_EXPECTED_WORLD_SIZE = 8
_EXPECTED_HIDDEN = 7168
_EXPECTED_IN_PROJ_N = 4876
_EXPECTED_HEADS = 96
_EXPECTED_HEAD_DIM = 128
_MAX_BATCH = 16
_MAX_CAPACITY = 96
_MAX_WINDOW = 8

_COMM_CTX_LOCK = Lock()
_SHARED_COMM_CTX: dict[tuple[int, int, int], Any] = {}


def _get_or_create_comm_ctx(comm_ctx_cls: Any, rank: int, world_size: int, device_id: int) -> Any:
    """Share one symmetric SHMEM workspace across all KDA layers on this rank."""
    key = (int(rank), int(world_size), int(device_id))
    with _COMM_CTX_LOCK:
        ctx = _SHARED_COMM_CTX.get(key)
        if ctx is None:
            ctx = comm_ctx_cls(rank=rank, world_size=world_size, device_id=device_id)
            _SHARED_COMM_CTX[key] = ctx
        return ctx


def _extract_mxfp8_weight_and_scale(
    linear: Any,
    expected_n: int,
    expected_k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract row-major uint8 MXFP8 weight [N, K] and E8M0 scale [N, K//32] from a linear layer."""
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    scale = None
    for attr in ("weight_scale", "weight_scale_inv", "weight_scale_mxfp8"):
        candidate = getattr(linear, attr, None)
        if isinstance(candidate, torch.Tensor):
            scale = candidate
            break
    if scale is None:
        return None
    if weight.element_size() != 1 or scale.element_size() != 1:
        return None
    if tuple(weight.shape) != (expected_n, expected_k):
        return None
    if tuple(scale.shape) == (expected_n, expected_k // 32):
        s_u8 = scale.view(torch.uint8).contiguous()
    elif tuple(scale.shape) == (expected_n, expected_k // 64, 2):
        s_u8 = scale.view(torch.uint8).reshape(expected_n, expected_k // 32).contiguous()
    else:
        return None
    return weight.view(torch.uint8).contiguous(), s_u8


def _extract_bf16_linear_weight(linear: Any, expected_n: int, expected_k: int) -> torch.Tensor | None:
    """Extract contiguous BF16 [N, K] weight from f_b_proj / g_b_proj."""
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        return None
    if tuple(weight.shape) == (expected_n, expected_k):
        return weight.contiguous()
    if tuple(weight.shape) == (expected_k, expected_n):
        return weight.transpose(0, 1).contiguous()
    return None


class KdaAgVerifyOprojBinding:
    """Per-layer binding for ``flashinfer.glm.glm_kda_ag_verify_oproj`` on Ascend 950."""

    def __init__(
        self,
        *,
        op: Any,
        comm_ctx: Any,
        w_in_nz: torch.Tensor,
        s_in: torch.Tensor,
        w_fb: torch.Tensor,
        w_gb: torch.Tensor,
        w_o_nz: torch.Tensor,
        s_o: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        channel_first: bool,
    ) -> None:
        self.op = op
        self.comm_ctx = comm_ctx
        self.w_in_nz = w_in_nz
        self.s_in = s_in
        self.w_fb = w_fb
        self.w_gb = w_gb
        self.w_o_nz = w_o_nz
        self.s_o = s_o
        self.a_log = a_log
        self.dt_bias = dt_bias
        self.norm_weight = norm_weight
        self.channel_first = channel_first
        device = w_fb.device
        # Pre-allocated static fallback buffers for eager RecoverSSM steps (pending == 0).
        self._eager_record_rows = torch.arange(_MAX_BATCH, dtype=torch.int32, device=device)
        self._eager_pending = torch.zeros(_MAX_BATCH, dtype=torch.int32, device=device)

    @classmethod
    def prepare(cls, layer: Glm5NextLinearAttention) -> KdaAgVerifyOprojBinding | None:
        """Bind flashinfer.glm.glm_kda_ag_verify_oproj and pack MXFP8 weights once after loading."""
        projection_tp = getattr(layer, "projection_tp", None)
        if projection_tp is None or projection_tp.group is None or projection_tp.size != _EXPECTED_WORLD_SIZE:
            return None
        try:
            from flashinfer.glm import glm_kda_ag_verify_oproj as mega_op
        except Exception as exc:
            logger.warning_once(
                "enable_kda_ag_verify_oproj requested but flashinfer.glm.glm_kda_ag_verify_oproj "
                "is unavailable (%s); falling back to standard KDA path.",
                exc,
            )
            return None

        in_pair = _extract_mxfp8_weight_and_scale(layer.in_proj_qkvbfg_a, _EXPECTED_IN_PROJ_N, _EXPECTED_HIDDEN)
        o_pair = _extract_mxfp8_weight_and_scale(layer.o_proj, _EXPECTED_HIDDEN, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM)
        w_fb = _extract_bf16_linear_weight(layer.f_b_proj, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM, _EXPECTED_HEAD_DIM)
        w_gb = _extract_bf16_linear_weight(layer.g_b_proj, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM, _EXPECTED_HEAD_DIM)
        if in_pair is None or o_pair is None or w_fb is None or w_gb is None:
            logger.warning_once(
                "enable_kda_ag_verify_oproj requires MXFP8 in_proj/o_proj [4876,7168]/[7168,12288] "
                "and BF16 f_b_proj/g_b_proj [12288,128]; falling back to standard KDA path."
            )
            return None

        pack_fn = getattr(mega_op, "pack_mxfp8_weight_nz", None)
        comm_ctx_cls = getattr(mega_op, "comm_context_cls", None)
        if pack_fn is None or comm_ctx_cls is None:
            logger.warning_once(
                "flashinfer.glm.glm_kda_ag_verify_oproj missing pack_mxfp8_weight_nz or comm_context_cls; "
                "falling back to standard KDA path."
            )
            return None

        w_in_nz, s_in = pack_fn(*in_pair)
        w_o_nz, s_o = pack_fn(*o_pair)
        device = w_fb.device
        device_id = device.index if device.index is not None else 0
        rank = int(projection_tp.group.rank_in_group)
        try:
            comm_ctx = _get_or_create_comm_ctx(comm_ctx_cls, rank, projection_tp.size, device_id)
            runner_fn = getattr(mega_op, "get_runner", None)
            if callable(runner_fn):
                runner_fn().warmup(comm_ctx, channel_first=bool(getattr(layer, "_conv_state_dim_first", False)))
        except Exception as exc:
            logger.warning_once(
                "Failed to initialize SHMEM KdaMegaCommContext for glm_kda_ag_verify_oproj (%s); "
                "falling back to standard KDA path.",
                exc,
            )
            return None

        a_log = layer.A_log.reshape(-1).to(torch.float32).contiguous()
        dt_bias = layer.dt_bias.reshape(-1).to(torch.float32).contiguous()
        norm_weight = layer.o_norm.weight.contiguous()
        if norm_weight.dtype not in (torch.float32, torch.bfloat16):
            norm_weight = norm_weight.float().contiguous()
        return cls(
            op=mega_op,
            comm_ctx=comm_ctx,
            w_in_nz=w_in_nz,
            s_in=s_in,
            w_fb=w_fb,
            w_gb=w_gb,
            w_o_nz=w_o_nz,
            s_o=s_o,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            channel_first=bool(getattr(layer, "_conv_state_dim_first", False)),
        )

    def _effective_capacity(self, hidden_states: torch.Tensor) -> int:
        local_tokens = int(hidden_states.shape[0])
        dp_tokens = _EXTRA_CTX.max_tokens_across_dp
        return max(local_tokens, int(dp_tokens)) if dp_tokens is not None else local_tokens

    def can_run(
        self,
        layer: Glm5NextLinearAttention,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
    ) -> bool:
        """Check whether the current forward step satisfies the mega-operator ABI contract."""
        if attn_metadata is None or hidden_states.ndim != 2:
            return False
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[1] != _EXPECTED_HIDDEN:
            return False
        if not hidden_states.is_contiguous():
            return False
        capacity = self._effective_capacity(hidden_states)
        if not (1 <= capacity <= _MAX_CAPACITY):
            return False

        # Pure speculative-decode verify step only (no prefills, no non-spec decodes).
        num_spec_decodes = int(getattr(attn_metadata, "num_spec_decodes", 0) or 0)
        num_prefills = int(getattr(attn_metadata, "num_prefills", 0) or 0)
        num_decodes = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        if num_spec_decodes <= 0 or num_prefills > 0 or num_decodes > 0:
            return False
        non_spec_token_indx = getattr(attn_metadata, "non_spec_token_indx", None)
        if non_spec_token_indx is not None and non_spec_token_indx.numel() > 0:
            return False
        if not (1 <= num_spec_decodes <= _MAX_BATCH):
            return False

        spec_starts = getattr(attn_metadata, "spec_query_start_loc", None)
        spec_pages = getattr(attn_metadata, "spec_state_indices_tensor", None)
        spec_meta = getattr(attn_metadata, "spec_decode_metadata", None)
        conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
        accepted = getattr(conv_meta, "num_accepted_tokens", None) if conv_meta is not None else None
        if spec_starts is None or spec_pages is None or accepted is None:
            return False
        if spec_starts.dtype != torch.int32 or spec_pages.dtype != torch.int32 or accepted.dtype != torch.int32:
            return False
        if spec_pages.ndim < 1 or spec_pages.shape[0] < num_spec_decodes:
            return False

        records = getattr(layer, "recoverssm_records", None)
        if records is None:
            return False
        for attr in ("correction", "key_gate", "decay_cache", "normalized_key_cache"):
            if getattr(records, attr, None) is None:
                return False
        window = int(records.correction.shape[2])
        if not (1 <= window <= _MAX_WINDOW):
            return False
        if records.correction.dtype != torch.float32 or records.key_gate.dtype != torch.bfloat16:
            return False
        if records.decay_cache.dtype != torch.bfloat16 or records.normalized_key_cache.dtype != torch.bfloat16:
            return False

        conv_state, recurrent_state = layer.kv_cache
        if conv_state.dtype != torch.bfloat16 or recurrent_state.dtype != torch.float32:
            return False
        if recurrent_state.ndim != 4 or tuple(recurrent_state.shape[1:]) != (
            _EXPECTED_HEADS,
            _EXPECTED_HEAD_DIM,
            _EXPECTED_HEAD_DIM,
        ):
            return False
        if layer._merged_conv_weight is None or tuple(layer._merged_conv_weight.shape) != (
            4,
            3 * _EXPECTED_HEADS * _EXPECTED_HEAD_DIM,
        ):
            return False

        record_rows = getattr(attn_metadata, "record_rows", None)
        pending = getattr(attn_metadata, "pending", None)
        if (record_rows is None) != (pending is None):
            return False
        return True

    def run(
        self,
        layer: Glm5NextLinearAttention,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        output_buffer: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Execute single-launch 8-rank fused KDA AG + Verify + o_proj."""
        local_num_tokens = int(hidden_states.shape[0])
        capacity = self._effective_capacity(hidden_states)
        padded_hidden = (
            F.pad(hidden_states, (0, 0, 0, capacity - local_num_tokens))
            if capacity > local_num_tokens
            else hidden_states
        )

        num_spec_decodes = int(attn_metadata.num_spec_decodes)
        query_start_loc = attn_metadata.spec_query_start_loc[: num_spec_decodes + 1].contiguous()
        spec_pages = attn_metadata.spec_state_indices_tensor
        state_indices = spec_pages[:num_spec_decodes, 0] if spec_pages.ndim == 2 else spec_pages[:num_spec_decodes]
        conv_num_accepted = attn_metadata.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens[
            :num_spec_decodes
        ].contiguous()

        record_rows = getattr(attn_metadata, "record_rows", None)
        pending = getattr(attn_metadata, "pending", None)
        if record_rows is None:
            record_rows = self._eager_record_rows[:num_spec_decodes]
            pending = self._eager_pending[:num_spec_decodes]
        else:
            record_rows = record_rows[:num_spec_decodes]

        conv_state, recurrent_state = layer.kv_cache
        if layer._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)

        records = layer.recoverssm_records
        assert records is not None
        assert layer._merged_conv_weight is not None

        direct_out = (
            output_buffer
            if (
                output_buffer is not None
                and output_buffer.is_contiguous()
                and tuple(output_buffer.shape) == (capacity, _EXPECTED_HIDDEN)
                and output_buffer.dtype == torch.bfloat16
            )
            else None
        )
        out = self.op(
            padded_hidden,
            self.w_in_nz,
            self.s_in,
            self.w_fb,
            self.w_gb,
            self.w_o_nz,
            self.s_o,
            layer._merged_conv_weight,
            conv_state,
            self.a_log,
            self.dt_bias,
            self.norm_weight,
            recurrent_state,
            query_start_loc,
            state_indices,
            conv_num_accepted,
            record_rows,
            pending,
            records.correction,
            records.key_gate,
            records.decay_cache,
            records.normalized_key_cache,
            comm_ctx=self.comm_ctx,
            lower_bound=float(layer.kda_lower_bound),
            norm_eps=float(getattr(layer.o_norm, "eps", 1e-6)),
            out=direct_out,
        )
        if direct_out is not None:
            return None
        sliced = out[:local_num_tokens] if capacity > local_num_tokens else out
        if output_buffer is None:
            return sliced
        output_buffer.copy_(sliced)
        return None
