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


def _to_nd(weight: torch.Tensor) -> torch.Tensor:
    """Convert NZ NPU weights back to physical row-major ND without discarding FP8 bits."""
    if weight.device.type != "npu":
        return weight
    try:
        import torch_npu
    except ImportError:
        return weight
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    fmt_cast = getattr(torch_npu, "npu_format_cast", None)
    if not callable(get_fmt) or not callable(fmt_cast):
        return weight
    # ACL_FORMAT_ND (2) and NCHW (0) are already physical row-major.
    if int(get_fmt(weight)) in (0, 2):
        return weight
    opts: dict[str, Any] = {"customize_dtype": torch.float8_e4m3fn} if weight.element_size() == 1 else {}
    return fmt_cast(weight, 2, **opts)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Extract row-major uint8 MXFP8 weight [N, K], raw scale [N, K//32], and optional shared packed scale.

    Handles NZ-formatted weights, transposed [K, N] layouts, and pre-packed (K//64, N, 2) scales.
    """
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
    w = _to_nd(weight)
    if tuple(w.shape) == (expected_k, expected_n):
        w = w.t()
    if tuple(w.shape) != (expected_n, expected_k):
        return None
    packed_scale: torch.Tensor | None = None
    if tuple(scale.shape) == (expected_k // 64, expected_n, 2):
        # Layer already owns the exact hardware RowMajorMxScaleB layout; share it with fallback.
        packed_scale = scale.contiguous().view(torch.uint8)
        raw_scale = packed_scale.transpose(0, 1).reshape(expected_n, expected_k // 32).contiguous()
    elif tuple(scale.shape) == (expected_n, expected_k // 32):
        raw_scale = scale.view(torch.uint8).contiguous()
    elif tuple(scale.shape) == (expected_n, expected_k // 64, 2):
        raw_scale = scale.view(torch.uint8).reshape(expected_n, expected_k // 32).contiguous()
    else:
        return None
    return w.contiguous().view(torch.uint8), raw_scale, packed_scale


def _extract_bf16_linear_weight(linear: Any, expected_n: int, expected_k: int) -> torch.Tensor | None:
    """Extract contiguous BF16 [N, K] weight from f_b_proj / g_b_proj (handling NZ and transposed ND)."""
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        return None
    w = _to_nd(weight)
    if tuple(w.shape) == (expected_k, expected_n):
        w = w.t()
    if tuple(w.shape) != (expected_n, expected_k):
        return None
    return w.contiguous()


def _pack_projection(pack_fn: Any, linear: Any, expected_n: int, expected_k: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    extracted = _extract_mxfp8_weight_and_scale(linear, expected_n, expected_k)
    if extracted is None:
        return None
    w_u8, raw_s_u8, packed_s_u8 = extracted
    w_nz, s_packed = pack_fn(w_u8, raw_s_u8)
    return w_nz, (packed_s_u8 if packed_s_u8 is not None else s_packed)


def _resolve_verify_metadata(attn_metadata: Any) -> tuple[Any, bool]:
    """Return (verify_meta, is_kda_verify_obj) supporting both GLM-CSA kda_verify and GDNAttentionMetadata."""
    kda_verify = getattr(attn_metadata, "kda_verify", None)
    if kda_verify is not None:
        return kda_verify, True
    if hasattr(attn_metadata, "cache_indices") and hasattr(attn_metadata, "query_start_loc"):
        return attn_metadata, True
    return attn_metadata, False


def initialize_prepared(model: torch.nn.Module) -> Any | None:
    """Initialize shared TP8 SHMEM workspace, warm up kernels, and bind all eligible KDA layers.

    Must be invoked after weight loading / quant postprocessing (and N26 init, if enabled) and
    before any ACLGraph capture.
    """
    layers = [m for m in model.modules() if getattr(m, "_use_kda_ag_verify_oproj", False)]
    if not layers:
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

    layer0 = layers[0]
    proj_tp = getattr(layer0, "projection_tp", None)
    if proj_tp is None or proj_tp.group is None or proj_tp.size != _EXPECTED_WORLD_SIZE:
        return None
    group = proj_tp.group
    rank = int(group.rank_in_group)
    device_id = int(torch.npu.current_device()) if hasattr(torch, "npu") and torch.npu.is_available() else 0

    try:
        import glm_kda_shmem as shm

        if callable(getattr(shm, "init", None)):
            shm.init(rank, lambda uid: group.broadcast_object(uid, src=0))
    except ImportError:
        pass

    comm_ctx_cls = getattr(mega_op, "comm_context_cls", None)
    if comm_ctx_cls is None:
        return None
    ctx = _get_or_create_comm_ctx(comm_ctx_cls, rank, proj_tp.size, device_id)

    runner_fn = getattr(mega_op, "get_runner", None)
    if callable(runner_fn):
        runner = runner_fn()
        for layout in {bool(getattr(m, "_conv_state_dim_first", False)) for m in layers}:
            runner.warmup(ctx, channel_first=layout)

    bound = 0
    for m in layers:
        if getattr(m, "projection_tp", None) is None or m.projection_tp.group is not group:
            raise RuntimeError("MegaKDA requires a common QKV TP8 group across all eligible layers")
        binding = KdaAgVerifyOprojBinding.prepare(m, comm_ctx=ctx, warmup=False)
        if binding is not None:
            m._kda_ag_verify_oproj = binding
            bound += 1

    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    if callable(getattr(group, "barrier", None)):
        group.barrier()
    logger.info("MEGAKDA_READY rank=%d layers=%d/%d FP32-replay CEIL", rank, bound, len(layers))
    return ctx


def shutdown_prepared(comm_ctx: Any | None) -> None:
    """Release shared MegaKDA SHMEM workspace cleanly before tearing down N26/process groups."""
    if comm_ctx is None:
        return
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    if callable(getattr(comm_ctx, "free", None)):
        comm_ctx.free()
    with _COMM_CTX_LOCK:
        stale_keys = [k for k, v in _SHARED_COMM_CTX.items() if v is comm_ctx]
        for k in stale_keys:
            _SHARED_COMM_CTX.pop(k, None)
    try:
        import glm_kda_shmem as shm

        if callable(getattr(shm, "close", None)):
            shm.close()
    except ImportError:
        pass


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
        norm_eps: float,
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
        self.norm_eps = float(norm_eps)
        self.channel_first = channel_first
        device = w_fb.device
        # Pre-allocated static fallback buffers for eager RecoverSSM steps (pending == 0).
        self._eager_record_rows = torch.arange(_MAX_BATCH, dtype=torch.int32, device=device)
        self._eager_pending = torch.zeros(_MAX_BATCH, dtype=torch.int32, device=device)

    @classmethod
    def prepare(
        cls,
        layer: Glm5NextLinearAttention,
        *,
        comm_ctx: Any | None = None,
        warmup: bool = True,
    ) -> KdaAgVerifyOprojBinding | None:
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

        pack_fn = getattr(mega_op, "pack_mxfp8_weight_nz", None)
        comm_ctx_cls = getattr(mega_op, "comm_context_cls", None)
        if pack_fn is None or comm_ctx_cls is None:
            logger.warning_once(
                "flashinfer.glm.glm_kda_ag_verify_oproj missing pack_mxfp8_weight_nz or comm_context_cls; "
                "falling back to standard KDA path."
            )
            return None

        in_packed = _pack_projection(pack_fn, layer.in_proj_qkvbfg_a, _EXPECTED_IN_PROJ_N, _EXPECTED_HIDDEN)
        o_packed = _pack_projection(pack_fn, layer.o_proj, _EXPECTED_HIDDEN, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM)
        w_fb = _extract_bf16_linear_weight(layer.f_b_proj, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM, _EXPECTED_HEAD_DIM)
        w_gb = _extract_bf16_linear_weight(layer.g_b_proj, _EXPECTED_HEADS * _EXPECTED_HEAD_DIM, _EXPECTED_HEAD_DIM)
        if in_packed is None or o_packed is None or w_fb is None or w_gb is None:
            logger.warning_once(
                "enable_kda_ag_verify_oproj requires MXFP8 in_proj/o_proj [4876,7168]/[7168,12288] "
                "and BF16 f_b_proj/g_b_proj [12288,128]; falling back to standard KDA path."
            )
            return None

        records = getattr(layer, "recoverssm_records", None)
        if records is None or any(
            getattr(records, attr, None) is None or getattr(records, attr).dtype != torch.float32
            for attr in ("correction", "decay_cache", "normalized_key_cache")
        ):
            logger.warning_once(
                "enable_kda_ag_verify_oproj requires FP32 correction/decay_cache/normalized_key_cache; "
                "falling back to standard KDA path."
            )
            return None

        w_in_nz, s_in = in_packed
        w_o_nz, s_o = o_packed
        device = w_fb.device
        device_id = device.index if device.index is not None else 0
        rank = int(projection_tp.group.rank_in_group)
        try:
            if comm_ctx is None:
                comm_ctx = _get_or_create_comm_ctx(comm_ctx_cls, rank, projection_tp.size, device_id)
            if warmup:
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
        norm_weight = layer.o_norm.weight.to(torch.float32).contiguous()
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
            norm_eps=float(getattr(layer.o_norm, "eps", 1e-6)),
            channel_first=bool(getattr(layer, "_conv_state_dim_first", False)),
        )

    @staticmethod
    def _effective_capacity(layer: Any, hidden_states: torch.Tensor) -> int:
        proj_tp = getattr(layer, "projection_tp", None)
        input_cap_fn = getattr(proj_tp, "input_capacity", None)
        if callable(input_cap_fn):
            return int(input_cap_fn(hidden_states.size(0)))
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
        # Only capture uniform speculative steps to guarantee every DP rank enters the same collective path.
        if not bool(getattr(_EXTRA_CTX, "capturing", False)):
            return False
        if attn_metadata is None or hidden_states.ndim != 2:
            return False
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[1] != _EXPECTED_HIDDEN:
            return False
        if not hidden_states.is_contiguous():
            return False
        capacity = self._effective_capacity(layer, hidden_states)
        if not (1 <= capacity <= _MAX_CAPACITY):
            return False

        md, is_kda_verify = _resolve_verify_metadata(attn_metadata)
        if is_kda_verify:
            if getattr(md, "pending", None) is None or getattr(md, "record_rows", None) is None:
                return False
            spec_pages = getattr(md, "cache_indices", None)
            spec_starts = getattr(md, "query_start_loc", None)
            accepted = getattr(md, "num_accepted_tokens", None)
            if spec_pages is None or spec_starts is None or accepted is None:
                return False
            num_spec_decodes = int(spec_pages.numel())
            if not (1 <= num_spec_decodes <= _MAX_BATCH):
                return False
            if spec_starts.numel() != num_spec_decodes + 1 or accepted.numel() != num_spec_decodes:
                return False
            if spec_starts.dtype != torch.int32 or spec_pages.dtype != torch.int32 or accepted.dtype != torch.int32:
                return False
        else:
            # Upstream GDNAttentionMetadata: pure speculative-decode verify step only.
            num_spec_decodes = int(getattr(md, "num_spec_decodes", 0) or 0)
            num_prefills = int(getattr(md, "num_prefills", 0) or 0)
            num_decodes = int(getattr(md, "num_decodes", 0) or 0)
            if num_spec_decodes <= 0 or num_prefills > 0 or num_decodes > 0:
                return False
            non_spec_token_indx = getattr(md, "non_spec_token_indx", None)
            if non_spec_token_indx is not None and non_spec_token_indx.numel() > 0:
                return False
            if not (1 <= num_spec_decodes <= _MAX_BATCH):
                return False
            spec_starts = getattr(md, "spec_query_start_loc", None)
            spec_pages = getattr(md, "spec_state_indices_tensor", None)
            spec_meta = getattr(md, "spec_decode_metadata", None)
            conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
            accepted = (
                getattr(conv_meta, "num_accepted_tokens", None)
                if conv_meta is not None
                else getattr(md, "num_accepted_tokens", None)
            )
            if spec_starts is None or spec_pages is None or accepted is None:
                return False
            if spec_starts.dtype != torch.int32 or spec_pages.dtype != torch.int32 or accepted.dtype != torch.int32:
                return False
            if spec_pages.ndim < 1 or spec_pages.shape[0] < num_spec_decodes:
                return False
            record_rows = getattr(md, "record_rows", None)
            pending = getattr(md, "pending", None)
            if (record_rows is None) != (pending is None):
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
        if records.decay_cache.dtype != torch.float32 or records.normalized_key_cache.dtype != torch.float32:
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
        capacity = self._effective_capacity(layer, hidden_states)
        padded_hidden = (
            F.pad(hidden_states, (0, 0, 0, capacity - local_num_tokens))
            if capacity > local_num_tokens
            else hidden_states
        )

        md, is_kda_verify = _resolve_verify_metadata(attn_metadata)
        if is_kda_verify:
            state_indices = md.cache_indices
            num_spec_decodes = int(state_indices.numel())
            query_start_loc = md.query_start_loc
            conv_num_accepted = md.num_accepted_tokens
            record_rows = md.record_rows[:num_spec_decodes]
            pending = md.pending
        else:
            num_spec_decodes = int(md.num_spec_decodes)
            query_start_loc = md.spec_query_start_loc[: num_spec_decodes + 1].contiguous()
            spec_pages = md.spec_state_indices_tensor
            state_indices = spec_pages[:num_spec_decodes, 0] if spec_pages.ndim == 2 else spec_pages[:num_spec_decodes]
            spec_meta = getattr(md, "spec_decode_metadata", None)
            conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
            raw_acc = (
                conv_meta.num_accepted_tokens
                if conv_meta is not None and getattr(conv_meta, "num_accepted_tokens", None) is not None
                else md.num_accepted_tokens
            )
            conv_num_accepted = raw_acc[:num_spec_decodes].contiguous()
            record_rows = getattr(md, "record_rows", None)
            pending = getattr(md, "pending", None)
            if record_rows is None:
                record_rows = self._eager_record_rows[:num_spec_decodes]
                pending = self._eager_pending[:num_spec_decodes]
            else:
                record_rows = record_rows[:num_spec_decodes]

        logger.info_once("MEGAKDA_CAPTURE rows=%d batch=%d", padded_hidden.shape[0], num_spec_decodes)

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
            norm_eps=self.norm_eps,
            out=direct_out,
        )
        if direct_out is not None:
            return None
        sliced = out[:local_num_tokens] if capacity > local_num_tokens else out
        if output_buffer is None:
            return sliced
        output_buffer.copy_(sliced)
        return None
