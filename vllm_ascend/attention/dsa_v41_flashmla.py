# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Own the complete native FlashMLA attention forward for Ascend 950."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.triton_utils import triton
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.dsa_v1 import oproj_tp_enable
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41Impl,
    dsv4_dsa_overlap_stream,
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_config import get_npu_cube_core_num
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.deepseek_v41 import flashinfer_mla_3op
from vllm_ascend.models.deepseek_v41.cache_config import uses_a5_packed_cache
from vllm_ascend.models.deepseek_v41.flashmla_kv.decode_metadata import (
    allocate_swa_rows,
    build_swa_rows,
    map_long_rows,
)
from vllm_ascend.models.deepseek_v41.input_projections import (
    MX_GROUP_SIZE,
    load_deepgemm,
)
from vllm_ascend.models.deepseek_v41.mixed_quant_attention import _resolve_window_indices
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
from vllm_ascend.ops.triton.dsv41_flashmla_prefill import (
    PrefillRequestRange,
    build_prefill_plan,
    combine_prefill_indices,
)
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    is_pd_decode_recompute_scheduler_enabled,
    npu_stream_switch,
)
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

_WO_GROUPS = 8
_WO_GROUP_IN = 4096
_WO_GROUP_OUT = 1024
_WO_HIDDEN = 5120
_WO_MID = _WO_GROUPS * _WO_GROUP_OUT
_DEFAULT_DEEPGEMM_FUSED_WO_CUBE_COUNTS = (32, 36)
_FLASHINFER_EPILOGUE_EAGER_MAX_TOKENS = 512


def _supports_deepgemm_fused_wo() -> bool:
    """Return True when the installed DeepGEMM fused Wo kernel supports this NPU."""
    cube_cores = get_npu_cube_core_num()
    return cube_cores is None or cube_cores in _DEFAULT_DEEPGEMM_FUSED_WO_CUBE_COUNTS


def _uses_flashinfer_epilogue_wo(vllm_config) -> bool:
    """Use ``mla_epilogue_950`` for graphed or small-batch decode; keep native Wo for eager large-chunk prefill."""
    cg_mode = vllm_config.compilation_config.cudagraph_mode
    if cg_mode is not None and cg_mode != CUDAGraphMode.NONE:
        return True
    return vllm_config.scheduler_config.max_num_batched_tokens <= _FLASHINFER_EPILOGUE_EAGER_MAX_TOKENS


def prepare_wo_weight(layer, block_size: int) -> None:
    """Keep the checkpoint's FP8 storage and install its packed DeepGEMM scale."""
    weight, scale = layer.weight.detach(), layer.weight_scale.detach()
    if scale.dtype == torch.int16:
        if getattr(layer, "_use_flashinfer_3op", False) and not hasattr(layer, "_fi3op_wo_scale"):
            flashinfer_mla_3op.prepare_wo_scale(layer, scale.contiguous().view(torch.uint8), weight.shape[-1])
        return
    is_wo_a = layer.prefix.endswith(".wo_a")
    rows, cols = (_WO_MID, _WO_GROUP_IN) if is_wo_a else (_WO_HIDDEN, _WO_MID)
    if (
        weight.shape != (rows, cols)
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or block_size <= 0
        or block_size % MX_GROUP_SIZE
        or layer.bias is not None
    ):
        raise ValueError(f"Unsupported FlashMLA fused Wo checkpoint layout for {layer.prefix}")
    block_scale_shape = (rows // block_size, cols // block_size)
    row_scale_shape = (rows, cols // MX_GROUP_SIZE)
    if scale.shape != block_scale_shape and (block_size != MX_GROUP_SIZE or scale.shape != row_scale_shape):
        raise ValueError(f"Unsupported FlashMLA fused Wo checkpoint scale shape for {layer.prefix}")
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    elif scale.dtype == torch.float32:
        scale = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    elif scale.dtype != torch.uint8:
        raise ValueError(f"Unsupported FlashMLA fused Wo scale dtype for {layer.prefix}: {scale.dtype}")

    if scale.shape == block_scale_shape:
        scale = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size // MX_GROUP_SIZE, dim=1)
    if getattr(layer, "_use_flashinfer_3op", False):
        flashinfer_mla_3op.prepare_wo_scale(layer, scale, cols)
    if is_wo_a:
        weight = weight.view(_WO_GROUPS, _WO_GROUP_OUT, _WO_GROUP_IN)
        scale = scale.reshape(_WO_GROUPS, _WO_GROUP_OUT, cols // MX_GROUP_SIZE)
    scale = scale.contiguous().view(torch.int16).transpose(-1, -2).contiguous().transpose(-1, -2)
    layer.weight.data = weight
    layer.weight_scale.data = scale


class _FlashMLAWoLinearMethod(AscendLinearMethod):
    """Prepare the checkpoint layout for FlashMLA's fused Wo projection."""

    def __init__(self, scheme: AscendW8A8MXFP8DSDynamicLinearMethod) -> None:
        super().__init__(scheme)
        self.block_size = scheme.group_size if scheme.quant_method == ASCEND_QUANTIZATION_METHOD else scheme.block_size

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prepare_wo_weight(layer, self.block_size)


def project_wo_from_fp8(projector, values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.int16:
        scale = scale.contiguous().view(torch.uint8).unflatten(-1, (-1, 2))
    wo_a = projector.wo_a
    projected = torch_npu.npu_transpose_quant_batchmatmul(
        values,
        wo_a.weight,
        dtype=torch.bfloat16,
        bias=None,
        group_sizes=(0, 0, MX_GROUP_SIZE),
        x1_scale=scale.view(torch.float8_e8m0fnu),
        x2_scale=wo_a.weight_scale.view(torch.float8_e8m0fnu),
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
    )
    return projector.wo_b(projected.flatten(1))


def project_wo(projector, values: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
    project = load_deepgemm().experimental.v41f_wv_o_proj
    wa = (projector.wo_a.weight, projector.wo_a.weight_scale)
    wb = (projector.wo_b.weight, projector.wo_b.weight_scale)
    project((values, scale), wa, wb, out)


def _supports_deepgemm_fp8_wo() -> bool:
    try:
        dg = load_deepgemm()
    except Exception:
        return False
    return hasattr(dg, "fp8_einsum") and hasattr(dg, "fp8_fp4_gemm_nt")


def project_wo_deepgemm_fp8(projector, values: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
    dg = load_deepgemm()
    t, g = values.shape[0], values.shape[1]
    if scale.dtype == torch.int16:
        a_sf = scale
    else:
        a_sf = scale.view(torch.uint8).reshape(t, g, -1).view(torch.int16).permute(1, 2, 0).contiguous().permute(2, 0, 1)
    mid_fp8 = torch.empty((t, g, _WO_GROUP_OUT), dtype=torch.float8_e4m3fn, device=values.device)
    mid_sf = torch.empty((_WO_MID // 64, t), dtype=torch.int16, device=values.device).T
    dg.fp8_einsum(
        "bhr,hdr->bhd",
        (values, a_sf),
        (projector.wo_a.weight, projector.wo_a.weight_scale),
        (mid_fp8, mid_sf),
        recipe=(1, 1, MX_GROUP_SIZE),
    )
    dg.fp8_fp4_gemm_nt(
        (mid_fp8.view(t, _WO_MID), mid_sf),
        (projector.wo_b.weight, projector.wo_b.weight_scale),
        out,
        recipe=(1, 1, MX_GROUP_SIZE),
    )


class FlashMLAPrefillWorkspace(NamedTuple):
    kv_rows: int
    query_rows: int
    index_width: int

    def reserve(self, head_dim):
        current_workspace_manager().get_simultaneous(
            ((self.query_rows, self.index_width), torch.int32),
            ((self.kv_rows, head_dim), torch.bfloat16),
        )


def _prefill_workspace_config(vllm_config, config):
    max_len = vllm_config.model_config.max_model_len
    max_queries = vllm_config.scheduler_config.max_num_batched_tokens
    window = config.sliding_window
    ratio = min((r for r in config.compress_ratios[: config.num_hidden_layers] if r > 0), default=0)
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    if factor is None:
        factor = 5 if max_len <= 256 * 1024 else 2
    budget = factor * max_len
    longest = min(max_len, max_queries + window - 1) + (max_len // ratio if ratio else 0)
    if budget < longest:
        raise ValueError(
            f"FlashMLA Prefill workspace has {budget} KV rows but one request can need {longest}. "
            "Increase sparse_mla_prefill_workspace_factor."
        )
    width = window + (config.index_topk if ratio else 0)
    return FlashMLAPrefillWorkspace(budget, max_queries, triton.cdiv(width, 64) * 64)


def validate_flashmla_config(vllm_config, config):
    parallel = vllm_config.parallel_config
    if (
        not uses_a5_packed_cache()
        or vllm_config.cache_config.block_size != 128
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_sequence_parallel_moe
        or get_ascend_config().finegrained_tp_config.oproj_tensor_parallel_size > 1
        or (config.num_attention_heads, config.head_dim, config.qk_rope_head_dim) != (64, 512, 64)
    ):
        raise ValueError("DeepSeek V4.1 FlashMLA requires Ascend 950, block size 128, and TP=PP=PCP=DCP=1 without SP")
    if flashinfer_mla_3op.should_use_flashinfer_mla_3op():
        # FlashInfer reads both KV planes directly through their block tables.
        return None
    return _prefill_workspace_config(vllm_config, config)


def _prefill_groups(request_ranges: list[PrefillRequestRange], kv_row_budget: int):
    groups = []
    start, rows = 0, 0
    for i, request in enumerate(request_ranges):
        required = request.swa_end - request.swa_start + request.compressed_rows
        if required > kv_row_budget:
            raise ValueError(f"FlashMLA Prefill request needs {required} KV rows, workspace holds {kv_row_budget}")
        if rows + required > kv_row_budget:
            groups.append((request_ranges[start:i], rows))
            start, rows = i, 0
        rows += required
    if rows:
        groups.append((request_ranges[start:], rows))
    return groups


class AscendDSAV41FlashMLAImpl(AscendDSAV41Impl):
    """Use pre-RoPE query rows and return MXFP8 attention outputs to WoA."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not flashinfer_mla_3op.should_use_flashinfer_mla_3op():
            from vllm_ascend.third_party import flashmla

            if not flashmla.is_flashmla_available():
                raise RuntimeError(flashmla.UNAVAILABLE_REASON or "Ascend FlashMLA is required for Prefill and DSpark")
            self.flashmla = flashmla
        # Check the writer dependencies during model setup, before KV is allocated.
        from vllm_ascend.models.deepseek_v41.flashmla_kv import cache

        self.kv_ops = cache
        self.supports_fused_q_norm = get_current_hardware_profile().supports(
            HardwareCapability.DYNAMIC_MX_QUANT_FUSION
        ) and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")

    @staticmethod
    def _pure_decode(swa):
        return swa.num_prefills == 0 and swa.num_decodes >= (swa.num_actual_reqs or swa.num_reqs)

    def _can_use_flashinfer_3op(self, attn, swa, dtype) -> bool:
        if getattr(swa, "is_runtime_idle_dp", False):
            return False
        projector = attn.dsa_attn.dsa_attn.impl
        if not getattr(projector, "_use_flashinfer_3op", False):
            return False
        if dtype != torch.bfloat16:
            raise RuntimeError("28-core FlashInfer MLA requires BF16 hidden states")
        for field in ("wqa", "wqb", "wkv", "sa", "sb", "skv", "gamma_qr", "gamma_kv", "sinks"):
            if getattr(attn, f"_fi3op_{field}", None) is None:
                raise RuntimeError(f"28-core FlashInfer MLA QKV weight or scale not prepared: {field}")
        if getattr(projector, "_use_flashinfer_epilogue_wo", False):
            for name in ("wo_a", "wo_b"):
                if getattr(getattr(projector, name), "_fi3op_wo_scale", None) is None:
                    raise RuntimeError(f"28-core FlashInfer MLA {name} scale was not prepared")
        return True

    def _fused_qkv(self, attn, hidden_states, cos, sin, local_metadata, *, packed_input=None):
        from vllm_ascend.models.deepseek_v41.input_projections import project_decode_qkv

        if hidden_states.shape[0] > 0 and self._can_use_flashinfer_3op(attn, local_metadata.swa, hidden_states.dtype):
            return flashinfer_mla_3op.project_qkv(
                self, attn, hidden_states, cos, sin, local_metadata.swa, packed_input=packed_input
            )
        if (
            hidden_states.shape[0] > 0
            and hidden_states.dtype == torch.bfloat16
            and hasattr(attn, "packed_qkv_weight")
            and self._pure_decode(local_metadata.swa)
        ):
            return project_decode_qkv(
                self, attn, hidden_states, local_metadata.swa, local_metadata.positions, packed_input=packed_input
            )
        return None

    def _project_prefill_qkv(self, attn, hidden_states, local_metadata):
        from vllm_ascend.models.deepseek_v41.input_projections import project_qkv

        if (
            local_metadata.swa.num_prefills > 0
            and hidden_states.shape[0] > 0
            and hidden_states.dtype == torch.bfloat16
            and getattr(attn, "flashmla_prefill_qkv", False)
        ):
            return project_qkv(
                hidden_states,
                attn.packed_qkv_weight,
                attn.packed_qkv_scale,
                prefill_quantize=attn.dsa_attn.dsa_attn.impl.cv_wq_a.quantize,
            )
        return None

    def _use_fused_long_writer(self, local_metadata):
        return self._pure_decode(local_metadata.swa) and not getattr(local_metadata.swa, "is_runtime_idle_dp", False)

    def _store_normalized_long_kv(self, attn, metadata, latent, positions):
        return self.kv_ops.fused_norm_rope_write(
            attn.long_kv_cache.kv_cache,
            metadata.flat_slot_mapping[: latent.shape[0]],
            latent,
            attn.compressor.norm,
            positions,
            attn.rotary_emb.flashmla_rope_table,
            return_norm=True,
        )

    def _write_decode_swa(self, attn, metadata, latent, positions):
        if not getattr(metadata, "is_runtime_idle_dp", False):
            if getattr(attn, "is_native_flashmla_draft", False):
                # The non-causal draft publishes its write coordinates through
                # `_build_flashmla_decode_rows` (swa cache, no prefill rows, device
                # ops available), refreshed in place on every build, so the captured
                # writer can reuse them. Falling back to the per-step tensors here
                # would resurrect the stale-pointer bug this path fixes, so demand
                # the decode rows instead of guessing.
                rows = metadata.flashmla_decode_rows
                slots = metadata.flashmla_write_slots
                if rows is None or slots is None:
                    raise RuntimeError(
                        "native FlashMLA draft must publish flashmla_decode_rows and "
                        "flashmla_write_slots; check the draft metadata builder preconditions"
                    )
                positions = rows[1]
            else:
                slots = metadata.flashmla_write_slots
                if slots is None:
                    slots = metadata.flat_slot_mapping
            self.kv_ops.fused_norm_rope_write(
                attn.dsa_attn.swa_cache_layer.kv_cache,
                slots[: latent.shape[0]],
                latent,
                attn.kv_norm,
                positions[: latent.shape[0]],
                attn.rotary_emb.flashmla_rope_table,
            )

    @staticmethod
    def _prefill_swa_slots(attn, metadata, latent):
        if metadata.num_decodes or metadata.global_metadata is not None or getattr(attn.kv_norm, "bias_loaded", False):
            return None
        if metadata.positions is None or metadata.flat_slot_mapping is None:
            return None
        return metadata.flat_slot_mapping[: latent.shape[0]]

    def _write_prefill_swa(self, attn, metadata, latent, slots):
        if getattr(metadata, "is_runtime_idle_dp", False):
            return
        self.kv_ops.fused_norm_rope_write(
            attn.dsa_attn.swa_cache_layer.kv_cache,
            slots,
            latent,
            attn.kv_norm,
            metadata.positions[: latent.shape[0]],
            attn.rotary_emb.flashmla_rope_table,
        )

    def _can_project_c2(self, compressor, hidden_states):
        return (
            compressor.c2_projection_weight is not None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] > 0
        )

    @staticmethod
    def configure_output_projection(projector, vllm_config):
        if (
            not projector.support_fp8_attention
            or getattr(projector.wo_a, "weight_scale", None) is None
            or projector.n_local_groups != 8
        ):
            raise ValueError("DeepSeek V4.1 FlashMLA requires the eight-group MXFP8 WoA projection")
        projector._use_flashinfer_3op = flashinfer_mla_3op.should_use_flashinfer_mla_3op()
        projector._use_flashinfer_epilogue_wo = projector._use_flashinfer_3op and _uses_flashinfer_epilogue_wo(
            vllm_config
        )
        projector._use_deepgemm_fp8_wo = (
            projector._use_flashinfer_3op
            and not projector._use_flashinfer_epilogue_wo
            and not oproj_tp_enable()
            and _supports_deepgemm_fp8_wo()
        )
        if (
            projector._use_flashinfer_epilogue_wo
            or projector._use_deepgemm_fp8_wo
            or (
                not projector._use_flashinfer_3op
                and is_pd_decode_recompute_scheduler_enabled(vllm_config)
                and _supports_deepgemm_fused_wo()
            )
        ):
            for layer in (projector.wo_a, projector.wo_b):
                method = layer.quant_method
                if not isinstance(method, AscendLinearMethod) or not isinstance(
                    method.quant_method, AscendW8A8MXFP8DSDynamicLinearMethod
                ):
                    raise ValueError("FlashMLA fused Wo requires a DeepSeek MXFP8 linear method")
                layer.quant_method = _FlashMLAWoLinearMethod(method.quant_method)
                layer._flashmla_fused_wo = True
                layer._use_flashinfer_3op = projector._use_flashinfer_epilogue_wo

    @classmethod
    def _normalize_kv(cls, attn, projected_kv, cos, sin):
        kv = attn.kv_norm(projected_kv).view(-1, 1, attn.head_dim)
        cls._apply_rotary(attn, kv, cos, sin)
        return kv.squeeze(1)

    def _update_caches(self, attn, hidden_states, metadata):
        if hidden_states.shape[0] == 0:
            return
        cos, sin = metadata.rope(attn.rotary_emb.layername, hidden_states.shape[0])
        kv = self._project_kv(attn, hidden_states, cos, sin)
        self._write_swa_cache(attn, metadata.swa, kv)
        if self.role.is_kv_source:
            self._compress_and_write_caches(attn, hidden_states, cos, sin, metadata, metadata)

    def _preprocess(
        self,
        attn,
        hidden_states,
        local_metadata,
        global_metadata,
        *,
        start_swa_cache_write: Callable[[torch.Tensor], Callable[[], None]] | None = None,
        packed_input=None,
    ):
        """Prepare FlashMLA queries and write their packed KV caches."""
        if start_swa_cache_write is not None:
            return super()._preprocess(
                attn, hidden_states, local_metadata, global_metadata, start_swa_cache_write=start_swa_cache_write
            )
        hidden_states = hidden_states[: local_metadata.swa.num_actual_tokens]
        cos, sin = (
            local_metadata.rope(attn.rotary_emb.layername, hidden_states.shape[0])
            if hidden_states.shape[0]
            else (None, None)
        )
        fused_qkv = (
            self._fused_qkv(attn, hidden_states, cos, sin, local_metadata)
            if packed_input is None
            else self._fused_qkv(attn, hidden_states, cos, sin, local_metadata, packed_input=packed_input)
        )
        prefill_qkv = (
            self._project_prefill_qkv(attn, hidden_states, local_metadata)
            if fused_qkv is None and hidden_states.shape[0]
            else None
        )
        if fused_qkv is not None:
            q, qr = fused_qkv
        elif hidden_states.shape[0] and self.multistream_dsv4_dsa_overlap:
            if prefill_qkv is None:
                q, qr, finish_swa_cache_write = self._multistream_qkv(attn, hidden_states, cos, sin, local_metadata.swa)
                if finish_swa_cache_write is not None:
                    finish_swa_cache_write()
            else:
                q, qr = self._multistream_projected_qkv(attn, cos, sin, local_metadata.swa, prefill_qkv)
        else:
            if hidden_states.shape[0]:
                q_a = attn.wq_a(hidden_states) if prefill_qkv is None else prefill_qkv[0]
                qr = attn.q_norm(q_a)
                if self.role.is_index_source and attn.indexer.fused_prologue_qw is not None:
                    projection = attn.dsa_attn.dsa_attn.impl.cv_wq_b
                    qr = projection.quantize(qr)
                    q = projection.matmul(*qr, bias=attn.wq_b.bias).unflatten(-1, (-1, attn.head_dim))
                else:
                    q = attn.wq_b(qr).unflatten(-1, (-1, attn.head_dim))
                swa = local_metadata.swa
                slots = None if prefill_qkv is None else self._prefill_swa_slots(attn, swa, prefill_qkv[1])
                if prefill_qkv is not None and slots is not None:
                    self._write_prefill_swa(attn, swa, prefill_qkv[1], slots)
                else:
                    kv = (
                        self._project_kv(attn, hidden_states, cos, sin)
                        if prefill_qkv is None
                        else self._normalize_kv(attn, prefill_qkv[1], cos, sin)
                    )
                    self._write_swa_cache(attn, swa, kv)
            else:
                q = qr = None
        prepared_indexer = None
        if q is not None:
            prepared_indexer = self._prepare_indexer_inputs(attn, hidden_states, qr, cos, sin)
        self._prepare_compressed_cache(attn, hidden_states, cos, sin, local_metadata, global_metadata, prepared_indexer)
        return q.to(hidden_states.dtype) if q is not None else None, prepared_indexer

    def _multistream_projected_qkv(self, attn, cos, sin, swa_metadata, projected):
        wq_b = attn.dsa_attn.dsa_attn.impl.cv_wq_b
        q_a, kv = projected
        fused_indexer = self.role.is_index_source and attn.indexer.fused_prologue_qw is not None
        q_b_input = None
        if swa_metadata.num_decodes == 0:
            q_b_input = self._fuse_prefill_q_norm(attn, wq_b, q_a, fused_indexer)
        if q_b_input is None:
            qr = attn.q_norm(q_a)
            q_b_input = wq_b.quantize(qr)
        else:
            qr = None

        write_cache_on_main = self._write_swa_cache_on_main_stream(attn, swa_metadata)
        slots = self._prefill_swa_slots(attn, swa_metadata, kv)
        indexer_input = q_b_input if fused_indexer else qr

        # A fused main-stream write needs no auxiliary work or stream join.
        if write_cache_on_main and slots is not None:
            q = wq_b.matmul(*q_b_input, bias=attn.wq_b.bias).unflatten(-1, (-1, attn.head_dim))
            self._write_prefill_swa(attn, swa_metadata, kv, slots)
            return q, indexer_input

        main_stream = torch.npu.current_stream()
        aux_stream = dsv4_dsa_overlap_stream()
        projected_ready = main_stream.record_event()
        with npu_stream_switch(aux_stream):
            aux_stream.wait_event(projected_ready)
            if slots is None:
                kv = self._normalize_kv(attn, kv, cos, sin)
                if not write_cache_on_main:
                    self._write_swa_cache(attn, swa_metadata, kv)
            else:
                self._write_prefill_swa(attn, swa_metadata, kv, slots)

        q = wq_b.matmul(*q_b_input, bias=attn.wq_b.bias).unflatten(-1, (-1, attn.head_dim))
        main_stream.wait_stream(aux_stream)
        if write_cache_on_main:
            self._write_swa_cache(attn, swa_metadata, kv)
        return q, indexer_input

    def _fuse_prefill_q_norm(self, attn, wq_b, q_a, fused_indexer):
        if not self.supports_fused_q_norm or (self.role.is_index_source and not fused_indexer):
            return None
        norm = attn.q_norm
        if norm.weight.dtype != q_a.dtype or getattr(norm, "bias_loaded", False):
            return None
        quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
            q_a,
            norm.weight,
            epsilon=norm.variance_epsilon,
            scale_alg=wq_b._mxfp8_quant_method.dynamic_mx_quant_scale_alg,
            dst_type=torch.float8_e4m3fn,
        )
        return quantized, scale

    def _compress_and_write_caches(
        self, attn, hidden_states, cos, sin, local_metadata, global_metadata, *, prepared_indexer=None
    ):
        if not hidden_states.shape[0]:
            return
        compressor = attn.compressor
        compressor_metadata = local_metadata.compressor
        ratio = self.role.compress_ratio
        fused_writer = self._use_fused_long_writer(local_metadata)
        fused_positions = None
        if ratio == 1:
            self._quantize_indexer_query(attn, prepared_indexer, local_metadata)
            latent = compressor.wkv(hidden_states) if fused_writer else compressor(hidden_states)
            if fused_writer:
                fused_positions = local_metadata.positions
            # C1 source positions are the current token positions. Reuse the
            # query RoPE selected by the SWA metadata builder instead of
            # indexing the global table a second time.
            source_cos = cos
            source_sin = sin
        else:
            state_metadata = compressor_metadata.state
            if state_metadata.c2_metadata_group_id is not None:
                wait_for_device_metadata(DeviceMetadataStage.COMPRESSOR, state_metadata.c2_metadata_group_id)
            if self._can_project_c2(compressor, hidden_states):
                self._quantize_indexer_query(attn, prepared_indexer, local_metadata)
                kv, score = compressor.project_c2(hidden_states)
            else:
                hidden_states_fp32 = hidden_states.float()
                # Finish the cast before staging the independent indexer projection.
                self._quantize_indexer_query(attn, prepared_indexer, local_metadata)
                kv = compressor.wkv(hidden_states_fp32)
                score = compressor.wgate(hidden_states_fp32)
            pool_kwargs = {"normalize": False} if fused_writer else {}
            latent = compressor.pool_projected(
                kv, score, state_metadata, prev_rows=None, prev_row_indices=None, **pool_kwargs
            )
            if fused_writer:
                fused_positions = state_metadata.c2_source_positions
                assert fused_positions is not None
            source_cos = state_metadata.c2_source_cos
            source_sin = state_metadata.c2_source_sin
            if source_cos is None or source_sin is None:
                fallback_cos, fallback_sin = get_cos_and_sin_dsa(state_metadata.c2_source_positions)
                source_cos = fallback_cos[attn.rotary_emb.layername]
                source_sin = fallback_sin[attn.rotary_emb.layername]

        if fused_positions is None:
            self._write_flashmla_compressed_caches(attn, latent, source_cos, source_sin, global_metadata)
        else:
            self._write_flashmla_compressed_caches(
                attn, latent, source_cos, source_sin, global_metadata, fused_positions=fused_positions
            )

    def _write_flashmla_compressed_caches(
        self, attn, latent, source_cos, source_sin, metadata, *, fused_positions=None
    ):
        compressor_metadata = metadata.compressor
        indexer_metadata = metadata.indexer
        num_tokens = latent.shape[0]
        # PCP restoration may remove padding retained by the source RoPE tables.
        source_cos = source_cos[:num_tokens]
        source_sin = source_sin[:num_tokens]
        index_slots = indexer_metadata.cache.slot_mapping[:num_tokens]
        if fused_positions is not None:
            latent = self._store_normalized_long_kv(
                attn, compressor_metadata.cache, latent, fused_positions[:num_tokens]
            )
        attn.indexer.update_keys(
            latent,
            index_slots,
            source_cos,
            source_sin,
        )
        if fused_positions is not None:
            return
        latent = latent.view(-1, 1, attn.head_dim)
        AscendDSAV41Impl._apply_rotary(attn, latent, source_cos, source_sin)
        self._store_long_kv(attn, compressor_metadata.cache, latent.squeeze(1))

    @staticmethod
    def _write_swa_cache(attn, metadata, value):
        from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import write

        if value.shape[0]:
            write(attn.dsa_attn.swa_cache_layer.kv_cache, metadata.flat_slot_mapping[: value.shape[0]], value)

    @staticmethod
    def _store_long_kv(attn, metadata, latent):
        from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import write

        write(attn.long_kv_cache.kv_cache, metadata.flat_slot_mapping[: latent.shape[0]], latent)

    def _call_fused(self, kernel, attn, q, positions, **cache):
        values, scale, *_ = kernel(
            enable_q_norm=False,
            rms_norm_eps=0.0,
            token_positions=positions,
            is_rope_neox_style=False,
            rope_dim=attn.rope_head_dim,
            cos_sin_cache=attn.rotary_emb.flashmla_rope_table,
            n_wv_group=attn.n_local_groups,
            num_per_channels=32,
            use_tma_aligned_col_major_sf=True,
            round_sf=True,
            use_packed_ue8m0=True,
            q=q.contiguous(),
            sm_scale=attn.softmax_scale,
            attn_sink=attn.attn_sink.detach().float().contiguous(),
            **cache,
        )
        return values, scale

    def _decode(self, attn, q, positions, metadata, swa_cache, long_cache, selected, lengths):
        swa = metadata.swa
        tokens = q.shape[0]
        long_topk = 0 if long_cache is None else selected.flatten(1).shape[1]
        rows = swa.flashmla_decode_rows
        if (
            rows is None
            or rows[0].shape[0] < tokens
            or (long_cache is not None and swa.flashmla_long_topk != long_topk)
        ):
            indices, lengths_swa = _resolve_window_indices(q, metadata, attn.window_size)
            rows = allocate_swa_rows(positions, indices.flatten(1).shape[1], tokens)
            build_swa_rows(swa, indices, lengths_swa, positions, long_topk, rows)
        swa_slots, positions, _, long_lengths = (row[:tokens] for row in rows)
        long_slots = None
        if long_cache is not None:
            long = metadata.attention
            shared = getattr(attn, "shared_state", None)
            if shared is None:
                long_slots = map_long_rows(selected, lengths, long, long_cache.shape[1], q.shape[0])
            else:
                key = (
                    self.role.index_source_layer,
                    self.long_kv_source_prefix,
                    q.shape[0],
                    long_cache.shape[1],
                    tuple(
                        None if t is None else (t.data_ptr(), t.shape, t.stride())
                        for t in (selected, lengths, long.block_table, long.flashmla_row_owner, long.seq_lens)
                    ),
                )
                # The source overwrites the logical TopK buffer. Each consumer reuses
                # only mappings built for its own long KV group and index source.
                cache = shared.flashmla_decode_long_slots
                if self.role.is_index_source or key not in cache:
                    cache[key] = map_long_rows(selected, lengths, long, long_cache.shape[1], q.shape[0])
                long_slots = cache[key]
        return self._call_fused(
            self.flashmla.decode,
            attn,
            q,
            positions,
            k_cache=swa_cache,
            indices_in_kvcache=swa_slots,
            extra_k_cache=long_cache,
            extra_indices_in_kvcache=long_slots,
            extra_topk_length=long_lengths if long_slots is not None else None,
        )

    def _prefill(self, attn, q, positions, metadata, swa_cache, long_cache, selected, lengths, projector, output):
        swa = metadata.swa
        requests = swa.num_actual_reqs or swa.num_reqs
        boundaries = swa.query_start_loc_cpu[: requests + 1].tolist()
        seq_lens = swa.seq_lens_cpu[:requests].tolist()
        swa_indices, swa_lengths = _resolve_window_indices(q, metadata, attn.window_size)
        swa_indices = swa_indices.reshape(swa_indices.shape[0], -1)
        swa_lengths = swa_lengths.reshape(-1) if swa_lengths is not None else None
        long_indices = None if long_cache is None else selected.reshape(selected.shape[0], -1)
        long_lengths = lengths.reshape(-1) if long_cache is not None and lengths is not None else None
        long_table = metadata.attention.block_table if long_cache is not None else None
        ratio = metadata.attention.compress_ratio if long_table is not None else 0
        request_ranges = []
        for req, end in enumerate(seq_lens):
            start, stop = boundaries[req : req + 2]
            first = max(0, end - (stop - start) - attn.window_size + 1)
            long_rows = end // ratio if ratio else 0
            if start < stop:
                request_ranges.append(PrefillRequestRange(req, start, stop, first, end, long_rows))

        budget = attn.flashmla_prefill_workspace
        groups = _prefill_groups(request_ranges, budget.kv_rows)
        if not groups:
            return
        swa_width = swa_indices.shape[-1]
        width = swa_width + (long_indices.shape[-1] if long_indices is not None else 0)
        padded_width = triton.cdiv(width, 64) * 64
        if q.shape[0] > budget.query_rows or padded_width > budget.index_width:
            raise ValueError("FlashMLA Prefill query or index shape exceeds its reserved workspace")

        shared = attn.shared_state
        manager = current_workspace_manager()
        stream = torch.npu.current_stream(q.device).npu_stream
        position_key = (stream, positions.data_ptr(), positions.shape, positions.stride(), positions.dtype)
        position_pair = shared.flashmla_prefill_positions.get(position_key)
        if position_pair is None:
            position_pair = (positions, positions.to(dtype=torch.int32, memory_format=torch.contiguous_format))
            shared.flashmla_prefill_positions[position_key] = position_pair
        positions = position_pair[1]
        swa_page_rows = swa_cache.shape[1]
        long_page_rows = long_cache.shape[1] if long_cache is not None else 1
        plan_inputs: tuple[torch.Tensor, ...] = (swa.query_start_loc, swa.seq_lens, swa.block_table)
        if long_table is not None:
            plan_inputs = (*plan_inputs, long_table)
        plan_key = (
            stream,
            attn.window_size,
            ratio,
            swa_page_rows,
            long_page_rows,
            tuple((tensor.data_ptr(), tensor.shape, tensor.stride()) for tensor in plan_inputs),
        )
        source = None
        if long_table is not None:
            source = (
                shared.flashmla_prefill_epoch,
                stream,
                q.dtype,
                q.shape[-1],
                tuple((t.data_ptr(), t.shape, t.stride()) for t in (long_cache, long_table)),
            )

        indexed_groups = list(enumerate(groups))
        retained = shared.flashmla_prefill_last_group
        if source is not None and not self.role.is_kv_source and retained is not None:
            retained_source, retained_index, retained_geometry = retained
            if (
                retained_source == source
                and 0 < retained_index < len(groups)
                and retained_geometry == tuple(groups[retained_index][0])
            ):
                # Consume the previous layer's tail before another group takes it over.
                indexed_groups.insert(0, indexed_groups.pop(retained_index))

        for group_index, (group, total_rows) in indexed_groups:
            start, stop = group[0].query_start, group[-1].query_end
            group_geometry = tuple(group)
            index_spec = ((stop - start, padded_width), torch.int32)
            kv_shape = (total_rows, q.shape[-1])
            reuse_long = False
            if source is None:
                indices, gathered = manager.get_simultaneous(index_spec, (kv_shape, q.dtype))
            else:
                # The manager tracks whether scratch at the head has overwritten the retained KV tail.
                (indices,) = manager.get_simultaneous(index_spec)
                gathered, intact = manager.get_retained((source, group_geometry), kv_shape, q.dtype)
                reuse_long = intact and not self.role.is_kv_source

            key = (plan_key, group_geometry)
            plan = shared.flashmla_prefill_plans.get(key)
            if plan is None:
                plan = build_prefill_plan(
                    swa.query_start_loc,
                    swa.seq_lens,
                    swa.block_table,
                    long_table,
                    group,
                    attn.window_size,
                    ratio,
                    swa_page_rows,
                    long_page_rows,
                )
                shared.flashmla_prefill_plans[key] = plan
            combine_prefill_indices(
                swa_indices[start:stop],
                swa_lengths[start:stop] if swa_lengths is not None else None,
                long_indices[start:stop] if long_indices is not None else None,
                long_lengths[start:stop] if long_lengths is not None else None,
                swa.query_start_loc,
                plan,
                group[0].request_id,
                start,
                indices,
            )
            self.kv_ops.gather(swa_cache, plan.swa_segments, gathered)
            if plan.long_segments is not None and not reuse_long:
                self.kv_ops.gather(long_cache, plan.long_segments, gathered)
            values, scale = self._call_fused(
                self.flashmla.prefill,
                attn,
                q[start:stop],
                positions[start:stop],
                kv=gathered.unsqueeze(1),
                indices=indices.unsqueeze(1),
            )
            output[start:stop] = project_wo_from_fp8(projector, values, scale)
            if source is not None:
                shared.flashmla_prefill_last_group = (source, group_index, group_geometry)

    def forward(self, attn, positions, hidden_states, output=None, *, packed_input=None):
        if output is None:
            output = torch.empty_like(hidden_states)
        context = get_forward_context()
        if context.attn_metadata is None:
            workspace = getattr(attn, "flashmla_prefill_workspace", None)
            if workspace is not None and not getattr(attn.dsa_attn.dsa_attn.impl.wo_a, "_flashmla_fused_wo", False):
                workspace.reserve(attn.head_dim)
            return output.zero_()

        metadata = self._get_layer_metadata(context.attn_metadata)
        swa = metadata.swa
        num_tokens = swa.num_actual_tokens
        projector = attn.dsa_attn.dsa_attn.impl
        native_draft = getattr(attn, "is_native_flashmla_draft", False)
        use_fused_wo = getattr(projector.wo_a, "_flashmla_fused_wo", False)
        decode = native_draft or context.cudagraph_runtime_mode is CUDAGraphMode.FULL or self._pure_decode(swa)
        run_attention = num_tokens and not getattr(swa, "is_runtime_idle_dp", False)
        use_flashinfer = getattr(projector, "_use_flashinfer_3op", False)
        if (
            use_fused_wo
            and not use_flashinfer
            and run_attention
            and not native_draft
            and (swa.num_prefills or not decode)
        ):
            raise RuntimeError("FlashMLA fused Wo requires decode-only batches on the PD recompute worker")

        wait_for_kv_layer_from_connector(attn.v41_layer_name)
        if run_attention or not use_flashinfer:
            if packed_input is None:
                q, indexer = self._prepare_inputs_and_caches(attn, hidden_states, metadata, context.attn_metadata)
            else:
                q, indexer = self._preprocess(attn, hidden_states, metadata, metadata, packed_input=packed_input)
        swa_cache = attn.dsa_attn.swa_cache_layer.kv_cache
        if run_attention:
            positions = metadata.positions[:num_tokens]
            selected = self._select_sparse_indices(attn, positions, metadata, prepared_indexer=indexer)
            long_cache, lengths = None, None
            if self.role.has_long_context:
                long_cache = context.no_compile_layers[self.long_kv_source_prefix].kv_cache
                if attn.shared_state.topk_lengths is not None:
                    lengths = attn.shared_state.topk_lengths[:num_tokens]
            projected = output[:num_tokens]
            if use_flashinfer:
                cos, sin = metadata.rope(attn.rotary_emb.layername, num_tokens)
                if getattr(projector, "_use_flashinfer_epilogue_wo", False):
                    attn_out = flashinfer_mla_3op.sparse_attention(
                        self, attn, q, metadata, swa_cache, long_cache, selected, lengths
                    )
                    flashinfer_mla_3op.project_wo(projector, attn_out, cos, sin, projected)
                elif getattr(projector, "_use_deepgemm_fp8_wo", False):
                    attn_out, attn_scale = flashinfer_mla_3op.sparse_attention(
                        self, attn, q, metadata, swa_cache, long_cache, selected, lengths,
                        o_rope_sin=sin, o_rope_cos=cos,
                    )
                    if attn_scale is not None:
                        values = attn_out.view(num_tokens, projector.n_local_groups, -1)
                        project_wo_deepgemm_fp8(projector, values, attn_scale, projected)
                    else:
                        AscendDSAV41Impl._apply_rotary(attn, attn_out, cos, sin, inverse=True)
                        xf, xs = torch_npu.npu_dynamic_mx_quant(
                            attn_out.view(num_tokens, projector.n_local_groups, -1),
                            dst_type=torch.float8_e4m3fn, round_mode="rint", scale_alg=0,
                        )
                        project_wo_deepgemm_fp8(projector, xf, xs, projected)
                elif not oproj_tp_enable():
                    attn_out, attn_scale = flashinfer_mla_3op.sparse_attention(
                        self, attn, q, metadata, swa_cache, long_cache, selected, lengths,
                        o_rope_sin=sin, o_rope_cos=cos,
                    )
                    if attn_scale is not None:
                        values = attn_out.view(num_tokens, projector.n_local_groups, -1)
                        scale = attn_scale.view(num_tokens, projector.n_local_groups, -1, 2)
                        projected.copy_(project_wo_from_fp8(projector, values, scale))
                    else:
                        AscendDSAV41Impl._apply_rotary(attn, attn_out, cos, sin, inverse=True)
                        projector._forward_o_proj(attn_out, projected)
                else:
                    attn_out = flashinfer_mla_3op.sparse_attention(
                        self, attn, q, metadata, swa_cache, long_cache, selected, lengths
                    )
                    AscendDSAV41Impl._apply_rotary(attn, attn_out, cos, sin, inverse=True)
                    projector._forward_o_proj(attn_out, projected)
                stage = "DSpark draft" if native_draft else ("prefill" if swa.num_prefills else "decode")
                logger.info_once(
                    "DeepSeek V4.1 FlashInfer MLA 3-op dispatched for %s (paged KV, compress_ratio=%d)",
                    stage,
                    self.role.compress_ratio,
                    scope="process",
                )
            elif decode:
                if native_draft and (swa.causal or swa.ori_sparse_indices is None):
                    raise RuntimeError("FlashMLA DSpark requires noncausal SWA indices")
                values, scale = self._decode(attn, q, positions, metadata, swa_cache, long_cache, selected, lengths)
                if use_fused_wo:
                    project_wo(projector, values, scale, projected)
                else:
                    projected.copy_(project_wo_from_fp8(projector, values, scale))
            else:
                self._prefill(attn, q, positions, metadata, swa_cache, long_cache, selected, lengths, projector, output)
            if num_tokens < output.shape[0]:
                output[num_tokens:].zero_()
        else:
            output.zero_()
        maybe_save_kv_layer_to_connector(attn.v41_layer_name, swa_cache)
        return output
