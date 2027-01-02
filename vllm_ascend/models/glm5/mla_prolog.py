# SPDX-License-Identifier: Apache-2.0
"""Bridge GLM-5.3 MXFP8 weights and the native Prolog V3 call to FlashInfer."""

from functools import lru_cache

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger

from vllm_ascend.hisparse.c8 import c8_storage_view, map_c8_physical_indices
from vllm_ascend.models.glm5 import supports_prepacked_weights, tensor_signature

KERNEL = "catlass_dsl/attention/mla_prolog_opt/Ascend950"
SCALE_NAMES = ("weight_dq_scale", "weight_uq_qr_scale", "weight_dkv_kr_scale")


@lru_cache(maxsize=1)
def _load():
    try:
        from catlass import tla  # noqa: F401
        from flashinfer import config
        from flashinfer.attention.mla_prolog_opt import SUPPORTS_PREPACKED_MX_SCALES, mla_prolog_opt
        from flashinfer.npu import GraphCapability, graph_requirements

        if SUPPORTS_PREPACKED_MX_SCALES and not config.jit_disabled():
            cap, updates = graph_requirements(KERNEL)
            return mla_prolog_opt, cap == GraphCapability.CAPTURE_SAFE and not updates
    except (ImportError, AttributeError, OSError, RuntimeError, KeyError, ValueError) as exc:
        logger.warning_once("GLM-5.3 FlashInfer MLAProlog unavailable, using native Prolog V3: %s", str(exc))
    return None, False


def prepare(layer, src, uq):
    """Check GLM-specific deployment constraints and pack the original MX scale views."""
    vc = layer.vllm_config
    pc, mc = vc.parallel_config, vc.model_config
    draft = getattr(layer, "_is_mtp_layer", False)
    # DeviceOperator has selected GLM-5.3 with FP8 KV. MTP may use a remapped
    # draft configuration, so read the target's architecture and index width.
    hf = mc.hf_text_config
    if draft:
        target = getattr(getattr(vc, "speculative_config", None), "target_model_config", None)
        hf = getattr(target, "hf_text_config", hf)
    if (
        "GlmMoeDsaForCausalLM" not in (getattr(hf, "architectures", None) or ())
        or getattr(hf, "index_topk", None) != 2048
        or not supports_prepacked_weights(vc)
        or layer.rl_weight_update_enabled
        or layer.store_kv_cache_on_host
        or getattr(layer, "kv_sharing_target_layer_name", None)
        or not layer.use_rope
        or (layer.q_lora_rank, layer.kv_lora_rank, layer.qk_nope_head_dim, layer.qk_rope_head_dim)
        != (2048, 512, 192, 64)
        or layer.sfa_qsfa_tile_size != 128
        or layer.sfa_qsfa_packed_kv_head_dim != 656
        or layer.local_num_heads * pc.tensor_parallel_size != 64
    ):
        return None
    prefill = layer.is_kv_producer and not layer.is_kv_consumer
    decode = layer.is_kv_consumer and not layer.is_kv_producer
    if prefill:
        if not mc.enforce_eager or draft:
            return None
    elif decode:
        if pc.prefill_context_parallel_size != 1:
            return None
        # A graph must be warmed for its exact shape before capture. Keep
        # eager dispatch available when JIT warmup is disabled.
        if not mc.enforce_eager and (
            not getattr(getattr(vc, "kernel_config", None), "enable_jit_warmup", True)
            or getattr(vc.compilation_config.cudagraph_mode, "name", "") not in ("FULL_DECODE_ONLY", "FULL")
        ):
            return None
    else:
        return None
    op, can_capture = _load()
    if op is None or (not mc.enforce_eager and not can_capture):
        return None
    n = layer.local_num_heads
    # Native Prolog V3 already prepares NZ projections. Only the original
    # interleaved scales are outside the operator's input validation.
    if src.shape != (96, 2624, 2) or uq.shape != (32, n * 256, 2):
        return None
    if any(t.element_size() != 1 or t.device != layer.weight_dq.device for t in (src, uq)):
        return None
    logical = tuple(getattr(layer, name) for name in SCALE_NAMES)
    # MXFP8 stores pairs as [K/64, N, 2]. Only the fused slices need compacting.
    packed = tuple(
        t.view(torch.uint8).contiguous().view(torch.float8_e8m0fnu) for t in (src[:, :2048], uq, src[:, 2048:])
    )
    role = "P" if prefill else ("MTP" if draft else "D")
    logger.info_once("GLM-5.3 FlashInfer MLAProlog prepared role=%s local_heads=%d", role, n)
    return Adapter(op, role, packed, logical, not mc.enforce_eager)


def _step_metadata(layer):
    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    return metadata.get(getattr(layer, "layer_name", None)) if isinstance(metadata, dict) else None


def _int32_slots(step, slots: torch.Tensor) -> torch.Tensor:
    """Reuse the int32 source of SFA's per-step cast for this exact cache index."""
    if slots.dtype == torch.int64:
        pair = getattr(step, "kv_slots_i64", None)
        if pair is not None:
            original, converted = pair
            # Prolog V3 passes a flattened view of the converted tensor.
            if (
                original.dtype == torch.int32
                and converted.dtype == slots.dtype
                and original.device == converted.device == slots.device
                and original.shape == converted.shape
                and slots.shape == (converted.numel(),)
                and original.is_contiguous()
                and converted.is_contiguous()
                and slots.is_contiguous()
                and converted.data_ptr() == slots.data_ptr() != 0
            ):
                return original.view(-1)
    return slots.reshape(-1).to(torch.int32).contiguous()


def _resident_slots(slots, block, stride, capacity):
    """Share the physical write indices across layers using the same resident slots."""
    context = get_forward_context()
    scope = getattr(context, "_glm53_mla_slots", None)
    if scope is None:
        scope = context._glm53_mla_slots = {}
    # HiSparse supplies a per-forward snapshot via _prolog_slot_mapping.
    # Capture the translation on the consuming stream so replay reads new slots.
    key = (
        slots.data_ptr(),
        slots.numel(),
        slots.device,
        torch.npu.current_stream().npu_stream,
        block,
        stride,
        capacity,
    )
    if key not in scope:
        if slots.device.type == "npu" and block == 128 and slots.numel() > 0:
            from vllm_ascend.ops.triton.qsfa_page_indices import resident_write_rows

            physical = resident_write_rows(slots, stride, capacity)
        else:
            logical = slots.view(-1, 1).to(torch.int32)
            physical = map_c8_physical_indices(logical, block, stride, capacity)
        scope[key] = slots, physical.view(-1)
    return scope[key][1]


class Adapter:
    def __init__(self, op, role, packed, logical, graph):
        self.op, self.role, self.scales = op, role, packed
        self.logical = logical
        self.sources = tuple(map(tensor_signature, logical))
        self.graph = graph
        self.warmed = {}
        self.captured = False

    def __call__(self, layer, native, **kwargs):
        """Fall back only before launch. A failed launch may have written KV."""
        x, kv, kr = kwargs["token_x"], kwargs["kv_cache"], kwargs["kr_cache"]
        t = x.shape[0]
        # SFA provides the Prolog V3 input contract. Require our paged layout
        # and a direct KV write, and reject stale prepacked scales.
        if (
            not t
            or kv.shape[1:] != (128, 1, 656)
            or any(getattr(layer, name) is not orig for name, orig in zip(SCALE_NAMES, self.logical))
            or tuple(map(tensor_signature, self.logical)) != self.sources
        ):
            return native(**kwargs)
        geometry = None
        if not kv.is_contiguous():
            # TODO: Drop this view when MLAProlog can scatter to a pitched C8 cache.
            # Only HiSparse supplies logical resident slots for this layout.
            if (
                self.role != "D"
                or getattr(layer, "ascend_hisparse_cache_handle", None) is None
                or not is_forward_context_available()
                or not kwargs["cache_index"].is_contiguous()
                or kv.dtype != torch.float8_e4m3fn
            ):
                return native(**kwargs)
            try:
                flat, block, stride, capacity = c8_storage_view(kv.squeeze(2))
            except ValueError:
                return native(**kwargs)
            # The operator indexes flat rows. Expose exactly the valid span,
            # including interleaved gaps but no padding past the last page.
            kv = flat.unsqueeze(1)
            geometry = block, stride, capacity
        capturing = torch.npu.is_current_stream_capturing()
        if capturing and not self.graph:
            return native(**kwargs)
        static = (
            layer.weight_dq,
            layer.weight_uq_qr,
            layer.W_UK_T,
            layer.weight_dkv_kr,
            layer.q_a_layernorm.weight,
            layer.kv_a_layernorm.weight,
        )
        if self.role != "P":
            # DLPack rejects trainable parameters during full graph capture.
            # Keep the original allocation and version counter for replay.
            static = tuple(w.detach() if w.requires_grad else w for w in static)
        step = _step_metadata(layer)
        # Paged HiSparse followers can consume the same packed allocation as
        # prefill. Keep native overlap, Copy-SFA and draft launches unchanged.
        packed_query = (
            (self.role == "P" and getattr(step, "qsfa", None) is not None)
            or (
                self.role == "D"
                and getattr(layer, "_qsfa_op", None) is not None
                and getattr(layer, "index_group_index", 0) > 0
            )
        ) and layer.local_num_heads == 64
        options = dict(
            eps_cq=kwargs["rmsnorm_epsilon_cq"],
            eps_ckv=kwargs["rmsnorm_epsilon_ckv"],
            qc_qr_scale=kwargs["qc_qr_scale"],
            kc_scale=kwargs["kc_scale"],
            query_layout=int(packed_query),
            weight_layout=1,
            backend="catlass_dsl",
        )
        if self.graph:
            # KV contents change on every forward. Only its storage identity is static.
            key = (
                tuple(map(tensor_signature, (*static, *self.scales))),
                tensor_signature(kv)[:-1],
                tensor_signature(kr)[:-1],
                tuple(options.values()),
                kwargs["query_norm_flag"],
            )
            if capturing and self.warmed.get(t) != key:
                logger.warning_once(
                    "GLM-5.3 FlashInfer MLAProlog native fallback for unwarmed graph role=%s T=%d", self.role, t
                )
                return native(**kwargs)
        args = (
            x,
            *static,
            kwargs["rope_sin"].to(torch.bfloat16),
            kwargs["rope_cos"].to(torch.bfloat16),
            kv,
            kr,
            _resident_slots(kwargs["cache_index"], *geometry)
            if geometry
            else _int32_slots(step, kwargs["cache_index"]),
            kwargs["dequant_scale_x"],
            *self.scales,
        )
        if self.graph and not capturing and not self.warmed:
            self.op(*args, **options, compile_only=True)
        q, rope, updated_kv, updated_kr, qscale, norm, norm_scale = self.op(*args, **options)
        if updated_kv is not kv or updated_kr is not kr:
            raise RuntimeError("GLM-5.3 FlashInfer MLAProlog must update the supplied caches in place")
        if packed_query:
            q, rope = q.split((layer.kv_lora_rank, layer.qk_rope_head_dim), dim=-1)
        if self.graph:
            if capturing:
                self.captured = True
            else:
                self.warmed[t] = key
        logger.info_once("GLM-5.3 FlashInfer MLAProlog hit role=%s capture=%s", self.role, capturing)
        if not kwargs["query_norm_flag"]:
            norm = norm_scale = None
        return q, rope, qscale, norm, norm_scale
