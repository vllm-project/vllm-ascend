# SPDX-License-Identifier: Apache-2.0
"""Bridge GLM-5.3 MXFP8 weights and the native Prolog V3 call to FlashInfer."""

from functools import lru_cache

import torch
import torch_npu
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger

from vllm_ascend.models.glm53 import is_glm53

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


def _storage(t):
    return (
        t.data_ptr(),
        t.device,
        t.dtype,
        tuple(t.shape),
        tuple(t.stride()),
        None if torch.is_inference(t) else t._version,
    )


def _glm53(hf):
    return (
        is_glm53(hf)
        and "GlmMoeDsaForCausalLM" in (getattr(hf, "architectures", None) or ())
        and getattr(hf, "q_lora_rank", None) == 2048
        and getattr(hf, "index_topk", None) == 2048
    )


def prepare(layer, src, uq):
    """Validate native projections and pack the original MX scale views."""
    vc = layer.vllm_config
    pc, mc = vc.parallel_config, vc.model_config
    draft = getattr(layer, "_is_mtp_layer", False)
    hf = mc.hf_text_config
    if not _glm53(hf):
        target = getattr(getattr(vc, "speculative_config", None), "target_model_config", None)
        if not (draft and _glm53(getattr(target, "hf_text_config", None))):
            return None
    if (
        mc.dtype != torch.bfloat16
        or getattr(mc, "enable_sleep_mode", False)
        or layer.rl_weight_update_enabled
        or vc.lora_config is not None
        or layer.store_kv_cache_on_host
        or getattr(layer, "kv_sharing_target_layer_name", None)
        or getattr(vc.attention_config, "hisparse_config", None) is not None
        or not layer.enable_sparse_sfa_c8
        or layer.c8_cache_dtype != torch.float8_e4m3fn
        or not layer.use_rope
        or layer.enable_sparse_sfa_turboquant
        or (layer.q_lora_rank, layer.kv_lora_rank, layer.qk_nope_head_dim, layer.qk_rope_head_dim)
        != (2048, 512, 192, 64)
        or layer.sfa_qsfa_tile_size != 128
        or layer.sfa_qsfa_packed_kv_head_dim != 656
        or pc.decode_context_parallel_size != 1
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
    projections = (layer.weight_dq, layer.weight_uq_qr, layer.weight_dkv_kr)
    if any(
        w.dtype != torch.float8_e4m3fn or w.shape != shape or torch_npu.get_npu_format(w) != 29
        for w, shape in zip(projections, ((6144, 2048), (2048, n * 256), (6144, 576)))
    ):
        return None
    if layer.W_UK_T.dtype != torch.bfloat16 or layer.W_UK_T.shape != (n, 192, 512):
        return None
    logical = tuple(getattr(layer, name) for name in SCALE_NAMES)
    if src.shape != (96, 2624, 2) or uq.shape != (32, n * 256, 2):
        return None
    if any(t.element_size() != 1 or t.device != projections[0].device for t in (src, uq, *logical)):
        return None
    if any(t.shape != shape for t, shape in zip(logical, ((2048, 192), (n * 256, 64), (576, 192)))):
        return None
    # MXFP8 stores pairs as [K/64, N, 2]. Only the fused slices need compacting.
    packed = tuple(
        t.view(torch.uint8).contiguous().view(torch.float8_e8m0fnu) for t in (src[:, :2048], uq, src[:, 2048:])
    )
    role = "P" if prefill else ("MTP" if draft else "D")
    logger.info_once("GLM-5.3 FlashInfer MLAProlog prepared role=%s local_heads=%d", role, n)
    return Adapter(op, role, packed, logical, not mc.enforce_eager)


def _int32_slots(layer, slots: torch.Tensor) -> torch.Tensor:
    """Reuse the int32 source of SFA's per-step cast for this exact cache index."""
    if slots.dtype == torch.int64 and is_forward_context_available():
        metadata = get_forward_context().attn_metadata
        step = metadata.get(getattr(layer, "layer_name", None)) if isinstance(metadata, dict) else None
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


class Adapter:
    def __init__(self, op, role, packed, logical, graph):
        self.op, self.role, self.scales = op, role, packed
        self.logical = logical
        self.sources = tuple(map(_storage, logical))
        self.graph = graph
        self.warmed = {}
        self.captured = False

    def __call__(self, layer, native, **kwargs):
        """Keep the original keyword arguments intact for a pre-launch fallback."""
        result = self.run(
            layer,
            kwargs["token_x"],
            kwargs["dequant_scale_x"],
            kwargs["kv_cache"],
            kwargs["kr_cache"],
            kwargs["cache_index"],
            kwargs["rope_sin"],
            kwargs["rope_cos"],
            kwargs,
        )
        return native(**kwargs) if result is None else result

    def run(self, layer, x, sx, kv, kr, slots, sin, cos, common):
        # All rejection paths precede the first cache write. Never retry a failed launch.
        t = x.shape[0]
        if (
            t <= 0
            or x.shape != (t, 6144)
            or sx.shape != (t, 192)
            or kv.ndim != 4
            or kv.shape[1:] != (128, 1, 656)
            or not kv.is_contiguous()
            or kv.dtype != torch.float8_e4m3fn
            or kv.numel() // 656 > 2**31 - 1
            or kr.numel()
            or kr.dtype != torch.bfloat16
            or slots.numel() != t
            or slots.dtype not in (torch.int32, torch.int64)
            or sin.shape != (t, 64)
            or cos.shape != (t, 64)
            or any(getattr(layer, name) is not orig for name, orig in zip(SCALE_NAMES, self.logical))
            or tuple(map(_storage, self.logical)) != self.sources
        ):
            return None
        gamma = (layer.q_a_layernorm.weight, layer.kv_a_layernorm.weight)
        if any(g.dtype != torch.bfloat16 or not g.is_contiguous() for g in gamma):
            return None
        capturing = torch.npu.is_current_stream_capturing()
        if capturing and not self.graph:
            return None
        static = (layer.weight_dq, layer.weight_uq_qr, layer.W_UK_T, layer.weight_dkv_kr, *gamma)
        options = dict(
            eps_cq=common["rmsnorm_epsilon_cq"],
            eps_ckv=common["rmsnorm_epsilon_ckv"],
            qc_qr_scale=common["qc_qr_scale"],
            kc_scale=common["kc_scale"],
            query_layout=0,
            weight_layout=1,
            backend="catlass_dsl",
        )
        if self.graph:
            # KV contents change on every forward. Only its storage identity is static.
            key = (
                tuple(map(_storage, (*static, *self.scales))),
                _storage(kv)[:-1],
                _storage(kr)[:-1],
                tuple(options.values()),
                common["query_norm_flag"],
            )
            if capturing and self.warmed.get(t) != key:
                logger.warning_once(
                    "GLM-5.3 FlashInfer MLAProlog native fallback for unwarmed graph role=%s T=%d", self.role, t
                )
                return None
        args = (
            x,
            *static,
            sin.to(torch.bfloat16),
            cos.to(torch.bfloat16),
            kv,
            kr,
            _int32_slots(layer, slots),
            sx,
            *self.scales,
        )
        if self.graph and not capturing and not self.warmed:
            self.op(*args, **options, compile_only=True)
        result = self.op(*args, **options)
        if len(result) != 7 or result[2] is not kv or result[3] is not kr:
            raise RuntimeError("GLM-5.3 FlashInfer MLAProlog returned an unexpected result after launch")
        if self.graph:
            if capturing:
                self.captured = True
            else:
                self.warmed[t] = key
        logger.info_once("GLM-5.3 FlashInfer MLAProlog hit role=%s capture=%s", self.role, capturing)
        q, rope, _, _, qscale, norm, norm_scale = result
        if not common["query_norm_flag"]:
            norm = norm_scale = None
        return q, rope, qscale, norm, norm_scale
