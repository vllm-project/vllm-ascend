# SPDX-License-Identifier: Apache-2.0
"""Eager GLM-5.3 QLI. Keep the Mooncake C8 wire/cache format unchanged."""

from dataclasses import dataclass

import torch
import torch_npu
from vllm.logger import logger

# Bound transient re-quantization, independently of total KV cache capacity.
_MAX_PAGES = 4096


@dataclass(frozen=True)
class FlashInferQLIPlan:
    cu_q: torch.Tensor
    used_k: torch.Tensor
    page_ids: torch.Tensor
    table: torch.Tensor
    unit_scale: torch.Tensor
    num_input_tokens: int
    max_kv_len: int | None = None


def supports_short_kv(vc):
    pc = vc.parallel_config
    return (
        getattr(pc, "prefill_context_parallel_size", 1) == 8
        and getattr(pc, "decode_context_parallel_size", 1) == 1
        and getattr(pc, "tensor_parallel_size", 1) == 1
        and not getattr(getattr(vc, "kv_transfer_config", None), "is_kv_consumer", False)
    )


def short_kv_bound(cpu_lens, batches, columns):
    # MRV2 bounds are local query start position + scheduled tokens, including
    # cached prefixes and the mirrored PCP tail. Never infer KV from query size.
    if (
        not isinstance(cpu_lens, torch.Tensor)
        or cpu_lens.device.type != "cpu"
        or cpu_lens.dtype not in (torch.int32, torch.int64)
        or cpu_lens.ndim != 1
        or cpu_lens.numel() < batches
        or batches < 1
    ):
        return None
    lengths = cpu_lens[:batches].numpy()
    bound = int(lengths.max())
    if not 0 < bound <= min(65536, columns * 128) or int(lengths.min()) < 0:
        return None
    return bound


def _fallback(reason):
    logger.info_once("FlashInfer QLI fallback to CANN: %s", reason, scope="process")
    return None


def is_glm53(hf):
    """Match the text configuration used by the GLM-5.3 indexer."""
    return (
        getattr(hf, "model_type", None) == "glm_moe_dsa"
        and getattr(hf, "num_hidden_layers", None) == 78
        and getattr(hf, "hidden_size", None) == 6144
    )


def has_qli_kernel() -> bool:
    """Probe optional worker dependencies before replacing CANN metadata."""
    try:
        from catlass import tla  # noqa: F401
        from flashinfer import config, quant_lightning_indexer

        return callable(quant_lightning_indexer) and not config.jit_disabled()
    except (ImportError, OSError, AttributeError) as exc:
        logger.warning_once("FlashInfer QLI unavailable: %s", str(exc))
        return False


def eligible(vllm_config, config, block_size):
    model = vllm_config.model_config
    if not is_glm53(model.hf_text_config):
        return False
    # Eager consumers still use native C8. Direct MX reads have a separate plan.
    if getattr(getattr(vllm_config, "kv_transfer_config", None), "is_kv_consumer", False):
        return False
    if not model.enforce_eager or vllm_config.parallel_config.decode_context_parallel_size != 1:
        _fallback("graph mode or DCP")
        return False
    if config is None or (config.num_heads_q, config.head_dim, config.quant_mode, config.topk, block_size) != (
        32,
        128,
        1,
        2048,
        128,
    ):
        _fallback("requires A5 FP8 C8, 32 heads, D128, PA128 and topk 2048")
        return False
    return True


def prepare_qli_plan(cu_q, used_k, table, num_input_tokens, *, num_actual_tokens, cu_q_cpu, kv_upper_bound_cpu=None):
    """Rebuild once per metadata group. Share only geometry, never layer K."""
    batches = used_k.numel()
    if not 1 <= num_actual_tokens <= 4096 or not 1 <= batches <= 256:
        return _fallback("outside FlashInfer non-DCP batch/token limits")
    # MRV2 eager PCP supplies real request boundaries and padded input rows.
    # Check the matching host boundary once, without reading device scalars.
    if (
        num_actual_tokens > num_input_tokens
        or cu_q_cpu is None
        or cu_q_cpu.device.type != "cpu"
        or cu_q_cpu.ndim != 1
        or cu_q_cpu.numel() < batches + 1
        or int(cu_q_cpu[0]) != 0
        or int(cu_q_cpu[batches]) != num_actual_tokens
    ):
        return _fallback("inconsistent live query count or PCP padding")
    if (
        table.ndim != 2
        or table.shape[0] != batches
        or not 1 <= table.shape[1] <= 32768
        or cu_q.shape != (batches + 1,)
        or used_k.shape != (batches,)
    ):
        return _fallback("unsupported table or length layout")

    # PCP uses the local right-aligned query spans and visible K lengths.
    # Mask by device lengths, never by speculative CPU upper bounds. Stale
    # table suffixes can contain negative or unmapped physical page IDs.
    cu_q = cu_q.to(dtype=torch.int32, copy=True).contiguous()
    used_k = used_k.to(dtype=torch.int32, copy=True).contiguous()
    cols = torch.arange(table.shape[1], dtype=torch.int32, device=table.device)
    live = (cols * 128 < used_k[:, None]) & (cu_q[1:] > cu_q[:-1])[:, None]
    ids, inverse = torch.unique(table[live], sorted=True, return_inverse=True)
    if not 1 <= ids.numel() <= _MAX_PAGES:
        return _fallback("empty or oversized MXFP8 conversion workspace")
    compact = torch.zeros(table.shape, dtype=torch.int32, device=table.device)
    compact.masked_scatter_(live, inverse.to(torch.int32))
    # E8M0 byte 127 encodes exactly 1.0. Positive per-head Q scales can
    # move outside ReLU into the weights without re-quantizing Q codes.
    ones = torch.full((num_actual_tokens, 32, 2, 2), 127, dtype=torch.uint8, device=table.device)
    bound = short_kv_bound(kv_upper_bound_cpu, batches, table.shape[1]) if kv_upper_bound_cpu is not None else None
    return FlashInferQLIPlan(
        cu_q, used_k, ids.long(), compact, ones.view(torch.float8_e8m0fnu), num_input_tokens, bound
    )


def select_qli(plan, query, q_scale, weights, key, k_scale, *, mx_query=False):
    """Read the just-written pages from this layer, after the PCP gather."""
    tokens = plan.num_input_tokens
    live = plan.unit_scale.shape[0]
    if (
        query.shape != (tokens, 32, 128)
        or query.dtype != torch.float8_e4m3fn
        or q_scale.shape != ((tokens, 32, 2, 2) if mx_query else (tokens, 32))
        or q_scale.dtype != (torch.float8_e8m0fnu if mx_query else torch.float32)
        or weights.shape != (tokens, 32)
        or key.ndim != 4
        or key.shape[1:] != (128, 1, 128)
        or key.dtype != torch.float8_e4m3fn
        or not key.is_contiguous()
        or k_scale.shape != (*key.shape[:3], 1)
        or k_scale.dtype != torch.float32
        or not k_scale.is_contiguous()
    ):
        return _fallback("unsupported query, cache or scale layout")

    from flashinfer import quant_lightning_indexer

    # TODO: Drop per-layer re-encoding once FlashInfer accepts scalar FP32
    # scales. Until then, keep C8 intact for decode and prefix hits.
    codes = key.view(torch.uint8).index_select(0, plan.page_ids).view(torch.float8_e4m3fn)
    scales = k_scale.index_select(0, plan.page_ids)
    restored = codes.float().mul_(scales).to(torch.bfloat16)
    mx_key, mx_scale = torch_npu.npu_dynamic_mx_quant(restored.view(-1, 128), dst_type=torch.float8_e4m3fn)
    indices, _ = quant_lightning_indexer(
        query[:live].contiguous(),
        mx_key.view(-1, 128, 1, 128),
        weights[:live].float() if mx_query else weights[:live].float() * q_scale[:live],
        q_scale[:live].contiguous() if mx_query else plan.unit_scale,
        mx_scale.view(torch.float8_e8m0fnu).view(-1, 128, 1, 2, 2),
        plan.cu_q,
        plan.used_k,
        plan.table,
        topk=2048,
        **({"max_kv_len": plan.max_kv_len} if plan.max_kv_len is not None else {}),
    )
    if plan.max_kv_len is not None:
        logger.info_once("GLM53 FI QLI bounded: max_kv_len=%d", plan.max_kv_len, scope="process")
    logger.info_once("FlashInfer QLI hit: GLM-5.3 PA128, transient MXFP8 pages", scope="process")
    if live == tokens:
        return indices
    # The shared top-k buffer and subsequent QSFA use the padded T dimension.
    # Only the active prefix is defined by the FI kernel. Publish -1 elsewhere.
    result = indices.new_empty((tokens, 1, 2048))
    result[:live].copy_(indices)
    result[live:].fill_(-1)
    return result
