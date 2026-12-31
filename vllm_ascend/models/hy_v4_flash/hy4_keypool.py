"""HY4 Prefill and Decode adapters for FlashInfer-Ascend KeyPoolNorm and PoolKeyIndexer on A5."""

import os
from functools import lru_cache

import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

# Match the FlashInfer PoolKeyIndexer and metadata operator limits.
PKI_MAX_QUERY_ROWS = 32768
PKI_MAX_POOLS = 262144
PKI_MAX_TABLE_WIDTH = 16384
PKI_MAX_PHYSICAL_PAGES = 2**24


@lru_cache(maxsize=2)
def _flashinfer_ops_available(*operators: str) -> bool:
    """Probe optional public APIs without running kernels or hiding execution errors."""
    try:
        import flashinfer
    except ModuleNotFoundError as exc:
        if exc.name != "flashinfer":
            raise
        logger.warning_once("FlashInfer is not installed; HY4 uses the existing KeyPool and indexer paths.")
        return False

    namespace = getattr(flashinfer, "hy_v4", None)
    missing = [name for name in operators if not callable(getattr(namespace, name, None))]
    if missing:
        logger.warning_once(
            "FlashInfer HY4 operators %s are unavailable; using the existing path for this component.",
            ", ".join(missing),
        )
        return False
    return True


def keypool_enabled():
    return _flashinfer_ops_available("key_pool_norm")


def pki_enabled():
    return _flashinfer_ops_available("pool_key_indexer", "pool_key_indexer_metadata")


@lru_cache(maxsize=1)
def _has_dynamic_pki_schedule():
    # An external AOT package can differ from the installed Python definitions.
    if os.environ.get("FLASHINFER_AOT_PATHS"):
        return False
    from flashinfer.operators.models.hy_v4.pool_key_indexer import operator as pki
    from flashinfer.operators.models.hy_v4.pool_key_indexer_metadata import operator as plan

    # The legacy native status buffer has 32 rows. The dynamic-core ABI
    # sizes it from MAX_CORE_GROUPS in both the host tiler and Python runner.
    groups = getattr(pki, "MAX_CORE_GROUPS", 0)
    if groups <= 32 or getattr(pki, "STATUS_SHAPE", None) != (groups, 16):
        return False
    # Query the wheel's own Q8 planner without launching either NPU operator.
    lengths = torch.empty(1, dtype=torch.int32, device="cpu")
    _, attrs, _ = plan.OPERATOR.metadata(
        16, 2048, 4, lengths, seqused_k=lengths, max_seqlen_q=8, max_seqlen_k=2048, layout_k="PA_BBND"
    )
    return not (attrs["length_mask"] & plan.GENERAL)


def _supports_pki_schedule(device, rows, pools):
    return (pools < 2048 or 16 < rows <= 256 or rows % 256 == 0) and (
        _has_dynamic_pki_schedule() or torch.npu.get_device_properties(device).cube_core_num >= 32
    )


def pool_complete_groups(raw, wk, gate, ape, *, gamma=None, eps=1e-6, rope=None):
    """Decode optionally rotates the RMS-normalized keys before the final BF16 cast."""
    from flashinfer import hy_v4

    groups, ratio, width = raw.shape
    assert ratio == 4 and width == 128
    assert wk.shape == gate.shape == (128, 128)
    hidden = raw.reshape(1, groups * ratio, width).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    cos, sin = (None, None) if rope is None else (rope[0].unsqueeze(0).contiguous(), rope[1].unsqueeze(0).contiguous())
    pooled = hy_v4.key_pool_norm(
        hidden,
        wk,
        gate,
        ape,
        cos=cos,
        sin=sin,
        rms_norm_weight=gamma,
        cmp_ratio=ratio,
        norm_eps=eps,
        rotary_mode=1,
        backend="ascendc",
    )
    if gamma is None:
        logger.info_once("HY4 Prefill uses FlashInfer FP32 KeyPoolNorm.")
    elif rope is not None:
        logger.info_once("HY4 Decode uses FlashInfer KeyPoolNorm with fused RMSNorm and RoPE.")
    else:
        logger.info_once("HY4 Decode uses FlashInfer KeyPoolNorm with RMSNorm.")
    return pooled.reshape(groups, width)


@lru_cache(maxsize=1024)
def _pki_metadata(device, stream_handle, rows, groups, tail, heads, ratio, topk):
    from flashinfer import hy_v4

    tails = torch.full((1,), tail, dtype=torch.int32, device=device)
    return hy_v4.pool_key_indexer_metadata(
        heads, topk, ratio, tails, max_seqlen_q=rows, max_seqlen_k=groups, backend="ascendc"
    )


def supports_prefill_pki(query, rows, visible, pool_rows, *, tp_shard, ratio, budget):
    return (
        pki_enabled()
        and is_950()
        and not tp_shard
        and (ratio, budget) == (4, 511)
        and query.shape[-2:] == (16, 128)
        and 1 <= rows <= min(PKI_MAX_QUERY_ROWS, visible)
        and visible // ratio <= min(PKI_MAX_POOLS, pool_rows)
        and (_has_dynamic_pki_schedule() or _supports_pki_schedule(query.device, rows, visible // ratio))
    )


def pool_key_indices(query, weights, packed_pool, visible, ratio, topk):
    from flashinfer import hy_v4

    q, q_scale = query
    k, k_scale = packed_pool
    rows, heads, width = q.shape
    complete, tail = divmod(visible, ratio)
    stream = torch.npu.current_stream(q.device)
    plan = _pki_metadata(q.device, stream.npu_stream, rows, complete, tail, heads, ratio, topk)
    indices, _ = hy_v4.pool_key_indexer(
        q.unsqueeze(0),
        k[:complete].reshape(1, complete, 1, width),
        weights.unsqueeze(0),
        q_scale.unsqueeze(0),
        k_scale[:complete].reshape(1, complete, 1),
        topk,
        ratio,
        plan,
        backend="ascendc",
    )
    logger.info_once("HY4 Prefill uses FlashInfer PoolKeyIndexer and metadata.")
    return indices.reshape(rows, topk)


def supports_decode_keypool(raw, projection, ape, gamma):
    return (
        keypool_enabled()
        and 0 < raw.shape[0] <= (2**32 - 1) // (4 * 128)
        and raw.shape[1:] == (4, 128)
        and raw.dtype == torch.bfloat16
        and projection.dtype == ape.dtype == gamma.dtype == torch.float32
        and projection.is_contiguous()
        and ape.is_contiguous()
        and gamma.is_contiguous()
        and is_950()
    )


def supports_decode_pki(query, pages, table, max_groups, ratio):
    """Check PKI constraints after the batched C8 path has established a 2048-token budget."""
    return (
        pki_enabled()
        and is_950()
        and ratio == 4
        and query.shape[-2:] == (16, 128)
        and pages.dtype == torch.float8_e4m3fn
        and 1 <= pages.shape[0] <= PKI_MAX_PHYSICAL_PAGES
        and 16 <= pages.shape[1] <= 1024
        and pages.shape[1] % 16 == 0
        and table.dtype == torch.int32
        and 1 <= table.shape[1] <= PKI_MAX_TABLE_WIDTH
        and 0 <= max_groups <= PKI_MAX_POOLS
        and _supports_pki_schedule(query.device, query.shape[0], max_groups)
    )
