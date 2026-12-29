# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt DSA arguments to the installed MixedQuantSparseFlashMla operators.

Three paths share the MixedQuantSparseFlashMla (cann_ops_transformer) operator:

* TurboQuant (quant_mode=3): ``mixed_quant_sparse_flash_mla_turboquant`` /
  ``mixed_quant_sparse_flash_mla_metadata_turboquant`` (see
  vllm_ascend/quantization/methods/kv_cache/turboquant.py).
* DSV4 FP8 (quant_mode=1): ``mixed_quant_sparse_flash_mla_fp8`` /
  ``mixed_quant_sparse_flash_mla_metadata_fp8``, adapted from
  the former ``npu_kv_quant_sparse_attn_sharedkv`` path.
* A3 INT8 CSA (quant_mode=1): ``mixed_quant_sparse_flash_mla_int8`` /
  ``mixed_quant_sparse_flash_mla_metadata_int8`` with the INT8 packed cache
  writer.
"""

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module

import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.sparse_flash_mla import (
    _add_compressed_kv_lengths,
    _drop_paged_kv_cu_seqlens,
    _ensure_sinks,
)
from vllm_ascend.models.deepseek_v41.cache_config import INT8_KV_RECORD_BYTES
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
from vllm_ascend.quantization.methods.kv_cache.turboquant import COMPRESS_RATIO
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata


@lru_cache
def _get_mixed_quant_sparse_flash_mla_ops() -> tuple[Callable, Callable]:
    try:
        import_module("cann_ops_transformer")
        namespace = torch.ops.cann_ops_transformer
        return namespace.mixed_quant_sparse_flash_mla, namespace.mixed_quant_sparse_flash_mla_metadata
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "MixedQuantSparseFlashMla requires cann_ops_transformer from a matching ops-transformer package."
        ) from exc


def _adapt(kwargs):
    kwargs.pop("device", None)
    kwargs.pop("kv_quant_mode", None)
    kwargs.pop("tile_size", None)
    # This adapter is selected only for DeepSeek V4 C4 TurboQuant pages.
    # Keep the operator's compressed-length arithmetic in that mode even when
    # a lightweight caller omits the generic DSA ``cmp_ratio`` argument.
    kwargs.update(quant_mode=3, rope_head_dim=64, cmp_ratio=COMPRESS_RATIO, layout_kv="PA_BBND")
    if "seqused_kv" in kwargs:
        kwargs["seqused_ori_kv"] = kwargs.pop("seqused_kv")
    if "max_seqlen_kv" in kwargs:
        kwargs["max_seqlen_ori_kv"] = kwargs.pop("max_seqlen_kv")
    _drop_paged_kv_cu_seqlens(kwargs)


def mixed_quant_sparse_flash_mla_metadata_turboquant(**kwargs):
    _adapt(kwargs)
    # Metadata requires explicit compressed lengths; fused TQ attention derives them.
    _add_compressed_kv_lengths(kwargs)
    _, metadata_op = _get_mixed_quant_sparse_flash_mla_ops()
    return metadata_op(**kwargs)


def mixed_quant_sparse_flash_mla_turboquant(q, **kwargs):
    _adapt(kwargs)
    _ensure_sinks(kwargs)
    attention_op, _ = _get_mixed_quant_sparse_flash_mla_ops()
    return attention_op(q, **kwargs)


# ---------------------------------------------------------------------------
# DSV4 FP8 quantMode=1 adapter
# ---------------------------------------------------------------------------


def _has_cmp(kw):
    return bool(kw.get("has_cmp_kv", int(kw.get("cmp_ratio", 1)) > 1))


def _split_seqused(seqused, ratio, has_cmp):
    if not has_cmp:
        return None, None
    return seqused // ratio, seqused % ratio


def _fullcov_sparse_indices(si, max_used):
    """True when the sparse indices cover the whole KV range.

    ``max_used`` is the per-sequence KV length limit as a host int
    (``max(seqused_kv)``). Callers already hold it as ``max_seqlen_kv``
    derived from the CPU sequence lengths, so no NPU-to-CPU tensor
    migration is needed for the coverage decision.
    """
    if si is None:
        return False
    valid = si[si >= 0]
    if valid.numel() == 0:
        return False
    return valid.numel() >= max_used and int(valid.max().item()) >= max_used - 1


# ---------------------------------------------------------------------------
# metadata op
# ---------------------------------------------------------------------------


def mq_meta_adapter(kw):
    # quantMode=1 (FP8): keep the operator's per-mode layout; the generic DSA
    # ``layout_kv`` argument is rewritten to the paged PA_BBND contract.
    kw.pop("device", None)
    kw.pop("kv_quant_mode", None)
    kw.pop("tile_size", None)
    kw.update(quant_mode=1, layout_kv="PA_BBND")
    # ``has_ori_kv``/``has_cmp_kv`` are host booleans, not tensors; the op
    # rejects tensors for them.
    kw["has_ori_kv"] = bool(kw.get("has_ori_kv", True))
    kw["has_cmp_kv"] = _has_cmp(kw)
    ratio = max(int(kw.get("cmp_ratio", 1)), 1)
    cmp_len, residual = _split_seqused(kw["seqused_kv"], ratio, kw["has_cmp_kv"])
    # max(cmp_len) == max(seqused) // ratio for floor division, and
    # max_seqlen_kv is the host int max(seqused_kv) supplied by the caller
    # (derived from the CPU sequence lengths), so no NPU-to-CPU sync is
    # needed here. Graph-capture warmup may omit the key; fall back to the
    # old device-free 0, keeping the previous .item() path's behavior.
    max_cmp = max(int(kw.get("max_seqlen_kv", 0)) // ratio, 1) if kw["has_cmp_kv"] else 0
    kw.update(
        num_heads_kv=int(kw.get("num_heads_kv", 1)),
        seqused_ori_kv=kw["seqused_kv"],
        seqused_cmp_kv=cmp_len,
        cmp_residual_kv=residual,
        max_seqlen_ori_kv=int(kw["max_seqlen_kv"]),
        max_seqlen_cmp_kv=max_cmp,
        ori_topk=0,
        cmp_topk=int(kw.get("cmp_topk", 0)),
        rope_head_dim=int(kw.get("rope_head_dim", 64)),
        cmp_ratio=ratio,
        ori_mask_mode=int(kw.get("ori_mask_mode", 4)),
        cmp_mask_mode=3 if kw["has_cmp_kv"] else 0,
        ori_win_left=int(kw.get("ori_win_left", 0)),
        ori_win_right=int(kw.get("ori_win_right", 0)),
        layout_q=kw.get("layout_q", "TND"),
    )
    # ``seqused_kv`` is the caller-facing DSA name; the op reads the split
    # ``*_ori_kv``/``*_cmp_kv`` names instead.
    kw.pop("seqused_kv", None)
    kw.pop("max_seqlen_kv", None)
    # Explicit per-branch topk lengths are unused in this mode.
    kw.update(ori_topk_length=None, cmp_topk_length=None)
    # Keep the op-facing optionals explicit (None), matching the operator's
    # schema defaults and the prior full-dict contract.
    kw.update(seqused_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None)
    # cu_seqlens_q stays for the fused attention kernel.
    kw["cu_seqlens_q"] = kw.get("cu_seqlens_q")


def mixed_quant_sparse_flash_mla_metadata_fp8(**kw):
    mq_meta_adapter(kw)
    _, meta_op = _get_mixed_quant_sparse_flash_mla_ops()
    return meta_op(**kw)


# ---------------------------------------------------------------------------
# attention op
# ---------------------------------------------------------------------------


def mq_attn_adapter(q, kw):
    kw.pop("device", None)
    kw.pop("kv_quant_mode", None)
    kw.pop("tile_size", None)
    kw.update(quant_mode=1, layout_kv="PA_BBND")
    ratio = max(int(kw.get("cmp_ratio", 1)), 1)
    has_cmp = ratio > 1 and kw.get("cmp_kv") is not None
    cmp_len, residual = _split_seqused(kw["seqused_kv"], ratio, has_cmp)
    if not has_cmp:
        kw.pop("cmp_block_table", None)
        kw.pop("cmp_kv", None)
        kw.pop("cmp_sparse_indices", None)
        kw.pop("cmp_mask_mode", None)
    win_r = int(kw.get("ori_win_right", 0))
    osi = kw.get("ori_sparse_indices")
    if osi is not None:
        # Full coverage: the new op derives attention from the window instead.
        # The coverage check needs the batch total on the host, so it only
        # runs outside graph capture (vision prefill, executed eagerly).
        # Inside CUDA-graph capture the DSpark draft window from kwargs is
        # equivalent: the sliding window clips at the sequence start, so a
        # short sequence gets full coverage either way.
        # max_seqlen_kv is the host int max(seqused_kv); the window right
        # edge at max_seqlen_kv - 1 covers every sequence's KV (per-sequence
        # KV is independently addressed), so no NPU-to-CPU sync is needed
        # here either. Graph-capture warmup may not supply max_seqlen_kv, so
        # keep the lookup inside the non-capturing branch.
        if not torch.npu.is_current_stream_capturing():
            max_kv = kw.get("max_seqlen_kv")
            if max_kv is not None and _fullcov_sparse_indices(osi, int(max_kv)):
                win_r = int(q.shape[0]) - 1
        # Original indices are never passed: the new op derives attention
        # from the window (ori_mask_mode) instead.
        kw.pop("ori_sparse_indices", None)
    kw.update(
        seqused_ori_kv=kw["seqused_kv"],
        seqused_cmp_kv=cmp_len,
        cmp_residual_kv=residual,
        ori_topk_length=None,
        cmp_topk_length=None,
        quant_mode=1,
        rope_head_dim=int(kw.get("rope_head_dim", 64)),
        cmp_ratio=ratio,
        ori_mask_mode=int(kw.get("ori_mask_mode", 4)),
        cmp_mask_mode=3 if has_cmp else 0,
        ori_win_left=int(kw.get("ori_win_left", 0)),
        ori_win_right=win_r,
        layout_q=kw.get("layout_q", "TND"),
        topk_value_mode=1,
        return_softmax_lse=False,
    )
    # ``seqused_kv`` is the caller-facing DSA name; the op reads the split
    # ``*_ori_kv``/``*_cmp_kv`` names instead.
    kw.pop("seqused_kv", None)
    kw.pop("max_seqlen_kv", None)
    # Keep the op-facing optionals explicit (None), matching the operator's
    # schema defaults and the prior full-dict contract.
    kw.update(
        seqused_q=None,
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        ori_sparse_indices=None,
        metadata=kw.get("metadata"),
    )
    # cu_seqlens_q stays for the fused attention kernel.
    kw["cu_seqlens_q"] = kw.get("cu_seqlens_q")


def mixed_quant_sparse_flash_mla_fp8(q, **kw):
    mq_attn_adapter(q, kw)
    attention_op, _ = _get_mixed_quant_sparse_flash_mla_ops()
    out, lse = attention_op(q, **kw)
    return out, lse


INT8_NOPE_HEAD_DIM = 448
INT8_ROPE_HEAD_DIM = 64
INT8_QUANT_GROUP_SIZE = 64
INT8_NOPE_GROUPS = INT8_NOPE_HEAD_DIM // INT8_QUANT_GROUP_SIZE
# Byte layout inside one record: rope bf16 | nope int8 | group bf16 scales | padding.
INT8_ROPE_BYTES = INT8_ROPE_HEAD_DIM * 2
INT8_NOPE_START = INT8_ROPE_BYTES
INT8_NOPE_END = INT8_NOPE_START + INT8_NOPE_HEAD_DIM
INT8_SCALE_BF16_START = INT8_NOPE_END // 2
INT8_SCALE_BF16_END = INT8_SCALE_BF16_START + INT8_NOPE_GROUPS
INT8_METADATA_SIZE_LEGACY = 2048


@lru_cache(maxsize=None)
def metadata_size_int8(device: torch.device | None = None) -> int:
    """Return the SMLA metadata element count the installed CANN allocates."""
    try:
        from cann_ops_transformer.ops.attention.mixed_quant_sparse_flash_mla.mixed_quant_sparse_flash_mla import (
            _get_smla_metadata_size,
        )

        probed = int(_get_smla_metadata_size(device or torch.device("npu:0")))
    except (ImportError, AttributeError, RuntimeError, TypeError):  # pragma: no cover
        return INT8_METADATA_SIZE_LEGACY
    return probed if probed > 0 else INT8_METADATA_SIZE_LEGACY


def pack_kv_int8(values: torch.Tensor) -> torch.Tensor:
    """Quantize one RoPE-applied latent row set into 608-byte INT8 records."""
    if values.ndim != 2 or values.shape[-1] != INT8_NOPE_HEAD_DIM + INT8_ROPE_HEAD_DIM:
        raise ValueError(f"INT8 CSA expects [tokens, 512], got {tuple(values.shape)}")
    tokens = values.shape[0]
    nope = values[:, :INT8_NOPE_HEAD_DIM].float().contiguous()
    rope = values[:, INT8_NOPE_HEAD_DIM:].to(torch.bfloat16).contiguous()
    groups = nope.view(tokens, INT8_NOPE_GROUPS, INT8_QUANT_GROUP_SIZE)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-8)
    scale = (amax / 127.0).to(torch.bfloat16)
    quantized = (
        torch.round(groups / scale.float().unsqueeze(-1))
        .clamp(-127, 127)
        .to(torch.int8)
    )

    packed = torch.zeros((tokens, INT8_KV_RECORD_BYTES), dtype=torch.int8, device=values.device)
    packed_u8 = packed.view(torch.uint8)
    packed_bf16 = packed.view(torch.bfloat16)
    packed_bf16[:, :INT8_ROPE_HEAD_DIM] = rope
    packed_u8[:, INT8_NOPE_START:INT8_NOPE_END] = quantized.reshape(tokens, INT8_NOPE_HEAD_DIM).view(
        torch.uint8
    )
    packed_bf16[:, INT8_SCALE_BF16_START:INT8_SCALE_BF16_END] = scale
    return packed


@triton.jit(do_not_specialize=["tokens", "width"])
def _write_packed_cache_int8(
    cache,
    updates,
    slots,
    tokens,
    width,
    pages: tl.constexpr,
    page_size: tl.constexpr,
    page_stride: tl.constexpr,
    row_stride: tl.constexpr,
    update_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    columns: tl.constexpr,
):
    columns_idx = tl.arange(0, columns)
    for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
        first = tl.load(slots + token * slot_stride).to(tl.int64)
        block = first // page_size
        offset = first % page_size
        if (first >= 0) & (block < pages) & (offset >= 0) & (offset < page_size):
            value = tl.load(updates + token * update_stride + columns_idx, columns_idx < width, other=0)
            address = block * page_stride + offset * row_stride + columns_idx
            tl.store(cache + address, value, columns_idx < width)


def _smla_window(ori_mask_mode: int, win_left: int, win_right: int) -> tuple[int, int]:
    """Sliding bounds handed to the operator; only mask 4 uses a real window."""
    if ori_mask_mode != 4:
        return -1, -1
    return win_left, win_right


def _write_packed_cache_tensor_int8(cache: torch.Tensor, updates: torch.Tensor, slots: torch.Tensor) -> None:
    """Write packed rows while preserving the allocator's physical-page stride.

    Target SWA caches arrive as ``[pages, page_size, 1, width]``. A DSpark draft
    cache is a single-batch view whose trailing head axis has already been
    dropped, so it shows up as ``[pages, page_size, width]``. Normalize both to
    the same kernel contract instead of rejecting the draft shape.
    """
    if cache.ndim not in (3, 4):
        raise ValueError("Cache must be [pages, page_size, (1,) width] with contiguous rows")
    if cache.ndim == 4 and cache.shape[2] != 1:
        raise ValueError("Cache must be [pages, page_size, 1, width] with contiguous rows")
    if cache.stride(-1) != 1:
        raise ValueError("Cache rows must be contiguous in the last dimension")
    pages, page_size = cache.shape[:2]
    if updates.ndim != 2 or updates.shape[-1] != cache.shape[-1]:
        raise ValueError("Packed updates must be [tokens, cache_width]")
    if updates.dtype != cache.dtype or updates.stride(-1) != 1:
        raise ValueError("Packed updates must match the cache dtype and be row-contiguous")
    if slots.ndim != 1 or slots.shape[0] != updates.shape[0]:
        raise ValueError("Slots must be one-dimensional with one entry per update row")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Slots must be int32 or int64")
    tokens = updates.shape[0]
    if tokens == 0:
        return
    _write_packed_cache_int8[(min(get_vectorcore_num(), tokens),)](
        cache,
        updates,
        slots,
        tokens,
        cache.shape[-1],
        pages,
        page_size,
        cache.stride(0),
        cache.stride(1),
        updates.stride(0),
        slots.stride(0),
        triton.next_power_of_2(cache.shape[-1]),
        multibuffer=False,
    )


def write_attention_cache_int8(
    cache: torch.Tensor,
    flat_slots: torch.Tensor,
    values: torch.Tensor,
    *,
    kind: str,
) -> None:
    """Pack one SWA/compressed latent batch and scatter it into the INT8 cache."""
    if kind not in ("win", "cmp"):
        raise ValueError(f"unsupported INT8 cache kind: {kind}")
    packed = pack_kv_int8(values)
    slots = flat_slots[: packed.shape[0]].contiguous()
    _write_packed_cache_tensor_int8(cache, packed, slots)


def pad_sparse_indices(indices: torch.Tensor, topk: int) -> torch.Tensor:
    """Convert V4.1's compact [T, K] selection into SMLA [T, 1, topk]."""
    if indices.shape[-1] < topk:
        indices = torch.nn.functional.pad(indices, (0, topk - indices.shape[-1]), value=-1)
    return indices[:, None, :].to(torch.int32).contiguous()


def mixed_quant_sparse_flash_mla_int8(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    cmp_kv: torch.Tensor | None,
    metadata,
    compressed_indices: torch.Tensor | None,
    *,
    window_size: int,
    sinks: torch.Tensor | None,
    softmax_scale: float,
    compressed_lengths: torch.Tensor | None = None,
    compress_ratio: int = 1,
    index_topk: int | None = None,
) -> torch.Tensor:
    """Run the INT8 CSA operator for one layer.

    ``cmp_kv=None`` is a pure SWA layer and runs the ori-only contract.
    """
    attention_op, _ = _get_mixed_quant_sparse_flash_mla_ops()

    task_metadata = metadata.swa.smla_metadata
    if task_metadata is None:
        raise RuntimeError("INT8 CSA metadata was not built")
    wait_for_device_metadata(DeviceMetadataStage.ATTENTION, id(task_metadata))

    has_cmp = cmp_kv is not None
    num_reqs = metadata.swa.num_reqs
    ori_block_table = metadata.swa.block_table[:num_reqs]
    ori_seq_lens = metadata.swa.seq_lens[:num_reqs]
    if metadata.swa.replay_block_table is not None:
        # Bounded replay keeps only the retained SWA prefix in the cache;
        # rebase the original KV view exactly as the bf16 fallback does.
        ori_kv = ori_kv[metadata.swa.replay_cache_blocks, metadata.swa.replay_cache_offsets]
        ori_kv = ori_kv.reshape(-1, metadata.swa.storage_block_size, 1, ori_kv.shape[-1])
        ori_block_table = metadata.swa.replay_block_table[:num_reqs]
        ori_seq_lens = metadata.swa.replay_seq_lens[:num_reqs]

    cmp_kwargs = {"cmp_ratio": 1}
    if has_cmp:
        if compressed_indices is None:
            raise ValueError("INT8 CSA requires compressed indices")
        topk = index_topk if index_topk is not None else compressed_indices.shape[-1]
        cmp_residual = metadata.attention.cmp_residual
        cmp_kwargs = {
            "cmp_kv": cmp_kv,
            "cmp_sparse_indices": pad_sparse_indices(compressed_indices, topk),
            "cmp_block_table": metadata.attention.block_table[:num_reqs],
            "seqused_cmp_kv": metadata.attention.cache_seq_lens[:num_reqs],
            "cmp_residual_kv": (
                None if compress_ratio == 1 or cmp_residual is None else cmp_residual[:num_reqs]
            ),
            "cmp_ratio": compress_ratio,
            "cmp_mask_mode": 3,
            "cmp_topk_length": compressed_lengths,
        }

    ori_mask_mode = metadata.swa.ori_mask_mode
    win_left, win_right = _smla_window(ori_mask_mode, metadata.swa.ori_win_left, metadata.swa.ori_win_right)
    output, _ = attention_op(
        q,
        quant_mode=1,
        ori_kv=ori_kv,
        ori_block_table=ori_block_table,
        cu_seqlens_q=metadata.swa.query_start_loc[: num_reqs + 1],
        seqused_ori_kv=ori_seq_lens,
        sinks=None if sinks is None else sinks.detach().float().contiguous(),
        metadata=task_metadata,
        rope_head_dim=INT8_ROPE_HEAD_DIM,
        softmax_scale=softmax_scale,
        ori_mask_mode=ori_mask_mode,
        ori_win_left=win_left,
        ori_win_right=win_right,
        layout_q="TND",
        layout_kv="PA_BBND",
        topk_value_mode=1,
        return_softmax_lse=False,
        **cmp_kwargs,
    )
    return output


def mixed_quant_sparse_flash_mla_metadata_int8(
    *,
    num_heads_q: int,
    head_dim: int,
    num_reqs: int,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    cmp_seq_lens: torch.Tensor | None = None,
    cmp_residual: torch.Tensor | None = None,
    max_seqlen_q: int,
    max_seqlen_ori_kv: int,
    max_seqlen_cmp_kv: int = 0,
    index_topk: int = 0,
    compress_ratio: int = 1,
    ori_mask_mode: int,
    ori_win_left: int,
    ori_win_right: int,
    has_cmp_kv: bool = True,
) -> torch.Tensor:
    """Build the fixed launch metadata for the A3 INT8 path.

    ``has_cmp_kv=False`` is the pure-SWA ori-only contract.
    """
    _, metadata_op = _get_mixed_quant_sparse_flash_mla_ops()

    cmp_kwargs = (
        {
            "seqused_cmp_kv": cmp_seq_lens,
            "cmp_residual_kv": None if compress_ratio == 1 else cmp_residual,
            "max_seqlen_cmp_kv": max_seqlen_cmp_kv,
            "cmp_topk": index_topk,
            "cmp_ratio": compress_ratio,
            "cmp_mask_mode": 3,
            "has_cmp_kv": True,
        }
        if has_cmp_kv
        else {
            "max_seqlen_cmp_kv": 0,
            "cmp_topk": 0,
            "cmp_ratio": 1,
            "cmp_mask_mode": 0,
            "has_cmp_kv": False,
        }
    )
    win_left, win_right = _smla_window(ori_mask_mode, ori_win_left, ori_win_right)
    return metadata_op(
        num_heads_q,
        1,
        head_dim,
        1,
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=seq_lens,
        batch_size=num_reqs,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_ori_kv=max_seqlen_ori_kv,
        rope_head_dim=INT8_ROPE_HEAD_DIM,
        ori_mask_mode=ori_mask_mode,
        ori_win_left=win_left,
        ori_win_right=win_right,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        **cmp_kwargs,
    )

