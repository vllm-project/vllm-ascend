# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from typing import Any

import torch

from vllm_ascend.utils import enable_custom_op


@lru_cache
def _get_sparse_flash_mla_ops() -> tuple[Callable, Callable]:
    """Load SparseFlashMla operators without importing vllm_ascend.ops."""
    try:
        import_module("cann_ops_transformer")
        namespace = torch.ops.cann_ops_transformer
        return namespace.sparse_flash_mla, namespace.sparse_flash_mla_metadata
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "DeepSeek-V4 paged KV requires SparseFlashMla and its Metadata op from the matching CANN toolkit."
        ) from exc


@lru_cache
def _get_eager_sharedkv_ops(device: torch.device) -> tuple[Callable, Callable]:
    # A2/A3's directly registered binding allocates one 1024-entry plan page.
    # A stream can reduce the available cores but cannot increase that size.
    from vllm_ascend.attention.utils import SPARSE_FLASH_MLA_PLAN_ALIGNMENT, get_sparse_flash_mla_plan_buffer_size

    if (
        device.type == "npu"
        and enable_custom_op()
        and get_sparse_flash_mla_plan_buffer_size(device) == SPARSE_FLASH_MLA_PLAN_ALIGNMENT
    ):
        ops = torch.ops._C_ascend
        if hasattr(ops, "npu_sparse_flash_mla_cann") and hasattr(ops, "npu_sparse_flash_mla_metadata_cann"):
            return ops.npu_sparse_flash_mla_cann, ops.npu_sparse_flash_mla_metadata_cann
    return _get_sparse_flash_mla_ops()


def _get_sharedkv_ops(input_tensor: torch.Tensor | None) -> tuple[Callable, Callable]:
    # Graph converters are registered against the toolkit's operator names.
    if torch.compiler.is_compiling() or input_tensor is None:
        return _get_sparse_flash_mla_ops()
    return _get_eager_sharedkv_ops(input_tensor.device)


def _add_compressed_kv_lengths(kwargs: dict[str, Any]) -> None:
    cmp_ratio = kwargs.get("cmp_ratio") or 0
    seqused_ori_kv = kwargs.get("seqused_ori_kv")
    if cmp_ratio <= 1 or seqused_ori_kv is None:
        return
    if "seqused_cmp_kv" not in kwargs:
        kwargs["seqused_cmp_kv"] = seqused_ori_kv // cmp_ratio
    if "cmp_residual_kv" not in kwargs:
        kwargs["cmp_residual_kv"] = seqused_ori_kv % cmp_ratio
    if kwargs.get("max_seqlen_cmp_kv") is None and kwargs.get("max_seqlen_ori_kv") is not None:
        kwargs["max_seqlen_cmp_kv"] = kwargs["max_seqlen_ori_kv"] // cmp_ratio


def _drop_paged_kv_cu_seqlens(kwargs: dict[str, Any]) -> None:
    """Drop KV cu_seqlens; SparseFlashMla only accepts them when layout_kv is TND.

    This adapter always uses PA_BBND paged cache. Passing cu_seqlens_ori_kv or
    cu_seqlens_cmp_kv raises EZ0037 from aclnnSparseFlashMla.
    """
    kwargs.pop("cu_seqlens_ori_kv", None)
    kwargs.pop("cu_seqlens_cmp_kv", None)


def _prepare_metadata_kwargs(kwargs: dict[str, Any]) -> None:
    kwargs.pop("device", None)
    kwargs.pop("kv_quant_mode", None)
    # This adapter is only selected for the BF16 paged-KV path. SparseFlashMla
    # accepts PA_BBND for this cache; PA_ND belongs to the FP8 quantized op.
    kwargs["layout_kv"] = "PA_BBND"
    if "seqused_kv" in kwargs:
        kwargs["seqused_ori_kv"] = kwargs.pop("seqused_kv")
    if "max_seqlen_kv" in kwargs:
        kwargs["max_seqlen_ori_kv"] = kwargs.pop("max_seqlen_kv")
    _drop_paged_kv_cu_seqlens(kwargs)
    _add_compressed_kv_lengths(kwargs)


def sparse_flash_mla_metadata(**kwargs):
    """Adapt existing DSA metadata kwargs to SparseFlashMla BF16 KV."""
    _prepare_metadata_kwargs(kwargs)
    _, metadata_op = _get_sparse_flash_mla_ops()
    return metadata_op(**kwargs)


def sharedkv_flash_mla_metadata(**kwargs):
    """Build the A2/A3 plan using the TND query offsets supplied by DSA."""
    # DSA's seqused_q is an empty placeholder. cu_seqlens_q carries the
    # actual lengths; do not pass a second, empty query description.
    kwargs.pop("seqused_q", None)
    _prepare_metadata_kwargs(kwargs)
    # The toolkit treats an absent/None metadata attribute as its schema default.
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    kwargs.setdefault("cmp_ratio", 1)
    _, metadata_op = _get_sharedkv_ops(kwargs.get("cu_seqlens_q"))
    return metadata_op(**kwargs)


def sharedkv_flash_mla(q: torch.Tensor, **kwargs):
    """Run A2/A3 paged attention with logical indices and its matching plan."""
    kwargs["layout_kv"] = "PA_BBND"
    kwargs["topk_value_mode"] = 1
    kwargs["seqused_ori_kv"] = kwargs.pop("seqused_kv")
    _drop_paged_kv_cu_seqlens(kwargs)
    _add_compressed_kv_lengths(kwargs)
    _ensure_sinks(kwargs)
    kwargs.setdefault("cmp_ratio", 1)
    attention_op, _ = _get_sharedkv_ops(q)
    return attention_op(q, **kwargs)


def _ensure_sinks(kwargs: dict[str, Any]) -> None:
    """Reject calls that omit the required per-head sinks tensor.

    SparseFlashMla needs a per-head float32 sinks tensor and the caller must
    own it. A tensor allocated here would only be referenced by these kwargs,
    so ACL Graph capture bakes in an address that the allocator reuses as soon
    as the call returns; replaying that graph then reads freed memory and traps
    inside the kernel (507011). Device errors are reported asynchronously, so
    the failure surfaces at an unrelated synchronize() rather than at the
    operator that caused it, which makes it very hard to attribute.
    """
    if kwargs.get("sinks") is None:
        raise ValueError(
            "SparseFlashMla requires a caller-owned per-head sinks tensor; "
            "allocating one here would not survive ACL Graph capture."
        )


def _fullcov_sparse_indices(si: torch.Tensor, max_used: int) -> bool:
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


def sparse_flash_mla(q: torch.Tensor, **kwargs):
    """Adapt existing DSA attention kwargs to SparseFlashMla BF16 KV."""
    kwargs.pop("kv_quant_mode", None)
    kwargs.pop("tile_size", None)
    kwargs.pop("rope_head_dim", None)
    kwargs["layout_kv"] = "PA_BBND"
    # Window assignment mirrors the FP8 mixed-quant adapter of #18808: the
    # caller's values pass through unchanged; only a full-coverage index set
    # widens the right edge (the coverage decision needs a host sync, which
    # only eager mode allows — the BF16 DSA path runs enforce_eager). Vision
    # indices are still passed to this op, so their span semantics never rely
    # on the widened window.
    win_r = int(kwargs.get("ori_win_right", 0))
    # DSpark draft (decode, borrow mode) passes physical indices that this op
    # cannot execute on A5 (kernel trap 507015). The draft metadata is already
    # built with non-causal tiling and the caller supplies the DSpark window,
    # so the indices are redundant: drop them and derive attention from the
    # window, exactly like the FP8 mixed-quant adapter. Vision prefill also
    # passes indices, but always as a prefill call (cu_seqlens_ori_kv set by
    # the prefill extra kwargs), and its span-level bidirectionality genuinely
    # needs them, so those pass through unchanged.
    if kwargs.get("ori_sparse_indices") is not None and kwargs.get("cu_seqlens_ori_kv") is None:
        draft_indices = kwargs.pop("ori_sparse_indices")
        max_kv = kwargs.get("max_seqlen_kv")
        if max_kv is not None and _fullcov_sparse_indices(draft_indices, int(max_kv)):
            win_r = int(q.shape[0]) - 1
    kwargs["ori_win_left"] = int(kwargs.get("ori_win_left", 0))
    kwargs["ori_win_right"] = win_r
    if "seqused_kv" in kwargs:
        kwargs["seqused_ori_kv"] = kwargs.pop("seqused_kv")
    _drop_paged_kv_cu_seqlens(kwargs)
    _add_compressed_kv_lengths(kwargs)
    _ensure_sinks(kwargs)
    attention_op, _ = _get_sparse_flash_mla_ops()
    return attention_op(q, **kwargs)


# HIF8 per-tensor quantized sparse MLA (aclnnQuantSparseFlashMla,
# Ascend 950PR/950DT only): sparse MLA attention over per-tensor
# HIF8-quantized Q and latent KV. ``quant_sparse_flash_mla_metadata``
# (aclnnQuantSparseFlashMlaMetadata) must be invoked first to produce the
# 2048-int32 core-split plan the main operator requires. HIF8 payloads are
# passed as ``torch.uint8`` tensors carrying raw HIFLOAT8 bit patterns; the
# operators identify them through ``quant_mode=1``.

# quant_mode=1: Q, K and V are all per-tensor quantized to hifloat8.
HIF8_QUANT_MODE = 1
# The quant operator's fixed metadata (core-split plan) size, in int32 words.
# Mirrors QSMLA_METADATA_SIZE in the operator package.
SMLA_QUANT_METADATA_SIZE = 2048


@lru_cache
def _get_quant_sparse_flash_mla_ops() -> tuple[Callable, Callable]:
    """Load the QuantSparseFlashMla operators without importing vllm_ascend.ops."""
    try:
        import_module("cann_ops_transformer")
        namespace = torch.ops.cann_ops_transformer
        return namespace.quant_sparse_flash_mla, namespace.quant_sparse_flash_mla_metadata
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "HIF8 C8 sparse MLA on Ascend 950PR/950DT requires QuantSparseFlashMla from a matching CANN toolkit."
        ) from exc


def quant_sparse_flash_mla_metadata(**kwargs):
    """Build the core-split plan for the HIF8 quantized sparse MLA operator."""
    _, metadata_op = _get_quant_sparse_flash_mla_ops()
    return metadata_op(**kwargs)


def quant_sparse_flash_mla(q: torch.Tensor, **kwargs):
    """Run sparse MLA attention over HIF8-quantized Q and latent KV."""
    attention_op, _ = _get_quant_sparse_flash_mla_ops()
    return attention_op(q, HIF8_QUANT_MODE, **kwargs)
