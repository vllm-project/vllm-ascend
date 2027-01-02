# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the upstream CANN software repository for the full text of the License.


"""Torch dispatcher contracts for the packaged A5 DSV4.1 operators.

Load the operator package lazily so tracing can use fake implementations
without importing the DSL compiler.
"""

from functools import cache
from importlib import import_module

import torch

_CANN_MQSMLA_PACKED_QUANT_MODE = 4
_DSV41_ROPE_HEAD_DIM = 64
_CANN_MQSMLA_REQUIREMENT = (
    "DeepSeek V4.1 packed mixed FP8/FP4 sparse MLA on Ascend A5 requires a CANN weekly "
    "with the cann_ops_transformer mixed_quant_sparse_flash_mla quant_mode=4 route and "
    "its metadata operator; please upgrade CANN."
)


def _smla_quant_mode() -> int:
    """Quant mode of the packaged mixed-quant attention reader (1=A5, 4=delivered)."""
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile

    return int(get_current_hardware_profile().smla_quant_mode)


# The delivered operator package has shipped in two layouts: a flat
# ``ops.<op>`` tree and the categorised ``cann_ops_transformer.ops`` tree.
_DSL_PACKAGE_ROOTS = ("cann_ops_transformer.ops", "ops")
_DSL_CATEGORIES = (
    "",
    "attention.",
    "moe.",
    "mhc.",
    "mc2.",
    "ffn.",
    "gmm.",
    "mamba.",
    "engram.",
    "posembedding.",
)


@cache
def _dsl_attention_takes_out(fn) -> bool:
    """Whether ``fn`` fills the caller's ``out`` and ``lse`` tensors."""
    accepted = _get_accepted_params(fn)
    return accepted is None or {"out", "lse"} <= set(accepted)


_DROPPED_WARNED: dict[int, bool] = {}


V41_METADATA_BUFFER_SIZE = 1024
# Delivered mode-4 plans are longer than the mode-1 layout (2048 elements).
V41_MODE4_METADATA_BUFFER_SIZE = 2048


def _metadata_buffer_size() -> int:
    return V41_MODE4_METADATA_BUFFER_SIZE if _smla_quant_mode() != 1 else V41_METADATA_BUFFER_SIZE


@cache
def _get_accepted_params(fn):
    """Keyword names ``fn`` binds, or ``None`` when it accepts anything.

    Callables that declare ``**kwargs`` and C++ builtins without an
    inspectable signature accept every keyword, so nothing is dropped for
    them and an unknown name fails loudly inside the call.
    """
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return None
    return tuple(params)


def _dsl_call(fn, /, **kwargs):
    """Call a delivered DSL kernel by keyword, dropping params this build lacks.

    Delivered metadata kernels order their leading parameters differently per
    build (some start with the head geometry, not the seqlens), so a positional
    call silently binds the wrong slots. Drop parameters the binding does not
    expose instead of failing the whole call.
    """
    import warnings

    accepted = _get_accepted_params(fn)
    if accepted is None:
        return fn(**kwargs)
    dropped = sorted(k for k in kwargs if k not in accepted)
    if dropped and not _DROPPED_WARNED.get(id(fn)):
        _DROPPED_WARNED[id(fn)] = True
        warnings.warn(
            f"{getattr(fn, '__name__', fn)} does not accept {', '.join(dropped)}; dropping it may change behaviour",
            stacklevel=2,
        )
    return fn(**{k: v for k, v in kwargs.items() if k in accepted})


def _dsl_candidates(leaves: tuple[str, ...]) -> tuple[str, ...]:
    """Prefer the DSL flavour (``<op>.op_dsl.<op>``) over the eager binding."""
    return tuple(
        f"{root}.{category}{leaf}{flavour}"
        for flavour in (".op_dsl", "")
        for root in _DSL_PACKAGE_ROOTS
        for category in _DSL_CATEGORIES
        for leaf in leaves
    )


def _import_dsl_module(candidates: tuple[str, ...], attr: str):
    """Import the first candidate module that exposes ``attr``."""
    last: Exception | None = None
    for candidate in candidates:
        try:
            module = import_module(candidate)
        except (ModuleNotFoundError, RuntimeError) as exc:
            # RuntimeError: the package's binding build failed for that flavour.
            last = exc
            continue
        if hasattr(module, attr):
            return module
    if last is not None:
        raise last
    raise AttributeError(f"no delivered DSL module exposes {attr!r}")


@cache
def _get_dsl_ops(name: str):
    """Load matching compute and metadata APIs from the operator package."""
    suffix = "_dsl" if name in ("quant_lightning_indexer", "quant_sparse_lightning_indexer") else ""
    if _smla_quant_mode() != 1:
        # Delivered builds may version the module (``<op>_v2``), place it in a
        # category, or export metadata beside compute. Prefer the co-located
        # metadata so one build supplies the matching mode-4 schema.
        names = tuple(f"{base}{sfx}" for sfx in dict.fromkeys(("", suffix)) for base in (name, f"{name}_v2"))
        compute = _import_dsl_module(_dsl_candidates(names), name)
        metadata_attr = f"{name}_metadata"
        if hasattr(compute, metadata_attr):
            metadata = compute
        else:
            metadata_leaves = tuple(f"{n}_metadata" for n in names)
            metadata = _import_dsl_module(_dsl_candidates(metadata_leaves) + _dsl_candidates(names), metadata_attr)
        return getattr(compute, name), getattr(metadata, metadata_attr)
    compute = import_module(f"ops.{name}{suffix}")
    metadata = import_module(f"ops.{name}_metadata{suffix}")
    return getattr(compute, name), getattr(metadata, f"{name}_metadata")


@cache
def _get_cann_mqsmla_op():
    """Load the CANN mixed FP8/FP4 dispatcher (its quant_mode=4 route)."""
    try:
        import_module("cann_ops_transformer")
        return torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla.default
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(_CANN_MQSMLA_REQUIREMENT) from exc


@cache
def _get_cann_mqsmla_metadata_op():
    """Load the CANN metadata operator for the packaged task table."""
    try:
        import_module("cann_ops_transformer")
        return torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata.default
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(_CANN_MQSMLA_REQUIREMENT) from exc


@cache
def _get_cann_qli_ops():
    cann_ops = import_module("cann_ops_transformer.ops")
    return cann_ops.quant_lightning_indexer, cann_ops.quant_lightning_indexer_metadata


def _get_qli_ops():
    """Load the indexer pair from the delivered package for this cache mode."""
    if _smla_quant_mode() != 1:
        return _get_dsl_ops("quant_lightning_indexer")
    return _get_cann_qli_ops()


torch.library.define(
    "vllm_ascend::quant_lightning_indexer_metadata",
    "(Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, "
    "Tensor? cmp_residual_k=None, *, int? batch_size=None, int max_seqlen_q=-1, int max_seqlen_k=-1, int "
    "num_heads_q, int num_heads_k, int head_dim, int topk, int mask_mode=0, int cmp_ratio=1, str "
    'layout_q="TND", str layout_k="TND", int candidate_topk_blocks=-1, int candidate_block_size=-1) -> Tensor',
)


torch.library.define(
    "vllm_ascend::quant_lightning_indexer",
    "(Tensor q, Tensor k, Tensor w, Tensor descale_q, Tensor descale_k, int topk, int quant_mode, *, Tensor? "
    "cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, Tensor? "
    "cmp_residual_k=None, Tensor? block_table=None, Tensor? output_idx_offset=None, Tensor? metadata=None, int"
    ' max_seqlen_q=-1, int mask_mode=0, int cmp_ratio=1, str layout_q="TND", str layout_k="TND", bool '
    "return_value=False, int candidate_topk_blocks=-1, int candidate_block_size=-1) -> (Tensor, Tensor, "
    "Tensor, Tensor)",
)


@torch.library.register_fake("vllm_ascend::quant_lightning_indexer_metadata")
def _quant_lightning_indexer_metadata_fake(
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    device = next(
        (t.device for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k) if t is not None), None
    )
    if device is None:
        device = torch.device("npu", torch.npu.current_device())
    return torch.empty((_metadata_buffer_size(),), dtype=torch.int32, device=device)


@torch.library.register_fake("vllm_ascend::quant_lightning_indexer")
def _quant_lightning_indexer_fake(
    q,
    k,
    w,
    descale_q,
    descale_k,
    topk,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    heads = k.shape[1] if layout_k == "TND" else k.shape[2]
    output_shape = (q.shape[0], heads, topk)
    sparse_indices = torch.empty(output_shape, dtype=torch.int32, device=q.device)
    sparse_values_shape = output_shape if return_value else (0,)
    sparse_values = torch.empty(sparse_values_shape, dtype=torch.bfloat16, device=q.device)
    candidate_indices_shape: tuple[int, ...]
    candidate_length_shape: tuple[int, ...]
    if candidate_topk_blocks > 0:
        candidate_indices_shape = (q.shape[0], heads, candidate_topk_blocks)
        candidate_length_shape = (q.shape[0], heads)
    else:
        candidate_indices_shape = (0,)
        candidate_length_shape = (0,)
    candidate_block_indices = torch.empty(candidate_indices_shape, dtype=torch.int32, device=q.device)
    candidate_block_length = torch.empty(candidate_length_shape, dtype=torch.int32, device=q.device)
    return (sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)


@torch.library.impl("vllm_ascend::quant_lightning_indexer", "PrivateUse1")
def _quant_lightning_indexer_impl(
    q,
    k,
    w,
    descale_q,
    descale_k,
    topk,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    """Run QLI through the Torch NPU dispatcher."""
    compute, _ = _get_qli_ops()

    # The CANN QLI API expects E8M0 scales as typed tensors.
    return compute(
        q,
        k,
        w,
        descale_q.view(torch.float8_e8m0fnu),
        descale_k.view(torch.float8_e8m0fnu),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        block_table=block_table,
        output_idx_offset=output_idx_offset,
        metadata=metadata,
        topk=topk,
        quant_mode=quant_mode,
        max_seqlen_q=max_seqlen_q,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
        return_value=return_value,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )


@torch.library.impl("vllm_ascend::quant_lightning_indexer_metadata", "CompositeExplicitAutograd")
def _quant_lightning_indexer_metadata_impl(
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    _, build_metadata = _get_qli_ops()
    if _smla_quant_mode() != 1:
        # Drop only what this delivered build does not expose.
        return _dsl_call(
            build_metadata,
            num_heads_q=num_heads_q,
            num_heads_k=num_heads_k,
            head_dim=head_dim,
            topk=topk,
            quant_mode=5,  # CANN MXFP4 mode
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            layout_q=layout_q,
            layout_k=layout_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
        )

    return build_metadata(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_k=num_heads_k,
        head_dim=head_dim,
        topk=topk,
        quant_mode=5,  # CANN MXFP4 mode
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )


torch.library.define(
    "vllm_ascend::quant_sparse_lightning_indexer_metadata",
    "(Tensor candidate_block_length, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? "
    "seqused_q=None, Tensor? seqused_k=None, Tensor? cmp_residual_k=None, *, int? batch_size=None, int "
    "max_seqlen_q=-1, int max_seqlen_k=-1, int num_heads_q, int num_heads_k, int head_dim, int topk, int "
    'quant_mode, int candidate_block_size, int mask_mode=0, int cmp_ratio=1, str layout_q="TND", str '
    'layout_k="TND") -> Tensor',
)


torch.library.define(
    "vllm_ascend::quant_sparse_lightning_indexer",
    "(Tensor q, Tensor k, Tensor w, Tensor descale_q, Tensor candidate_block_indices, Tensor "
    "candidate_block_length, int topk, int quant_mode, int candidate_block_size, *, Tensor? descale_k=None, "
    "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, "
    "Tensor? cmp_residual_k=None, Tensor? block_table=None, Tensor? output_idx_offset=None, Tensor? "
    'metadata=None, int max_seqlen_q=-1, int mask_mode=0, int cmp_ratio=1, str layout_q="TND", str '
    'layout_k="TND", bool return_value=False) -> (Tensor, Tensor)',
)


@torch.library.register_fake("vllm_ascend::quant_sparse_lightning_indexer_metadata")
def _quant_sparse_lightning_indexer_metadata_fake(
    candidate_block_length,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
    candidate_block_size,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    device = candidate_block_length.device
    return torch.empty((1024,), dtype=torch.int32, device=device)


@torch.library.register_fake("vllm_ascend::quant_sparse_lightning_indexer")
def _quant_sparse_lightning_indexer_fake(
    q,
    k,
    w,
    descale_q,
    candidate_block_indices,
    candidate_block_length,
    topk,
    quant_mode,
    candidate_block_size,
    *,
    descale_k=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    output_shape = (q.shape[0], candidate_block_indices.shape[1], topk)
    sparse_indices = torch.empty(output_shape, dtype=torch.int32, device=q.device)
    sparse_values_shape = output_shape if return_value else (0,)
    sparse_values = torch.empty(sparse_values_shape, dtype=torch.bfloat16, device=q.device)
    return (sparse_indices, sparse_values)


def _quant_sparse_lightning_indexer_impl(
    q,
    k,
    w,
    descale_q,
    candidate_block_indices,
    candidate_block_length,
    topk,
    quant_mode,
    candidate_block_size,
    *,
    descale_k=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
):
    """Run the CANNBotDSL QSLI kernel through the Torch NPU dispatcher."""
    dsl_quant_sparse_lightning_indexer, _ = _get_dsl_ops("quant_sparse_lightning_indexer")
    positional = _takes_key_scale_positionally(dsl_quant_sparse_lightning_indexer)
    if quant_mode in (3, 5):
        # The delivered binding wants typed E8M0 scales, except for its PA_BBND
        # contract, which requires an empty uint8 K scale tensor.
        descale_q = descale_q.view(torch.float8_e8m0fnu)
        if positional and layout_k == "PA_BBND":
            if descale_k is None:
                descale_k = q.new_empty((0,), dtype=torch.uint8)
            elif descale_k.dtype != torch.uint8 or descale_k.numel() != 0:
                raise ValueError("key_dequant_scale must be an empty uint8 tensor for PA_BBND")
        else:
            descale_k = (
                q.new_empty((0,), dtype=torch.float8_e8m0fnu)
                if descale_k is None
                else descale_k.view(torch.float8_e8m0fnu)
            )
    if positional:
        # cann_ops_transformer wrapper: the five tensors are positional and
        # everything else, topk and quant_mode included, is keyword-only.
        return dsl_quant_sparse_lightning_indexer(
            q,
            k,
            w,
            descale_q,
            descale_k,
            topk=topk,
            quant_mode=quant_mode,
            candidate_block_indices=candidate_block_indices,
            candidate_block_length=candidate_block_length,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            block_table=block_table,
            output_idx_offset=output_idx_offset,
            metadata=metadata,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            layout_q=layout_q,
            layout_k=layout_k,
            return_value=return_value,
        )
    return dsl_quant_sparse_lightning_indexer(
        q,
        k,
        w,
        descale_q,
        candidate_block_indices,
        candidate_block_length,
        descale_k=descale_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        block_table=block_table,
        output_idx_offset=output_idx_offset,
        metadata=metadata,
        topk=topk,
        quant_mode=quant_mode,
        candidate_block_size=candidate_block_size,
        max_seqlen_q=max_seqlen_q,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
        return_value=return_value,
    )


@cache
def _takes_key_scale_positionally(fn) -> bool:
    """Whether ``fn`` binds the K scale as its fifth positional parameter."""
    accepted = _get_accepted_params(fn)
    names = list(accepted) if accepted is not None else []
    return len(names) > 4 and names[4] == "key_dequant_scale"


torch.library.impl("vllm_ascend::quant_sparse_lightning_indexer", "PrivateUse1", _quant_sparse_lightning_indexer_impl)


@torch.library.impl("vllm_ascend::quant_sparse_lightning_indexer_metadata", "CompositeExplicitAutograd")
def _quant_sparse_lightning_indexer_metadata_impl(
    candidate_block_length,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
    candidate_block_size,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
):
    _, dsl_metadata = _get_dsl_ops("quant_sparse_lightning_indexer")
    if _smla_quant_mode() != 1:
        return _dsl_call(
            dsl_metadata,
            num_heads_q=num_heads_q,
            num_heads_k=num_heads_k,
            head_dim=head_dim,
            topk=topk,
            quant_mode=quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            layout_q=layout_q,
            layout_k=layout_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            candidate_block_length=candidate_block_length,
            candidate_block_size=candidate_block_size,
        )

    return dsl_metadata(
        candidate_block_length,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_k=num_heads_k,
        head_dim=head_dim,
        topk=topk,
        quant_mode=quant_mode,
        candidate_block_size=candidate_block_size,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
    )


torch.library.define(
    "vllm_ascend::mixed_quant_sparse_flash_mla_metadata",
    "(Tensor ori_topk_length, Tensor cmp_topk_length, *, Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, "
    "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, int? batch_size=None, int? max_seqlen_q=None, "
    "int? max_seqlen_ori_kv=None, int? max_seqlen_cmp_kv=None, int? ori_topk=None, int? cmp_topk=None, "
    "int num_heads_q, int num_heads_kv, int "
    'head_dim, int quant_mode, str layout_q="TND", str layout_kv="PA_BBND", bool has_ori_kv=True, bool '
    "has_cmp_kv=True, int? cmp_ratio=None) -> Tensor",
)


torch.library.define(
    "vllm_ascend::mixed_quant_sparse_flash_mla",
    "(Tensor q, *, Tensor? ori_kv=None, Tensor? cmp_kv=None, Tensor? ori_sparse_indices=None, Tensor? "
    "cmp_sparse_indices=None, Tensor? ori_block_table=None, Tensor? cmp_block_table=None, Tensor? "
    "cu_seqlens_q=None, Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
    "Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, Tensor? sinks=None, Tensor? metadata=None, "
    'int rope_head_dim=64, int quant_mode, float? softmax_scale=None, str layout_q="TND", str layout_kv="PA_BBND", '
    "bool return_softmax_lse=False, int? cmp_ratio=None) -> (Tensor, Tensor)",
)


@torch.library.register_fake("vllm_ascend::mixed_quant_sparse_flash_mla_metadata")
def _mixed_quant_sparse_flash_mla_metadata_fake(
    ori_topk_length: torch.Tensor,
    cmp_topk_length: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_ori_kv: torch.Tensor | None = None,
    seqused_cmp_kv: torch.Tensor | None = None,
    batch_size: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_ori_kv: int | None = None,
    max_seqlen_cmp_kv: int | None = None,
    ori_topk: int | None = None,
    cmp_topk: int | None = None,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    quant_mode: int,
    layout_q: str = "TND",
    layout_kv: str = "PA_BBND",
    has_ori_kv: bool = True,
    has_cmp_kv: bool = True,
    cmp_ratio: int | None = None,
):
    return torch.empty((_metadata_buffer_size(),), dtype=torch.int32, device=ori_topk_length.device)


@torch.library.register_fake("vllm_ascend::mixed_quant_sparse_flash_mla")
def _mixed_quant_sparse_flash_mla_fake(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim: int = 64,
    quant_mode,
    softmax_scale=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
    cmp_ratio=None,
):
    attn_out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    lse_shape: tuple[int, ...]
    if return_softmax_lse:
        n2 = ori_kv.shape[2]
        if layout_q == "TND":
            lse_shape = (n2, q.shape[0], q.shape[1] // n2)
        else:
            lse_shape = (q.shape[0], n2, q.shape[1], q.shape[2] // n2)
    else:
        lse_shape = (0,)
    softmax_lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    return (attn_out, softmax_lse)


def _mixed_quant_sparse_flash_mla_metadata_impl(
    ori_topk_length: torch.Tensor,
    cmp_topk_length: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_ori_kv: torch.Tensor | None = None,
    seqused_cmp_kv: torch.Tensor | None = None,
    batch_size: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_ori_kv: int | None = None,
    max_seqlen_cmp_kv: int | None = None,
    ori_topk: int | None = None,
    cmp_topk: int | None = None,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    quant_mode: int,
    layout_q: str = "TND",
    layout_kv: str = "PA_BBND",
    has_ori_kv: bool = True,
    has_cmp_kv: bool = True,
    cmp_ratio: int | None = None,
):
    shared_kwargs = dict(
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_ori_kv=max_seqlen_ori_kv,
        max_seqlen_cmp_kv=max_seqlen_cmp_kv,
        ori_topk=ori_topk,
        cmp_topk=cmp_topk,
        layout_q=layout_q,
        layout_kv=layout_kv,
        has_ori_kv=has_ori_kv,
        has_cmp_kv=has_cmp_kv,
    )
    if quant_mode == _CANN_MQSMLA_PACKED_QUANT_MODE:
        # The delivered packages order the leading parameters differently
        # (topk lengths vs head geometry), so pass every value by keyword.
        _, dsl_metadata = _get_dsl_ops("mixed_quant_sparse_flash_mla")
        return dsl_metadata(
            ori_topk_length=ori_topk_length,
            cmp_topk_length=cmp_topk_length,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            quant_mode=quant_mode,
            cmp_ratio=cmp_ratio,
            **shared_kwargs,
        )
    # The default A5 contract runs through the CANN metadata operator.
    metadata_op = _get_cann_mqsmla_metadata_op()
    return metadata_op(
        num_heads_q,
        num_heads_kv,
        head_dim,
        quant_mode,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        **shared_kwargs,
    )


torch.library.impl(
    "vllm_ascend::mixed_quant_sparse_flash_mla_metadata",
    "CompositeExplicitAutograd",
    _mixed_quant_sparse_flash_mla_metadata_impl,
)


def _mixed_quant_sparse_flash_mla_impl(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim: int = 64,
    quant_mode,
    softmax_scale=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
    cmp_ratio=None,
):
    if quant_mode != _CANN_MQSMLA_PACKED_QUANT_MODE:
        # The default A5 contract runs through the CANN quant_mode=4 route.
        cann_attention = _get_cann_mqsmla_op()
        dispatcher_quant_mode = _CANN_MQSMLA_PACKED_QUANT_MODE if quant_mode == 1 else quant_mode
        try:
            return cann_attention(
                q,
                dispatcher_quant_mode,
                ori_kv=ori_kv,
                cmp_kv=cmp_kv,
                ori_sparse_indices=ori_sparse_indices,
                cmp_sparse_indices=cmp_sparse_indices,
                ori_block_table=ori_block_table,
                cmp_block_table=cmp_block_table,
                cu_seqlens_q=cu_seqlens_q,
                seqused_q=seqused_q,
                seqused_ori_kv=seqused_ori_kv,
                seqused_cmp_kv=seqused_cmp_kv,
                ori_topk_length=ori_topk_length,
                cmp_topk_length=cmp_topk_length,
                sinks=sinks,
                metadata=metadata,
                rope_head_dim=_DSV41_ROPE_HEAD_DIM,
                softmax_scale=softmax_scale,
                layout_q=layout_q,
                layout_kv=layout_kv,
                return_softmax_lse=return_softmax_lse,
            )
        except RuntimeError as exc:
            message = str(exc)
            if "quant_mode" in message or "544" in message or "608" in message:
                raise RuntimeError(_CANN_MQSMLA_REQUIREMENT) from exc
            raise

    """Allocate outputs and pass the original inputs to the external DSL."""
    dsl_attention, _ = _get_dsl_ops("mixed_quant_sparse_flash_mla")

    attn_out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    lse_shape: tuple[int, ...]
    if return_softmax_lse:
        n2 = ori_kv.shape[2]
        if layout_q == "TND":
            lse_shape = (n2, q.shape[0], q.shape[1] // n2)
        else:
            lse_shape = (q.shape[0], n2, q.shape[1], q.shape[2] // n2)
    else:
        lse_shape = (0,)
    softmax_lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    call_kwargs = dict(
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices,
        ori_block_table=ori_block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        sinks=sinks,
        metadata=metadata,
        quant_mode=quant_mode,
        softmax_scale=softmax_scale,
        layout_q=layout_q,
        layout_kv=layout_kv,
        return_softmax_lse=return_softmax_lse,
    )
    if quant_mode != 1:
        call_kwargs["rope_head_dim"] = rope_head_dim
        if cmp_ratio is not None:
            call_kwargs["cmp_ratio"] = cmp_ratio
        if _dsl_attention_takes_out(dsl_attention):
            dsl_attention(q, **call_kwargs, out=attn_out, lse=softmax_lse)
            _retire_eager_temporaries(q, attn_out)
            return (attn_out, softmax_lse)
        returned = dsl_attention(q, **call_kwargs)
        if not isinstance(returned, (tuple, list)):
            attn_out, softmax_lse = returned, softmax_lse
        elif len(returned) >= 2:
            attn_out, softmax_lse = returned[0], returned[1]
        else:
            attn_out = returned[0]
        _retire_eager_temporaries(q, attn_out)
        return (attn_out, softmax_lse)
    dsl_attention(q, **call_kwargs, out=attn_out, lse=softmax_lse)
    _retire_eager_temporaries(q, attn_out)
    return (attn_out, softmax_lse)


def _retire_eager_temporaries(q, attn_out) -> None:
    # Temporary workaround for eager execution. CannBotDSL records these
    # temporaries on the submission stream. Retire those uses after a device
    # event so the allocator can reuse the buffers without synchronizing the
    # host. Graph capture retains the buffer lifetimes.
    # TODO(lihefei): Remove this workaround once CannBotDSL manages eager
    # buffer lifetimes without caller-side cleanup.
    if not torch.npu.is_current_stream_capturing():
        from torch_npu.npu.utils import _erase_stream

        stream = torch.npu.current_stream(q.device)
        submitted = stream.record_event()
        stream.wait_event(submitted)
        _erase_stream(q, stream)
        _erase_stream(attn_out, stream)


torch.library.impl("vllm_ascend::mixed_quant_sparse_flash_mla", "PrivateUse1", _mixed_quant_sparse_flash_mla_impl)


quant_lightning_indexer_metadata = torch.ops.vllm_ascend.quant_lightning_indexer_metadata.default


quant_lightning_indexer = torch.ops.vllm_ascend.quant_lightning_indexer.default


quant_sparse_lightning_indexer_metadata = torch.ops.vllm_ascend.quant_sparse_lightning_indexer_metadata.default


quant_sparse_lightning_indexer = torch.ops.vllm_ascend.quant_sparse_lightning_indexer.default


mixed_quant_sparse_flash_mla_metadata = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata.default


mixed_quant_sparse_flash_mla = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla.default


__all__ = [
    "quant_lightning_indexer_metadata",
    "quant_lightning_indexer",
    "quant_sparse_lightning_indexer_metadata",
    "quant_sparse_lightning_indexer",
    "mixed_quant_sparse_flash_mla_metadata",
    "mixed_quant_sparse_flash_mla",
]
