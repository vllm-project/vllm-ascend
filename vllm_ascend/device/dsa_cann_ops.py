# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Signature shims for the DSv4 fused operators delivered by ``cann_ops_transformer``.

On A6 the DSv4 fused ops come from the CANN-bundled ``cann_ops_transformer`` package
(``_OT_PACKAGE``), reached through ``torch.ops.cann_ops_transformer`` or -- where the
registered schema is not callable as documented -- through the package's own python
callable (``_OT_PYTHON_INTERFACE``). ``_OT_OP_NAMES`` lists the ops this module wraps.

The shims below adapt the fork's call convention (which matches the in-tree ``_C_ascend``
ops) to the delivered package's schema. Where an op has a genuinely different contract
(``compressor`` stops before RMSNorm + RoPE) the shim documents and closes the gap.

:func:`moe_gating_top_k_hash_npu` is the one PTA (``torch_npu``) shim: the delivered
package has no hash-placement gating op, and ``npu_moe_gating_top_k`` takes the hash
arguments (``input_ids`` / ``tid2eid``) directly.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.utils import rms_norm_gamma

# Ops whose FIRST successful call is followed by a device synchronize. Some aclnn failures are
# only reported when the stream is next synchronized (e.g. EZ9999 missing op binary arriving
# asynchronously long after the launch returned). One synchronize per op surfaces the error at
# the offending call site while keeping later calls asynchronous.
#
# `_stream_is_capturing` skips the sync during ACLGraph capture (synchronizing a captured
# stream fails with runtime error 107027) and leaves the op unmarked so the next eager call
# performs the check.
# Module-level state: process-lifetime set populated on first eager call per op.
_SYNCED_FIRST_CALL: set[str] = set()


def _stream_is_capturing() -> bool:
    """Whether the current NPU stream is being captured (ACLGraph).

    ``torch.compiler.is_compiling()`` tracks Dynamo / ``torch.compile`` only and
    returns False during ``torch.npu.graph`` capture, so query PTA directly.
    """
    probe = getattr(torch_npu.npu, "is_current_stream_capturing", None)
    if probe is None:
        return False
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - never let this probe break an op call
        return False


def _sync_first_call(op_key: str) -> None:
    """Synchronize once per op so asynchronously-reported aclnn failures surface at the call.

    Skipped -- and deliberately NOT marked as done -- while a stream is being captured: an aclnn
    op may not synchronize one (on A6 that is runtime 107027 "Not allow to synchronize
    captured-stream", the very failure ``dsv4_compressor_metadata`` was rewritten to avoid). The
    first call outside a capture then pays the sync, so attribution survives either ordering.
    """
    if op_key in _SYNCED_FIRST_CALL or _stream_is_capturing():
        return
    _SYNCED_FIRST_CALL.add(op_key)
    sync = getattr(torch_npu.npu, "synchronize", None)
    if sync is not None:
        sync()


# ---------------------------------------------------------------------------
# The delivered op package.
#
# ``cann_ops_transformer`` is the delivery: it ships csrc behind op builders and compiles /
# loads its extensions on first import, so the box needs a working C++ toolchain (a missing
# ``c++`` alone makes the whole package unimportable). That is why the package must be
# imported and the ops resolved before the first captured forward (see
# ``device_op.A6DeviceAdaptor`` / the model constructors).
#
# The package ships inside the CANN install (``/usr/local/Ascend/cann/python/site-packages``,
# put on ``PYTHONPATH`` by ``cann/set_env.sh``) and registers FLAT names --
# ``cann_ops_transformer::compressor``. There is no ``ops.`` level in a torch op name:
# in ``cann_ops_transformer.ops.<name>`` the ``ops`` is the python submodule that registers
# the schema, not part of the op name.
# ---------------------------------------------------------------------------
_OT_PACKAGE = "cann_ops_transformer"

# The op name each shim asks for -> the name ``cann_ops_transformer`` actually registers.
#
# The map states the contracted interface explicitly instead of guessing per call site. A name
# that is not listed is NOT resolved -- no alternate spelling, no python re-export -- so a
# package that stops delivering an op shows up as that op being unavailable.
_OT_OP_NAMES = {
    "sparse_flash_attention": "sparse_flash_attention",
    "kv_quant_sparse_flash_attention": "kv_quant_sparse_flash_attention",
    "compressor": "compressor",
    "inplace_partial_rotary_mul": "inplace_partial_rotary_mul",
    "indexer_quant_cache": "indexer_quant_cache",
    "mhc_pre_sinkhorn": "mhc_pre_sinkhorn",
    "quant_lightning_indexer": "quant_lightning_indexer",
    "quant_lightning_indexer_metadata": "quant_lightning_indexer_metadata",
    "lightning_indexer": "lightning_indexer",
    "lightning_indexer_metadata": "lightning_indexer_metadata",
}


def _ot_registered_name(name: str) -> str | None:
    """The spelling ``name`` is registered under in ``cann_ops_transformer``."""
    return _OT_OP_NAMES.get(name)


@lru_cache(maxsize=1)
def ot_ops() -> Any:
    """The ``cann_ops_transformer.ops`` module, or None when the package is not installed."""
    try:
        return importlib.import_module(f"{_OT_PACKAGE}.ops")
    except Exception as exc:  # noqa: BLE001 - not installed / import failure
        logger.warning("%s.ops is not importable (%s: %s)", _OT_PACKAGE, type(exc).__name__, exc)
        return None


# Resolve ``compressor`` via ``cann_ops_transformer.ops.compressor``: CANN trunk's
# registered schema matches the python entry (6 positional + 6 keyword-only args,
# no ``quant_mode``), and keeping this entry defends against delivered builds
# whose registered schema binding lags behind the python wrapper.
_OT_PYTHON_INTERFACE = frozenset({"compressor"})


def _ot_op_in(name: str) -> Callable[..., Any] | None:
    """Resolve the delivered op our shim calls ``name``.

    ``name`` is this repository's name for the op; the delivered spelling comes from
    ``_OT_OP_NAMES`` (measured, see above).

    Two entries can serve the same op:

    * ``torch.ops.cann_ops_transformer.<registered>`` -- the registered schema. This is what our
      shims are written against and the default.
    * ``cann_ops_transformer.ops.<name>`` -- the package's own interface: ``ops/__init__.py``
      imports each op's ``torch_extension`` module and binds that module-level function under the
      op name (vendor source: ``_discover_ops_from_dir`` + ``_load_op``). The binding uses the op
      *directory* name, so the delivered spelling and ours can differ.

    ``_OT_PYTHON_INTERFACE`` names the ops where only the second works; everything else keeps the
    schema, so a package-side difference cannot quietly change what we call. An op still counts
    only when its entry actually provides a callable, otherwise it resolves to None and the
    caller degrades explicitly instead of reaching a stand-in by accident.
    """
    ops_mod = ot_ops()
    if ops_mod is None:
        return None

    registered = _ot_registered_name(name)
    if registered is None:
        return None

    if name in _OT_PYTHON_INTERFACE:
        # The registered schema for these is not callable as documented, so the package's own
        # python entry is the only entry -- never fall back to the schema.
        for attr in (registered, name):
            candidate = getattr(ops_mod, attr, None)
            if callable(candidate):
                return candidate
        return None

    ns = getattr(torch.ops, _OT_PACKAGE, None)
    if ns is None:
        return None
    try:
        return getattr(ns, registered)
    except (AttributeError, RuntimeError):
        return None


def ot_op(name: str) -> Callable[..., Any] | None:
    """The delivered op ``name``, or None when its package does not provide it."""
    return _ot_op_in(name)


def _ot_impl(name: str) -> Callable[..., Any]:
    """The delivered implementation a shim body calls."""
    fn = ot_op(name)
    if fn is None:
        raise RuntimeError(
            f"the delivered op for '{name}' is unavailable -- '{_OT_PACKAGE}' does not "
            "provide it in this process (the registered spellings are in _OT_OP_NAMES)."
        )
    return fn


@lru_cache(maxsize=1)
def warmup_cann_ops() -> None:
    """Import ``cann_ops_transformer`` and resolve mapped ops before graph capture.

    The delivered package loads each op's extension lazily on first access; doing
    that inside an ACLGraph / ``torch.compile`` capture is fatal. Idempotent and
    never raises: missing ops are reported at their call sites.
    """
    if ot_ops() is None:
        return
    for name in _OT_OP_NAMES:
        try:
            if ot_op(name) is None:
                logger.warning("%s warmup: op '%s' is not registered", _OT_PACKAGE, name)
        except Exception as exc:  # noqa: BLE001 - warmup must never block construction
            logger.warning("%s warmup: failed to resolve '%s' (%s: %s)", _OT_PACKAGE, name, type(exc).__name__, exc)


# ===========================================================================
# Signature shims: (fork / _C_ascend call convention)  ->  transformer packages
# ===========================================================================
#
# The signature shims below adapt the fork's call convention to the delivered
# ``cann_ops_transformer`` package (``_OT_OP_NAMES`` above lists the wrapped ops). Shim
# bodies call ``_ot_impl``, which resolves the delivered implementation or raises.
#
# Every shim re-checks its own arguments, so a contract difference between the fork's call
# convention and the delivered op fails at the call instead of computing a wrong result.

# Op key of the compressor in the delivered package (also the name the shim's ``ot_op`` /
# ``_ot_impl`` / ``_sync_first_call`` lookups use).
_COMPRESSOR_OP_KEY = "compressor"


def inplace_partial_rotary_mul(x, r1, r2, *, rotary_mode="interleave", partial_slice=(0, 0), negate_sin=False):
    """``_C_ascend.inplace_partial_rotary_mul`` -> delivered ``inplace_partial_rotary_mul``.

    The delivered schema has no ``negate_sin`` parameter, so an in-tree ``negate_sin=True``
    is folded into ``r2 = -r2`` before the call (the same value the fork's tiling computes).
    ``partial_slice`` defaults to the schema's own default ``[0, 0]``.
    """
    fn = _ot_impl("inplace_partial_rotary_mul")
    if negate_sin:
        r2 = -r2
    return fn(x, r1, r2, rotary_mode=rotary_mode, partial_slice=list(partial_slice))


def resolve_sparse_flash_attention():
    """Return the delivered SFA shim or the in-tree custom op per profile capability."""
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if get_current_hardware_profile().supports(HardwareCapability.SPARSE_FLASH_ATTENTION_DELIVERED):
        return sparse_flash_attention
    return torch.ops._C_ascend.npu_sparse_flash_attention


def resolve_kv_quant_sparse_flash_attention():
    """Return the delivered QSFA shim or the in-tree custom op per profile capability."""
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if get_current_hardware_profile().supports(HardwareCapability.KV_QUANT_SPARSE_FLASH_ATTENTION_DELIVERED):
        return kv_quant_sparse_flash_attention
    return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm


def sparse_flash_attention(**kwargs):
    """``_C_ascend.npu_sparse_flash_attention`` -> delivered ``sparse_flash_attention``.

    The delivered schema matches the fork call site argument for argument (TND query /
    PA_BSND paged KV, ``attention_mode=2`` MLA, optional query/key rope, three-tuple return).
    """
    fn = _ot_impl("sparse_flash_attention")
    return fn(**kwargs)


def kv_quant_sparse_flash_attention(**kwargs):
    """``_C_ascend.npu_kv_quant_sparse_flash_attention_vllm`` -> delivered
    ``kv_quant_sparse_flash_attention`` (aclnn KvQuantSparseFlashAttentionV2).

    Schema names mirror the fork kwargs (query/key/value/sparse_indices/scale_value,
    key_quant_mode/value_quant_mode, block_table, actual_seq_lengths_*, layout_*,
    sparse_mode, attention_mode, quant_scale_repo_mode, tile_size, rope_head_dim,
    return_softmax_lse). Three-tuple return, like the fork op.
    """
    fn = _ot_impl("kv_quant_sparse_flash_attention")
    return fn(**kwargs)


@dataclass(frozen=True)
class RopeTables:
    """Partial-RoPE inputs of the compressor epilogue.

    ``head_dim`` is the rotated width (0 = no rotation) and ``sin``/``cos`` are the flattened
    ``[rows, head_dim]`` tables the fork hands over -- the same bytes the metadata op produces
    in ``[rows, 1, 1, head_dim]`` form.
    """

    sin: torch.Tensor | None = None
    cos: torch.Tensor | None = None
    head_dim: int = 0


def _compressor_norm_and_rope(
    compressed: torch.Tensor,
    norm_weight: torch.Tensor,
    rope: RopeTables,
    *,
    norm_eps: float,
) -> torch.Tensor:
    """Finish the compressor the delivered op stops short of: RMSNorm, then partial RoPE.

    The delivered ``compressor`` documents five steps and names its output ``cmpKvOut =
    C_i^Comp``: matmul -> group +ape -> softmax -> Hadamard -> sum over the compression axis.
    This repo's in-tree compressor carries on with two more
    (``csrc/attention/compressor/README.md`` steps 6-7): ``RmsNorm(C^Comp) = norm_weight *
    C^Comp / RMS(C^Comp)``, then RoPE on the last ``rope_head_dim`` columns only
    (``op_kernel/arch35/compressor_block_vec.h``: "rope: 只对后RD进行rope"). The delivered
    arch35 kernel contains no norm and no rope at all -- its ``vf/`` directory has only
    ``vf_add`` / ``vf_mul`` / ``vf_softmax``, unlike the arch22 variant which still carries an
    ``RmsNormParam`` -- so for that entry the two steps belong to the caller.

    ``norm_weight`` is ``[D]`` and ``C^Comp`` is ``[..., D]``, so the norm is over the last dim,
    with eps inside the sqrt exactly as ``vf/vf_rms_norm.h`` computes it (sum of squares ->
    ``* 1/N`` -> ``+ eps`` -> ``sqrt`` -> divide -> multiply by gamma).
    """
    if compressed is None or compressed.numel() == 0:
        return compressed

    result = compressed
    if norm_weight is not None:
        # ``aclnnRmsNorm`` rejects mismatched float/low-precision pairs (e.g. fp32 x
        # with bf16 gamma). ``rms_norm_gamma`` keeps fp32 gamma and otherwise aligns
        # gamma to the activation dtype. Note: CANN trunk's ``compressor`` outputs
        # ``cmp_kv`` with ``dtype=x.dtype`` (bf16/fp16).
        norm_weight = rms_norm_gamma(norm_weight, compressed)
        result, _ = torch_npu.npu_rms_norm(compressed, norm_weight, norm_eps)
    if rope.head_dim > 0:
        if rope.cos is None or rope.sin is None:
            raise ValueError(
                f"compressor partial RoPE epilogue requires both cos and sin when head_dim={rope.head_dim}"
            )
        if result.dim() != 2:
            raise ValueError(
                f"compressor partial RoPE epilogue expects 2-D [rows, D] output, got shape {tuple(result.shape)}"
            )
        head_dim = result.shape[-1]
        if rope.head_dim > head_dim:
            raise ValueError(
                f"compressor partial RoPE head_dim ({rope.head_dim}) exceeds output dim ({head_dim})"
            )
        # Delivered ``inplace_partial_rotary_mul`` requires 4-D x, cos and sin
        # together (EZ0013 otherwise). Restore unit axes on a view via
        # ``unsqueeze`` so the in-place write mutates ``result``.
        x4 = result.unsqueeze(-2).unsqueeze(-2)
        rows = x4.shape[0]
        inplace_partial_rotary_mul(
            x4,
            rope.cos.reshape(rows, 1, 1, rope.head_dim),
            rope.sin.reshape(rows, 1, 1, rope.head_dim),
            rotary_mode="interleave",
            partial_slice=[head_dim - rope.head_dim, head_dim],
        )
    return result


def compressor(
    x,
    wkv,
    wgate,
    state_cache,
    ape,
    *,
    norm_weight=None,
    rope_sin=None,
    rope_cos=None,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    rope_head_dim: int = 0,
    cmp_ratio: int = 4,
    coff: int = 1,
    norm_eps: float = 1e-6,
    rotary_mode: int = 0,
    cache_mode: int = 1,
):
    """``_C_ascend.compressor`` (18-arg) -> the delivered compressor.

    CANN sig: ``compressor(x, wkv, wgate, state_cache, ape, cmp_ratio=4, *,
    state_block_table, cu_seqlens, seqused, start_pos, coff=1, cache_mode=1)``
    returning only ``cmp_kv``. It is resolved through the package's own interface
    (``cann_ops_transformer.ops.compressor``) because the registered ``torch.ops`` schema for
    this op cannot be called as documented -- see ``_OT_PYTHON_INTERFACE``.

    ``norm_weight`` / ``rope_sin`` / ``rope_cos`` / ``rope_head_dim`` / ``norm_eps`` /
    ``rotary_mode`` are keyword-only here (the five required tensors of the delivered op stay
    positional): the CANN op has **no** norm and no RoPE input, while this repo's compressor
    folds both in. The two missing steps are applied here, after the call
    (``_compressor_norm_and_rope``). ``rotary_mode`` accepts ``0`` (default) or ``2``
    (interleave, matching the delivered op's only supported mode).
    """
    if rotary_mode not in (0, 2):
        raise ValueError(
            f"delivered compressor partial RoPE supports rotary_mode in (0, 2) ('interleave'), got {rotary_mode!r}"
        )
    fn = _ot_impl(_COMPRESSOR_OP_KEY)
    out = fn(
        x,
        wkv,
        wgate,
        state_cache,
        ape,
        cmp_ratio,
        state_block_table=state_block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
        coff=coff,
        cache_mode=cache_mode,
    )
    # One synchronize after the first call: aclnn failures can be reported only at the next
    # sync, so without this the worker dies with the engine's error long after the call that
    # caused it.
    _sync_first_call(_COMPRESSOR_OP_KEY)
    return _compressor_norm_and_rope(
        out,
        norm_weight,
        RopeTables(sin=rope_sin, cos=rope_cos, head_dim=rope_head_dim),
        norm_eps=norm_eps,
    )


def _storage_shape_exact(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous ``tensor`` whose storage holds exactly its own elements.

    CANN tiling inspects ``GetStorageShape()``, so a view sliced from a larger
    persistent buffer can match ``tensor.shape`` while failing the op's row check.
    """
    element_size = max(tensor.element_size(), 1)
    if tensor.is_contiguous() and tensor.untyped_storage().size() // element_size == tensor.numel():
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def indexer_quant_cache(
    cache: torch.Tensor,
    cache_scale: torch.Tensor,
    x: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    quant_mode: str = "fp8",
    round_scale: bool = True,
) -> None:
    """Fused indexer K quant + paged scatter on ``cann_ops_transformer.indexer_quant_cache``.

    Expects 4-D ``cache`` ``[blockNum, blockSize, 1, headDim]`` (uint8/fp8) and
    separate 4-D float32 ``cache_scale`` ``[blockNum, blockSize, 1, scaleDim]``.
    """
    fn = _ot_impl("indexer_quant_cache")
    if cache.dim() != 4:
        raise ValueError(
            "indexer_quant_cache expects 4-D [blockNum, blockSize, 1, headDim] K cache, "
            f"got shape {tuple(cache.shape)}"
        )
    if cache_scale.dim() != 4:
        raise ValueError(
            "indexer_quant_cache expects 4-D [blockNum, blockSize, 1, scaleDim] scale cache, "
            f"got shape {tuple(cache_scale.shape)}"
        )
    if cache.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(
            f"indexer_quant_cache quant_mode={quant_mode!r} expects an 8-bit K cache, got {cache.dtype}"
        )
    if cache_scale.dtype != torch.float32:
        raise ValueError(
            f"indexer_quant_cache quant_mode={quant_mode!r} requires float32 cache_scale, got {cache_scale.dtype}"
        )
    if x.dim() != 2 or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"indexer_quant_cache expects 2-D bf16/fp16 x, got shape {tuple(x.shape)} and dtype {x.dtype}"
        )
    x_rows = int(x.shape[0])
    slot_mapping = slot_mapping.reshape(-1)
    if slot_mapping.dtype != torch.int32:
        slot_mapping = slot_mapping.to(torch.int32)
    if slot_mapping.numel() < x_rows:
        raise ValueError(
            f"indexer_quant_cache needs one slot per row: slot_mapping has {slot_mapping.numel()}, x has {x_rows}"
        )
    if slot_mapping.numel() > x_rows:
        # Graph-padded slot_mapping may be longer than the active token rows.
        slot_mapping = slot_mapping[:x_rows]
    x = _storage_shape_exact(x)
    slot_mapping = _storage_shape_exact(slot_mapping)
    fn(cache, cache_scale, x, slot_mapping, quant_mode=quant_mode, round_scale=round_scale)
    _sync_first_call("indexer_quant_cache")


# ===========================================================================
# mHC fused pre (delivered) and post (PTA).
# ===========================================================================


def mhc_pre_sinkhorn(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    norm_eps: float,
    out_flag: bool = False,
):
    """Run ``cann_ops_transformer.mhc_pre_sinkhorn`` with repo shape adaptation.

    Adds/strips a unit sequence axis for 3-D ``[T, n, c]`` inputs and reshapes
    flattened ``h_res`` ``[..., n*n]`` back to ``[..., n, n]``. Returns
    ``(hin, h_post, comb)`` when ``out_flag=False`` and
    ``(hin, h_post, comb, h_pre)`` when ``out_flag=True``.
    """
    if hc_mult != 4 or int(sinkhorn_iters) != 20:
        raise ValueError(
            "Delivered mhc_pre_sinkhorn requires hc_mult == 4 and sinkhorn_iters == 20, "
            f"got hc_mult={hc_mult}, sinkhorn_iters={sinkhorn_iters}"
        )
    fn = _ot_impl("mhc_pre_sinkhorn")
    added_axis = x.dim() == 3
    if added_axis:
        x = x.unsqueeze(1)
    out = fn(x, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps, norm_eps, out_flag)
    needed = 4 if out_flag else 3
    if len(out) < needed:
        raise RuntimeError(f"mhc_pre_sinkhorn returned {len(out)} values; expected at least {needed}")
    hin, h_post, h_res = out[0], out[1], out[2]
    if added_axis:
        hin = hin.squeeze(1)
        h_post = h_post.squeeze(1)
        h_res = h_res.squeeze(1)
    comb = h_res.reshape(*h_res.shape[:-1], hc_mult, hc_mult)
    if out_flag:
        h_pre = out[3].squeeze(1) if added_axis else out[3]
        return hin, h_post, comb, h_pre
    return hin, h_post, comb


def mhc_post_npu(
    residual: torch.Tensor,
    comb: torch.Tensor,
    x: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    """Run PTA ``torch_npu.npu_mhc_post(residual, comb, x, post)``."""
    return torch_npu.npu_mhc_post(residual, comb, x, post)


# ===========================================================================
# MoE gating top-k with hash placement.
#
# The delivered package has no hash-placement gating op, but torch_npu's
# ``npu_moe_gating_top_k`` takes ``input_ids`` / ``tid2eid`` for it, so A6 uses
# that real kernel. A build whose wrapper lacks those arguments is refused (see
# ``moe_gating_top_k_hash_npu``): the only pure-torch alternative would ignore the
# hash placement and route differently.
# ===========================================================================

# The hash-placement arguments the gating wrapper takes. Named once: ``moe_gating_top_k_hash_npu``
# passes them and the wrapper probe below looks for them in three different places.
_GATING_HASH_ARG_NAMES = ("input_ids", "tid2eid")


def _npu_gating_schema_args() -> set[str] | None:
    """Argument names of ``npu::npu_moe_gating_top_k`` from the registered torch schema.

    The schema is authoritative because ``torch_npu``'s python wrapper is an
    ``OpCommand``-style ``(*args, **kwargs)`` function.
    """
    try:
        packet = getattr(getattr(torch.ops, "npu", None), "npu_moe_gating_top_k", None)
        schemas = getattr(packet, "_schemas", None)
        if schemas:
            names: set[str] = set()
            for schema in schemas.values():
                names |= {arg.name for arg in schema.arguments}
            return names
        # Fallback to torch's private schema registry when _schemas is absent.
        all_schemas = getattr(getattr(torch, "_C", None), "_jit_get_all_schemas", None)
        if all_schemas is not None:
            for schema in all_schemas():
                if str(schema.name) == "npu::npu_moe_gating_top_k":
                    return {arg.name for arg in schema.arguments}
    except Exception:  # noqa: BLE001 - schema introspection is best-effort
        return None
    return None


@lru_cache(maxsize=None)
def _npu_gating_accepts_hash(fn: Callable[..., Any]) -> bool:
    """Whether ``torch_npu.npu_moe_gating_top_k`` accepts ``input_ids`` / ``tid2eid``.

    Checks in order:
      1. the registered torch schema (authoritative, avoids the ``(*args, **kwargs)`` trap);
      2. ``inspect.signature``, ignoring bare ``*args`` / ``**kwargs``;
      3. the wrapper's docstring generated from the schema.

    If none is conclusive, assume True so passing the arguments fails loudly
    inside the op rather than silently dropping hash placement.
    """
    names = _npu_gating_schema_args()
    if names is None:
        try:
            params = set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            params = set()
        names = params - {"args", "kwargs"} or None
    if names is None:
        doc = getattr(fn, "__doc__", "") or ""
        if all(argument in doc for argument in _GATING_HASH_ARG_NAMES):
            names = set(_GATING_HASH_ARG_NAMES)
    return True if names is None else all(argument in names for argument in _GATING_HASH_ARG_NAMES)


def moe_gating_top_k_hash_npu(
    x: torch.Tensor,
    *,
    k: int,
    bias: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    tid2eid: torch.Tensor | None = None,
    k_group: int = 1,
    group_count: int = 1,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-20,
    group_select_mode: int = 1,
    renorm: int = 0,
    norm_type: int = 2,
    out_flag: bool = False,  # noqa: ARG001 - torch_npu always returns the 3-tuple
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``torch.ops._C_ascend.moe_gating_top_k_hash`` -> ``torch_npu.npu_moe_gating_top_k``
    carrying the hash-placement arguments (``input_ids`` / ``tid2eid``).

    Same A6 kernel as ``torch_npu.npu_moe_gating_top_k``; the hash variant only
    adds the token-id -> expert re-placement.

    ``x`` and ``k`` are passed positionally to match torch_npu's documented prototype
    (``npu_moe_gating_top_k(x, k, bias=None, input_ids=None, tid2eid=None, ...)``); everything
    after them is keyword-only in the registered schema.

    A build that really does not take those arguments is refused loudly instead of falling back
    to a pure-torch top-k: that stand-in IGNORES the hash placement, i.e. it routes tokens to
    different experts than the fused op -- a silently wrong result is worse than a failed start.
    (The refusal must be based on the registered schema, not on ``inspect.signature`` of this
    ``OpCommand`` wrapper -- see :func:`_npu_gating_accepts_hash`.)
    """
    fn = getattr(torch_npu, "npu_moe_gating_top_k", None)
    if fn is None:
        raise RuntimeError(
            "torch_npu.npu_moe_gating_top_k is not available in this process; the A6 hash gating op cannot be called."
        )
    if (input_ids is not None or tid2eid is not None) and not _npu_gating_accepts_hash(fn):
        raise RuntimeError(
            "torch_npu.npu_moe_gating_top_k does not expose the hash-placement arguments "
            "(input_ids / tid2eid) in this build: neither the registered schema, nor the "
            "wrapper docstring, nor its signature lists them. Refusing instead of substituting a "
            "top-k that ignores hash placement (it would route tokens to different experts). "
            "Upgrade the torch_npu build."
        )

    topk_weights, topk_ids, out = fn(
        x,
        k,
        bias=bias,
        input_ids=input_ids,
        tid2eid=tid2eid,
        k_group=k_group,
        group_count=group_count,
        group_select_mode=group_select_mode,
        renorm=renorm,
        norm_type=norm_type,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
    )
    return topk_weights, topk_ids.to(torch.int32), out
