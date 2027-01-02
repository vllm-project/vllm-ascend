# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend 950 index selection on shared MXFP4 pages."""

import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import cache, partial
from importlib import import_module
from importlib.metadata import version
from inspect import signature
from pathlib import Path

import torch
import torch.nn.functional as F
from vllm import envs as vllm_envs
from vllm.logger import logger

from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

from ..indexer import page_view
from ..operator_backend import IndexerRequest, IndexerResult

_BLOCKS = 2048
_BLOCK_SIZE = 8
_KV_ALIGNMENT = 16384


@dataclass
class _IndexerOps:
    prepare: Callable
    select: Callable
    # Only successful graph warmups populate this set. Never cache a plan or KV.
    warmed: set[tuple] = field(default_factory=set)


def _operator(sparse: bool) -> str:
    return "quant_sparse_lightning_indexer" if sparse else "quant_lightning_indexer"


@cache
def _fallback(sparse: bool, reason: str) -> None:
    logger.warning("FlashInfer %s unavailable, using the A5 indexer: %s", _operator(sparse), reason)


@cache
def _load_ops(sparse: bool):
    # A wheel may expose either indexer independently of the other.
    try:
        ops = import_module("flashinfer.deepseek_v4_1")
        name = _operator(sparse)
        prepare = getattr(ops, f"{name}_metadata")
        select = getattr(ops, name)
        if sparse:
            signature(prepare).bind(*([None] * 7), compact_lens=None)
        else:
            signature(prepare).bind(*([None] * 6))
        signature(select).bind(None, None, None, None, topk=512)
    except (ImportError, AttributeError, OSError, TypeError, ValueError) as exc:
        _fallback(sparse, str(exc))
        return None
    return _IndexerOps(prepare, select)


@cache
def _capture_safe(sparse: bool) -> bool:
    # Older wheels can still be used eagerly. Neither operator has parameter
    # update tasks in this adapter, so require an explicit capture-safe ABI.
    try:
        from flashinfer.runtime import GraphCapability, get_global_registry

        kernel = f"catlass_dsl/deepseek_v4_1/{_operator(sparse)}/Ascend950"
        capability, updates = get_global_registry().graph_requirements(kernel)
        return capability == GraphCapability.CAPTURE_SAFE and not updates
    except (ImportError, AttributeError, KeyError, OSError):
        return False


@dataclass(frozen=True)
class _IndexerCacheRoot(os.PathLike[str]):
    """CATLASS 2.3 resolves cache_dir / cache_key before its first cache read."""

    root: Path
    locks: ExitStack

    def __fspath__(self) -> str:
        return str(self.root)

    def __truediv__(self, cache_key: str) -> Path:
        import fcntl

        # Keep the inode across releases. Closing the fd also unlocks on
        # exceptions and worker death. The returned path is an ordinary Path.
        fd = self.locks.enter_context((self.root / f"{cache_key}.lock").open("a"))
        fcntl.flock(fd, fcntl.LOCK_EX)
        return self.root / cache_key


def _compile_indexer(kernel, *, type_args=None, **kwargs):
    """Serialize the disk-cache transaction only on an indexer executor miss."""
    from catlass import runtime

    options = runtime.compile_option_from_kwargs(kwargs)
    root = Path(options.cache_dir or vllm_envs.VLLM_CACHE_ROOT) / "dsv41_indexer"
    root.mkdir(parents=True, exist_ok=True)
    # TODO(#28718): Drop this adapter once flashinfer-ascend QLI/QSLI or CATLASS
    # locks JIT artifacts internally. Let CATLASS compute the real key and check
    # its manifest under our lock, including extern dependency validation.
    with ExitStack() as locks:
        return runtime.compile_and_cache(
            kernel.fn,
            kind=kernel.kind,
            options=kernel.options,
            compile_option=replace(options, cache_dir=_IndexerCacheRoot(root, locks)),
            type_args=type_args,
            decorator_location=kernel.decorator_location,
        )


def _guard_tla_kernels(kernels, jit_type) -> None:
    # Only wrap kernels defined by this operator. Never replace tla.compile,
    # TlaJitFunction.compile, or the cache directory of unrelated operators.
    local = [k for k in vars(kernels).values() if isinstance(k, jit_type) and k.fn.__module__ == kernels.__name__]
    if not local:
        raise RuntimeError(f"FlashInfer indexer module {kernels.__name__} did not expose its CATLASS JIT kernels")
    for kernel in local:
        kernel.compile = partial(_compile_indexer, kernel)


@cache
def _guard_indexer_kernels(sparse: bool) -> bool:
    """Install a per-artifact disk-cache lock on local indexer kernels once."""
    # TODO(#28718): Remove this when CATLASS or flashinfer-ascend QLI/QSLI
    # serializes concurrent JIT cache writes. Ranks compiling the same kernel
    # otherwise unlink each other's extern depfiles.
    operator = _operator(sparse)
    modules: tuple[str, ...]
    if sparse:
        modules = ("_reference_sparse_metadata_tla", "kernels", "_deepselect_reference_tla", "_restore_tla")
    else:
        modules = ("_pack", "_score", "_select")

    try:
        from catlass.dsl import TlaJitFunction

        if version("ascend-catlass") != "2.3.0":
            logger.warning("FlashInfer indexer JIT locking requires ascend-catlass==2.3.0, using the A5 indexer")
            return False
        prefix = f"flashinfer.catlass_dsl.models.deepseek_v4_1.{operator}"
        kernels = [import_module(f"{prefix}.{name}") for name in modules]
    except (ImportError, OSError) as exc:
        logger.warning("FlashInfer %s JIT kernels unavailable, using the A5 indexer: %s", operator, exc)
        return False

    for module in kernels:
        _guard_tla_kernels(module, TlaJitFunction)
    return True


def _in_capture(device):
    return device.type == "npu" and torch.npu.is_current_stream_capturing()


def _supported(req: IndexerRequest, tokens: int, sparse: bool, *, graph: bool) -> bool:
    meta = req.cache
    page = meta.storage_block_size
    num_reqs = meta.num_reqs if graph else meta.num_actual_reqs
    if (
        req.topk not in (512, 2048)
        or page not in (64, 128)
        or req.compress_ratio not in (1, 2)
        or meta.compress_ratio != req.compress_ratio
        or meta.causal is not True
        or meta.cache_seq_lens is None
        or not 0 < meta.max_cache_seq_len <= meta.block_table.shape[1] * page
        or not 0 < meta.num_actual_reqs <= meta.num_reqs
        or tokens != meta.num_actual_tokens
        or tokens > meta.num_input_tokens
        or num_reqs + 1 > meta.query_start_loc.numel()
        or num_reqs > min(meta.block_table.shape[0], meta.cache_seq_lens.numel())
    ):
        return False
    if not (req.is_candidate_source or sparse):
        return True
    compact = meta.indexer_compact_lens
    cann = getattr(meta, "indexer_cann_candidates", None)
    if sparse and compact is None and cann is None:
        return False
    if (
        sparse
        and compact is not None
        and (
            compact.shape != (tokens,)
            or compact.dtype != torch.int32
            or compact.device != meta.cache_seq_lens.device
            or not compact.is_contiguous()
        )
    ):
        return False
    if (
        sparse
        and cann is not None
        and (
            cann.shape != (tokens, 1, _BLOCKS) or cann.dtype != torch.int32 or cann.device != meta.cache_seq_lens.device
        )
    ):
        return False
    # As in run_a5_indexer, layer roles select the operator. Causality is
    # expressed per query row for prefill, decode and mixed batches alike.
    return (
        not (req.is_candidate_source and sparse)
        and req.candidate_topk_blocks == _BLOCKS
        and req.candidate_block_size == _BLOCK_SIZE
        and req.candidates is not None
        and req.candidates.shape == (tokens, 1, _BLOCKS)
        and req.candidates.dtype == torch.int32
        and req.candidates.device == meta.cache_seq_lens.device
        and req.candidate_lengths is not None
        and req.candidate_lengths.shape == (tokens, 1)
        and req.candidate_lengths.dtype == torch.int32
        and req.candidate_lengths.device == meta.cache_seq_lens.device
    )


def _row_inputs(req: IndexerRequest, positions: torch.Tensor, *, graph: bool):
    """Map request-level metadata to the FI per-query ABI, in index-cache coordinates."""
    meta = req.cache
    assert meta.cache_seq_lens is not None
    # Eager passes only live queries. Replay uses the captured request extent
    # and the builder zeros cache_seq_lens for padded requests on device.
    num_reqs = meta.num_reqs if graph else meta.num_actual_reqs
    ends = meta.query_start_loc[1 : num_reqs + 1].contiguous()
    rows = torch.arange(positions.numel(), device=positions.device, dtype=ends.dtype)
    owners = torch.searchsorted(ends, rows, right=True, out_int32=True)
    live = owners < num_reqs
    ids = owners.clamp_max(num_reqs - 1).long()
    used = meta.cache_seq_lens.index_select(0, ids)
    # C2 lengths are already compressed. A query between writes can still see
    # history, so the compressed slot mapping cannot be used as a live mask.
    limit = (positions + 1) // req.compress_ratio
    # The dummy batch's host maximum is not a bound on future replays.
    # The table width is fixed, while device lengths and positions change.
    bound = meta.block_table.shape[1] * meta.storage_block_size if graph else meta.max_cache_seq_len
    visible = torch.minimum(used, limit).clamp(0, bound).int()
    visible.masked_fill_(~live, 0)
    capacity = ((bound + _KV_ALIGNMENT - 1) // _KV_ALIGNMENT) * _KV_ALIGNMENT
    width = capacity // meta.storage_block_size
    table = meta.block_table[:, :width].index_select(0, ids).int().contiguous()
    if table.shape[1] < width:
        table = F.pad(table, (0, width - table.shape[1]))
    return visible, table, owners, capacity


def _compact(indices: torch.Tensor, visible: torch.Tensor, topk: int) -> IndexerResult:
    """Keep the FI ordering while removing even internal positive sentinel holes."""
    if indices.shape != (visible.numel(), topk) or indices.dtype != torch.int32:
        raise RuntimeError("Unexpected FlashInfer Top-K ABI")
    valid = (indices >= 0) & (indices < visible[:, None])
    rank = valid.cumsum(1, dtype=torch.int32)
    lengths = rank[:, -1:].contiguous()
    cols = torch.arange(topk, dtype=torch.int32, device=indices.device)
    # Each input slot has a distinct destination, including padding.
    dst = torch.where(valid, rank - 1, lengths + cols - rank)
    out = torch.empty_like(indices).scatter_(1, dst.long(), indices.masked_fill(~valid, -1))
    return IndexerResult(out, lengths)


def _check_prefix(blocks: torch.Tensor, prefix: torch.Tensor, counts: torch.Tensor, n: torch.Tensor):
    """Only strictly increasing, visible block IDs may reach the FI gather."""
    valid = (blocks >= 0) & (blocks < n[:, None])
    valid[:, 1:] &= blocks[:, 1:] > blocks[:, :-1]
    last = blocks.gather(1, (counts - 1).clamp(0, _BLOCKS - 1).long()[:, None]).squeeze(1)
    return (valid | ~prefix).all(1), last


def _publish(req: IndexerRequest, blocks: torch.Tensor, compact: torch.Tensor, visible: torch.Tensor):
    """Keep shared lengths in blocks for fallback. FI expects the exact token count."""
    assert req.candidates is not None and req.candidate_lengths is not None
    if (
        blocks.shape != (visible.numel(), _BLOCKS)
        or blocks.dtype != torch.int32
        or compact.shape != visible.shape
        or compact.dtype != torch.int32
    ):
        raise RuntimeError("Unexpected FlashInfer candidate ABI")
    # QLI always retains the last visible block, including a partial final block.
    n = (visible + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    counts = n.clamp_max(_BLOCKS)
    col = torch.arange(_BLOCKS, dtype=torch.int32, device=visible.device)
    prefix = col < counts[:, None]
    ok, last = _check_prefix(blocks, prefix, counts, n)
    ok &= (counts == 0) | (last == n - 1)
    ok &= compact == visible - (n - counts) * _BLOCK_SIZE
    # Check on the producing stream before either backend consumes the blocks.
    torch._assert_async(ok.all(), "Invalid FlashInfer QLI candidate blocks or compact lengths")
    req.candidates[:, 0].copy_(blocks.masked_fill(~prefix, -1))
    req.candidate_lengths[:, 0].copy_(counts)
    req.cache.indexer_compact_lens = compact.contiguous()
    req.cache.indexer_cann_candidates = None


def _sparse_inputs(req: IndexerRequest, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize a CANN source once, leaving its shared block buffers intact."""
    assert req.candidates is not None and req.candidate_lengths is not None
    meta = req.cache
    compact = meta.indexer_compact_lens
    cann = getattr(meta, "indexer_cann_candidates", None)
    if compact is not None:
        return (req.candidates if cann is None else cann)[:, 0].contiguous(), compact

    assert cann is not None
    counts = req.candidate_lengths[:, 0]
    prefix = torch.arange(_BLOCKS, device=visible.device, dtype=torch.int32) < counts[:, None]
    # CANN guarantees a valid prefix, but FI also requires increasing IDs.
    # Move the padding past the valid IDs before sorting the private copy.
    blocks = cann[:, 0].masked_fill(~prefix, torch.iinfo(torch.int32).max).sort(dim=1).values
    n = (visible + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    ok, last = _check_prefix(blocks, prefix, counts, n)
    # FI reads min(ceil(visible / 8), 2048) blocks, even with explicit lengths.
    ok &= counts == n.clamp_max(_BLOCKS)
    torch._assert_async(ok.all(), "Invalid CANN QLI candidate blocks or block counts for FlashInfer QSLI")
    blocks.masked_fill_(~prefix, -1)
    # Subtract the invisible tail only if the last visible block was selected.
    padding = torch.where(last == n - 1, n * _BLOCK_SIZE - visible, 0)
    compact = counts * _BLOCK_SIZE - padding
    meta.indexer_cann_candidates = blocks[:, None]
    meta.indexer_compact_lens = compact
    return blocks, compact


def run_indexer(source_cache, query, weights, positions, metadata, *, sparse: bool) -> IndexerResult | None:
    """Return None before publishing anything if the original A5 path must run."""
    if not isinstance(metadata, IndexerRequest):
        return None
    req = metadata
    tokens = positions.numel()
    capturing = _in_capture(positions.device)
    graph = capturing or getattr(req.cache, "indexer_graph_mode", False)
    if not tokens or positions.ndim != 1 or not _supported(req, tokens, sparse, graph=graph):
        _fallback(sparse, "unsupported indexer metadata or layout")
        return None
    q, scale = query
    if (
        q.shape != (tokens, 32, 64)
        or q.dtype not in (torch.int8, torch.uint8)
        or scale.dtype != torch.uint8
        or scale.shape not in ((tokens, 32, 4), (tokens, 32, 2, 2))
        or weights.shape != (tokens, 32)
    ):
        _fallback(sparse, "unsupported query, scale or weights")
        return None
    page = req.cache.storage_block_size
    try:
        # The optional third view is the folded cache for CANN QSLI fallback.
        kv = page_view(source_cache[:2], page)
    except ValueError:
        _fallback(sparse, "incompatible packed index cache")
        return None
    if kv.data_ptr() % 4 or scale.storage_offset() % 2:
        _fallback(sparse, "unaligned cache or scale")
        return None
    ops = _load_ops(sparse)
    if ops is None or (positions.device.type == "npu" and not _guard_indexer_kernels(sparse)):
        return None
    if graph:
        if not _capture_safe(sparse):
            _fallback(sparse, "kernel does not declare capture support without parameter updates")
            return None
        # MRV2 recreates metadata between warmup and capture. Compare the
        # fixed FI layout and options, not tensor identity or live lengths.
        key = (kv.device, kv.shape, kv.stride(), tokens, req.cache.block_table.shape[1], req.topk)
        if capturing and key not in ops.warmed:
            _fallback(sparse, "no matching graph warmup")
            return None
    # A scheduled CANN task uses its output buffer as the event key.
    # FlashInfer builds its own plan even when no such task exists.
    qli_metadata = getattr(req.cache, "qli_metadata", None)
    if qli_metadata is not None:
        wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(qli_metadata))
    visible, table, owners, capacity = _row_inputs(req, positions, graph=graph)
    # Reinterpret the packed bytes, including four E8M0 exponents per head.
    data = q.contiguous().view(torch.int8).unsqueeze(1)
    sf = scale.contiguous().view(tokens, 1, 32, 4).view(torch.int16)
    w = weights.to(torch.bfloat16).contiguous()
    if sparse:
        blocks, compact = _sparse_inputs(req, visible)
    try:
        if sparse:
            # Capture preparation together with FIRST so replay gathers current
            # KV, even when the addresses of the candidate buffers are unchanged.
            plan = ops.prepare(visible, table, owners, page, blocks, torch.int8, _BLOCK_SIZE, compact_lens=compact)
            selected = ops.select((data, sf), kv, w, plan, topk=req.topk)
        else:
            plan = ops.prepare(visible, table, owners, page, torch.int8, capacity)
            selected, _, blocks, compact = ops.select((data, sf), kv, w, plan, topk=req.topk)
    except NotImplementedError:
        # The wheel can further restrict supported shapes. Kernel failures propagate.
        _fallback(sparse, "unsupported operator configuration")
        return None
    result = _compact(selected, visible, req.topk)
    if not sparse and req.is_candidate_source:
        _publish(req, blocks, compact, visible)
    if graph and not capturing:
        ops.warmed.add(key)
    return result
