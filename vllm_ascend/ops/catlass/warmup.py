# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Sharded multi-worker precompilation for CATLASS QLI, QSFA, and MLA Prolog.

During ``compile_or_warm_up_model()``, local workers on the same host share one
CATLASS disk cache directory. Instead of having all 8 workers compile the same
shape sequentially behind a global lock during CUDA-graph capture (Decode) or
on live traffic (Prefill), this module enumerates the worker's reachable QLI,
QSFA, and MLA Prolog specializations and executes a lock-free two-pass schedule:

1. **Pass 1 (Sharded parallel compile)**: Worker ``r`` (``local_rank % S``)
   compiles only ``tasks[i]`` with ``i % S == r`` using CPU placeholder tensors
   (zero NPU HBM perturbation). Disjoint per-signature locks allow all ``S``
   workers to run ``hivmc-a5`` concurrently across CPU cores.
2. **Pass 2 (Fast-index hydration / work-stealing)**: Worker ``r`` visits the
   remaining shards starting from ``(r + 1) % S``, loading sibling-compiled
   kernels directly from ``manifest.json`` via the fast signature index in
   ~1.5 ms per kernel (skipping ``BaseDSL()._lower()``) so ``_PLAN_CACHE``,
   ``_MAIN_CACHE`` and ``_EXECUTOR_CACHE`` are 100% populated before graph
   capture or serving begins.
"""

from __future__ import annotations

import glob
import os
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.catlass_qli import (
    CATLASS_QLI_BATCH_BUCKET_MIN,
    CATLASS_QLI_HEAD_DIM,
    CATLASS_QLI_HEADS,
    CATLASS_QLI_PAGE_SIZE,
    CATLASS_QLI_QUERY_BUCKET_MIN,
    CATLASS_QLI_TOPK,
)
from vllm_ascend.attention.catlass_qsfa import (
    CATLASS_PAGE_SIZE,
    CATLASS_QSFA_TABLE_WIDTH,
    CATLASS_RECORD_BYTES,
    supports_catlass_qsfa,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

CATLASS_MLA_PROLOG_BUCKET_MIN = 8
_MLA_PROLOG_KV_DIM = 512
_MLA_PROLOG_ROPE_DIM = 64
_MLA_PROLOG_MX_GROUP = 32
_MLA_PROLOG_SUPPORTED_MODELS = ("glm_loop_text", "glm_moe_dsa")

if TYPE_CHECKING:
    from vllm_ascend.worker.worker import NPUWorker

logger = init_logger(__name__)


def _flatten_groups(items: Any) -> Iterable[Any]:
    if items is None:
        return
    if isinstance(items, (list, tuple)):
        for item in items:
            yield from _flatten_groups(item)
    else:
        yield items


def _collect_layer_table_columns(worker: NPUWorker, default_cols: int) -> dict[str, int]:
    """Map attention/indexer layer names to their bound block-table width."""
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        return {}

    layer_cols: dict[str, int] = {}
    group_sources = (
        getattr(runner, "attn_groups", None),
        getattr(getattr(runner, "speculator", None), "attn_groups", None),
        getattr(getattr(runner, "drafter", None), "draft_attn_groups", None),
    )
    for source in group_sources:
        for group in _flatten_groups(source):
            cols: int | None = None
            kernel_bt = getattr(group, "kernel_block_table", None)
            if isinstance(kernel_bt, torch.Tensor) and kernel_bt.ndim >= 2:
                cols = int(kernel_bt.shape[-1])
            elif hasattr(runner, "block_tables") and getattr(runner.block_tables, "block_tables", None):
                gid = getattr(group, "kv_cache_group_id", None)
                if gid is not None and gid < len(runner.block_tables.block_tables):
                    gpu_bt = getattr(runner.block_tables.block_tables[gid], "gpu", None)
                    if isinstance(gpu_bt, torch.Tensor) and gpu_bt.ndim >= 2:
                        cols = int(gpu_bt.shape[-1])
                        spec = getattr(group, "kv_cache_spec", None)
                        kbs = getattr(group, "kernel_block_size", None)
                        if spec is not None and kbs and getattr(spec, "block_size", kbs) >= kbs:
                            cols *= int(spec.block_size) // int(kbs)
            elif hasattr(runner, "input_batch") and getattr(runner.input_batch, "block_table", None):
                gid = getattr(group, "kv_cache_group_id", None)
                if gid is not None and gid < len(runner.input_batch.block_table):
                    bt_entry = runner.input_batch.block_table[gid]
                    get_dev = getattr(bt_entry, "get_device_tensor", None)
                    if callable(get_dev):
                        dev_bt = get_dev()
                        if isinstance(dev_bt, torch.Tensor) and dev_bt.ndim >= 2:
                            cols = int(dev_bt.shape[-1])
            resolved_cols = default_cols if not cols or cols <= 0 else cols
            for lname in getattr(group, "layer_names", ()) or ():
                layer_cols[str(lname)] = resolved_cols
    return layer_cols


def _discover_qli_layouts(
    worker: NPUWorker,
    layer_cols: dict[str, int],
    default_cols: int,
) -> set[tuple[int, int, int, int, bool]]:
    """Return unique ``(num_pages, k_stride0, sk_stride0, table_cols, use_pcp)`` tuples."""
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend

    seen_indexers: set[int] = set()
    candidates: list[AscendSFAIndexerBackend] = []

    static_ctx = worker.vllm_config.compilation_config.static_forward_context
    for layer in static_ctx.values():
        indexer = getattr(getattr(layer, "impl", None), "indexer", None)
        if isinstance(indexer, AscendSFAIndexerBackend) and id(indexer) not in seen_indexers:
            seen_indexers.add(id(indexer))
            candidates.append(indexer)

    runner = getattr(worker, "model_runner", None)
    for model_obj in (
        getattr(runner, "model", None),
        getattr(getattr(runner, "speculator", None), "draft_model", None),
        getattr(getattr(runner, "drafter", None), "model", None),
    ):
        modules_fn = getattr(model_obj, "modules", None)
        if callable(modules_fn):
            for mod in modules_fn():
                if isinstance(mod, AscendSFAIndexerBackend) and id(mod) not in seen_indexers:
                    seen_indexers.add(id(mod))
                    candidates.append(mod)

    layouts: set[tuple[int, int, int, int, bool]] = set()
    for indexer in candidates:
        if not getattr(indexer, "enable_catlass_qli", False):
            continue
        k_cache_layer = getattr(indexer, "k_cache", None)
        kv_cache = getattr(k_cache_layer, "kv_cache", None)
        if not isinstance(kv_cache, (list, tuple)) or len(kv_cache) != 2:
            continue
        key, key_scale = kv_cache
        if (
            not isinstance(key, torch.Tensor)
            or not isinstance(key_scale, torch.Tensor)
            or key.dtype != torch.float8_e4m3fn
            or key.ndim != 4
            or tuple(key.shape[1:]) != (CATLASS_QLI_PAGE_SIZE, 1, CATLASS_QLI_HEAD_DIM)
            or key_scale.dtype != torch.float8_e8m0fnu
            or tuple(key_scale.shape) != (*key.shape[:3], 2, 2)
            or key.stride()[1:] != (128, 128, 1)
            or key_scale.stride()[1:] != (4, 4, 2, 1)
            or key.stride(0) < CATLASS_QLI_PAGE_SIZE * CATLASS_QLI_HEAD_DIM
            or key_scale.stride(0) < CATLASS_QLI_PAGE_SIZE * 4
        ):
            continue
        prefix = str(getattr(k_cache_layer, "prefix", ""))
        table_cols = layer_cols.get(prefix, default_cols)
        if table_cols <= 0:
            continue
        layouts.add(
            (
                int(key.shape[0]),
                int(key.stride(0)),
                int(key_scale.stride(0)),
                int(table_cols),
                bool(getattr(indexer, "use_pcp", False)),
            )
        )
    return layouts


def _extract_first_cache_tensor(kv_cache_attr: Any) -> torch.Tensor | None:
    if isinstance(kv_cache_attr, torch.Tensor):
        return kv_cache_attr if kv_cache_attr.numel() > 0 else None
    if isinstance(kv_cache_attr, (list, tuple)) and kv_cache_attr:
        return _extract_first_cache_tensor(kv_cache_attr[0])
    return None


def _discover_qsfa_page_counts(worker: NPUWorker) -> set[int]:
    """Return unique paged FP8 main-cache page counts eligible for CATLASS QSFA."""
    fusion = get_ascend_config().ascend_fusion_config
    if fusion.fusion_ops_catlass_qsfa is not True or not supports_catlass_qsfa(worker.vllm_config):
        return set()

    page_counts: set[int] = set()
    static_ctx = worker.vllm_config.compilation_config.static_forward_context
    for layer in static_ctx.values():
        cache = _extract_first_cache_tensor(getattr(layer, "kv_cache", None))
        if cache is None or cache.dtype != torch.float8_e4m3fn or cache.shape[-1] != CATLASS_RECORD_BYTES:
            continue
        if cache.ndim == 4 and cache.shape[1:3] == (CATLASS_PAGE_SIZE, 1):
            page_counts.add(int(cache.shape[0]))
        elif cache.ndim == 4 and cache.shape[2] == 1 and (cache.shape[0] * cache.shape[1]) % CATLASS_PAGE_SIZE == 0:
            page_counts.add(int(cache.shape[0] * cache.shape[1]) // CATLASS_PAGE_SIZE)
    return page_counts


def _max_pcp_local_rows(
    *,
    max_batched_tokens: int,
    pcp_size: int,
    max_num_seqs: int,
) -> int:
    """Return an upper bound on per-rank local rows after PCP DualChunkSwap.

    Under ``PCP = P > 1``, ``PCPManager`` partitions each prefill request ``L_i``
    into ``2 * P`` chunks of width ``ceil(L_i / (2 * P))`` and assigns two chunks
    to each rank (ranks ``1..P-1`` receive two full chunks while rank ``0``
    absorbs the tail slack), padding all ranks to ``max(per_rank_num_tokens)``.
    When multiple chunked-prefill slices share a step (``max_num_seqs > 1``),
    per-request ceiling remainders accumulate beyond ``ceil(M / P)`` (e.g.
    ``8170 + 8214 = 16384`` at ``P = 8`` yields ``2 * (511 + 514) = 2050 > 2048``),
    requiring the next power-of-two bucket (``4096``).
    """
    if pcp_size <= 1:
        return max(1, max_batched_tokens)
    num_chunks = 2 * pcp_size
    if max_num_seqs <= 1:
        return min(max_batched_tokens, max(1, 2 * ((max_batched_tokens + num_chunks - 1) // num_chunks)))
    k = min(max_num_seqs, max_batched_tokens)
    ceil_bound = 2 * ((max_batched_tokens + (num_chunks - 1) * k) // num_chunks)
    slope_bound = max(
        (2 * max_batched_tokens) // (pcp_size + 1),
        (max_batched_tokens + pcp_size - 1) // pcp_size + k,
    )
    return min(max_batched_tokens, max(1, min(ceil_bound, slope_bound)))


def _enumerate_qli_shapes(
    worker: NPUWorker,
    *,
    use_pcp: bool,
) -> list[tuple[int, int]]:
    """Return sorted unique ``(physical_rows, physical_batch)`` pairs for QLI."""
    vllm_cfg = worker.vllm_config
    sched_cfg = vllm_cfg.scheduler_config
    comp_cfg = vllm_cfg.compilation_config
    model_cfg = vllm_cfg.model_config
    par_cfg = vllm_cfg.parallel_config
    spec_cfg = vllm_cfg.speculative_config

    max_num_seqs = max(1, int(sched_cfg.max_num_seqs))
    max_batched_tokens = max(1, int(sched_cfg.max_num_batched_tokens))
    query_len = 1 + (int(spec_cfg.num_speculative_tokens or 0) if spec_cfg is not None else 0)

    shapes: set[tuple[int, int]] = set()
    if use_pcp:
        pcp_size = max(1, int(par_cfg.prefill_context_parallel_size))
        max_local_rows = max(
            CATLASS_QLI_QUERY_BUCKET_MIN,
            _max_pcp_local_rows(
                max_batched_tokens=max_batched_tokens,
                pcp_size=pcp_size,
                max_num_seqs=max_num_seqs,
            ),
        )
        max_row_bucket = max(
            CATLASS_QLI_QUERY_BUCKET_MIN,
            1 << (max_local_rows - 1).bit_length(),
        )
        # Cover batch buckets 8..32 (or up to VLLM_CATLASS_WARMUP_MAX_PCP_BATCH)
        # so c=1, c=8 and c=32 short/long prompts all hit precompiled kernels.
        env_max_batch = int(os.getenv("VLLM_CATLASS_WARMUP_MAX_PCP_BATCH", "32"))
        batch_cap = max(
            CATLASS_QLI_BATCH_BUCKET_MIN,
            1 << (min(max_num_seqs, max(CATLASS_QLI_BATCH_BUCKET_MIN, env_max_batch)) - 1).bit_length(),
        )
        b = CATLASS_QLI_BATCH_BUCKET_MIN
        while b <= batch_cap:
            r = CATLASS_QLI_QUERY_BUCKET_MIN
            while r <= max_row_bucket:
                shapes.add((r, b))
                r <<= 1
            b <<= 1
        return sorted(shapes)

    # Non-PCP (Decode / graph-capture or single-rank eager): preserve exact
    # unbucketed capture shapes so decode runs with zero padding copy overhead.
    runner = getattr(worker, "model_runner", None)
    dispatcher = getattr(runner, "cudagraph_dispatcher", None)
    cg_keys = getattr(dispatcher, "cudagraph_keys", None)
    if isinstance(cg_keys, dict):
        for desc_set in cg_keys.values():
            for desc in desc_set or ():
                nt = getattr(desc, "num_tokens", None)
                nr = getattr(desc, "num_reqs", None)
                if isinstance(nt, int) and nt > 0 and isinstance(nr, int) and nr > 0:
                    shapes.add((nt, nr))

    if not model_cfg.enforce_eager and comp_cfg.cudagraph_mode != CUDAGraphMode.NONE:
        decode_qlens = [query_len]
        get_qlens = getattr(vllm_cfg, "get_decode_cudagraph_query_lens", None)
        uniform_qlen = getattr(vllm_cfg, "uniform_decode_query_len", query_len)
        if callable(get_qlens):
            try:
                qlens = list(get_qlens(uniform_qlen))
                if qlens:
                    decode_qlens = [int(q) for q in qlens if int(q) > 0]
            except Exception:
                pass
        for size in comp_cfg.cudagraph_capture_sizes or ():
            size_i = int(size)
            if size_i <= 0:
                continue
            matched = False
            for qlen in decode_qlens:
                if size_i % qlen == 0 and (size_i // qlen) <= max_num_seqs:
                    shapes.add((size_i, max(1, size_i // qlen)))
                    matched = True
            if not matched:
                shapes.add((size_i, min(max_num_seqs, max(1, (size_i + query_len - 1) // query_len))))

    for warm_size in comp_cfg.compile_sizes or ():
        if isinstance(warm_size, int) and warm_size > 0:
            shapes.add((warm_size, min(max_num_seqs, max(1, (warm_size + query_len - 1) // query_len))))

    return sorted(shapes)


def _enumerate_mla_prolog_tokens(
    worker: NPUWorker,
    *,
    long_d192_supported: bool,
) -> list[int]:
    """Return sorted unique ``tokens`` extents to precompile for CATLASS MLA Prolog.

    * Eager / PCP Prefill: power-of-two row buckets ``8..max_row_bucket`` so
      arbitrary dynamic prompt lengths execute with zero runtime compilation.
    * Graph-captured Decode: all exact ``cudagraph_capture_sizes`` (zero padding
      inside captured decode graphs) plus power-of-two eager buckets ``8..512``
      so eager warmup runs and eager speculative drafters (e.g. MTP with
      ``enforce_eager=True``) also execute with zero runtime compilation.
    """
    vllm_cfg = worker.vllm_config
    sched_cfg = vllm_cfg.scheduler_config
    comp_cfg = vllm_cfg.compilation_config
    model_cfg = vllm_cfg.model_config
    par_cfg = vllm_cfg.parallel_config

    pcp_size = max(1, int(getattr(par_cfg, "prefill_context_parallel_size", 1) or 1))
    max_batched_tokens = max(1, int(sched_cfg.max_num_batched_tokens))
    token_cap = None if long_d192_supported else 512

    tokens_set: set[int] = set()
    is_decode_graph = (
        pcp_size == 1
        and not bool(getattr(model_cfg, "enforce_eager", False))
        and comp_cfg.cudagraph_mode != CUDAGraphMode.NONE
    )
    if is_decode_graph:
        for nt, _nr in _enumerate_qli_shapes(worker, use_pcp=False):
            if token_cap is None or nt <= token_cap:
                tokens_set.add(int(nt))
        max_eager_bucket = max(
            CATLASS_MLA_PROLOG_BUCKET_MIN,
            1 << (max_batched_tokens - 1).bit_length(),
        )
        if token_cap is not None:
            max_eager_bucket = min(max_eager_bucket, token_cap)
        b = CATLASS_MLA_PROLOG_BUCKET_MIN
        while b <= max_eager_bucket:
            tokens_set.add(b)
            b <<= 1
        return sorted(tokens_set)

    max_num_seqs = max(1, int(sched_cfg.max_num_seqs))
    max_local_rows = max(
        CATLASS_MLA_PROLOG_BUCKET_MIN,
        _max_pcp_local_rows(
            max_batched_tokens=max_batched_tokens,
            pcp_size=pcp_size,
            max_num_seqs=max_num_seqs,
        ),
    )
    max_row_bucket = max(
        CATLASS_MLA_PROLOG_BUCKET_MIN,
        1 << (max_local_rows - 1).bit_length(),
    )
    if token_cap is not None:
        max_row_bucket = min(max_row_bucket, token_cap)
    b = CATLASS_MLA_PROLOG_BUCKET_MIN
    while b <= max_row_bucket:
        tokens_set.add(b)
        b <<= 1
    return sorted(tokens_set)


def _discover_mla_prolog_specs(worker: NPUWorker) -> list[dict[str, Any]]:
    """Discover unique MLA Prolog layer geometries/caches and prepare layer bindings."""
    fusion = get_ascend_config().ascend_fusion_config
    enabled = getattr(fusion, "fusion_ops_catlass_mla_prolog", False)
    hf_text_cfg = getattr(worker.vllm_config.model_config, "hf_text_config", None)
    model_type = getattr(hf_text_cfg, "model_type", None)
    if enabled is False:
        return []
    if enabled is None and model_type != "glm_loop_text":
        return []
    if enabled is True and model_type not in _MLA_PROLOG_SUPPORTED_MODELS:
        return []

    try:
        from vllm_ascend.ops.catlass import mla_prolog_opt as mla_mod
    except ImportError:
        return []

    specs_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    synced_devices: set[torch.device] = set()
    static_ctx = worker.vllm_config.compilation_config.static_forward_context

    for layer in static_ctx.values():
        impl = getattr(layer, "impl", None)
        if impl is None or getattr(impl, "rl_weight_update_enabled", False):
            continue
        qt = getattr(impl, "_quant_type", None)
        if (
            getattr(qt, "__name__", "") != "AscendW8A8MXFP8DynamicLinearMethod"
            or not getattr(impl, "enable_sparse_sfa_c8", False)
            or getattr(impl, "c8_cache_dtype", None) != torch.float8_e4m3fn
            or not getattr(impl, "use_rope", False)
            or getattr(impl, "sfa_qsfa_tile_size", None) != 128
            or getattr(impl, "sfa_qsfa_k_nope_clip_alpha", None) is not None
        ):
            continue

        cache = _extract_first_cache_tensor(getattr(layer, "kv_cache", None))
        if (
            cache is None
            or cache.ndim != 4
            or tuple(cache.shape[2:]) != (1, CATLASS_RECORD_BYTES)
            or cache.dtype != torch.float8_e4m3fn
            or not cache.is_contiguous()
        ):
            continue
        cache_rows = int(cache.numel() // CATLASS_RECORD_BYTES)
        if cache_rows <= 0 or cache_rows >= 2**31:
            continue

        q_ln = getattr(impl, "q_a_layernorm", None)
        kv_ln = getattr(impl, "kv_a_layernorm", None)
        w_dq = getattr(impl, "weight_dq", None)
        w_dkv = getattr(impl, "weight_dkv_kr", None)
        w_uq = getattr(impl, "weight_uq_qr", None)
        w_uk = getattr(impl, "W_UK_T", None)
        s_dq = getattr(impl, "weight_dq_scale", None)
        s_dkv = getattr(impl, "weight_dkv_kr_scale", None)
        s_uq = getattr(impl, "weight_uq_qr_scale", None)
        if any(x is None for x in (q_ln, kv_ln, w_dq, w_dkv, w_uq, w_uk, s_dq, s_dkv, s_uq)):
            continue

        gamma_q = q_ln.weight.data
        gamma_kv = kv_ln.weight.data
        if w_uk.ndim != 3 or w_uk.dtype != torch.bfloat16 or not w_uk.is_contiguous():
            continue
        heads, head_dim, kv_dim = (int(v) for v in w_uk.shape)
        if w_dq.ndim != 2 or kv_dim != _MLA_PROLOG_KV_DIM:
            continue
        hidden, rank = int(w_dq.shape[0]), int(w_dq.shape[1])
        valid_geometry = (
            (hidden, rank, head_dim) == (7168, 1536, 128)
            and heads in (12, 96)
            or ((hidden, rank, head_dim) == (6144, 2048, 192) and heads in (8, 64))
        )
        if not valid_geometry:
            continue

        weight_shapes = (
            (hidden, rank),
            (hidden, _MLA_PROLOG_KV_DIM + _MLA_PROLOG_ROPE_DIM),
            (rank, heads * (head_dim + _MLA_PROLOG_ROPE_DIM)),
        )
        weights = (w_dq, w_dkv, w_uq)
        raw_scales = (
            s_dq.view(torch.float8_e8m0fnu),
            s_dkv.view(torch.float8_e8m0fnu),
            s_uq.view(torch.float8_e8m0fnu),
        )
        if any(
            tuple(w.shape) != (inp, out)
            or w.dtype != torch.float8_e4m3fn
            or torch_npu.get_npu_format(w) != ACL_FORMAT_FRACTAL_NZ
            or tuple(sc.shape) != (out, inp // _MLA_PROLOG_MX_GROUP)
            for w, sc, (inp, out) in zip(weights, raw_scales, weight_shapes)
        ):
            continue

        eps_cq = float(q_ln.variance_epsilon)
        eps_ckv = float(kv_ln.variance_epsilon)
        prepared = getattr(impl, "_catlass_mla_prolog_prepared", None)
        if prepared is None or not prepared.matches(eps_cq, eps_ckv, 1.0, 1.0, 1):
            prepared = mla_mod.PreparedMlaPrologWeights(
                w_dq,
                w_uq,
                w_uk,
                w_dkv,
                gamma_q,
                gamma_kv,
                raw_scales[0],
                raw_scales[2],
                raw_scales[1],
                eps_cq,
                eps_ckv,
                qc_qr_scale=1.0,
                kc_scale=1.0,
                weight_layout=1,
            )
            impl._catlass_mla_prolog_prepared = prepared
            synced_devices.add(w_dq.device)

        spec_key = (w_dq.device, hidden, rank, heads, head_dim, kv_dim, cache_rows)
        if spec_key not in specs_by_key:
            cache_bytes = cache.view(torch.uint8).view(-1, CATLASS_RECORD_BYTES)
            long_d192 = enabled is True and (hidden, rank, head_dim, heads) == (6144, 2048, 192, 64)
            specs_by_key[spec_key] = {
                "device": w_dq.device,
                "hidden": hidden,
                "low_rank": rank,
                "heads": heads,
                "head_dim": head_dim,
                "kv_dim": kv_dim,
                "cache_rows": cache_rows,
                "prepared": prepared,
                "cache_bytes_binding": mla_mod._static(cache_bytes),
                "long_d192_supported": long_d192,
            }

    # Ensure converted weight scale events are completed before NPU graph capture starts.
    for dev in synced_devices:
        torch.npu.current_stream(dev).synchronize()

    return [specs_by_key[k] for k in sorted(specs_by_key, key=lambda x: (str(x[0]), x[1:]))]


def _make_mla_prolog_warmup_task(
    *,
    spec: dict[str, Any],
    tokens: int,
    cores: int,
) -> Callable[[], bool]:
    def _run() -> bool:
        from vllm_ascend.ops.catlass import mla_prolog_opt as mla_mod

        precompile_fn = getattr(mla_mod, "precompile_mla_prolog_for_warmup", None)
        if callable(precompile_fn):
            return bool(
                precompile_fn(
                    device=spec["device"],
                    tokens=tokens,
                    hidden=spec["hidden"],
                    low_rank=spec["low_rank"],
                    heads=spec["heads"],
                    head_dim=spec["head_dim"],
                    kv_dim=spec["kv_dim"],
                    cache_rows=spec["cache_rows"],
                    prepared=spec["prepared"],
                    cache_bytes_binding=spec["cache_bytes_binding"],
                    block_num=cores,
                )
            )
        return False

    return _run


def _enumerate_qsfa_constants(
    *,
    cores: int,
    kv_pages: int,
    max_rows: int,
) -> list[tuple[bool, ...]]:
    """Return all unique 13-boolean QSFA specialization tuples reachable up to ``max_rows``."""
    from vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2 import (
        _MODE2_PAGE_SIZE,
        _MODE2_RECORD_BYTES,
    )

    seen: set[tuple[bool, ...]] = set()
    ordered: list[tuple[bool, ...]] = []
    # Constants depend monotonically on waves and blocks; sampling 1..max(4*cores, 256)
    # plus max_rows covers every distinct single-wave, two-wave and >=3-wave regime.
    probe_limit = min(max_rows, max(4 * max(1, cores) + 4, 256))
    candidate_rows = list(range(1, probe_limit + 1))
    if max_rows > probe_limit:
        candidate_rows.append(max_rows)

    kv_fit_pair = kv_pages * _MODE2_PAGE_SIZE * (_MODE2_RECORD_BYTES // 16) <= (1 << 31)
    kv_fit_mask = kv_pages * _MODE2_PAGE_SIZE <= 0xFF000000

    for rows in candidate_rows:
        blocks = min(cores, rows)
        waves = (rows + blocks - 1) // blocks
        stream_queries = waves >= 2
        split_startup = waves == 1 and rows < cores
        bypass_kv_cache = stream_queries and waves >= 3
        if stream_queries:
            blocks = (rows + waves - 1) // waves
        full_topk_single_wave = waves == 1
        light_two_wave = stream_queries and waves == 2 and 4 * blocks <= 3 * cores
        masked_cast = full_topk_single_wave or light_two_wave
        mixed_kv_cache = stream_queries and waves == 2 and not light_two_wave
        pair_descriptors = (split_startup or (light_two_wave and 3 * blocks <= 2 * cores)) and kv_fit_pair
        descriptor_mask = (mixed_kv_cache or bypass_kv_cache) and kv_fit_mask
        constants = (
            True,
            False,
            False,
            False,
            stream_queries,
            waves == 1,
            bypass_kv_cache,
            stream_queries and waves <= 2,
            split_startup,
            masked_cast,
            mixed_kv_cache,
            pair_descriptors,
            descriptor_mask,
        )
        if constants not in seen:
            seen.add(constants)
            ordered.append(constants)
    return ordered


def _make_qsfa_warmup_task(
    device_str: str,
    constants: tuple[bool, ...],
) -> Callable[[], bool]:
    def _run() -> bool:
        import catlass.tla as tla
        from catlass.tla.runtime import from_dlpack

        from vllm_ascend.ops.catlass import mixed_quant_sparse_flash_mla_quant_mode2 as qsfa_mod

        key = (id(qsfa_mod.sparse_flash_mla_quant_mode2_kernel), device_str, constants)
        if key in qsfa_mod._EXECUTOR_CACHE:
            return False

        cpu = torch.device("cpu")
        dtypes = (
            torch.bfloat16,
            torch.uint8,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.float32,
            torch.bfloat16,
            torch.float32,
            torch.float32,
        )
        args = tuple(
            from_dlpack(
                torch.empty((16,), dtype=dt, device=cpu),
                layout_tag=tla.arch.RowMajor,
                origin_shape=(16,),
            ).mark_layout_dynamic()
            for dt in dtypes
        ) + (
            tla.Float32(qsfa_mod.HEAD_DIM**-0.5),
            tla.Int32(64),
            tla.Int32(8),
            tla.Int32(0),
            tla.Int32(64),
            tla.Int32(min(1024, CATLASS_QSFA_TABLE_WIDTH)),
        )
        executor = qsfa_mod.compile_catlass_kernel(
            qsfa_mod.sparse_flash_mla_quant_mode2_kernel,
            *args,
            *constants,
            options=qsfa_mod.NPU_ARCH,
            log_prefix="CATLASS_QSFA",
        )
        if len(qsfa_mod._EXECUTOR_CACHE) >= qsfa_mod._EXECUTOR_CACHE_LIMIT:
            qsfa_mod._EXECUTOR_CACHE.clear()
        qsfa_mod._EXECUTOR_CACHE[key] = executor
        return True

    return _run


def _make_qli_plan_warmup_task(
    *,
    device_str: str,
    rows: int,
    batch: int,
    table_cols: int,
    workers: int,
) -> Callable[[], bool]:
    def _run() -> bool:
        from vllm_ascend.ops.catlass.qli import quant_lightning_indexer_v2_single_plan as plan_mod

        cpu = torch.device("cpu")
        capacity = table_cols * CATLASS_QLI_PAGE_SIZE
        plan = plan_mod.alloc_qli_v2_metadata_plan(
            batch,
            rows,
            capacity,
            num_heads=CATLASS_QLI_HEADS,
            workers=workers,
            topk=CATLASS_QLI_TOPK,
            device=cpu,
        )
        starts = torch.empty((batch + 1,), dtype=torch.int32, device=cpu)
        lengths = torch.empty((batch,), dtype=torch.int32, device=cpu)
        views, constexpr = plan_mod._prepare_launch(
            plan,
            cu_seqlens_q=starts,
            seqused_k=lengths,
            mask_mode=3,
            cmp_ratio=1,
            layout_k="PA_BBND",
        )
        key = constexpr + (device_str,)
        if key in plan_mod._PLAN_CACHE:
            return False
        artifact = plan_mod.compile_kernel(
            plan_mod.qli_v2_metadata_plan,
            *views,
            *constexpr,
            options=plan_mod._COMPILE_OPTIONS,
        )
        if len(plan_mod._PLAN_CACHE) >= 512:
            plan_mod._PLAN_CACHE.clear()
        plan_mod._PLAN_CACHE[key] = artifact
        return True

    return _run


def _make_qli_main_warmup_task(
    *,
    device_str: str,
    rows: int,
    batch: int,
    num_pages: int,
    k_stride0: int,
    sk_stride0: int,
    table_cols: int,
    workers: int,
) -> Callable[[], bool]:
    def _run() -> bool:
        from vllm_ascend.ops.catlass.qli import quant_lightning_indexer_v2_single as main_mod
        from vllm_ascend.ops.catlass.qli import quant_lightning_indexer_v2_single_plan as plan_mod

        cpu = torch.device("cpu")
        page = CATLASS_QLI_PAGE_SIZE
        topk = CATLASS_QLI_TOPK
        quant_mode = 3
        data_dim = 128
        layout_k = "PA_BBND"
        local_topk = int(topk) == 2048
        role_pipeline = (
            local_topk
            and layout_k == "PA_BBND"
            and page == 128
            and not main_mod.S1_MXFP8
            and main_mod.S1_HAS_BF16_FMA
            and main_mod.S1_EPI_MODE == "dyn6"
        )
        capacity = table_cols * page
        meta_plan = plan_mod.alloc_qli_v2_metadata_plan(
            batch,
            rows,
            capacity,
            num_heads=CATLASS_QLI_HEADS,
            workers=workers,
            topk=topk,
            device=cpu,
        )
        max_k = max(256, main_mod._align256(capacity))
        out_stride = main_mod.row_stride(int(topk))
        slot_rows = int(meta_plan.max_slots) * 6
        trunk = main_mod.choose_local_trunk(int(topk))
        ppr = main_mod.choose_parts_per_round(int(topk))
        ld_row_stride = main_mod._coprime_row_stride(rows)
        while ppr > 1 and main_mod.ld_arena_offsets(int(topk), ppr)["total"] > main_mod.LD_ARENA_BYTES:
            ppr -= 1
        arena_bytes = main_mod.single_arena_bytes(int(topk), trunk, ppr)
        local_trunk = 8192
        if local_topk:
            s1_bytes = 0 if role_pipeline else main_mod.S1_ARENA_BYTES
            if role_pipeline:
                arena_bytes = max(arena_bytes, main_mod.ROLE_S1_ARENA_BYTES)
            for cand in (22528, 20480, 16384, 8192):
                if s1_bytes + main_mod.topk_arena_bytes(int(topk), cand) <= arena_bytes:
                    local_trunk = cand
                    break
        short_k = role_pipeline and max_k <= 16384
        k_prefetch = role_pipeline

        main_key = (
            rows,
            (num_pages, page, 1, data_dim),
            max_k,
            int(topk),
            out_stride,
            slot_rows,
            int(meta_plan.max_segments),
            int(meta_plan.max_slots),
            trunk,
            local_trunk,
            ppr,
            arena_bytes,
            layout_k,
            page,
            int(workers),
            False,
            (batch, table_cols),
            device_str,
            bool(local_topk),
            bool(role_pipeline),
            k_prefetch,
            short_k,
            quant_mode,
            k_stride0,
            sk_stride0,
        )
        if main_key in main_mod._MAIN_CACHE:
            return False

        q_u8 = torch.empty((rows, CATLASS_QLI_HEADS, data_dim), dtype=torch.uint8, device=cpu)
        k_u8 = torch.empty_strided(
            (num_pages, page, 1, data_dim),
            (k_stride0, data_dim, data_dim, 1),
            dtype=torch.uint8,
            device=cpu,
        )
        sq_u8 = torch.empty((rows, CATLASS_QLI_HEADS, 2, 2), dtype=torch.uint8, device=cpu)
        sk_u8 = torch.empty_strided(
            (num_pages, page, 1, 2, 2),
            (sk_stride0, 4, 4, 2, 1),
            dtype=torch.uint8,
            device=cpu,
        )
        w = torch.empty((rows, CATLASS_QLI_HEADS), dtype=torch.float32, device=cpu)
        block_table = torch.empty((batch, table_cols), dtype=torch.int32, device=cpu)
        keys = torch.empty((rows, max_k), dtype=torch.uint16, device=cpu)
        out_idx = torch.empty((rows, out_stride), dtype=torch.int32, device=cpu)
        out_val = torch.empty((rows, out_stride), dtype=torch.bfloat16, device=cpu)
        part_idx = torch.empty((slot_rows, out_stride), dtype=torch.int32, device=cpu)
        part_bits = torch.empty((slot_rows, out_stride), dtype=torch.uint16, device=cpu)
        offsets = torch.empty((rows,), dtype=torch.int32, device=cpu)

        s1_views = main_mod._s1_6q256_keys_views(
            q_u8,
            k_u8,
            sq_u8,
            sk_u8,
            w,
            meta_plan.s1_tasks,
            keys,
            block_table=block_table,
            control=meta_plan.s1_control,
            layout_k=layout_k,
            page_size=page,
            quant_mode=quant_mode,
        )
        views = list(s1_views)
        views.extend(
            main_mod._view(x)
            for x in (
                meta_plan.seg_valid,
                meta_plan.seg_qrow,
                meta_plan.seg_visible,
                meta_plan.seg_row_visible,
                meta_plan.seg_kbegin,
                meta_plan.seg_klocal,
                meta_plan.seg_active,
                meta_plan.seg_slot,
                meta_plan.control,
                meta_plan.ld_base,
                meta_plan.ld_parts,
                meta_plan.ld_m,
                out_idx,
                out_val,
                part_idx,
                part_bits,
                offsets,
            )
        )
        artifact = main_mod.compile_kernel(
            main_mod.qli_v2_single_main,
            *views,
            rows,
            slot_rows,
            arena_bytes,
            int(topk),
            out_stride,
            out_stride,
            int(meta_plan.max_segments),
            int(meta_plan.max_slots),
            trunk,
            local_trunk,
            ppr,
            layout_k,
            page,
            max_k,
            int(workers),
            False,
            bool(local_topk),
            int(ld_row_stride),
            data_dim,
            bool(role_pipeline),
            k_prefetch,
            short_k,
            k_stride0,
            sk_stride0,
            options="--npu-arch 3510",
        )
        if len(main_mod._MAIN_CACHE) >= 512:
            main_mod._MAIN_CACHE.clear()
        main_mod._MAIN_CACHE[main_key] = artifact
        return True

    return _run


def _resolve_local_shard_topology(worker: NPUWorker) -> tuple[int, int]:
    """Return ``(shard_rank, num_shards)`` for local workers sharing this host."""
    par_cfg = worker.vllm_config.parallel_config
    world_size = max(1, int(getattr(par_cfg, "world_size", 1) or 1))
    dp_local = max(1, int(getattr(par_cfg, "data_parallel_size_local", 1) or 1))
    dp_size = max(dp_local, int(getattr(par_cfg, "data_parallel_size", 1) or 1))
    try:
        dev_count = max(1, int(torch.npu.device_count()))
    except Exception:
        dev_count = 1
    # External DP launchers set ASCEND_RT_VISIBLE_DEVICES=<single_card> per
    # process (making torch.npu.device_count() == 1 and dp_local == 1) while 8
    # processes still share one host and one CATLASS cache directory.
    if dp_size > 1 and dp_local == 1 and dev_count == 1:
        host_devs = len(glob.glob("/dev/davinci[0-9]*"))
        if host_devs > 1:
            dev_count = host_devs
    num_shards = max(1, min(dev_count, world_size * dp_size))
    local_rank = max(0, int(getattr(worker, "local_rank", 0) or 0))
    # Internal or external DP engines with assigned physical devices can each
    # expose local_rank=0; derive the host-local shard from DP rank or visible
    # physical device ID.
    dp_rank = getattr(par_cfg, "data_parallel_rank_local", None)
    if dp_rank is None or (dp_local == 1 and dp_size > 1):
        for attr in ("data_parallel_rank", "data_parallel_index", "data_parallel_rank_local"):
            val = getattr(par_cfg, attr, None)
            if val is not None:
                dp_rank = val
                break
    if dp_size > 1 and dp_rank is not None:
        local_rank = int(dp_rank) * world_size + (local_rank % world_size)
    elif dp_size > 1:
        vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")[0].strip()
        if vis.isdigit():
            local_rank = int(vis)
    return local_rank % num_shards, num_shards


def run_sharded_warmup_tasks(
    tasks: list[Callable[[], bool]],
    *,
    shard_rank: int,
    num_shards: int,
) -> tuple[int, int, float, float]:
    """Execute ``tasks`` in two passes: local shard first, remaining shards rotated."""
    if not tasks:
        return 0, 0, 0.0, 0.0
    num_shards = max(1, int(num_shards))
    shard_rank = int(shard_rank) % num_shards

    t0 = time.perf_counter()
    pass1_count = 0
    for idx in range(shard_rank, len(tasks), num_shards):
        if tasks[idx]():
            pass1_count += 1
    t1 = time.perf_counter()

    pass2_count = 0
    for offset in range(1, num_shards):
        peer_shard = (shard_rank + offset) % num_shards
        for idx in range(peer_shard, len(tasks), num_shards):
            if tasks[idx]():
                pass2_count += 1
    t2 = time.perf_counter()
    return pass1_count, pass2_count, t1 - t0, t2 - t1


def _is_catlass_warmup_enabled(worker: NPUWorker) -> bool:
    """Return whether startup CATLASS precompilation should run."""
    raw = os.environ.get("VLLM_CATLASS_WARMUP", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    # vLLM's `--enforce-eager` unconditionally resets
    # `kernel_config.enable_jit_warmup = False` to skip torch.compile / GPU
    # autotuning, whereas CATLASS TLA kernels still require CPU `hivmc-a5`
    # compilation in eager Prefill (PCP) mode. Only skip on
    # `enable_jit_warmup=False` when not auto-cleared by `enforce_eager`.
    model_cfg = getattr(worker.vllm_config, "model_config", None)
    enforce_eager = bool(getattr(model_cfg, "enforce_eager", False))
    if not enforce_eager:
        kernel_config = getattr(worker.vllm_config, "kernel_config", None)
        if not getattr(kernel_config, "enable_jit_warmup", True):
            return False
    return True


def warmup_catlass_kernels(worker: NPUWorker) -> None:
    """Precompile and populate in-memory caches for CATLASS QSFA and QLI kernels."""
    if getattr(worker, "_catlass_kernels_warmed_up", False):
        return
    if not _is_catlass_warmup_enabled(worker):
        return

    fusion = get_ascend_config().ascend_fusion_config
    mla_prolog_enabled = bool(getattr(fusion, "fusion_ops_catlass_mla_prolog", False))
    if not (fusion.fusion_ops_catlass_qli or fusion.fusion_ops_catlass_qsfa or mla_prolog_enabled):
        worker._catlass_kernels_warmed_up = True
        return

    max_model_len = int(worker.vllm_config.model_config.max_model_len)
    default_cols = max(1, (max_model_len + CATLASS_PAGE_SIZE - 1) // CATLASS_PAGE_SIZE)
    layer_cols = _collect_layer_table_columns(worker, default_cols)

    qli_layouts = _discover_qli_layouts(worker, layer_cols, default_cols)
    qsfa_pages = _discover_qsfa_page_counts(worker)
    mla_specs = _discover_mla_prolog_specs(worker)
    if not qli_layouts and not qsfa_pages and not mla_specs:
        worker._catlass_kernels_warmed_up = True
        return

    device = worker.device
    device_str = str(device)
    cores = int(torch_npu.npu.get_device_properties(device).cube_core_num)
    qli_workers = min(36, cores)

    sched_cfg = worker.vllm_config.scheduler_config
    spec_cfg = worker.vllm_config.speculative_config
    query_len = 1 + (int(spec_cfg.num_speculative_tokens or 0) if spec_cfg is not None else 0)
    max_rows = max(
        int(sched_cfg.max_num_batched_tokens),
        int(sched_cfg.max_num_seqs) * query_len,
        1,
    )

    # Place heavier tasks first (QSFA -> MLA Prolog -> QLI main -> QLI plan) so
    # round-robin sharding distributes long hivmc-a5 compiles evenly across ranks.
    tasks: list[Callable[[], bool]] = []
    qsfa_task_count = 0
    for kv_pages in sorted(qsfa_pages):
        for constants in _enumerate_qsfa_constants(cores=cores, kv_pages=kv_pages, max_rows=max_rows):
            tasks.append(_make_qsfa_warmup_task(device_str, constants))
            qsfa_task_count += 1

    mla_prolog_tasks: list[Callable[[], bool]] = []
    for spec in mla_specs:
        for tok_rows in _enumerate_mla_prolog_tokens(worker, long_d192_supported=spec["long_d192_supported"]):
            mla_prolog_tasks.append(_make_mla_prolog_warmup_task(spec=spec, tokens=tok_rows, cores=cores))
    tasks.extend(mla_prolog_tasks)

    qli_main_tasks: list[Callable[[], bool]] = []
    qli_plan_tasks: list[Callable[[], bool]] = []
    seen_plan_specs: set[tuple[int, int, int]] = set()
    for num_pages, k_stride0, sk_stride0, table_cols, use_pcp in sorted(qli_layouts):
        shapes = _enumerate_qli_shapes(worker, use_pcp=use_pcp)
        for rows, batch in shapes:
            qli_main_tasks.append(
                _make_qli_main_warmup_task(
                    device_str=device_str,
                    rows=rows,
                    batch=batch,
                    num_pages=num_pages,
                    k_stride0=k_stride0,
                    sk_stride0=sk_stride0,
                    table_cols=table_cols,
                    workers=qli_workers,
                )
            )
            plan_spec = (rows, batch, table_cols)
            if plan_spec not in seen_plan_specs:
                seen_plan_specs.add(plan_spec)
                qli_plan_tasks.append(
                    _make_qli_plan_warmup_task(
                        device_str=device_str,
                        rows=rows,
                        batch=batch,
                        table_cols=table_cols,
                        workers=qli_workers,
                    )
                )

    tasks.extend(qli_main_tasks)
    tasks.extend(qli_plan_tasks)
    worker._catlass_kernels_warmed_up = True
    if not tasks:
        return

    shard_rank, num_shards = _resolve_local_shard_topology(worker)
    logger.info(
        "CATLASS kernel warmup starting "
        "(rank=%d/%d, total_tasks=%d: qsfa=%d, mla_prolog=%d, qli_main=%d, qli_plan=%d).",
        shard_rank,
        num_shards,
        len(tasks),
        qsfa_task_count,
        len(mla_prolog_tasks),
        len(qli_main_tasks),
        len(qli_plan_tasks),
    )
    started = time.perf_counter()
    p1_cnt, p2_cnt, p1_s, p2_s = run_sharded_warmup_tasks(
        tasks,
        shard_rank=shard_rank,
        num_shards=num_shards,
    )
    logger.info(
        "CATLASS kernel warmup finished in %.2fs (rank=%d/%d, shard_compiled=%d in %.2fs, peer_loaded=%d in %.2fs).",
        time.perf_counter() - started,
        shard_rank,
        num_shards,
        p1_cnt,
        p1_s,
        p2_cnt,
        p2_s,
    )
