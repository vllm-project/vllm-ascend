# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compatibility hooks for HiSparse + synchronous external KV connectors (e.g. DecodeBenchConnector).

1. Scheduler-side: ``HiSparseSourceManager.allocate_external_computed_blocks``
   registers every externally loaded request in ``coordinator._pending_imports``
   and waits for ``finished_recving`` (async PD receive). Synchronous connectors
   like ``DecodeBenchConnector`` return ``(num_tokens, is_async=False)`` and
   schedule the request immediately without emitting ``finished_recving``. Complete
   such pending imports right before ``advance_scheduled`` in
   ``HiSparseConnectorScheduler.build_connector_meta`` so ``state.valid_pages``
   publishes all imported host pages and Resident pins only the active tail.
2. Worker-side:
   - On HiSparse shared-slab HMA layouts (and tuple-layout host/GPU KV caches),
     ``DecodeBenchConnectorWorker`` must fill ONLY the requested manager
     ``block_ids`` (expanded to physical sub-pages for multi-page C8 indexers
     and DSpark draft layers), never calling ``_fill_tensor`` across an entire
     shared-slab view (which would overwrite live blocks belonging to other
     requests/layers) or across the entire 80 GiB host pool per request.
   - On Ascend NPU, ``_fill_tensor`` and ``_make_fill_values`` must chunk
     constant fills and avoid ``float8_e4m3fn`` scalar ``fill_()`` directly on
     strided shared-slab views (which triggers a full-storage contiguous temp
     allocation and OOM in ``torch_npu``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import wraps

import numpy as np
import torch
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec


def _install_hisparse_sync_import_hook() -> None:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
            HiSparseConnectorScheduler,
        )
    except ImportError:
        return

    orig_build = HiSparseConnectorScheduler.build_connector_meta
    if getattr(orig_build, "_ascend_sync_import_wrapped", False):
        return

    @wraps(orig_build)
    def build_connector_meta(self, scheduler_output):
        coordinator = getattr(self, "coordinator", None)
        pending = getattr(coordinator, "_pending_imports", None)
        if coordinator is not None and pending:
            # Async imports stay in WAITING_FOR_REMOTE_KVS and are NOT in
            # num_scheduled_tokens until finished_recving arrives. A request
            # already scheduled while still in _pending_imports came from a
            # synchronous connector (e.g. DecodeBenchConnector) whose worker
            # start_load_kv runs before HiSparseConnector.start_load_kv.
            for req_id in list(scheduler_output.num_scheduled_tokens):
                if req_id in pending:
                    coordinator.finish_host_import(req_id, failed=False)
        return orig_build(self, scheduler_output)

    build_connector_meta._ascend_sync_import_wrapped = True  # type: ignore[attr-defined]
    HiSparseConnectorScheduler.build_connector_meta = build_connector_meta


def _install_decode_bench_hisparse_fill_hook() -> None:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
            DecodeBenchConnectorWorker,
        )
    except ImportError:
        return

    orig_init = DecodeBenchConnectorWorker.__init__
    if getattr(orig_init, "_ascend_hisparse_fill_wrapped", False):
        return

    @wraps(orig_init)
    def wrapped_init(self, vllm_config, kv_cache_config):
        orig_init(self, vllm_config, kv_cache_config)
        self._ascend_hisparse_kv_cache_config = kv_cache_config
        self._ascend_hisparse_forward_context = vllm_config.compilation_config.static_forward_context

    orig_make_fill_values = DecodeBenchConnectorWorker._make_fill_values

    @wraps(orig_make_fill_values)
    def wrapped_make_fill_values(
        self,
        size: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        fill_mean: float,
        fill_std: float,
    ) -> torch.Tensor:
        # On Ascend NPU, torch.full(..., dtype=float8_e4m3fn) can fail or force
        # an expensive cast buffer; encode the constant 1-byte bit pattern on CPU
        # and fill as uint8.
        if fill_std == 0 and dtype.is_floating_point and dtype.itemsize == 1:
            finfo = torch.finfo(dtype)
            clamped = min(max(fill_mean, finfo.min), finfo.max)
            raw_byte = int(torch.full((), clamped, dtype=dtype, device="cpu").view(torch.uint8).item())
            return torch.full(size, raw_byte, dtype=torch.uint8, device=device).view(dtype)
        return orig_make_fill_values(self, size, device, dtype, fill_mean, fill_std)

    orig_fill_tensor = DecodeBenchConnectorWorker._fill_tensor

    @wraps(orig_fill_tensor)
    def wrapped_fill_tensor(
        self,
        kv_cache: torch.Tensor,
        fill_mean: float,
        fill_std: float,
        fill_dtype: torch.dtype,
    ):
        if kv_cache.device.type != "npu" or kv_cache.ndim == 0 or kv_cache.shape[0] == 0:
            return orig_fill_tensor(self, kv_cache, fill_mean, fill_std, fill_dtype)

        # Chunk along dim 0 (<= 8 MiB per chunk) so torch_npu never materializes
        # a full-storage contiguous copy of a strided BLHNC shared-slab tensor.
        row_bytes = max(1, kv_cache[0].numel() * kv_cache.element_size())
        rows = max(1, (1 << 23) // row_bytes)
        if fill_std == 0 and fill_dtype.itemsize == 1:
            raw_byte = 0
            if fill_dtype.is_floating_point:
                finfo = torch.finfo(fill_dtype)
                clamped = min(max(fill_mean, finfo.min), finfo.max)
                raw_byte = int(torch.full((), clamped, dtype=fill_dtype, device="cpu").view(torch.uint8).item())
            u8_view = kv_cache.view(torch.uint8)
            for chunk in u8_view.split(rows, dim=0):
                tmp = torch.full(chunk.shape, raw_byte, dtype=torch.uint8, device=chunk.device)
                chunk.copy_(tmp)
            return

        view = kv_cache.view(fill_dtype)
        for chunk in view.split(rows, dim=0):
            tmp = self._make_fill_values(chunk.shape, chunk.device, fill_dtype, fill_mean, fill_std)
            chunk.copy_(tmp)

    orig_fill_block_tensor = DecodeBenchConnectorWorker._fill_block_tensor

    @wraps(orig_fill_block_tensor)
    def wrapped_fill_block_tensor(
        self,
        kv_cache: torch.Tensor,
        block_ids: list[int],
        fill_mean: float,
        fill_std: float,
        fill_dtype: torch.dtype,
    ):
        # On Ascend NPU, aclnnIndexPutImpl rejects DT_FLOAT8_E4M3FN and can
        # segfault on large (>2 GiB) strided shared-slab views. Coalesce valid
        # block IDs into contiguous [start, end) runs and use bounded slice
        # copy_ (verified zero-copy & 64-bit-offset safe on Ascend 950DT).
        if kv_cache.device.type != "npu":
            return orig_fill_block_tensor(self, kv_cache, block_ids, fill_mean, fill_std, fill_dtype)

        num_rows = kv_cache.shape[0]
        valid = sorted({int(b) for b in block_ids if 0 <= int(b) < num_rows})
        if not valid:
            return

        runs: list[tuple[int, int]] = []
        run_start = valid[0]
        run_end = run_start + 1
        for b in valid[1:]:
            if b == run_end:
                run_end += 1
            else:
                runs.append((run_start, run_end))
                run_start = b
                run_end = b + 1
        runs.append((run_start, run_end))

        row_bytes = max(1, kv_cache[0].numel() * kv_cache.element_size())
        max_chunk_rows = max(1, (1 << 23) // row_bytes)
        use_u8 = kv_cache.dtype.is_floating_point and kv_cache.dtype.itemsize == 1
        dst = kv_cache.view(torch.uint8) if use_u8 else kv_cache
        max_run_len = min(max(hi - lo for lo, hi in runs), max_chunk_rows)

        const_buf: torch.Tensor | None = None
        if fill_std == 0:
            const_buf = self._make_fill_values(
                (max_run_len, *kv_cache.shape[1:]),
                kv_cache.device,
                fill_dtype,
                fill_mean,
                0.0,
            ).view(dst.dtype)

        for lo, hi in runs:
            pos = lo
            while pos < hi:
                end = min(pos + max_chunk_rows, hi)
                span = end - pos
                if const_buf is not None:
                    dst[pos:end].copy_(const_buf[:span])
                else:
                    src = self._make_fill_values(
                        (span, *kv_cache.shape[1:]),
                        kv_cache.device,
                        fill_dtype,
                        fill_mean,
                        fill_std,
                    ).view(dst.dtype)
                    dst[pos:end].copy_(src)
                pos = end

    orig_fill_blocks = DecodeBenchConnectorWorker._fill_blocks

    @wraps(orig_fill_blocks)
    def wrapped_fill_blocks(self, group_idx: int, block_ids: list[int], num_tokens: int):
        kv_cache_config = getattr(self, "_ascend_hisparse_kv_cache_config", None)
        if kv_cache_config is None or getattr(kv_cache_config, "hisparse_host_num_blocks", None) is None:
            return orig_fill_blocks(self, group_idx, block_ids, num_tokens)
        if not block_ids:
            return

        group = kv_cache_config.kv_cache_groups[group_idx]
        assert self.kv_caches is not None
        fill_mean, fill_std = (0.0, 0.0) if group_idx in self._zero_fill_group_ids else (self.fill_mean, self.fill_std)
        forward_context = getattr(self, "_ascend_hisparse_forward_context", {}) or {}
        specs = get_group_layer_layouts(group)

        for layer_name in self.group_to_layers.get(group_idx, ()):
            kv_cache = self.kv_caches.get(layer_name)
            if kv_cache is None:
                continue
            spec = specs[layer_name]
            if group.host_resident:
                target_ids = block_ids
            elif isinstance(spec, AscendSFAIndexerCacheSpec):
                layer = forward_context.get(layer_name)
                stride = int(getattr(layer, "hisparse_block_stride", 1))
                pages_per_block = int(getattr(layer, "hisparse_pages_per_block", 1))
                target_ids = [b * stride + j for b in block_ids for j in range(pages_per_block)]
            elif isinstance(spec, AttentionSpec) and spec.is_draft:
                kernel_bs = min(spec.block_size, 128)
                pages_per_block = max(spec.block_size // kernel_bs, 1)
                target_ids = [b * pages_per_block + j for b in block_ids for j in range(pages_per_block)]
            elif isinstance(spec, MambaSpec):
                target_ids = block_ids
            else:
                target_ids = block_ids

            tensors = (
                (kv_cache,)
                if isinstance(kv_cache, torch.Tensor)
                else tuple(t for t in kv_cache if isinstance(t, torch.Tensor))
                if isinstance(kv_cache, (list, tuple))
                else ()
            )
            for tensor in tensors:
                fill_dtype = (
                    self._fp8_dtypes.get(layer_name, tensor.dtype)
                    if (len(tensors) == 1 or tensor.dtype == torch.uint8)
                    else tensor.dtype
                )
                self._fill_block_tensor(tensor, target_ids, fill_mean, fill_std, fill_dtype)

    wrapped_init._ascend_hisparse_fill_wrapped = True  # type: ignore[attr-defined]
    DecodeBenchConnectorWorker.__init__ = wrapped_init
    DecodeBenchConnectorWorker._make_fill_values = wrapped_make_fill_values
    DecodeBenchConnectorWorker._fill_tensor = wrapped_fill_tensor
    DecodeBenchConnectorWorker._fill_block_tensor = wrapped_fill_block_tensor
    DecodeBenchConnectorWorker._fill_blocks = wrapped_fill_blocks


def _install_hisparse_residency_scatter_hook() -> None:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as hisparse_worker
        from vllm.utils.torch_utils import async_tensor_h2d
        from vllm.v1.hisparse import runtime as hisparse_runtime
    except ImportError:
        return

    if getattr(hisparse_runtime.update_hisparse_residency, "_ascend_scatter_patched", False):
        return

    def _ascend_update_hisparse_residency(
        residency: torch.Tensor,
        updates: Mapping[str, object],
        request_ids: Sequence[str],
        request_state_indices: torch.Tensor,
    ) -> None:
        """Apply residency updates via 1D int64 scatter_ (avoids CANN aclnnIndexPutImpl SIGSEGV)."""
        if not updates:
            return
        batch_rows = {request_id: row for row, request_id in enumerate(request_ids)}
        num_groups = residency.shape[0]
        rows: list[int] = []
        pages: list[int] = []
        block_ids: list[list[int]] = [[] for _ in range(num_groups)]
        for request_id, update in updates.items():
            rows.append(batch_rows[request_id])
            pages.extend(update.pages)  # type: ignore[attr-defined]
            for group_block_ids, update_block_ids in zip(
                block_ids,
                update.block_ids,
                strict=True,  # type: ignore[attr-defined]
            ):
                group_block_ids.extend(update_block_ids)
        if not pages:
            return
        host_values = np.empty((len(pages), 2 + num_groups), dtype=np.int32)
        host_values[:, 0] = np.repeat(
            rows,
            [len(update.pages) for update in updates.values()],  # type: ignore[attr-defined]
        )
        host_values[:, 1] = pages
        host_values[:, 2:] = np.asarray(block_ids, dtype=np.int32).T
        if request_state_indices.device.type == "cpu":
            values = torch.from_numpy(host_values)
        else:
            values = async_tensor_h2d(host_values, device=request_state_indices.device, dtype=torch.int32)
        # Core's `residency[:, state_rows, values[:, 1]] = values[:, 2:].T` passes
        # [nullopt, int32, int32] with a non-contiguous RHS to aclnnIndexPutImpl,
        # which segfaults in CANN 9.3.0 on Ascend 950DT. Use 1D in-place scatter_.
        row_idx = values[:, 0].to(torch.int64)
        state_rows = request_state_indices.index_select(0, row_idx).to(torch.int64)
        num_pages = residency.shape[2]
        flat_idx = state_rows * num_pages + values[:, 1].to(torch.int64)
        for g in range(num_groups):
            residency[g].view(-1).scatter_(0, flat_idx, values[:, 2 + g].contiguous())

    _ascend_update_hisparse_residency._ascend_scatter_patched = True  # type: ignore[attr-defined]
    hisparse_runtime.update_hisparse_residency = _ascend_update_hisparse_residency
    hisparse_worker.update_hisparse_residency = _ascend_update_hisparse_residency


_install_hisparse_sync_import_hook()
_install_decode_bench_hisparse_fill_hook()
_install_hisparse_residency_scatter_hook()
