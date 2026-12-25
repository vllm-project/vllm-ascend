# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 row-sharded Host tables via Mooncake EngramStore."""

from importlib import import_module
from typing import Any
from uuid import uuid4

import torch
from vllm.logger import logger

from vllm_ascend.ops.triton.engram_lookup import dequantize_packed_engram, mapped_engram_gather_dequant

_MAX_LOOKUP_ROWS = 65536


class MooncakeEngramPool:
    """One logical Mooncake member per worker, independent of TP and DP rank."""

    def __init__(self, config, rows, dtype, dim, checkpoint, device):
        if dim != 256 or dtype not in (torch.int8, torch.float8_e4m3fn, torch.bfloat16):
            raise ValueError("Mooncake Engram requires 256-wide INT8, MXFP8 or BF16 rows")
        try:
            engram = import_module("mooncake.engram")
        except ImportError as exc:
            raise RuntimeError("Install Mooncake EngramStore with Host offload (#6039)") from exc
        if not hasattr(engram.EngramStore, "local_row_range"):
            raise RuntimeError("Mooncake #6039 with local_row_range is required for Host offload")
        self.device = device
        self.dtype = dtype
        self.row_bytes = {torch.int8: 288, torch.float8_e4m3fn: 264, torch.bfloat16: 512}[dtype]
        self.names = [f"slot{i}" for i in range(len(rows))]
        specs = {name: {"num_rows": n, "row_bytes": self.row_bytes} for name, n in zip(self.names, rows)}
        self.staging: dict[str, torch.Tensor] = {}
        self.loaded: set[int] = set()
        self.views: dict[int, Any] = {}
        self.ready = False
        self.closed = False
        # Independent engines can reuse local ranks. Let Master assign each worker
        # a shard and use only the SDK's contributor order for row ownership.
        namespace = f"deepseek-v41/{checkpoint}/{config.mooncake_group}"
        options = engram.EngramStoreConfig(
            backend="memfabric_gva",
            assignment="auto",
            group_size=config.world_size,
            node_id=uuid4().hex,
            model_key=namespace,
            caller_id=0,
            num_callers=1,
            max_lookup_rows=_MAX_LOOKUP_ROWS,
            timeout=config.timeout_seconds,
            backend_options={"store_url": config.store_url, "contribute": config.contribute},
        )
        self.store = engram.EngramStore(tables=specs, namespace=namespace, config=options)

    def owner_range(self, slot: int) -> tuple[int, int]:
        return self.store.local_row_range(self.names[slot])

    def weights(self, slot):
        start, end = self.owner_range(slot)
        raw = torch.zeros((end - start, self.row_bytes), dtype=torch.uint8, device="cpu")
        if end > start:
            self.staging[self.names[slot]] = raw
        if self.dtype == torch.bfloat16:
            return raw.view(self.dtype), None
        scale_type = torch.float32 if self.dtype == torch.int8 else torch.uint8
        return raw[:, :256].view(self.dtype), raw[:, 256:].view(scale_type)

    def finish_load(self, slot, error):
        if error is not None:
            raise RuntimeError(f"Mooncake Engram checkpoint load failed for slot {slot}: {error}")
        self.loaded.add(slot)

    def publish(self, tables):
        if self.closed:
            raise RuntimeError("Mooncake Engram pool is closed")
        if self.ready:
            return
        if self.loaded != set(range(len(self.names))) or len(tables) != len(self.names):
            raise RuntimeError("Mooncake Engram requires all layers to finish loading before publication")
        views = self.store.populate_and_sync(self.staging, table_owners=None)
        for table in tables:
            slot = table.layer_hash_index
            view = views.get(self.names[slot]) if views else None
            if view is not None:
                self.views[slot] = view
            else:
                # Warm the exact repeated-name metadata used by TP-local lookup.
                ids = torch.full((1, table.part_n_hash_cols), -1, device=self.device, dtype=torch.int32)
                self._gather(slot, ids)
        torch.npu.current_stream().synchronize()
        logger.info("Mooncake Host Engram: %d/%d tables mapped", len(self.views), len(tables))
        for table in tables:
            for param in (table.weight, table.weight_scale_inv):
                if param is not None:
                    param.data = torch.empty(0, dtype=param.dtype, device="cpu")
        self.staging.clear()
        self.ready = True

    def _gather(self, slot, ids):
        # IDs already include head offsets. Every column addresses the layer's table.
        raw = torch.zeros((*ids.shape, self.row_bytes), dtype=torch.uint8, device=self.device)
        self.store.lookup([self.names[slot]] * ids.shape[1], ids, raw, stream=torch.npu.current_stream().npu_stream)
        return raw

    def lookup(self, slot, indices, out, head_start, local_heads, vocab_start, vocab_end):
        if not self.ready or self.closed:
            raise RuntimeError("Mooncake Engram store is not ready")
        if not indices.numel() or not local_heads:
            return
        view = self.views.get(slot)
        if view is not None:
            mapped_engram_gather_dequant(
                view.bases,
                indices,
                out,
                view.rows_per_owner,
                view.row_bytes,
                256 * self.dtype.itemsize,
                head_start,
                local_heads,
                vocab_start,
                vocab_end,
                self.dtype,
            )
            return
        batch = max(1, _MAX_LOOKUP_ROWS // local_heads)
        for start in range(0, indices.shape[0], batch):
            ids = indices[start : start + batch, head_start : head_start + local_heads]
            valid = (ids >= vocab_start) & (ids < vocab_end)
            raw = self._gather(slot, torch.where(valid, ids, -1))
            target = out[start : start + batch, :local_heads]
            if self.dtype == torch.bfloat16:
                target.copy_(raw.view(torch.bfloat16).view_as(target))
            else:
                fp8 = self.dtype == torch.float8_e4m3fn
                decoded = (
                    target
                    if target.is_contiguous()
                    else torch.empty(target.shape, device=target.device, dtype=target.dtype)
                )
                dequantize_packed_engram(
                    raw, decoded, ids.numel(), self.row_bytes, "F8_E8M0" if fp8 else "F32", "F8_E4M3" if fp8 else "I8"
                )
                if decoded is not target:
                    target.copy_(decoded)

    def close(self):
        if self.closed:
            return
        self.store.close()
        self.views.clear()
        self.closed = True
