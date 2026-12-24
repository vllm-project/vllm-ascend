# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-engine DeepSeek V4.1 Engram tables in Mooncake MemFabric BM."""

from itertools import accumulate

import torch
from vllm.logger import logger

from vllm_ascend.ops.triton.engram_lookup import dequantize_packed_engram


class MooncakeEngramPool:
    """Stage contiguous checkpoint slices and publish all layers as one BM object.

    Each worker is one logical storage shard with one caller. This keeps TP
    lookup ownership independent of BM storage ownership and avoids relying
    on the same parent PID across independently spawned DP workers.
    """

    def __init__(self, config, layout, dtype, dim, checkpoint, rank, device):
        if dim != 256 or dtype not in (torch.int8, torch.float8_e4m3fn, torch.bfloat16):
            raise ValueError("Mooncake Engram requires 256-wide INT8, MXFP8 or BF16 rows")
        if not 0 <= rank < config.world_size:
            raise ValueError("Invalid Mooncake storage rank")
        self.config = config
        self.checkpoint = checkpoint
        self.rank = rank
        self.device = device
        self.dtype = dtype
        self.row_bytes = {torch.int8: 288, torch.float8_e4m3fn: 264, torch.bfloat16: 512}[dtype]
        self.names = []
        self.offsets = []
        self.ranges = []
        self.specs = {}
        self.owners = {}
        self.staging = {}
        self.loaded = set()
        self.store = None
        self.closed = False
        for slot, orders in enumerate(layout.primes):
            sizes = [size for order in orders for size in order]
            count = len(sizes)
            if count < config.world_size:
                raise ValueError("Mooncake Engram requires at least one hash head per storage shard")
            offsets = list(accumulate(sizes, initial=0))
            names = [f"layer{layout.layer_ids[slot]}/head{i}" for i in range(count)]
            self.names.append(names)
            self.offsets.append(offsets)
            for owner in range(config.world_size):
                first = owner * count // config.world_size
                last = (owner + 1) * count // config.world_size
                if owner == rank:
                    self.ranges.append((offsets[first], offsets[last]))
                for i in range(first, last):
                    self.specs[names[i]] = {"num_rows": sizes[i], "row_bytes": self.row_bytes}
                    self.owners[names[i]] = owner

    def owner_range(self, slot):
        return self.ranges[slot]

    def weights(self, slot):
        start, end = self.owner_range(slot)
        raw = torch.zeros((end - start, self.row_bytes), dtype=torch.uint8, device="cpu")
        self.staging[slot] = raw
        if self.dtype == torch.bfloat16:
            return raw.view(self.dtype), None
        scale_type = torch.float32 if self.dtype == torch.int8 else torch.uint8
        return raw[:, :256].view(self.dtype), raw[:, 256:].view(scale_type)

    def finish_load(self, slot, error):
        if error is not None:
            raise RuntimeError(f"Mooncake Engram checkpoint load failed for slot {slot}: {error}")
        self.loaded.add(slot)

    def publish(self, tables, max_tokens):
        if self.store is not None:
            return
        if self.closed or self.loaded != set(range(len(self.names))) or len(tables) != len(self.names):
            raise RuntimeError("Mooncake Engram requires all layers to finish loading before publication")
        try:
            from mooncake.engram import EngramStore, EngramStoreConfig
        except ImportError as exc:
            raise RuntimeError("Install Mooncake with EngramStore memfabric_gva support (#6039)") from exc

        config = self.config
        namespace = f"deepseek-v41/{self.checkpoint}/{config.mooncake_group}"
        options = EngramStoreConfig(
            backend="memfabric_gva",
            assignment="manual",
            group_id=config.mooncake_group,
            group_size=config.world_size,
            shard_id=self.rank,
            node_id=f"{config.mooncake_group}/{self.rank}",
            model_key=self.checkpoint,
            caller_id=0,
            num_callers=1,
            max_lookup_rows=max_tokens * max(map(len, self.names)),
            timeout=config.timeout_seconds,
            memfabric_store_url=config.store_url,
            memfabric_bm_id=config.mooncake_bm_id,
            memfabric_bm_direct_access=True,
        )
        local = {}
        for slot, names in enumerate(self.names):
            base, _ = self.owner_range(slot)
            offsets = self.offsets[slot]
            for i, name in enumerate(names):
                if self.owners[name] == self.rank:
                    local[name] = self.staging[slot][offsets[i] - base : offsets[i + 1] - base]
        store = EngramStore(tables=self.specs, namespace=namespace, config=options)
        try:
            store.populate_and_sync(local, table_owners=self.owners)
            # Cache exactly the TP-local name/offset combinations before ACL graph capture.
            for table in tables:
                ids = torch.full((1, table.part_n_hash_cols), -1, device=self.device, dtype=torch.int32)
                self._gather(store, table.layer_hash_index, ids, table.head_start)
                names = self.names[table.layer_hash_index][table.head_start : table.head_start + table.part_n_hash_cols]
                logger.info(
                    "Mooncake BM rank %d, Engram slot %d: %d/%d TP lookup heads on peer ranks",
                    self.rank,
                    table.layer_hash_index,
                    sum(self.owners[name] != self.rank for name in names),
                    len(names),
                )
            torch.npu.current_stream().synchronize()
        except BaseException:
            store.close()
            raise
        self.store = store
        # The immutable store owns the rows now. Drop the CPU staging aliases.
        for table in tables:
            for param in (table.weight, table.weight_scale_inv):
                if param is not None:
                    param.data = torch.empty(0, dtype=param.dtype, device="cpu")
        self.staging.clear()

    def _gather(self, store, slot, ids, first):
        last = first + ids.shape[1]
        # -1 leaves output bytes untouched in Mooncake. Engram expects zero.
        raw = torch.zeros((*ids.shape, self.row_bytes), dtype=torch.uint8, device=ids.device)
        store.lookup(
            self.names[slot][first:last],
            ids,
            raw,
            offsets=self.offsets[slot][first:last],
            stream=torch.npu.current_stream().npu_stream,
        )
        return raw

    def lookup(self, slot, indices, out, head_start, local_heads, vocab_start, vocab_end):
        if self.store is None or self.closed:
            raise RuntimeError("Mooncake Engram store is not ready")
        ids = indices[:, head_start : head_start + local_heads]
        if not ids.numel():
            return
        valid = (ids >= vocab_start) & (ids < vocab_end)
        raw = self._gather(self.store, slot, torch.where(valid, ids, -1), head_start)
        if self.dtype == torch.bfloat16:
            out.copy_(raw.view(torch.bfloat16).view_as(out))
        else:
            fp8 = self.dtype == torch.float8_e4m3fn
            dequantize_packed_engram(
                raw, out, ids.numel(), self.row_bytes, "F8_E8M0" if fp8 else "F32", "F8_E4M3" if fp8 else "I8"
            )

    def close(self):
        if self.store is not None:
            self.store.close()
            self.store = None
        self.closed = True
