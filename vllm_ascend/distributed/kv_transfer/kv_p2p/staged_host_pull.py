"""Use a registered NPU bounce buffer for MemFabric Pull into HiSparse Host KV."""

from threading import Lock


class StagedHostPull:
    def __init__(self, engine, stage, host_pools):
        self.engine = engine
        self.stage = stage
        self.host_pools = tuple(host_pools.items())
        self.lock = Lock()

    def batch_transfer_sync_read(self, session, destinations, sources, lengths):
        direct, staged = [], []
        for dst, src, size in zip(destinations, sources, lengths, strict=True):
            for base, pool in self.host_pools:
                if base <= dst < base + pool.numel():
                    offset = dst - base
                    if offset + size > pool.numel():
                        raise ValueError("Mooncake read exceeds its destination Host pool")
                    staged.append((pool, offset, src, size))
                    break
            else:
                direct.append((dst, src, size))
        if direct:
            dsts, srcs, sizes = map(list, zip(*direct, strict=True))
            status = self.engine.batch_transfer_sync_read(session, dsts, srcs, sizes)
            if status:
                return status
        if not staged:
            return 0
        with self.lock:
            return self._read_staged(session, staged)

    def _read_staged(self, session, ranges):
        capacity = self.stage.numel()
        stage_base = self.stage.data_ptr()
        batch = []
        used = 0
        for pool, offset, src, remaining in ranges:
            while remaining:
                size = min(remaining, capacity - used)
                batch.append((pool, offset, src, used, size))
                remaining -= size
                offset += size
                src += size
                used += size
                if used == capacity:
                    status = self._flush(session, stage_base, batch)
                    if status:
                        return status
                    batch.clear()
                    used = 0
        return self._flush(session, stage_base, batch) if batch else 0

    def _flush(self, session, stage_base, batch):
        sources = [src for _, _, src, _, _ in batch]
        destinations = [stage_base + slot for _, _, _, slot, _ in batch]
        sizes = [size for _, _, _, _, size in batch]
        status = self.engine.batch_transfer_sync_read(session, destinations, sources, sizes)
        if status:
            return status
        for pool, offset, _, slot, size in batch:
            pool[offset : offset + size].copy_(self.stage[slot : slot + size], non_blocking=False)
        return 0
