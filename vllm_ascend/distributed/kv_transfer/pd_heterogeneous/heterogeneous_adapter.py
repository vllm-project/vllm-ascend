"""Bridge Mooncake lifecycle hooks to heterogeneous KV transfer strategies."""

from __future__ import annotations

from dataclasses import dataclass

import msgspec
import torch
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.planning import TransferPlanner
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging_config import HeterogeneousStagingConfig
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.strategies.registry import BUILTIN_TRANSFER_STRATEGIES
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.transfer_contract import (
    CacheTransferStrategy,
    LayoutOffer,
    TransferPlan,
    WorkerLayout,
)

STAGING_ALIGNMENT_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class HeterogeneousStagingAllocation:
    """Own the backing storage and registered view for one worker."""

    storage: torch.Tensor
    buffers: list[torch.Tensor]
    registered_base_addr: int
    registered_size_bytes: int


class MooncakeHeterogeneousAdapter:
    """Bridge Mooncake lifecycle hooks to backend-neutral cache strategies."""

    def __init__(
        self,
        strategies: tuple[CacheTransferStrategy, ...] = BUILTIN_TRANSFER_STRATEGIES,
        staging: HeterogeneousStagingConfig | None = None,
    ) -> None:
        self.strategies = strategies
        self.staging_config = staging or HeterogeneousStagingConfig()
        self.staging: HeterogeneousStagingAllocation | None = None
        self.strategy: CacheTransferStrategy | None = None
        self.converter = None
        self._planner = TransferPlanner()

    @staticmethod
    def allocate_staging(device: torch.device, staging_size: int, buffer_count: int) -> HeterogeneousStagingAllocation:
        if staging_size <= 0 or buffer_count <= 0:
            raise ValueError("Invalid heterogeneous staging dimensions")
        total_staging_size = staging_size * buffer_count
        storage = torch.empty(
            total_staging_size + STAGING_ALIGNMENT_BYTES,
            dtype=torch.uint8,
            device=device,
        )
        staging_offset = (-storage.data_ptr()) % STAGING_ALIGNMENT_BYTES
        aligned_staging = storage[staging_offset : staging_offset + total_staging_size]
        if aligned_staging.data_ptr() % STAGING_ALIGNMENT_BYTES != 0:
            raise RuntimeError(
                f"Heterogeneous KV staging region is not aligned: addr=0x{aligned_staging.data_ptr():x}, "
                f"alignment={STAGING_ALIGNMENT_BYTES}"
            )
        buffers = [aligned_staging[index * staging_size : (index + 1) * staging_size] for index in range(buffer_count)]
        return HeterogeneousStagingAllocation(
            storage=storage,
            buffers=buffers,
            registered_base_addr=aligned_staging.data_ptr(),
            registered_size_bytes=aligned_staging.numel(),
        )

    def register(self, config, cache_config, caches, names, groups, addresses, regions, engine) -> bytes:
        self.target = WorkerLayout.describe(config, cache_config, caches, names, groups, addresses)
        self.offer = LayoutOffer(self.target.version, self.target.kind)
        if config.kv_transfer_config.is_kv_consumer:
            matches = [strategy for strategy in self.strategies if strategy.target_kind == self.target.kind]
            if len(matches) > 1:
                raise ValueError(f"Multiple transfer strategies for {self.target.kind}")
            if matches:
                self.strategy = matches[0]
                first = caches[names[0]]
                device = first[0].device if isinstance(first, (tuple, list)) else first.device
                # One effective batch size sizes the buffers and drives the
                # conversion, so allocation and batching can never disagree.
                batch_blocks = self.staging_config.effective_batch_blocks
                staging_size = self.strategy.workspace(self.target, batch_blocks)
                self.staging = self.allocate_staging(device, staging_size, self.staging_config.buffer_count)
                regions.ptrs.append(self.staging.registered_base_addr)
                regions.lengths.append(self.staging.registered_size_bytes)
                self.converter = self.strategy.create_converter(
                    engine, caches, self.target, self.staging.buffers, batch_blocks
                )
                logger.info(
                    "Heterogeneous KV staging: buffers=%d, batch_blocks=%d, per_buffer=%.2f MiB, per_worker=%.2f MiB",
                    self.staging_config.buffer_count,
                    batch_blocks,
                    staging_size / 2**20,
                    self.staging.registered_size_bytes / 2**20,
                )
        return msgspec.msgpack.encode(self.target)

    def resolve_peer_plan(
        self, local, remote, pairs, candidates, offer: LayoutOffer | None = None
    ) -> TransferPlan | None:
        return self._planner.resolve_peer_plan(
            self.target,
            self.offer,
            self.strategy,
            self.converter,
            local,
            remote,
            pairs,
            candidates,
            offer,
        )
