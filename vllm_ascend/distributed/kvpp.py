# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch
import torch.distributed as dist
import torch_npu
from vllm.distributed.parallel_state import GroupCoordinator


class BroadcastKVPPTransport:
    """Broadcast allocated cache bytes using the existing KVPP device group."""

    def __init__(
        self,
        kvpp_group: GroupCoordinator,
        layer_owner_ranks: dict[str, int],
        layer_buffers: dict[str, torch.Tensor],
        block_views: dict[str, list[torch.Tensor]] | None = None,
        packed_blocks: int = 0,
    ) -> None:
        self._device_group = kvpp_group.device_group
        self._owner_global_ranks = {name: kvpp_group.ranks[owner] for name, owner in layer_owner_ranks.items()}
        self._layer_buffers = layer_buffers
        self.block_ids: torch.Tensor | None = None
        self._views = block_views
        if block_views is not None:
            self._rank = kvpp_group.ranks[kvpp_group.rank_in_group]
            self._widths = {name: sum(view.shape[1] for view in views) for name, views in block_views.items()}
            # Only one layer prefetch is in flight. Reuse its workspace after
            # the transfer stream has finished reading or restoring the rows.
            if packed_blocks <= 0:
                raise ValueError("Active KVPP broadcast requires a positive workspace size.")
            self._packed = next(iter(layer_buffers.values())).new_empty((packed_blocks * max(self._widths.values()),))

    def _broadcast(self, payload: torch.Tensor, owner: int) -> None:
        work = dist.broadcast(payload, src=owner, group=self._device_group, async_op=True)
        work.wait()

    @torch.inference_mode()
    def _broadcast_active(self, layer_name: str, owner: int, ids: torch.Tensor) -> None:
        assert self._views is not None
        payload = self._packed[: ids.numel() * self._widths[layer_name]]
        if self._rank != owner:
            self._broadcast(payload, owner)
        offset = 0
        for view in self._views[layer_name]:
            end = offset + ids.numel() * view.shape[1]
            rows = payload[offset:end].view(ids.numel(), view.shape[1])
            if self._rank == owner:
                torch.index_select(view, 0, ids, out=rows)
            else:
                torch_npu.npu_scatter_nd_update_(view, ids.view(-1, 1), rows)
            offset = end
        if self._rank == owner:
            self._broadcast(payload, owner)

    def prefetch(self, layer_name: str, cache_ready: Any, transfer_stream: Any) -> None:
        with torch.npu.stream(transfer_stream):
            transfer_stream.wait_event(cache_ready)
            owner = self._owner_global_ranks[layer_name]
            if self.block_ids is None:
                self._broadcast(self._layer_buffers[layer_name], owner)
            else:
                self._broadcast_active(layer_name, owner, self.block_ids)
            done = torch.npu.Event()
            done.record(transfer_stream)
        # A Future must cover device completion, including the owner's source
        # reads, before attention can overwrite the persistent cache.
        done.synchronize()
