# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Shared level-2 sleep round trip for tensor-ownership tests.

``NPUWorker.load_model()`` runs model construction, ``load_weights`` and
``process_weights_after_loading`` inside ``CaMemAllocator.use_memory_pool(
tag="weights")``. Level-2 sleep discards every allocation of that pool without
a CPU backup and ``wake_up()`` restores contents only for
``model.named_buffers()``. Runtime tensors created in that scope therefore come
back pointing at remapped, empty storage unless they are registered buffers,
and a guard such as ``if self._table is None`` keeps them from being rebuilt.

The helpers below mirror that contract on CPU so ownership tests can pin it:
tensors the forward paths read must be discoverable through ``named_buffers()``,
must stay non-persistent, and must survive a deterministic discard/restore
round trip.
"""

from typing import Optional

import torch
from torch import nn


def level2_save(model: nn.Module) -> dict[str, torch.Tensor]:
    """Mirror ``NPUWorker.sleep(level=2)``."""
    return {name: buffer.detach().cpu().clone() for name, buffer in model.named_buffers()}


def level2_discard(model: nn.Module) -> None:
    """Mirror the level-2 unmap: pooled storage comes back undefined."""
    for _, buffer in model.named_buffers():
        buffer.fill_(float("nan"))


def level2_restore(model: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    """Mirror ``NPUWorker.wake_up()``."""
    for name, buffer in model.named_buffers():
        if name in saved:
            buffer.data.copy_(saved[name].data)


def buffer_is_visible(model: nn.Module, tensor: Optional[torch.Tensor]) -> bool:
    """Whether the sleep backup path can reach ``tensor`` through the module."""
    return any(buffer is tensor for _, buffer in model.named_buffers())
