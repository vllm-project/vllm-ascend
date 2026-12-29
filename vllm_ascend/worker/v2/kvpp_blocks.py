# SPDX-License-Identifier: Apache-2.0
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch


class KVPPBlockTable:
    """Mirror the single full-attention group without reading the device table back."""

    def __init__(
        self, shape: tuple[int, int], block_size: int, capacity: int, device: torch.device, packed_blocks: int
    ) -> None:
        self._rows: npt.NDArray[np.int64] = np.zeros(shape, dtype=np.int64)
        self._block_size = block_size
        self._capacity = capacity
        self._ids = torch.empty(packed_blocks, dtype=torch.long, device=device)
        self._key: tuple[bytes, bytes] | None = None
        self._count = 0

    def update(self, row: int, end: int, ids: Sequence[int], overwrite: bool, redirect: bool) -> None:
        if not overwrite and not len(ids):
            return
        # Replacing a request can shorten its row or reuse the same slot and counts.
        self._key = None
        if overwrite:
            self._rows[row].fill(0)
        self._rows[row, end - len(ids) : end] = 0 if redirect else ids

    def select(self, batch: Any) -> torch.Tensor:
        """Return sorted physical IDs covering the global batch's prior KV."""
        n = batch.num_reqs
        rows = batch.idx_mapping_np[:n]
        history = batch.num_computed_tokens_np[:n]
        counts = (history + self._block_size - 1) // self._block_size
        # All writes invalidate the key. Decode can reuse IDs until a request
        # crosses a block boundary, even though the contents change every step.
        key = rows.tobytes(), counts.tobytes()
        if key == self._key:
            return self._ids[: self._count]

        width = int(counts.max(initial=0))
        if width > self._rows.shape[1] or np.any(history < 0) or np.any(rows < 0):
            raise ValueError("Invalid KVPP request history or block table row.")
        # All group members see the same scheduler assignments. Sorting the
        # union also makes the wire order independent of local batch ordering.
        valid = np.arange(width) < counts[:, None]
        ids = np.unique(self._rows[rows, :width][valid])
        if ids.size and (ids[0] <= 0 or ids[-1] >= self._capacity):
            raise ValueError("KVPP history contains a null or out-of-range physical block.")
        if ids.size > self._ids.numel():
            raise ValueError("KVPP history exceeds the planned active block workspace.")
        self._ids[: ids.size].copy_(torch.from_numpy(ids))
        self._count = ids.size
        self._key = key
        return self._ids[: self._count]


def block_views(
    raw: torch.Tensor, bundle: tuple[str, ...], specs: dict[str, Any], caches: dict[str, Any], capacity: int
) -> list[torch.Tensor]:
    """Expose each bundle as zero-copy [physical block, bytes] views."""
    views = []
    cursor = 0
    for name in bundle:
        spec = specs[name]
        end = cursor + capacity * spec.page_size_bytes
        cache = caches[name]
        parts = (cache,) if isinstance(cache, torch.Tensor) else cache
        if not parts or parts[0].data_ptr() != raw.data_ptr() + cursor:
            raise ValueError(f"Unexpected KVPP cache offset for {name}.")
        if getattr(spec, "contiguous_cache_components", False):
            # Each component spans all blocks, including any indexer scales.
            for part in parts:
                if not part.is_contiguous() or part.shape[0] % capacity or part.data_ptr() != raw.data_ptr() + cursor:
                    raise ValueError(f"Invalid KVPP component layout for {name}.")
                views.append(raw[cursor : cursor + part.nbytes].view(capacity, -1))
                cursor += part.nbytes
            if cursor != end:
                raise ValueError(f"Incomplete KVPP component span for {name}.")
        else:
            # A manager page may contain several consecutive kernel blocks.
            for part in parts:
                slots, remainder = divmod(part.shape[0], capacity)
                if remainder or slots * part.stride(0) * part.element_size() != spec.page_size_bytes:
                    raise ValueError(f"Invalid KVPP block stride for {name}.")
            views.append(raw[cursor:end].view(capacity, -1))
            cursor = end
    if cursor != raw.numel():
        raise ValueError("Invalid KVPP layer bundle size.")
    return views
