# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer dual vector quantization for a packed GQA cache."""

from dataclasses import dataclass

import torch

from vllm_ascend.ops.triton.nova_kv.cache import read_history, write_vector
from vllm_ascend.ops.triton.nova_kv.encode import encode_vector
from vllm_ascend.ops.triton.nova_kv.query import project_query, restore_output
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks

CacheViews = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class NovaKVGQA:
    """Use the same per-head FP16 centers for encoding and reconstruction."""

    books: GQACodebooks

    def store(
        self, key: torch.Tensor, value: torch.Tensor, views: CacheViews | None, slots: torch.Tensor | None
    ) -> None:
        """Encode each side separately. Profiling runs the encoder without cache pages."""
        if key.shape != value.shape:
            raise ValueError("NOVA-KV requires matching K/V geometry")
        for index, (x, vector) in enumerate(((key, self.books.key), (value, self.books.value))):
            codes, rms = encode_vector(x, vector.transform, vector.centers, vector.mean)
            if views is not None:
                assert slots is not None
                write_vector(views[index], views[2], slots, codes, rms, index, clear_last=index == 1)

    def read(self, views: CacheViews, table: torch.Tensor, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct a bounded history interval in the transformed K/V spaces."""
        keys, values, scales = views
        return (
            read_history(keys, scales, table, self.books.key.centers, 0, start, stop),
            read_history(values, scales, table, self.books.value.centers, 1, start, stop),
        )

    def project_query(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return transformed queries and the dot product with the key mean."""
        return project_query(query, self.books)

    def restore_output(self, output: torch.Tensor) -> torch.Tensor:
        return restore_output(output, self.books)
