# SPDX-License-Identifier: Apache-2.0
"""Collect BF16 KV samples and attention statistics for NOVA-KV calibration."""

from pathlib import Path

import regex as re
import torch
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size


class NovaCapture:
    """Keep a bounded reservoir per layer and TP rank on the host."""

    def __init__(self, layer_name, options):
        self.layer_id = int(re.search(r"layers\.(\d+)", layer_name).group(1))
        self.root = Path(options.capture_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rank = get_tensor_model_parallel_rank()
        self.limit = options.sample_tokens
        self.seen = 0
        self.generator = torch.Generator().manual_seed(1024 + self.layer_id)
        self.world_size = get_tensor_model_parallel_world_size()
        self.priorities = torch.empty(0, dtype=torch.float64)
        self.moments = {}

    def add(self, query, key, value, output):
        """Accumulate full moments, retaining only the lowest random priorities for fitting."""
        count, heads, dim = key.shape
        if not count:
            return
        k, v = key.detach().cpu(), value.detach().cpu()

        def gram(rows):
            rows = rows.detach().cpu().reshape(count, heads, -1, dim).double()
            return torch.einsum("thgd,thgf->hdf", rows, rows)

        for name, moment in (
            ("query_moment", gram(query)),
            ("output_moment", gram(output)),
            ("key_sum", k.double().sum(0)),
            ("key_moment", gram(k)),
        ):
            self.moments[name] = self.moments.get(name, 0) + moment

        # Use the same RNG stream on every TP rank so K and V rows stay paired.
        if not self.seen:
            self.key = torch.empty((self.limit, heads, dim), dtype=torch.bfloat16)
            self.value = torch.empty_like(self.key)
        self.seen += count
        size = min(self.seen, self.limit)
        scores = torch.cat((self.priorities, torch.rand(count, dtype=torch.float64, generator=self.generator)))
        keep = scores.topk(size, largest=False, sorted=False).indices
        previous = len(self.priorities)
        retained = torch.zeros(len(scores), dtype=torch.bool)
        retained[keep] = True
        incoming = retained[previous:].nonzero().flatten()
        free = torch.cat(((~retained[:previous]).nonzero().flatten(), torch.arange(previous, size)))
        self.key[free] = k[incoming].bfloat16()
        self.value[free] = v[incoming].bfloat16()
        scores[free] = scores[previous + incoming]
        self.priorities = scores[:size].clone()

        path = self.root / f"layer_{self.layer_id:02d}_rank_{self.rank}.pt"
        temporary = path.with_suffix(".tmp")
        # Serialize only initialized rows. A slice alone saves the entire backing storage.
        torch.save(
            {
                "key": self.key[:size].clone(),
                "value": self.value[:size].clone(),
                **self.moments,
                "seen": self.seen,
                "tp_size": self.world_size,
            },
            temporary,
        )
        temporary.replace(path)
