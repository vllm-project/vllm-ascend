# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Local checkpoint-backed PLE embedding for Qwen4 on 310P."""

from bisect import bisect_right

import numpy as np
import torch
from safetensors import safe_open
from vllm.config import get_current_vllm_config
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding, Qwen4ExpPLEPinnedHostEmbedding

from vllm_ascend.models.host_offload import register_host_offload_owner
from vllm_ascend.models.qwen4_exp.ple_embedding import PLECheckpoint
from vllm_ascend.models.qwen4_exp.ple_quant import AscendPLEQuantizedEmbeddingMethod


class PLECheckpoint310(PLECheckpoint):
    def __init__(self, model):
        super().__init__(model)
        self._cpu_shard_files = {}
        self._cpu_shard_ends = np.asarray([right for _, _, _, right in self.shards], dtype=np.int64)
        self._native_views: dict[int, np.ndarray] = {}
        self._native_ends = self._cpu_shard_ends.tolist()

    def _native_shard_view(self, shard):
        path, key, left, _ = self.shards[shard]
        if shard not in self._native_views:
            handle = self._cpu_shard_files.get(path)
            if handle is None:
                handle = safe_open(path, framework="pt", device="cpu")
                self._cpu_shard_files[path] = handle
            self._native_views[shard] = handle.get_tensor(key).view(torch.int16).numpy()
        return left, self._native_views[shard]

    def lookup_native_row(self, ids, vocab_start, vocab_end, dtype):
        """Gather one native Decode row from immutable CPU checkpoint mappings."""
        bits = np.zeros((len(ids), self.width), dtype=np.int16)
        start, end = max(vocab_start, 0), min(vocab_end, self.rows)
        for i, token in enumerate(ids):
            if not start <= token < end:
                continue
            shard = bisect_right(self._native_ends, token)
            left, view = self._native_shard_view(shard)
            bits[i] = view[token - left]
        # Preserve the original BF16 bits until the final checkpoint conversion.
        return torch.from_numpy(bits).view(torch.bfloat16).to(dtype).unsqueeze(0)

    def lookup_native_batch(self, ids, vocab_start, vocab_end, dtype):
        """Gather CPU Decode rows while preserving checkpoint BF16 bits."""
        flat = ids.numpy().reshape(-1)
        bits = np.zeros((flat.size, self.width), dtype=np.int16)
        start, end = max(vocab_start, 0), min(vocab_end, self.rows)
        owned = np.flatnonzero((flat >= start) & (flat < end))
        shards = np.searchsorted(self._cpu_shard_ends, flat[owned], side="right")
        for shard in np.unique(shards):
            rows = owned[shards == shard]
            left, view = self._native_shard_view(shard)
            bits[rows] = view[flat[rows] - left]
        return torch.from_numpy(bits).view(torch.bfloat16).to(dtype).view(*ids.shape, self.width)

    def lookup_cpu(self, ids, vocab_start, vocab_end, dtype):
        """Read only the rows owned by this ETP rank from the mapped checkpoint."""
        flat = ids.to(device="cpu", dtype=torch.int64).reshape(-1)
        output = torch.zeros((flat.numel(), self.width), device="cpu", dtype=dtype)
        flat_np = flat.numpy()
        owned = np.flatnonzero((flat_np >= max(0, vocab_start)) & (flat_np < min(self.rows, vocab_end)))
        shard_ids = np.searchsorted(self._cpu_shard_ends, flat_np[owned], side="right")
        for shard_id in np.unique(shard_ids):
            path, key, left, _ = self.shards[shard_id]
            positions = torch.from_numpy(owned[shard_ids == shard_id])
            handle = self._cpu_shard_files.get(path)
            if handle is None:
                handle = safe_open(path, framework="pt", device="cpu")
                self._cpu_shard_files[path] = handle
            rows = handle.get_tensor(key).index_select(0, flat[positions] - left)
            output.index_copy_(0, positions, rows.to(dtype))
        return output.view(*ids.shape, self.width)


class Ascend310PPLEHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    supports_prefetch = False

    def __init__(self, *args, **kwargs):
        config = get_current_vllm_config()
        if (getattr(config, "additional_config", None) or {}).get("shared_engram"):
            raise ValueError("310P Qwen4 PLE supports local checkpoint offload only. Disable shared_engram.")
        if isinstance(kwargs.get("embedding_method"), AscendPLEQuantizedEmbeddingMethod):
            raise ValueError("310P PLE requires a local BF16 safetensors table")
        self._cpu_lookup_dtype = kwargs.get("params_dtype", torch.float16)
        self._cpu_checkpoint = PLECheckpoint310(config.model_config.model)
        self.ple_external_checkpoint_names = self._cpu_checkpoint.weight_names
        self._closing = False
        register_host_offload_owner(self)
        try:
            Qwen4ExpPLEEmbedding.__init__(self, *args, **kwargs)
            if self._cpu_checkpoint.width != self.embedding_dim:
                raise ValueError("310P PLE checkpoint does not match embedding width")
            weight = self._parameters.pop("weight")
            self.register_buffer("weight", weight.detach(), persistent=False)
        except Exception:
            self.close_host_offload()
            raise

    def close_host_offload(self) -> None:
        self._closing = True
        self._cpu_checkpoint._native_views.clear()
        self._cpu_checkpoint._cpu_shard_files.clear()

    def allocate_embedding_weight(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty((num_embeddings, embedding_dim), dtype=dtype, device="meta")

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        raise NotImplementedError("PLE asynchronous prefetch is not enabled")

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        raise NotImplementedError("PLE asynchronous prefetch is not enabled")

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        return self.sync_lookup(ngram_ids)

    def init_310p_graph_rows(self, capacity: int, heads: int, device: torch.device) -> None:
        self.use_310p_graph_rows = False
        self.register_buffer(
            "graph_rows_310p",
            torch.zeros((capacity, heads, self.embedding_dim), dtype=self._cpu_lookup_dtype, device=device),
            persistent=False,
        )

    def stage_310p_graph_rows(self, ids: torch.Tensor, *, non_blocking: bool = False) -> None:
        shard = self.shard_indices
        args = (shard.org_vocab_start_index, shard.org_vocab_end_index, self._cpu_lookup_dtype)
        if non_blocking and ids.device.type == "cpu" and ids.ndim == 2 and ids.shape[0] == 1:
            rows = self._cpu_checkpoint.lookup_native_row(ids[0].tolist(), *args)
        else:
            rows = self._cpu_checkpoint.lookup_cpu(ids, *args)
        target = self.graph_rows_310p[: rows.shape[0]]
        if non_blocking and target.device.type == "npu":
            target.copy_(rows.pin_memory(), non_blocking=True)
        else:
            target.copy_(rows)

    def _lookup(self, input_ids: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if getattr(self, "use_310p_graph_rows", False):
            return self.graph_rows_310p[: input_ids.shape[0]]
        if self._closing:
            raise RuntimeError("310P PLE checkpoint reader has been closed")
        rows = self._cpu_checkpoint.lookup_cpu(
            input_ids,
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
            self._cpu_lookup_dtype,
        )
        if output is None:
            return rows.to(device=input_ids.device)
        output.copy_(rows)
        return output


def register_310p_ple_embedding() -> None:
    Qwen4ExpPLEPinnedHostEmbedding.register_oot(Ascend310PPLEHostEmbedding)
