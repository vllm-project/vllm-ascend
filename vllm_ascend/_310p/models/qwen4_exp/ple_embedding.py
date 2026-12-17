# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Local checkpoint-backed PLE embedding for Qwen4 on 310P."""

import numpy as np
import torch
from safetensors import safe_open
from vllm.config import get_current_vllm_config
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding, Qwen4ExpPLEPinnedHostEmbedding

from vllm_ascend.models.host_offload import register_host_offload_owner
from vllm_ascend.models.qwen4_exp.ple_embedding import PLECheckpoint
from vllm_ascend.models.qwen4_exp.ple_quant import AscendPLEQuantizedEmbeddingMethod


class PLECheckpoint310(PLECheckpoint):
    # With 128 checkpoint shards, direct reads win up to roughly 900 IDs
    # on the 310P host. Larger gathers amortize sorting by shard.
    _DIRECT_LOOKUP_MAX_IDS = 896

    def __init__(self, model):
        super().__init__(model)
        self._cpu_shard_files = {}
        # PLECheckpoint validates equal-sized shards except for a possibly shorter last shard.
        self._shard_size = self.shards[0][3]
        self._native_views: dict[int, np.ndarray] = {}

    def _native_shard_view(self, shard):
        if shard not in self._native_views:
            path, key, _, _ = self.shards[shard]
            handle = self._cpu_shard_files.get(path)
            if handle is None:
                handle = safe_open(path, framework="pt", device="cpu")
                self._cpu_shard_files[path] = handle
            self._native_views[shard] = handle.get_tensor(key).view(torch.int16).numpy()
        return self._native_views[shard]

    def lookup_cpu(self, ids, vocab_start, vocab_end, dtype):
        """Gather local rows, preserving BF16 bits and zeroing non-local IDs."""
        flat = ids.to(device="cpu", dtype=torch.int64).reshape(-1)
        bits = np.zeros((flat.numel(), self.width), dtype=np.int16)
        start, end = max(vocab_start, 0), min(vocab_end, self.rows)
        if flat.numel() <= self._DIRECT_LOOKUP_MAX_IDS:
            for i, token in enumerate(flat.tolist()):
                if start <= token < end:
                    shard, offset = divmod(token, self._shard_size)
                    bits[i] = self._native_shard_view(shard)[offset]
        else:
            values = flat.numpy()
            owned = np.flatnonzero((values >= start) & (values < end))
            if owned.size:
                shards, offsets = np.divmod(values[owned], self._shard_size)
                order = shards.argsort()
                cuts = np.flatnonzero(np.diff(shards[order])) + 1
                for group in np.split(order, cuts):
                    view = self._native_shard_view(shards[group[0]])
                    bits[owned[group]] = view[offsets[group]]
        return torch.from_numpy(bits).view(torch.bfloat16).to(dtype).view(*ids.shape, self.width)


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

    def _lookup_host_rows(self, ids: torch.Tensor) -> torch.Tensor:
        if self._closing:
            raise RuntimeError("310P PLE checkpoint reader has been closed")
        shard = self.shard_indices
        return self._cpu_checkpoint.lookup_cpu(
            ids, shard.org_vocab_start_index, shard.org_vocab_end_index, self._cpu_lookup_dtype
        )

    def stage_310p_graph_rows(self, ids: torch.Tensor, *, non_blocking: bool = False) -> None:
        self._copy_graph_rows(self._lookup_host_rows(ids), non_blocking)

    def _copy_graph_rows(self, rows: torch.Tensor, non_blocking: bool) -> None:
        target = self.graph_rows_310p[: rows.shape[0]]
        if non_blocking and target.device.type == "npu":
            target.copy_(rows.pin_memory(), non_blocking=True)
        else:
            target.copy_(rows)

    def _lookup(self, input_ids: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if getattr(self, "use_310p_graph_rows", False):
            return self.graph_rows_310p[: input_ids.shape[0]]
        rows = self._lookup_host_rows(input_ids)
        if output is None:
            return rows.to(device=input_ids.device)
        output.copy_(rows)
        return output


def register_310p_ple_embedding() -> None:
    Qwen4ExpPLEPinnedHostEmbedding.register_oot(Ascend310PPLEHostEmbedding)
