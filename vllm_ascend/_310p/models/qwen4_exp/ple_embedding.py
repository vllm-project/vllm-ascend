# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""CPU-resident PLE embedding for Qwen4 on 310P."""

import ctypes
import weakref

import numpy as np
import regex as re
import torch
from safetensors import safe_open
from vllm.config import get_current_vllm_config
from vllm.logger import logger
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding, Qwen4ExpPLEPinnedHostEmbedding
from vllm.utils.cpu_resource_utils import get_available_memory

from vllm_ascend.models.deepseek_v41.engram.npu import _host_library
from vllm_ascend.models.host_offload import register_host_offload_owner
from vllm_ascend.models.qwen4_exp.ple_embedding import PLECheckpoint


def _free_rows(lib, ptr) -> None:
    if rc := lib.aclrtFreeHost(ptr):
        logger.error("310P PLE aclrtFreeHost failed: rc=%d", rc)


def _host_rows(rows: int, width: int) -> torch.Tensor:
    # CPU gathers need CANN host storage only, not a device-visible UVA mapping.
    size = rows * width * torch.float16.itemsize
    if not size:
        return torch.empty((rows, width), dtype=torch.float16, device="cpu")
    available = get_available_memory()
    if size > available:
        raise MemoryError(f"310P PLE requires {size} bytes on this rank, only {available} host bytes available")
    lib = _host_library()
    ptr = ctypes.c_void_p()
    rc = lib.aclrtMallocHost(ctypes.byref(ptr), size, 0)
    if rc or not ptr.value:
        raise RuntimeError(f"310P PLE aclrtMallocHost failed: rc={rc} size={size}")
    # frombuffer retains the buffer until the last storage view goes away.
    buf = (ctypes.c_char * size).from_address(ptr.value)
    weakref.finalize(buf, _free_rows, lib, ptr)
    return torch.frombuffer(buf, dtype=torch.float16).view(rows, width)


class PLECheckpoint310(PLECheckpoint):
    def __init__(self, model, *, prefix=""):
        match = re.search(r"(?:^|\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding$", prefix)
        super().__init__(model, local_layer_idx=int(match[1]) if match else None)
        self._resident: torch.Tensor | None = None
        self._start = 0

    def load_local(self, vocab_start: int, vocab_end: int) -> None:
        start, end = max(0, vocab_start), min(self.rows, vocab_end)
        weight = _host_rows(max(0, end - start), self.width)
        # Convert each local BF16 slice directly into its final FP16 storage.
        for path, key, left, right in self.shards:
            lo, hi = max(left, start), min(right, end)
            if lo < hi:
                with safe_open(path, framework="pt", device="cpu") as handle:
                    weight[lo - start : hi - start].copy_(handle.get_slice(key)[lo - left : hi - left])
        self._start = start
        self._resident = weight
        logger.info("310P PLE loaded FP16 rows [%d, %d) in CPU memory", start, end)

    def close(self) -> None:
        self._resident = None

    def lookup_cpu(self, ids: torch.Tensor) -> torch.Tensor:
        """Gather local FP16 rows and leave non-local IDs zero for ETP reduction."""
        weight = self._resident
        if weight is None:
            raise RuntimeError("310P PLE host table is not loaded or has been closed")
        values = ids.to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        rows = np.zeros((values.size, self.width), dtype=np.float16)
        owned = (values >= self._start) & (values < self._start + len(weight))
        rows[owned] = weight.numpy()[values[owned] - self._start]
        return torch.from_numpy(rows).view(*ids.shape, self.width)


class Ascend310PPLEHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    supports_prefetch = False

    def __init__(self, *args, **kwargs):
        config = get_current_vllm_config()
        if (getattr(config, "additional_config", None) or {}).get("shared_engram"):
            raise ValueError("310P Qwen4 PLE supports local checkpoint offload only. Disable shared_engram.")
        if kwargs.get("params_dtype", torch.float16) != torch.float16:
            raise ValueError("310P PLE host lookup requires FP16 activations")
        self._cpu_checkpoint = PLECheckpoint310(config.model_config.model, prefix=kwargs.get("prefix", ""))
        self.ple_external_checkpoint_names = self._cpu_checkpoint.weight_names
        self._closing = False
        register_host_offload_owner(self)
        try:
            Qwen4ExpPLEEmbedding.__init__(self, *args, **kwargs)
            if self._cpu_checkpoint.width != self.embedding_dim:
                raise ValueError("310P PLE checkpoint does not match embedding width")
            shard = self.shard_indices
            self._cpu_checkpoint.load_local(shard.org_vocab_start_index, shard.org_vocab_end_index)
            weight = self._parameters.pop("weight")
            self.register_buffer("weight", weight.detach(), persistent=False)
        except Exception:
            self.close_host_offload()
            raise

    def close_host_offload(self) -> None:
        self._closing = True
        self._cpu_checkpoint.close()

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
            torch.zeros((capacity, heads, self.embedding_dim), dtype=torch.float16, device=device),
            persistent=False,
        )

    def lookup_host_rows(self, ids: torch.Tensor) -> torch.Tensor:
        if self._closing:
            raise RuntimeError("310P PLE checkpoint reader has been closed")
        return self._cpu_checkpoint.lookup_cpu(ids)

    def stage_310p_graph_rows(self, ids: torch.Tensor, *, non_blocking: bool = False) -> None:
        self._copy_graph_rows(self.lookup_host_rows(ids), non_blocking)

    def _copy_graph_rows(self, rows: torch.Tensor, non_blocking: bool) -> None:
        target = self.graph_rows_310p[: rows.shape[0]]
        if non_blocking and target.device.type == "npu":
            target.copy_(rows.pin_memory(), non_blocking=True)
        else:
            target.copy_(rows)

    def _lookup(self, input_ids: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if getattr(self, "use_310p_graph_rows", False):
            return self.graph_rows_310p[: input_ids.shape[0]]
        rows = self.lookup_host_rows(input_ids)
        if output is None:
            return rows.to(device=input_ids.device)
        output.copy_(rows)
        return output


def register_310p_ple_embedding() -> None:
    Qwen4ExpPLEPinnedHostEmbedding.register_oot(Ascend310PPLEHostEmbedding)
