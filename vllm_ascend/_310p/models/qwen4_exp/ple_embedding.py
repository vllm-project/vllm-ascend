# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""CPU-resident PLE embedding for Qwen4 on 310P."""

import ctypes
import json
import mmap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import regex as re
import torch
from safetensors import safe_open
from vllm.config import get_current_vllm_config
from vllm.logger import logger
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding, Qwen4ExpPLEPinnedHostEmbedding
from vllm.utils.cpu_resource_utils import get_available_memory

from vllm_ascend.models.deepseek_v41.engram.shared_pool import ple_checkpoint_index
from vllm_ascend.models.host_offload import register_host_offload_owner
from vllm_ascend.models.qwen4_exp.ple_embedding import PLECheckpoint
from vllm_ascend.models.qwen4_exp.ple_quant import PLE_GROUP_SIZE, AscendPLEQuantizedEmbeddingMethod


def _locked_rows(rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    # Use a dedicated mapping so that releasing the last tensor view also
    # unlocks its pages without affecting unrelated allocations.
    size = rows * width * dtype.itemsize
    if not size:
        return torch.empty((rows, width), dtype=dtype, device="cpu")
    available = get_available_memory()
    if size > available:
        raise MemoryError(f"310P PLE requires {size} bytes on this rank, only {available} host bytes available")
    buf = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    address = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mlock(ctypes.c_void_p(address), ctypes.c_size_t(size)):
        error = ctypes.get_errno()
        buf.close()
        raise OSError(error, f"Cannot lock {size} bytes for 310P PLE. Check available RAM and the memlock limit.")
    return torch.frombuffer(buf, dtype=dtype).view(rows, width)


class PLECheckpoint310(PLECheckpoint):
    def __init__(self, model, *, prefix=""):
        match = re.search(r"(?:^|\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding$", prefix)
        super().__init__(model, local_layer_idx=int(match[1]) if match else None)
        self._resident: SimpleNamespace | None = None

    def _allocate_local(self, rows):
        return SimpleNamespace(weight=_locked_rows(rows, self.width, torch.bfloat16))

    def load_local(self, vocab_start: int, vocab_end: int) -> None:
        start, end = max(0, vocab_start), min(self.rows, vocab_end)
        local = self._allocate_local(max(0, end - start))
        # Copy only this rank's rows and release each source before opening the next.
        for i, (path, key, left, right) in enumerate(self.shards):
            lo, hi = max(left, start), min(right, end)
            if lo >= hi:
                continue
            dst, src = slice(lo - start, hi - start), slice(lo - left, hi - left)
            with safe_open(path, framework="pt", device="cpu") as handle:
                local.weight[dst].copy_(handle.get_tensor(key)[src])
            if hasattr(local, "weight_scale"):
                path, key = self.scales[i]
                with safe_open(path, framework="pt", device="cpu") as handle:
                    local.weight_scale[dst].copy_(handle.get_tensor(key)[src])
        local.start = start
        self._resident = local
        logger.info("310P PLE locked local rows [%d, %d) in CPU memory", start, end)

    def close(self) -> None:
        self._resident = None

    def _local_table(self):
        if self._resident is None:
            raise RuntimeError("310P PLE host table is not loaded or has been closed")
        return self._resident

    def lookup_cpu(self, ids, dtype):
        """Gather local rows, preserving BF16 bits and zeroing non-local IDs."""
        local = self._local_table()
        values = ids.to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        bits = np.zeros((values.size, self.width), dtype=np.int16)
        owned = (values >= local.start) & (values < local.start + local.weight.shape[0])
        bits[owned] = local.weight.view(torch.int16).numpy()[values[owned] - local.start]
        return torch.from_numpy(bits).view(torch.bfloat16).to(dtype).view(*ids.shape, self.width)


class QuantizedPLECheckpoint310(PLECheckpoint310):
    """Keep local codes and scales on the host and decode only requested rows."""

    def __init__(self, model, *, prefix, method):
        self.method = method
        self._checkpoint_dtype = "F8_E4M3" if method.mxfp8 else "I8"
        super().__init__(model, prefix=prefix)
        if self.width % PLE_GROUP_SIZE:
            raise ValueError("PLE embedding width must be divisible by the quantization group size")
        root = Path(model)
        index_path = ple_checkpoint_index(root)
        assert index_path is not None
        mapping = json.loads(index_path.read_text())["weight_map"]
        self.scales = []
        scale_dtype = "U8" if method.mxfp8 else "F32"
        for _, key, start, end in self.shards:
            name = key.removesuffix(".weight") + method.scale_suffix
            if name not in mapping:
                raise ValueError(f"Missing PLE scale shard {name}")
            path = root / mapping[name]
            with safe_open(path, framework="pt", device="cpu") as handle:
                scale = handle.get_slice(name)
                shape = [end - start, self.width // PLE_GROUP_SIZE]
                if scale.get_shape() != shape or scale.get_dtype() != scale_dtype:
                    raise ValueError(f"Invalid PLE scale shard {name}, expected {scale_dtype} {shape}")
            self.scales.append((path, name))
        self.weight_names |= frozenset(name for _, name in self.scales)

    def _allocate_local(self, rows):
        return SimpleNamespace(
            weight=_locked_rows(rows, self.width, self.method.weight_dtype),
            weight_scale=_locked_rows(
                rows, self.width // PLE_GROUP_SIZE, torch.uint8 if self.method.mxfp8 else torch.float32
            ),
        )

    def lookup_cpu(self, ids, dtype):
        local = self._local_table()
        flat = ids.to(device="cpu", dtype=torch.long).reshape(-1)
        output = torch.zeros((flat.numel(), self.width), dtype=dtype, device="cpu")
        owned = torch.where((flat >= local.start) & (flat < local.start + local.weight.shape[0]))[0]
        if owned.numel():
            layer = SimpleNamespace(weight=local.weight, weight_scale=local.weight_scale, params_dtype=dtype)
            output[owned] = self.method.embedding(layer, flat[owned] - local.start)
        return output.view(*ids.shape, self.width)


class Ascend310PPLEHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    supports_prefetch = False

    def __init__(self, *args, **kwargs):
        config = get_current_vllm_config()
        if (getattr(config, "additional_config", None) or {}).get("shared_engram"):
            raise ValueError("310P Qwen4 PLE supports local checkpoint offload only. Disable shared_engram.")
        method = kwargs.get("embedding_method")
        self._cpu_lookup_dtype = kwargs.get("params_dtype", torch.float16)
        model = config.model_config.model
        prefix = kwargs.get("prefix", "")
        self.uses_external_ple_scales = isinstance(method, AscendPLEQuantizedEmbeddingMethod)
        if self.uses_external_ple_scales:
            self._cpu_checkpoint = QuantizedPLECheckpoint310(model, prefix=prefix, method=method)
        else:
            self._cpu_checkpoint = PLECheckpoint310(model, prefix=prefix)
        self.ple_external_checkpoint_names = self._cpu_checkpoint.weight_names
        self._closing = False
        register_host_offload_owner(self)
        try:
            Qwen4ExpPLEEmbedding.__init__(self, *args, **kwargs)
            if self._cpu_checkpoint.width != self.embedding_dim:
                raise ValueError("310P PLE checkpoint does not match embedding width")
            shard = self.shard_indices
            self._cpu_checkpoint.load_local(shard.org_vocab_start_index, shard.org_vocab_end_index)
            names = ("weight", "weight_scale") if self.uses_external_ple_scales else ("weight",)
            for name in names:
                weight = self._parameters.pop(name)
                self.register_buffer(name, weight.detach(), persistent=False)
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
            torch.zeros((capacity, heads, self.embedding_dim), dtype=self._cpu_lookup_dtype, device=device),
            persistent=False,
        )

    def lookup_host_rows(self, ids: torch.Tensor) -> torch.Tensor:
        if self._closing:
            raise RuntimeError("310P PLE checkpoint reader has been closed")
        return self._cpu_checkpoint.lookup_cpu(ids, self._cpu_lookup_dtype)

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
