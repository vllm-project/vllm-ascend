# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Local checkpoint-backed PLE embedding for Qwen4 on 310P."""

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

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.deepseek_v41.engram.shared_pool import ple_checkpoint_index
from vllm_ascend.models.host_offload import register_host_offload_owner
from vllm_ascend.models.qwen4_exp.ple_embedding import PLECheckpoint
from vllm_ascend.models.qwen4_exp.ple_quant import PLE_GROUP_SIZE, AscendPLEQuantizedEmbeddingMethod


def _locked_rows(rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    # Use a dedicated mapping so that releasing the last tensor view also
    # unlocks its pages without affecting unrelated allocations.
    size = rows * width * dtype.itemsize
    if size > get_available_memory():
        raise MemoryError(f"Insufficient available host memory for {size} bytes")
    buf = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    address = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mlock(ctypes.c_void_p(address), ctypes.c_size_t(size)):
        error = ctypes.get_errno()
        buf.close()
        raise OSError(error, f"Cannot lock {size} bytes for 310P PLE")
    return torch.frombuffer(buf, dtype=dtype).view(rows, width)


class PLECheckpoint310(PLECheckpoint):
    # With 128 checkpoint shards, direct reads win up to roughly 900 IDs
    # on the 310P host. Larger gathers amortize sorting by shard.
    _DIRECT_LOOKUP_MAX_IDS = 896

    def __init__(self, model, *, prefix=""):
        match = re.search(r"(?:^|\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding$", prefix)
        super().__init__(model, local_layer_idx=int(match[1]) if match else None)
        self._cpu_shard_files = {}
        # PLECheckpoint validates equal-sized shards except for a possibly shorter last shard.
        self._shard_size = self.shards[0][3]
        self._native_views: dict[int, np.ndarray] = {}
        self._resident: SimpleNamespace | None = None

    def _allocate_local(self, rows):
        return SimpleNamespace(weight=_locked_rows(rows, self.width, torch.bfloat16))

    def load_local(self, vocab_start: int, vocab_end: int) -> None:
        start, end = max(0, vocab_start), min(self.rows, vocab_end)
        if start >= end:
            return
        try:
            local = self._allocate_local(end - start)
        except (MemoryError, OSError, OverflowError) as exc:
            logger.warning("310P PLE falling back to file-backed lookup for rows [%d, %d): %s", start, end, exc)
            return

        # Keep checkpoint errors outside the allocation fallback. Copy only
        # the intersection with this rank and release each source promptly.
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
        self._native_views.clear()
        self._cpu_shard_files.clear()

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
        if self._resident is not None:
            local = self._resident
            values = flat.numpy()
            owned = (values >= local.start) & (values < local.start + local.weight.shape[0])
            bits[owned] = local.weight.view(torch.int16).numpy()[values[owned] - local.start]
        elif flat.numel() <= self._DIRECT_LOOKUP_MAX_IDS:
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

    def _tensor(self, path, key):
        if path not in self._cpu_shard_files:
            self._cpu_shard_files[path] = safe_open(path, framework="pt", device="cpu")
        return self._cpu_shard_files[path].get_tensor(key)

    def lookup_cpu(self, ids, vocab_start, vocab_end, dtype):
        flat = ids.to(device="cpu", dtype=torch.long).reshape(-1)
        output = torch.zeros((flat.numel(), self.width), dtype=dtype, device="cpu")
        owned = torch.where((flat >= max(0, vocab_start)) & (flat < min(self.rows, vocab_end)))[0]
        if owned.numel() and self._resident is not None:
            local = self._resident
            layer = SimpleNamespace(weight=local.weight, weight_scale=local.weight_scale, params_dtype=dtype)
            output[owned] = self.method.embedding(layer, flat[owned] - local.start)
        elif owned.numel():
            shards = flat[owned] // self._shard_size
            for shard in shards.unique().tolist():
                rows = owned[shards == shard]
                path, key, start, _ = self.shards[shard]
                layer = SimpleNamespace(
                    weight=self._tensor(path, key),
                    weight_scale=self._tensor(*self.scales[shard]),
                    params_dtype=dtype,
                )
                output[rows] = self.method.embedding(layer, flat[rows] - start)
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
            if get_ascend_config().ple_cpu_resident:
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
        shard = self.shard_indices
        return self._cpu_checkpoint.lookup_cpu(
            ids, shard.org_vocab_start_index, shard.org_vocab_end_index, self._cpu_lookup_dtype
        )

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
