"""Explicit cold-start ownership and native-only Union dispatch; no hot mutation."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from .native import device_index


class ForwardScope:
    """Runner supplies CPU scheduling truth; absent/unknown context never becomes Decode."""

    def __init__(self):
        self._frame = ContextVar("qwen4_perf_forward_scope", default=None)

    @contextmanager
    def enter(self, *, mode, capturing, global_capture_size=None):
        if mode not in ("decode", "prefill", "mixed", "unknown") or type(capturing) is not bool:
            raise ValueError("explicit scheduler mode and capture flag required")
        if global_capture_size is not None and (
            type(global_capture_size) is not int or global_capture_size not in (1, 2, 4)
        ):
            raise ValueError("selected capture sizes are1/2/4")
        token = self._frame.set((mode, capturing, global_capture_size))
        try:
            yield
        finally:
            self._frame.reset(token)

    def decode_scope(self):
        f = self._frame.get()
        return bool(f and f[0] == "decode")

    def capture_scope(self):
        f = self._frame.get()
        return bool(f and f[1])

    def capture_key(self):
        f = self._frame.get()
        return f[2] if f and f[0] == "decode" and f[1] else None

    def providers(self):
        return dict(decode_scope=self.decode_scope, capture_scope=self.capture_scope, capture_key=self.capture_key)


@dataclass
class RuntimeContext:
    model: object
    device: object
    config: object
    native: object
    registry: dict = field(default_factory=dict)
    phase: str = "before_compile"


class UnionCore:
    def __init__(self, native, prefill=None, *, registry=None, enable_g1=True, tensor_api=None):
        self.native = native
        self.prefill = prefill
        self.registry = {} if registry is None else registry
        self.enable_g1 = enable_g1
        self._ready = set()
        self.d_capture_counts = {}
        self._tensor_api = tensor_api

    def initialize(self, device):
        index = device_index(device)
        self.native.initialize(index)
        if self._tensor_api is None:
            import torch

            self._tensor_api = torch
        if self.prefill is not None:
            self.prefill.initialize(index)
        self._ready.add(index)

    def _check(self, device):
        if device_index(device) not in self._ready:
            raise RuntimeError("cold initialize before forward")

    def _decode(self):
        fn = self.registry.get("decode_scope")
        if not callable(fn):
            return False
        try:
            return fn() is True
        except Exception:
            return False

    def prepare_native_metadata(self, groups, positions, owners, lengths, table, num_pages):
        torch = self._tensor_api
        self._check(groups.device)
        batches = (groups.shape[0] + 3) // 4
        physical = torch.empty((batches, 4096), dtype=torch.int32, device=groups.device)
        masks = torch.empty_like(physical)
        counts = torch.empty((batches,), dtype=torch.int32, device=groups.device)
        # Called inside the opaque attention op. Other shapes and Prefill retain R5.
        role = "D_metadata_R5"
        if (
            self._decode()
            and groups.shape[0] == 1
            and table.shape[0] == 1
            and table.stride(1) == 1
            and 1 <= table.shape[1] <= 1024
            and groups.stride(1) in (1, 2)
            and num_pages <= 262144
        ):
            role = "D_logical_fast_R2"
        capture_scope = self.registry.get("capture_scope")
        capture_key = self.registry.get("capture_key")
        if self.native.is_capturing() and callable(capture_scope) and callable(capture_key) and capture_scope():
            key = (capture_key(), role)
            self.d_capture_counts[key] = self.d_capture_counts.get(key, 0) + 1
        if batches:
            self.native.launch_metadata(
                role,
                groups,
                positions,
                owners,
                lengths,
                table,
                physical,
                masks,
                counts,
                num_pages=num_pages,
                cores=min((batches + 1) // 2, self.native.core_count(groups.device)),
            )
        return physical, masks, counts

    @staticmethod
    def g1_eligible(query, key_cache, value_cache, metadata, output=None, scale=None):
        # Exact frozen single-row shape/layout guards. This is not a scheduler Decode inference.
        if (
            str(query.dtype) != "torch.bfloat16"
            or query.ndim != 3
            or query.shape[0] != 1
            or not 1 <= query.shape[1] <= 4
            or query.shape[2] != 256
            or query.stride(2) != 1
            or query.stride(1) < 256
            or query.stride(1) % 16
            or query.storage_offset() % 16
            or scale not in (None, 0.0625)
            or metadata is None
        ):
            return False
        if (
            key_cache.ndim != 5
            or tuple(key_cache.shape[1:]) != (1, 16, 128, 16)
            or key_cache.dtype != query.dtype
            or value_cache.shape != key_cache.shape
            or value_cache.stride() != key_cache.stride()
            or key_cache.stride(0) < 65536
            or key_cache.stride(0) % 16
            or key_cache.stride()[1:] != (65536, 2048, 16, 1)
            or value_cache.data_ptr() != key_cache.data_ptr() + 65536
            or key_cache.storage_offset() % 16
        ):
            return False
        physical, masks, counts = metadata
        if (
            not all(str(t.dtype) == "torch.int32" and t.device == query.device and t.is_contiguous() for t in metadata)
            or physical.numel() != 4096
            or masks.numel() != 4096
            or counts.numel() != 1
        ):
            return False
        if output is not None:
            if (
                output.shape != query.shape
                or output.dtype != query.dtype
                or output.device != query.device
                or not output.is_contiguous()
                or output.storage_offset() % 16
            ):
                return False
            if not all(
                output.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
                for t in (query, key_cache, physical, masks, counts)
            ):
                return False
        return True

    def union_bf16_attention(
        self, query, key_cache, value_cache, pieces, piece_counts, scale=None, *, groups_metadata=None, output=None
    ):
        torch = self._tensor_api
        self._check(query.device)
        if scale not in (None, 0.0625) or query.dtype != torch.bfloat16 or query.ndim != 3 or query.shape[-1] != 256:
            raise ValueError("native BF16 D256 scale contract")
        if output is None:
            output = torch.empty(tuple(query.shape), dtype=query.dtype, device=query.device)
        if (
            self.enable_g1
            and self.native.core_count(query.device) >= 24
            and self.g1_eligible(query, key_cache, value_cache, groups_metadata, output, scale)
        ):
            scratch = dict(
                scores=torch.empty((24, 3, 16, 128), dtype=torch.float32, device=query.device),
                probability=torch.empty((24, 3, 16, 128), dtype=torch.bfloat16, device=query.device),
                contribution=torch.empty((24, 3, 16, 256), dtype=torch.float32, device=query.device),
                partials=torch.empty((24, 4, 264), dtype=torch.float32, device=query.device),
            )
            self.native.launch_g1(query, key_cache, *groups_metadata, output, scratch, splits=24)
            return output
        if (
            output.shape != query.shape
            or output.dtype != query.dtype
            or output.device != query.device
            or not output.is_contiguous()
        ):
            raise ValueError("native output contract")
        rows, heads, _ = query.shape
        if not rows:
            return output
        if groups_metadata is None:
            raise ValueError("physical groups/masks/counts required")
        kv_heads = key_cache.shape[1]
        if kv_heads <= 0 or heads % kv_heads:
            raise ValueError("invalid GQA")
        if (
            key_cache.shape != value_cache.shape
            or key_cache.dtype != query.dtype
            or value_cache.dtype != query.dtype
            or key_cache.stride() != value_cache.stride()
            or value_cache.data_ptr() != key_cache.data_ptr() + 65536
        ):
            raise ValueError("persistent KKVV alias contract")
        if query.stride(2) != 1:
            query = query.contiguous()
        head_tiles = (heads // kv_heads + 3) // 4
        tasks = ((rows + 3) // 4) * kv_heads * head_tiles
        cores = min(tasks, self.native.core_count(query.device))
        scores = torch.empty((cores, 3, 16, 128), dtype=torch.float32, device=query.device)
        prob = torch.empty((cores, 3, 16, 128), dtype=torch.bfloat16, device=query.device)
        contrib = torch.empty((cores, 3, 16, 256), dtype=torch.float32, device=query.device)
        self.native.launch_baseline(
            query,
            key_cache,
            *groups_metadata,
            scores,
            prob,
            contrib,
            output,
            tasks=tasks,
            cores=cores,
            kv_heads=kv_heads,
            head_tiles=head_tiles,
            rows=rows,
            query_heads=heads,
            page_stride=key_cache.stride(0),
            query_row_stride=query.stride(0),
            query_head_stride=query.stride(1),
        )
        return output

    def attention_from_raw(
        self, query, key_cache, value_cache, groups, positions, owners, lengths, table, num_pages, *, output=None
    ):
        self._check(query.device)
        capturing = self.native.is_capturing()
        if self.prefill is not None and self.prefill.eligible(query, groups, capturing=capturing):
            return self.prefill.attention_from_raw(
                query, key_cache, value_cache, groups, positions, owners, lengths, table, num_pages, output=output
            )
        metadata = self.prepare_native_metadata(groups, positions, owners, lengths, table, num_pages)
        return self.union_bf16_attention(
            query, key_cache, value_cache, None, None, groups_metadata=metadata, output=output
        )
