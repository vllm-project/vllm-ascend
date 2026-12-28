"""Cold-initialized logical R5 metadata + BF16 Lookahead2 attention.

Native resource ownership/registration belongs to the native resource owner. No private
path, runtime patch, graph identity replay or fallback descriptor builder.
"""


class Prefill:
    METADATA_ROLE = "P_metadata_logical_R5"
    READER_ROLE = "P_Lookahead2"

    def __init__(self, native, *, tensor_api=None, min_rows=768):
        if type(min_rows) is not int or min_rows < 4:
            raise ValueError("Prefill Union minimum rows must be an integer >=4")
        self.min_rows = min_rows
        self.native = native
        self._tensor_api = tensor_api
        self._devices = set()

    def _torch(self):
        if self._tensor_api is None:
            raise RuntimeError("Prefill.initialize(device_index) required before forward")
        return self._tensor_api

    @staticmethod
    def _index(device):
        index = device if isinstance(device, int) else device.index
        if index is None:
            raise ValueError("Explicit device index required during initialization")
        return index

    def initialize(self, device_index):
        index = self._index(device_index)
        self.native.initialize(index)
        if self._tensor_api is None:
            import torch

            self._tensor_api = torch
        self.native.core_count(index)
        self._devices.add(index)

    def _ready(self, device):
        index = self._index(device)
        if index not in self._devices:
            raise RuntimeError("Prefill.initialize(device_index) required before warmup/capture")
        return index

    def eligible(self, query, groups, capturing=None):
        if capturing is None:
            capturing = self.native.is_capturing()
        return not capturing and groups.shape[0] >= self.min_rows

    def prepare(self, groups, positions, owners, lengths, table, num_pages):
        torch = self._torch()
        device = self._ready(groups.device)
        rows = groups.shape[0]
        batches = (rows + 3) // 4
        physical = torch.empty((batches, 4096), dtype=torch.int32, device=groups.device)
        masks = torch.empty_like(physical)
        counts = torch.empty((batches,), dtype=torch.int32, device=groups.device)
        aux = torch.empty((batches, 4096), dtype=torch.int64, device=groups.device)
        if rows:
            cores = min(self.native.core_count(device), (batches + 1) // 2)
            self.native.launch_metadata(
                self.METADATA_ROLE,
                groups,
                positions,
                owners,
                lengths,
                table,
                physical,
                masks,
                counts,
                num_pages=num_pages,
                cores=cores,
                aux=aux,
            )
        # 'physical' is reserved/unwritten under R5 pieces-only metadata. Never
        # inspect it; the canonical reader consumes masks/counts/aux instead.
        return physical, masks, counts, aux

    def attention(self, query, key_cache, value_cache, metadata, *, output=None, scale=None):
        torch = self._torch()
        device = self._ready(query.device)
        if query.dtype != torch.bfloat16 or query.ndim != 3 or query.shape[2] != 256:
            raise ValueError("BF16 [rows, heads, 256] query required")
        if scale is not None and scale != 0.0625:
            raise ValueError("Standard D256 scale required")
        if output is None:
            output = torch.empty(tuple(query.shape), dtype=query.dtype, device=query.device)
        if (
            output.shape != query.shape
            or output.dtype != query.dtype
            or output.device != query.device
            or not output.is_contiguous()
        ):
            raise ValueError("Output must match query and be contiguous")
        rows, heads, _ = query.shape
        if not rows:
            return output
        physical, masks, counts, aux = metadata
        kv_heads = key_cache.shape[1]
        if kv_heads <= 0 or heads % kv_heads:
            raise ValueError("Query heads must be divisible by KV heads")
        if not (
            key_cache.shape == value_cache.shape
            and key_cache.dtype == query.dtype == value_cache.dtype
            and key_cache.stride() == value_cache.stride()
            and value_cache.data_ptr() == key_cache.data_ptr() + 128 * 256 * key_cache.element_size()
        ):
            raise ValueError("Aliased BF16 KKVV views required")
        if query.stride(2) != 1:
            query = query.contiguous()
        head_tiles = (heads // kv_heads + 3) // 4
        tasks = ((rows + 3) // 4) * kv_heads * head_tiles
        cores = min(tasks, self.native.core_count(device))
        scores = torch.empty((cores, 3, 16, 128), dtype=torch.float32, device=query.device)
        probability = torch.empty((cores, 3, 16, 128), dtype=torch.bfloat16, device=query.device)
        contribution = torch.empty((cores, 3, 16, 256), dtype=torch.float32, device=query.device)
        self.native.launch_reader(
            self.READER_ROLE,
            query,
            key_cache,
            physical,
            masks,
            counts,
            aux,
            scores,
            probability,
            contribution,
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
        metadata = self.prepare(groups, positions, owners, lengths, table, num_pages)
        return self.attention(query, key_cache, value_cache, metadata, output=output)
