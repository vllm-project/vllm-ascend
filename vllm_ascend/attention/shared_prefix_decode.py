# SPDX-License-Identifier: Apache-2.0
"""Opt-in shared-prefix FIA for one-query-per-request A3 decode graphs."""

from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
import torch
import torch_npu

from vllm_ascend.compilation.updatable_graph import ContextSource, get_capture_resource, register_task

BATCH_SIZE = 16
PAGE_SIZE = 128
MIN_PREFIX_TOKENS = 32 * 1024
# Only the additional capture installs this set. Normal FIA and other graph
# managers never register layers in it.
captured_prefix_layers: ContextVar[set[str] | None] = ContextVar("captured_prefix_layers", default=None)


class SharedPrefixPages:
    """Host mirror for the full-attention groups. Inspect physical IDs before replay."""

    def __init__(self, tables, groups):
        self.groups = tuple(groups)
        self.rows = {g: np.zeros(tuple(tables.block_tables[g].gpu.shape), dtype=np.int32) for g in self.groups}
        self.block_sizes = tables.block_sizes
        self.last_batch = None
        self.common_tokens = 0

    def update(self, row, ids, counts, overwrite):
        for group in self.groups:
            blocks = ids[group]
            if overwrite or blocks:
                self.last_batch = None
                end = int(counts[group, row])
                self.rows[group][row, end - len(blocks) : end] = blocks
                if overwrite:
                    self.rows[group][row, end:] = 0

    def length(self, batch):
        if (
            batch is None
            or batch.num_tokens != BATCH_SIZE
            or batch.num_reqs != BATCH_SIZE
            or batch.is_prefilling_np[:BATCH_SIZE].any()
        ):
            return 0
        rows = batch.idx_mapping_np[:BATCH_SIZE]
        key = tuple(rows)
        if self.last_batch != key:
            self.last_batch = key
            common = []
            for group in self.groups:
                pages = self.rows[group][rows]
                different = np.flatnonzero((pages[0] == 0) | (pages != pages[0]).any(axis=0))
                common.append((int(different[0]) if different.size else pages.shape[1]) * self.block_sizes[group])
            self.common_tokens = min(common, default=0)
        # Only complete kernel pages may change owner. Leave the current
        # token in the private suffix, even when every allocated page matches.
        extent = min(self.common_tokens, int(batch.num_computed_tokens_np[:BATCH_SIZE].min()))
        extent = extent // PAGE_SIZE * PAGE_SIZE
        return extent if extent >= MIN_PREFIX_TOKENS else 0


@dataclass(frozen=True, slots=True)
class SplitParams:
    layer_name: str
    prefix: bool
    page_stride: int

    def resolve(self, source):
        return source.resolve_split(self)


@dataclass(frozen=True, slots=True)
class SplitSource(ContextSource):
    prefix_tokens: int
    # Per replay: the runner can refill the same table storage with new page IDs.
    tables: dict = field(default_factory=dict)

    def get(self, provider):
        if not isinstance(provider, SplitParams):
            return super(SplitSource, self).get(provider)
        return (provider.resolve(self),)

    def resolve_split(self, provider):
        metadata = self.context[provider.layer_name]
        table = metadata.block_tables
        key = (table.data_ptr(), provider.page_stride)
        if key not in self.tables:
            scaled = table if provider.page_stride == 1 else table * provider.page_stride
            self.tables[key] = (scaled[:1], scaled[:, self.prefix_tokens // PAGE_SIZE :].contiguous())
        prefix, suffix = self.tables[key]
        if provider.prefix:
            return {"block_table": prefix, "actual_seq_lengths_kv": [self.prefix_tokens]}
        return {
            "block_table": suffix,
            "actual_seq_lengths_kv": [n - self.prefix_tokens for n in metadata.seq_lens_list],
        }


def capture_attention(impl, q, k, v, table, out):
    """Capture two paged FIAs and the LSE-weighted combination."""
    width = k.size(-1)
    page_elements = PAGE_SIZE * width
    stride = k.stride(0) // page_elements

    def physical_pages(x):
        # FIA BNSD uses contiguous pages. Preserve the offset of the K or V
        # lane and express the original interleaved leading stride in IDs.
        return x.as_strided((1 + (x.size(0) - 1) * stride, PAGE_SIZE, width), (page_elements, width, 1))

    k, v = physical_pages(k), physical_pages(v)
    ids = table if stride == 1 else table * stride

    def part(query, block_table, lengths, prefix):
        result = torch.empty_like(query)
        lse = torch.empty((*query.shape[:3], 1), dtype=torch.float32, device=query.device)
        args = dict(
            query=query,
            key=k,
            value=v,
            num_heads=impl.num_heads,
            num_key_value_heads=impl.num_kv_heads,
            input_layout="BNSD",
            scale=impl.scale,
            block_table=block_table,
            block_size=PAGE_SIZE,
            actual_seq_lengths_kv=lengths,
            softmax_lse_flag=True,
        )
        workspace = get_capture_resource(
            ("shared_prefix_decode", prefix),
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(**args),
            True,
        )
        register_task(
            torch_npu.npu_fused_infer_attention_score.out,
            {**args, "workspace": workspace, "out": [result, lse]},
            SplitParams(impl._layer_name, prefix, stride),
        )
        return result, lse

    x = q.unsqueeze(2)
    packed = x.permute(2, 1, 0, 3)
    # Keep the valid-length discriminator in the same updatable FIA task.
    # The extra zero query returns log(valid KV count) and has no model output.
    marked = torch.cat((packed, torch.zeros_like(packed[:, :, :1])), dim=2)
    head, head_lse = part(marked, ids[:1], [1], True)
    tail, tail_lse = part(x, ids[:BATCH_SIZE], [1] * BATCH_SIZE, False)
    head_out = head[:, :, :BATCH_SIZE].permute(2, 1, 0, 3)
    weight = torch.sigmoid(head_lse[:, :, :BATCH_SIZE].permute(2, 1, 0, 3) - tail_lse)
    merged = torch.lerp(tail.float(), head_out.float(), weight).to(q.dtype)
    out[:BATCH_SIZE].copy_(torch.where(head_lse[:, :, -1:] > 1, merged, tail).squeeze(2))


def eligible_for_capture(q, k, v, block_size, table):
    return (
        table is not None
        and block_size == PAGE_SIZE
        and q.shape == (BATCH_SIZE, 8, 256)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and k.ndim == v.ndim == 3
        and k.shape == v.shape
        and k.shape[1:] == (PAGE_SIZE, 512)
        and k.stride() == v.stride()
        and k.stride()[1:] == (512, 1)
        and k.stride(0) >= PAGE_SIZE * 512
        and k.stride(0) % (PAGE_SIZE * 512) == 0
    )


def supports_shared_prefix(config, mode):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if not get_ascend_config().enable_shared_prefix_decode:
        return False
    model = config.model_config
    text = model.hf_text_config
    parallel = config.parallel_config
    return (
        mode == CUDAGraphMode.FULL_DECODE_ONLY
        and get_ascend_device_type() == AscendDeviceType.A3
        and text.model_type == "qwen3_5_text"
        and (text.num_hidden_layers, text.num_attention_heads, text.num_key_value_heads, text.head_dim)
        == (32, 16, 4, 256)
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and parallel.tensor_parallel_size == 2
        and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
        and parallel.decode_context_parallel_size == parallel.prefill_context_parallel_size == 1
        and config.speculative_config is None
        and config.lora_config is None
        and config.kv_transfer_config is None
        and config.cache_config.enable_prefix_caching
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
    )
