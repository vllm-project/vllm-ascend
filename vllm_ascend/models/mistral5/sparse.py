# SPDX-License-Identifier: Apache-2.0
"""Paged sparse MQA for Nano. Logical top-k indices are request-relative."""

import torch
import torch_npu
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_KV_WIDTH = 512
_INDEX_WIDTH = 128
_PAGE_WIDTH = _KV_WIDTH + _INDEX_WIDTH
_KV_SUBBLOCKS = _KV_WIDTH // _INDEX_WIDTH
_PAGE_SUBBLOCKS = _KV_SUBBLOCKS + 1


def validate_sparse_runtime() -> None:
    """Reject unsupported sparse execution before allocating model weights."""
    if not get_current_hardware_profile().supports(HardwareCapability.PACKED_BF16_SPARSE_MQA):
        raise ValueError("Sparse Mistral 5 Nano requires Ascend 950 with packed BF16 sparse MQA support")
    if not all(
        callable(getattr(torch_npu, name, None)) for name in ("npu_lightning_indexer", "npu_sparse_flash_attention")
    ):
        raise RuntimeError(
            "Sparse Mistral 5 Nano requires the CANN LightningIndexer and SparseFlashAttention operators"
        )


def round_index(x, floor):
    # Match the reference's per-vector E4M3 rounding with a UE8M0 scale.
    x = x.float()
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(floor) / 448.0)))
    return ((x / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16()


class NanoSparseBackend(AscendAttentionBackend):
    """Store packed K|V and the index key in the same runner-owned page."""

    @classmethod
    def get_runtime_shapes_and_dtypes(cls, spec, num_blocks, layout=None, kernel_block_size=None):
        block = spec.block_size if kernel_block_size is None else kernel_block_size
        if (
            block <= 0
            or spec.block_size % block
            or block % _KV_SUBBLOCKS
            or spec.dtype != torch.bfloat16
            or (spec.num_kv_heads, spec.head_size, spec.head_size_v) != (1, _KV_WIDTH, _INDEX_WIDTH)
        ):
            raise ValueError("Invalid Nano sparse MQA cache geometry")
        blocks = num_blocks * (spec.block_size // block)
        return ((blocks, block, _PAGE_WIDTH),), (spec.dtype,)


class NanoSparseAttention(Attention):
    """Expose the v2 hybrid allocator's adjacent components as one page."""

    binds_materialized_kv_cache = True

    def bind_kv_cache(self, kv_cache):
        if len(kv_cache) == 1:
            (page,) = kv_cache
            if (
                page.ndim != 3
                or page.shape[-1] != _PAGE_WIDTH
                or page.shape[1] <= 0
                or page.shape[1] % _KV_SUBBLOCKS
                or page.dtype != torch.bfloat16
                or not page.is_contiguous()
            ):
                raise ValueError("Nano sparse MQA requires contiguous BF16 [pages, block, 640] cache storage")
            return super().bind_kv_cache(kv_cache)
        if len(kv_cache) != 2:
            raise ValueError("Nano sparse MQA requires either one packed page or adjacent KV and index views")
        kv, index = kv_cache
        if kv.ndim != 4 or index.ndim != 4:
            raise ValueError("Nano requires adjacent four-dimensional KV and index views")
        pages, block = kv.shape[0], kv.shape[1] * kv.shape[2]
        # The legacy hybrid runner returns strided views into [KV | index].
        # Refuse split storage or gaps instead of copying a live cache.
        if (
            block <= 0
            or block % _KV_SUBBLOCKS
            or kv.shape[-1] != _KV_WIDTH
            or index.shape[-1] != _INDEX_WIDTH
            or kv.shape[:-1] != index.shape[:-1]
            or kv.dtype != torch.bfloat16
            or index.dtype != kv.dtype
            or kv.device != index.device
            or kv.stride(0) != block * _PAGE_WIDTH
            or index.stride(0) != kv.stride(0)
            or kv.stride()[1:] != (kv.shape[2] * _KV_WIDTH, _KV_WIDTH, 1)
            or index.stride()[1:] != (index.shape[2] * _INDEX_WIDTH, _INDEX_WIDTH, 1)
            or index.data_ptr() != kv.data_ptr() + block * _KV_WIDTH * kv.element_size()
            or index.untyped_storage().data_ptr() != kv.untyped_storage().data_ptr()
        ):
            raise ValueError(
                f"Nano requires adjacent packed pages, got {kv.shape} {kv.stride()} and {index.shape} {index.stride()}"
            )
        page = kv.as_strided((pages, block, _PAGE_WIDTH), (block * _PAGE_WIDTH, _PAGE_WIDTH, 1))
        super().bind_kv_cache((page,))


class NanoIndexer(nn.Module):
    def __init__(self, vllm_config, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.heads, self.dim = config.index_n_heads, config.index_head_dim
        self.topk = config.nano_topk
        self.q_floor = getattr(config, "dsa_fp8_indexer_q_amax_floor", 1e-10)
        self.k_floor = getattr(config, "dsa_fp8_indexer_k_amax_floor", 1e-10)
        eps = getattr(config, "indexer_norm_eps", 1e-6)
        self.q_input_norm = LayerNorm(config.hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(config.hidden_size, self.heads * self.dim, bias=False, prefix=f"{prefix}.wq_b")
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size, [self.dim, self.heads], disable_tp=True, bias=False, prefix=f"{prefix}.wk_weights_proj"
        )
        self.k_norm = LayerNorm(self.dim, eps=eps)

    def forward(self, x):
        iq, _ = self.wq_b(self.q_input_norm(x))
        kw, _ = self.wk_weights_proj(x)
        ik, weights = kw.split([self.dim, self.heads], -1)
        return (
            round_index(iq.view(-1, self.heads, self.dim), self.q_floor),
            round_index(self.k_norm(ik), self.k_floor),
            weights.float() * (self.heads * self.dim) ** -0.5,
        )


def page_maps(table, slots, block):
    # Each page stores four quarters of packed KV followed by one index
    # block. Both operators address the same storage with different widths.
    base = table * _PAGE_SUBBLOCKS
    offsets = torch.arange(_KV_SUBBLOCKS, device=table.device, dtype=table.dtype)
    kv_table = (base.unsqueeze(-1) + offsets).flatten(1)
    index_table = base + _KV_SUBBLOCKS
    page = slots.clamp_min(0) // block
    row = slots % block
    kv_slots = (page * (block // _KV_SUBBLOCKS * _PAGE_SUBBLOCKS) + row).masked_fill(slots < 0, -1)
    index_slots = ((page * _PAGE_SUBBLOCKS + _KV_SUBBLOCKS) * block + row).masked_fill(slots < 0, -1)
    return kv_table, index_table, kv_slots, index_slots


def native_attention(q, iq, weights, packed, index, kv_table, index_table, cu_q, lens, topk):
    # LightningIndexer requires at least eight heads. Zero weights exclude
    # padded heads from the signed sum. Keep the four-head normalization.
    ids, _ = torch_npu.npu_lightning_indexer(
        query=nn.functional.pad(iq, (0, 0, 0, 4)),
        key=index,
        weights=nn.functional.pad(weights.to(iq.dtype), (0, 4)),
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_key=lens,
        block_table=index_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
    )
    # [Q, 0] @ [K, V].T gives Q @ K.T. The second half of the
    # resulting weighted sum is the desired attention over V.
    result, _, _ = torch_npu.npu_sparse_flash_attention(
        nn.functional.pad(q, (0, q.size(-1))),
        packed,
        packed,
        ids,
        scale_value=q.size(-1) ** -0.5,
        sparse_block_size=1,
        block_table=kv_table,
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_kv=lens,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
    )
    return result[:, :, q.size(-1) :].flatten(1)


def sparse_mqa(layer, indexer, x, q, k, v):
    from vllm_ascend.device.device_op import DeviceOperator

    iq, ik, w = indexer(x)
    metadata = get_forward_context().attn_metadata
    if metadata is None:
        # Exercise both operators without touching the live cache.
        n = len(q)
        if not n:
            return torch.zeros_like(q)
        block = 128
        pages = (n + block - 1) // block
        cache = q.new_zeros(pages, block, _PAGE_WIDTH)
        table = torch.arange(pages, device=q.device, dtype=torch.int32)[None]
        slots = torch.arange(n, device=q.device, dtype=torch.int32)
        cu_q = lens = torch.full((1,), n, device=q.device, dtype=torch.int32)
    else:
        meta = metadata[layer.layer_name]
        n = meta.num_actual_tokens
        if not n:
            return torch.zeros_like(q)
        (cache,) = layer.kv_cache
        block = cache.size(1)
        slots = meta.slot_mapping[:n]
        if not meta.num_prefills:
            cu_q = torch.arange(1, n + 1, device=q.device, dtype=torch.int32)
            lens = meta.seq_lens_gpu[:n].clamp_min(1)
        else:
            count = meta.num_prefills + meta.num_decodes
            cu_q = meta.query_start_loc_gpu[1 : count + 1]
            lens = meta.seq_lens_gpu[:count]
        table = meta.block_tables[: len(lens)]
    packed = cache.view(-1, block // _KV_SUBBLOCKS, 1, _KV_WIDTH)
    index = cache.view(-1, block, 1, _INDEX_WIDTH)
    kv_table, index_table, kv_slots, index_slots = page_maps(table, slots, block)
    DeviceOperator.scatter_cache(packed.view(-1, _KV_WIDTH), kv_slots.view(-1, 1), torch.cat((k[:n], v[:n]), -1))
    DeviceOperator.scatter_cache(index.view(-1, _INDEX_WIDTH), index_slots.view(-1, 1), ik[:n])
    out = native_attention(
        q[:n].view(n, -1, k.size(-1)), iq[:n], w[:n], packed, index, kv_table, index_table, cu_q, lens, indexer.topk
    )
    return nn.functional.pad(out, (0, 0, 0, len(q) - n)) if len(q) > n else out
