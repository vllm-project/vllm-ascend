# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Centralized DeepSeek-V4 attention-KV execution choices."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import Any

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
    mixed_quant_sparse_flash_mla_fp8,
    mixed_quant_sparse_flash_mla_metadata_fp8,
    mixed_quant_sparse_flash_mla_metadata_turboquant,
    mixed_quant_sparse_flash_mla_turboquant,
)
from vllm_ascend.attention.sparse_flash_mla import sparse_flash_mla, sparse_flash_mla_metadata
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
from vllm_ascend.quantization.methods.kv_cache.turboquant import is_turboquant
from vllm_ascend.utils import get_dsv4_compress_ratio

# "auto" means the model dtype, bfloat16, so it selects the bfloat16 layout on A5 and
# belongs with the requests that name it.
_BF16_KV_CACHE_DTYPES = frozenset({"auto", "bfloat16", "bf16"})


@lru_cache(maxsize=1)
def _get_kv_compress_epilog() -> Callable[..., Any]:
    import_module("cann_ops_transformer")
    return torch.ops.cann_ops_transformer.kv_compress_epilog


def _supports_dsv4_compressed_cache() -> bool:
    return get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE)


def supports_dsa_target_metadata_graph(vllm_config) -> bool:
    """The custom SAS/QLI kernels read changing lengths from device tensors.

    Other metadata implementations, context parallelism and vision need their
    own capture contract.
    """
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    return (
        model.architecture == "DeepseekV4ForCausalLM"
        and not getattr(model.hf_config, "vision_n_layers", 0)
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
        and not is_turboquant(vllm_config)
        and not _supports_dsv4_compressed_cache()
    )


def mtp_owns_dsa_c0_metadata(vllm_config) -> bool:
    """Does only the MTP prefill consume uncompressed SAS on this PP rank?"""
    spec = vllm_config.speculative_config
    if spec is None or spec.method != "mtp":
        return False
    model = vllm_config.model_config
    draft = spec.draft_model_config.hf_config
    start, end = model.get_layers_start_end_indices(vllm_config.parallel_config)
    return get_dsv4_compress_ratio(draft, draft.num_hidden_layers) <= 1 and all(
        get_dsv4_compress_ratio(model.hf_config, layer) > 1 for layer in range(start, end)
    )


def resolve_dsv4_cache_dtype(cache_dtype, model_dtype: str) -> str:
    """Return the KV cache dtype the platform should pin for DeepSeek-V4.

    On A5 the two layouts a request can select are bfloat16 and fp8, so an unset
    request is pinned to the bfloat16 one it means -- the model dtype -- and every
    other request keeps a string that says it is not bfloat16.
    """
    if not _supports_dsv4_compressed_cache():
        return model_dtype
    return "bfloat16" if str(cache_dtype).lower() in _BF16_KV_CACHE_DTYPES else "auto"


def is_a5_bf16_kv_enabled(vllm_config) -> bool:
    """Return whether BF16 SparseFlashMla KV is enabled on A5.

    An unset request means the model dtype, bfloat16, and has to select the same
    layout an explicit bfloat16 request does. Reading the literal alone is what put
    the fp8 plan on a bfloat16 page: the plan asked for ``head_size + 96`` and the
    page had ``head_size``, which the operator reports as ``ori_kv head dimension ...
    512, should be 608``.

    Callers must pass the engine ``vllm_config``. Do not look it up from the
    process-global current config: that context is only set during
    ``load_model()`` and a missing lookup would silently pick the FP8 plan.
    """
    if not _supports_dsv4_compressed_cache():
        return False
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None:
        return False
    return str(cache_config.cache_dtype).lower() in _BF16_KV_CACHE_DTYPES


DSA_COMPRESSOR_SLOT_MAPPING_FLAT = 1
DSA_COMPRESSOR_SLOT_MAPPING_BLOCK_OFFSET = 2


@triton.jit(do_not_specialize=["tokens", "width"])
def _write_dsa_cache(
    cache,
    updates,
    slots,
    tokens,
    width,
    pages: tl.constexpr,
    page_size: tl.constexpr,
    page_stride: tl.constexpr,
    row_stride: tl.constexpr,
    update_stride: tl.constexpr,
    slot_stride: tl.constexpr,
    slot_column_stride: tl.constexpr,
    paired: tl.constexpr,
    columns: tl.constexpr,
):
    columns_idx = tl.arange(0, columns)
    for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
        first = tl.load(slots + token * slot_stride).to(tl.int64)
        if paired:
            block = first
            offset = tl.load(slots + token * slot_stride + slot_column_stride).to(tl.int64)
        else:
            block = first // page_size
            offset = first % page_size
        if (first >= 0) & (block < pages) & (offset >= 0) & (offset < page_size):
            value = tl.load(updates + token * update_stride + columns_idx, columns_idx < width, other=0)
            address = block * page_stride + offset * row_stride + columns_idx
            tl.store(cache + address, value, columns_idx < width)


def write_dsa_cache(cache: torch.Tensor, updates: torch.Tensor, slots: torch.Tensor) -> None:
    """Write valid DSA slots while preserving packed physical-page strides."""
    if cache.ndim != 4 or cache.shape[2] != 1 or cache.stride(-1) != 1:
        raise ValueError("Cache must be [pages, page_size, 1, width] with contiguous rows")
    if updates.ndim not in (2, 3) or (updates.ndim == 3 and updates.shape[1] != 1):
        raise ValueError("Updates must be [tokens, width] or [tokens, 1, width]")
    if updates.shape[-1] != cache.shape[-1] or updates.stride(-1) != 1 or updates.dtype != cache.dtype:
        raise ValueError("Update rows must match the cache width and dtype")
    if slots.ndim not in (1, 2) or (slots.ndim == 2 and slots.shape[1] != 2):
        raise ValueError("Slots must be flat or [tokens, 2] block/offset pairs")
    if slots.shape[0] != updates.shape[0] or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Slots must have one int32/int64 entry per update row")
    if not (cache.device == updates.device == slots.device):
        raise ValueError("Cache, updates and slots must be on the same device")
    tokens = updates.shape[0]
    if tokens == 0:
        return
    _write_dsa_cache[(min(get_vectorcore_num(), tokens),)](
        cache,
        updates,
        slots,
        tokens,
        cache.shape[-1],
        cache.shape[0],
        cache.shape[1],
        cache.stride(0),
        cache.stride(1),
        updates.stride(0),
        slots.stride(0),
        slots.stride(1) if slots.ndim == 2 else 0,
        slots.ndim == 2,
        triton.next_power_of_2(cache.shape[-1]),
        multibuffer=False,
    )


@dataclass(frozen=True)
class DsaAttnKvPlan:
    """The attention-KV plan only; indexer KV remains independently quantized."""

    uses_sparse_flash_mla: bool
    uses_kv_compress_epilog: bool
    layout_kv: str
    compressor_slot_mapping_format: int
    requires_block_offset_slots: bool
    sparse_attn_op: Callable[..., Any]
    sparse_attn_metadata_op: Callable[..., Any]
    sparse_attn_base_kwargs: dict[str, Any]
    sparse_attn_metadata_kwargs: dict[str, Any]
    include_metadata_device: bool
    applies_sparse_attn_runtime_kwargs: bool

    def get_dsa_sparse_attn_metadata_op(self):
        return self.sparse_attn_metadata_op

    def get_dsa_sparse_attn_metadata_kwargs(self, device) -> dict[str, Any]:
        kwargs = dict(self.sparse_attn_metadata_kwargs)
        if self.include_metadata_device:
            kwargs["device"] = str(device)
        return kwargs

    def get_dsa_sparse_attn_op(self):
        return self.sparse_attn_op

    def get_dsa_sparse_attn_base_kwargs(self) -> dict[str, Any]:
        return dict(self.sparse_attn_base_kwargs)

    def add_dsa_sparse_attn_extra_kwargs(self, extra_kwargs: dict[str, Any], **kwargs_to_add) -> None:
        if self.applies_sparse_attn_runtime_kwargs:
            extra_kwargs.update(kwargs_to_add)

    def get_dsa_compressor_slot_mapping_format(self) -> int:
        return self.compressor_slot_mapping_format

    def format_dsa_slot_mapping(self, slot_mapping: torch.Tensor, block_size: int | torch.Tensor) -> torch.Tensor:
        if not self.requires_block_offset_slots:
            return slot_mapping
        valid = slot_mapping >= 0
        invalid = torch.full_like(slot_mapping, -1)
        block_idx = torch.where(valid, torch.div(slot_mapping, block_size, rounding_mode="floor"), invalid)
        offset = torch.where(valid, slot_mapping % block_size, invalid)
        return torch.stack([block_idx, offset], dim=-1).to(torch.int32)

    def dsa_kv_compress_scatter(self, cache: torch.Tensor, x: torch.Tensor | None, slot_mapping: torch.Tensor) -> None:
        if x is None:
            return
        if self.uses_sparse_flash_mla:
            if slot_mapping.ndim != 1:
                raise ValueError(f"BF16 DSA slot_mapping must be [num_tokens], got {tuple(slot_mapping.shape)}.")
            # Flatten the paged cache and keep a static [T, 1] index tensor so
            # ACLGraph capture matches the A5 FP8 / SFA one-dimensional slot
            # convention. Do not clamp PAD_SLOT_ID (-1) to 0: that overwrites
            # a live physical slot. The scatter kernel skips negative indices.
            flat_cache = cache.flatten(end_dim=1)
            indices = slot_mapping.view(-1, 1)
            updates = x.reshape((slot_mapping.shape[0],) + tuple(flat_cache.shape[1:]))
            torch_npu.npu_scatter_nd_update_(flat_cache, indices, updates)
            return
        if not self.uses_kv_compress_epilog:
            torch.ops._C_ascend.npu_scatter_nd_update_sk(cache, slot_mapping, x)
            return
        # cann_ops_transformer.kv_compress_epilog writes the PA_BBND
        # quantMode=1 (608 B/token) layout directly:
        #   [rope(64 bf16=128B) | nope(448 fp8) | scale(7 bf16=14B) | pad(18B)]
        # The op only accepts UINT8 caches, so reinterpret the FP8 cache view
        # (same 8-bit storage; the in-place update lands in the original
        # tensor). quant_mode="fp8_bf16" (int 0): group(64) FP8(e4m3) with
        # bf16 scale, rope kept bf16.
        _get_kv_compress_epilog()(
            cache=cache.view(torch.uint8),
            x=x.view(-1, x.shape[-1]),
            slot_mapping=slot_mapping,
            quant_group_size=64,
            quant_mode="fp8_bf16",
            round_scale=True,
            x_scale=1.0,
        )


def get_dsa_attn_kv_plan(vllm_config, compress_ratio: int = 1) -> DsaAttnKvPlan:
    """Select a cache plan by hardware, dtype and the layer compression ratio."""
    if is_turboquant(vllm_config) and compress_ratio == 4:
        return DsaAttnKvPlan(
            uses_sparse_flash_mla=False,
            uses_kv_compress_epilog=False,
            layout_kv="PA_BBND",
            compressor_slot_mapping_format=DSA_COMPRESSOR_SLOT_MAPPING_BLOCK_OFFSET,
            requires_block_offset_slots=True,
            sparse_attn_op=mixed_quant_sparse_flash_mla_turboquant,
            sparse_attn_metadata_op=mixed_quant_sparse_flash_mla_metadata_turboquant,
            sparse_attn_base_kwargs={},
            sparse_attn_metadata_kwargs={},
            include_metadata_device=False,
            applies_sparse_attn_runtime_kwargs=True,
        )
    if not _supports_dsv4_compressed_cache():
        return DsaAttnKvPlan(
            uses_sparse_flash_mla=False,
            uses_kv_compress_epilog=False,
            layout_kv="PA_ND",
            compressor_slot_mapping_format=DSA_COMPRESSOR_SLOT_MAPPING_BLOCK_OFFSET,
            requires_block_offset_slots=True,
            sparse_attn_op=torch.ops._C_ascend.npu_sparse_attn_sharedkv,
            sparse_attn_metadata_op=torch.ops._C_ascend.npu_sparse_attn_sharedkv_metadata,
            sparse_attn_base_kwargs={},
            sparse_attn_metadata_kwargs={},
            include_metadata_device=True,
            applies_sparse_attn_runtime_kwargs=True,
        )

    use_bf16 = is_a5_bf16_kv_enabled(vllm_config)
    if use_bf16:
        return DsaAttnKvPlan(
            uses_sparse_flash_mla=True,
            uses_kv_compress_epilog=False,
            layout_kv="PA_BBND",
            compressor_slot_mapping_format=DSA_COMPRESSOR_SLOT_MAPPING_FLAT,
            requires_block_offset_slots=False,
            sparse_attn_op=sparse_flash_mla,
            sparse_attn_metadata_op=sparse_flash_mla_metadata,
            sparse_attn_base_kwargs={},
            sparse_attn_metadata_kwargs={},
            include_metadata_device=True,
            applies_sparse_attn_runtime_kwargs=True,
        )
    return DsaAttnKvPlan(
        uses_sparse_flash_mla=False,
        uses_kv_compress_epilog=True,
        layout_kv="PA_ND",
        compressor_slot_mapping_format=DSA_COMPRESSOR_SLOT_MAPPING_FLAT,
        requires_block_offset_slots=False,
        sparse_attn_op=mixed_quant_sparse_flash_mla_fp8,
        sparse_attn_metadata_op=mixed_quant_sparse_flash_mla_metadata_fp8,
        sparse_attn_base_kwargs={},
        sparse_attn_metadata_kwargs={},
        include_metadata_device=False,
        applies_sparse_attn_runtime_kwargs=False,
    )
