# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2025 The MiniMax AI team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only MiniMaxM3 model."""

from collections.abc import Iterable, MutableSequence, Sequence
from copy import copy
from itertools import islice
from typing import Any

import torch
import torch_npu
from torch import nn
from transformers import PretrainedConfig
from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fusion.quant_activation import as_quantized_activation
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kMxfp8Dynamic
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.model_executor.offloader.base import NoopOffloader, get_offloader
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    get_kv_quant_mode,
)

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
)
from vllm_ascend.core.kv_cache_interface import AscendMiniMaxM3Int8CacheSpec
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
)
from vllm_ascend.models.common.ops.fused_norm_quant import (
    is_fused_add_norm_quant_enabled,
    maybe_fused_add_norm_quant,
    maybe_fused_rms_norm_quant,
)
from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.minimax_m3.fp8_wire_cache import (
    WIRE_MODULE,
    fp8_bnbd_views,
    wire_capacity,
)
from vllm_ascend.models.minimax_m3.msa_m3 import (
    AscendMiniMaxM3Indexer,
    AscendMiniMaxM3IndexerLinear,
    AscendMiniMaxM3IndexerMetadata,
    AscendMiniMaxM3QKVParallelLinearWithIndexer,
    AscendMiniMaxM3SparseBackend,
    AscendMiniMaxM3SparseImpl,
    AscendMiniMaxM3SparseMetadata,
    AscendMiniMaxM3SparsePrefillMetadata,
    MainKVCacheFormat,
    _get_minimax_m3_dense_backend,
    _register_m3_sparse_packed_modules,
    _use_fused_qkv_indexer,
    _validate_indexer_cp_config,
    get_indexer_cp_size,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_mxfp4 import (
    insert_mxfp4_index_cache,
    pack_mxfp4_query_and_insert_cache,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _index_key_scale, _quantize_index_int8
from vllm_ascend.ops.agmm import (
    all_gather_matmul,
    all_gather_matmul_v3,
    init_agmm_v3_context,
    is_agmm_supported,
    is_agmm_v3_supported,
)
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.mmrs import SequenceParallelMMReduceScatterOp
from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import (
    COMPACT_A8C4_PHYSICAL_HEAD_SIZE,
    cached_compact_a8c4_cache_views,
    compact_cache_scatter,
)
from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    AscendDeviceType,
    get_ascend_device_type,
    is_rl_weight_update_enabled,
    maybe_trans_nz,
)
from vllm_ascend.worker.v2.pp_transport import (
    make_empty_intermediate_tensors as make_pp_empty_intermediate_tensors,
)

_FP8_E4M3_MAX = 448.0
_MAX_FUSED_QKNORM_ROPE_CACHE_INSERT_TOKENS = 262144
# Minimum prefill rows for O-projection MM + ReduceScatter fusion.
_MMRS_MIN_TOKENS = 256
_MMRS_MAX_TOKENS = None
_A3_AGMM_MAX_TOKENS = 32768
_BF16_AGMM_MIN_LOCAL_TOKENS = 1024
# Padded rows per rank before AllGather. A3 TP4 NZ prefill measurements
# showed 4.16% lower projection latency at 512 rows and 22.16% at 1024.
_AGMM_MIN_LOCAL_TOKENS = 512
# A5 TP4 MXFP8 projection benchmarks informed this cutoff. End-to-end
# serving tests confirmed V3 dispatch at 512 local rows (2048 tokens).
_AGMM_V3_MIN_LOCAL_TOKENS = 512
# Bypassing the compiled backbone costs more than the saved copies on
# short prefills. This threshold does not apply to already eager forwards.
_FDO_EAGER_PREFILL_MIN_TOKENS = 4096

# Validated FP8 fallback policy for the 60-layer MiniMax-M3.1 target model.
# Global layer IDs keep the policy independent of PP partitions and draft layers.
_GBSA_FP8_DECODE_NUM_LAYERS = 60
_GBSA_FP8_DECODE_LAYER_IDS = (0, 1, 2, 3, 56, 57, 58, 59)


def _is_eager_forward() -> bool:
    # FULL_DECODE_ONLY can run prefill eagerly while replaying decode graphs.
    return (
        not torch.compiler.is_compiling()
        and is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not torch.npu.is_current_stream_capturing()
    )


def _full_prefill(metadata: object, num_tokens: int) -> AscendMiniMaxM3SparsePrefillMetadata | None:
    """Return the prefill only when it covers every row, with no decode or padding."""
    if (
        isinstance(metadata, AscendMiniMaxM3SparseMetadata)
        and metadata.num_prefills > 0
        and metadata.num_prefill_tokens == metadata.num_actual_tokens == num_tokens
    ):
        return metadata.prefill
    return None


def _resolve_layer_kv_cache_dtype(
    cache_config: CacheConfig | None,
    prefix: str,
) -> str:
    """Resolve the per-layer KV dtype using vLLM's skip-layer semantics."""
    if cache_config is None:
        return "auto"

    kv_cache_dtype = cache_config.cache_dtype
    skip_layers = getattr(cache_config, "kv_cache_dtype_skip_layers", None)
    if skip_layers and str(extract_layer_index(prefix)) in skip_layers:
        kv_cache_dtype = "auto"
    return kv_cache_dtype


def _resolve_layer_kv_cache_dtypes(
    cache_config: CacheConfig | None,
    prefix: str,
    model_config: ModelConfig,
) -> tuple[str, torch.dtype]:
    """Resolve MiniMax-M3's semantic and physical per-layer KV dtypes."""
    kv_cache_dtype = _resolve_layer_kv_cache_dtype(cache_config, prefix)
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        # vLLM represents generic FP8 KV storage as uint8. MiniMax-M3's
        # fixed-scale sparse-attention and indexer paths consume native E4M3
        # tensors, so preserve that physical dtype at the cache-spec boundary.
        kv_cache_torch_dtype = torch.float8_e4m3fn
    else:
        kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(kv_cache_dtype, model_config)
    return kv_cache_dtype, kv_cache_torch_dtype


def _resolve_main_kv_cache_format(
    vllm_config: VllmConfig, prefix: str, head_dim: int, cache_dtype: torch.dtype, block_size: int
) -> MainKVCacheFormat:
    """Resolve the main KV format for both prefill and decode of this layer."""
    parallel = vllm_config.parallel_config
    if (
        get_ascend_device_type() == AscendDeviceType.A5
        and not is_draft_config_context()
        and head_dim == 128
        and cache_dtype == torch.float8_e4m3fn
        and block_size == 128
        and vllm_config.model_config.dtype == torch.bfloat16
        and vllm_config.model_config.hf_text_config.num_hidden_layers == _GBSA_FP8_DECODE_NUM_LAYERS
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and _supports_compact_a8c4_transfer(vllm_config)
    ):
        if extract_layer_index(prefix) not in _GBSA_FP8_DECODE_LAYER_IDS:
            return "a8c4"
        transfer = vllm_config.kv_transfer_config
        if getattr(transfer, "kv_connector_module_path", None) == WIRE_MODULE and transfer.kv_role == "kv_consumer":
            return "fp8_bnbd"
        return "fp8_fallback"
    return "native"


def _supports_compact_a8c4_transfer(vllm_config: VllmConfig) -> bool:
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return True
    connector = getattr(transfer, "kv_connector", None)
    module = getattr(transfer, "kv_connector_module_path", None)
    if module:
        return connector == "MooncakeConnectorV2" and module == WIRE_MODULE
    if connector != "MultiConnector":
        return connector == "MooncakeConnectorV2"

    # Only the producer's pull child may substitute the model-owned transfer view.
    extra = getattr(transfer, "kv_connector_extra_config", None)
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if not isinstance(children, (list, tuple)):
        return False
    has_v2 = False
    for child in children:
        if not isinstance(child, dict):
            return False
        name = child.get("kv_connector")
        module = child.get("kv_connector_module_path")
        if module and (name != "MooncakeConnectorV2" or module != WIRE_MODULE):
            return False
        if name == "MooncakeConnectorV2":
            has_v2 = True
        elif name == "AscendStoreConnector":
            # C4 scales follow the packed data within each page. Layerwise
            # copies whole pages, but a partial bulk copy can omit scales.
            pool = child.get("kv_connector_extra_config", {})
            if not isinstance(pool, dict) or not (
                pool.get("use_layerwise") or pool.get("discard_partial_chunks", True)
            ):
                return False
        else:
            return False
    return has_v2


def _cast_for_cache(tensor: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    """Cast fixed-scale MiniMax-M3 KV values to the physical cache dtype."""
    if tensor.dtype == cache.dtype:
        return tensor
    if cache.dtype == torch.float8_e4m3fn:
        tensor = tensor.clamp(min=-_FP8_E4M3_MAX, max=_FP8_E4M3_MAX)
    return tensor.to(cache.dtype)


def _scatter_index_cache(
    cache: torch.Tensor,
    updates: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write MiniMax-M3 index keys into the paged cache."""
    slots = slot_mapping.reshape(-1)
    if slots.numel() == 0:
        return

    updates = updates.reshape(slots.shape[0], cache.shape[-1])
    if updates.dtype != cache.dtype:
        updates = updates.to(cache.dtype)

    if get_ascend_device_type() == AscendDeviceType.A5:
        if cache.ndim != 3:
            raise ValueError(f"Unexpected MiniMax-M3 index cache ndim on A5: {cache.ndim}")
        key = updates.reshape(slots.shape[0], 1, cache.shape[-1]).contiguous()
        key_cache = cache.unsqueeze(2)
        torch_npu.npu_scatter_pa_cache(
            key,
            slots.contiguous(),
            key_cache=key_cache,
        )
        return

    flat_cache = cache.view(-1, cache.shape[-1])
    torch.ops._C_ascend.npu_scatter_nd_update_sk(
        flat_cache,
        slots.view(-1, 1),
        updates,
    )


class MiniMaxM3SparseAttention(nn.Module, AttentionLayerBase):
    """Block-sparse attention with lightning indexer on Ascend."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rotary_dim: int,
        rope_parameters: dict[str, Any] | None = None,
        attn_window_size: int | None = None,
        max_position_embeddings: int = 8192,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        sparse_cfg: dict[str, Any] | None = None,
        disable_index_value: bool = False,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        assert sparse_cfg is not None
        self.hidden_size = hidden_size
        self.disable_index_value = disable_index_value

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or (hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings

        self.total_idx_heads = sparse_cfg["sparse_num_index_heads"]
        self.idx_head_dim = sparse_cfg["sparse_index_dim"]
        assert self.total_idx_heads == self.total_num_kv_heads, (
            "MiniMax M3 sparse attention requires sparse_num_index_heads == num_key_value_heads"
        )
        vllm_config = get_current_vllm_config()
        self._tile_qk = get_ascend_device_type() == AscendDeviceType.A3
        replicate_index_query = get_indexer_cp_size(vllm_config) > 1
        self.num_idx_heads = self.total_idx_heads if replicate_index_query else self.num_kv_heads
        self.index_q_size = self.num_idx_heads * self.idx_head_dim
        self._use_fused_qkv_indexer = _use_fused_qkv_indexer(quant_config, prefix)
        _register_m3_sparse_packed_modules(quant_config, self._use_fused_qkv_indexer)

        if self._use_fused_qkv_indexer:
            self.qkv_proj = AscendMiniMaxM3QKVParallelLinearWithIndexer(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                self.total_idx_heads,
                self.idx_head_dim,
                bias=qkv_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
                replicate_index_query=replicate_index_query,
            )
            self.indexer_proj = None
        else:
            self.qkv_proj = QKVParallelLinear(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=qkv_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.indexer_proj = AscendMiniMaxM3IndexerLinear(
                hidden_size,
                self.total_idx_heads,
                self.idx_head_dim,
                bias=qkv_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer_proj",
                replicate_index_query=replicate_index_query,
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        if rope_parameters is not None and "partial_rotary_factor" not in rope_parameters:
            rope_parameters["partial_rotary_factor"] = rotary_dim / self.head_dim
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
        )

        self.index_q_norm = GemmaRMSNorm(self.idx_head_dim, eps=rms_norm_eps)
        self.index_k_norm = GemmaRMSNorm(self.idx_head_dim, eps=rms_norm_eps)

        self.q_norm = GemmaRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=rms_norm_eps)

        self.layer_name = f"{prefix}.attn"
        self.kv_cache_dtype, self.kv_cache_torch_dtype = _resolve_layer_kv_cache_dtypes(
            cache_config,
            prefix,
            vllm_config.model_config,
        )
        self.main_kv_cache_format = _resolve_main_kv_cache_format(
            vllm_config, prefix, self.head_dim, self.kv_cache_torch_dtype, sparse_cfg["sparse_block_size"]
        )
        capacity = 0 if self.main_kv_cache_format == "native" else wire_capacity(vllm_config.kv_transfer_config)
        self._wire_prefill = capacity > 0
        if self.main_kv_cache_format == "a8c4":
            if capacity:
                from vllm_ascend.models.minimax_m3.fp8_wire import wire_shape

                if self.num_kv_heads != 1 or not vllm_config.model_config.enforce_eager:
                    raise ValueError("MiniMax FP8 wire requires eager P and one local KV head")
                # Charge the bounded wire pool to the model's pre-profile footprint.
                # Keep native K/V for all model ops, never expose C4 to P attention.
                self.c4_wire = torch.empty(wire_shape(capacity), dtype=torch.uint8, device=self.q_norm.weight.device)
                self.main_kv_cache_format = "native"
        self.attn_backend = AscendMiniMaxM3SparseBackend
        self.impl = AscendMiniMaxM3SparseImpl(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            kv_cache_dtype=self.kv_cache_dtype,
            topk_blocks=sparse_cfg["sparse_topk_blocks"],
            sparse_block_size=sparse_cfg["sparse_block_size"],
            main_kv_cache_format=self.main_kv_cache_format,
        )
        self.topk_blocks = sparse_cfg["sparse_topk_blocks"]
        self.sparse_block_size = sparse_cfg["sparse_block_size"]
        self.indexer = AscendMiniMaxM3Indexer(
            num_kv_heads=self.num_kv_heads,
            scale=self.scaling,
            topk_blocks=self.topk_blocks,
            sparse_block_size=self.sparse_block_size,
            num_index_heads=self.num_idx_heads,
            index_head_dim=self.idx_head_dim,
            prefix=self.layer_name,
            init_blocks=sparse_cfg.get("sparse_init_block", 0),
            local_blocks=sparse_cfg.get("sparse_local_block", 0),
            cache_config=cache_config,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_cache_torch_dtype=self.kv_cache_torch_dtype,
        )

        compilation_config = vllm_config.compilation_config
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        compilation_config.static_forward_context[self.layer_name] = self
        self.kv_cache = torch.tensor([])

        if self.kv_cache_torch_dtype == torch.int8:
            self.int8_v_scale = nn.Parameter(
                torch.empty(self.num_kv_heads, self.head_dim, dtype=torch.float32), requires_grad=False
            )
            self.int8_v_scale.weight_loader = self._load_int8_v_scale
            self.register_buffer("int8_p_scale", torch.full((1,), 127.0, dtype=torch.float32), persistent=False)

    @property
    def kv_cache(self):
        return self._kv_cache

    @kv_cache.setter
    def kv_cache(self, cache):
        # vLLM detaches caches by assigning an empty tensor or list. Drop
        # every view here even if the layer never runs another forward.
        self._compact_a8c4_planes = None
        self._compact_a8c4_views = None
        self._kv_cache = cache

    def _load_int8_v_scale(self, param: nn.Parameter, weight: torch.Tensor) -> None:
        # Match the V projection's replicated or sharded KV-head assignment.
        start = get_tensor_model_parallel_rank() // self.qkv_proj.num_kv_head_replicas * self.num_kv_heads
        scales = weight.reshape(self.total_num_kv_heads, self.head_dim)
        default_weight_loader(param, scales.narrow(0, start, self.num_kv_heads))

    def _quantize_kv_int8(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        k_scale_cache: torch.Tensor,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_int8, scale = torch_npu.npu_dynamic_quant(key.reshape(-1, self.head_dim).contiguous())
        # GBSA stores scales in [block, head, token] order.
        block_size = k_scale_cache.shape[2]
        page_stride = k_scale_cache.stride(0)
        head_offsets = torch.arange(self.num_kv_heads, device=slots.device) * block_size
        scale_slots = slots[:, None] + (slots[:, None] // block_size * (page_stride - block_size) + head_offsets)
        # Index a flat alias of the physical storage without writing the gaps between scale pages.
        scale_span = (k_scale_cache.shape[0] - 1) * page_stride + self.num_kv_heads * block_size
        torch.ops._C_ascend.npu_scatter_nd_update_sk(
            k_scale_cache.as_strided((scale_span, 1), (1, 1)),
            scale_slots.reshape(-1, 1),
            scale.reshape(-1, 1),
        )
        # Divide in FP32 (bf16/fp32 promotion): the operator restores with the
        # same unrounded FP32 table, so the division must see it unrounded —
        # a bf16 downcast would bias dequantized V once calibrated scales
        # dock, and the fused kernel divides in FP32 too.
        value_int8 = (value / self.int8_v_scale).round().clamp(-127, 127).to(torch.int8)
        return key_int8.view_as(key), value_int8

    def get_attn_backend(self) -> type[AscendMiniMaxM3SparseBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        spec = self.get_kv_cache_spec(vllm_config)
        if spec is None:
            return None
        return FullAttentionManager.layer_config(spec)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        block_size = vllm_config.cache_config.block_size
        indexer_cp = get_indexer_cp_size(vllm_config)
        if indexer_cp > 1 and vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            # Match Index K's logical span in the native unified cache.
            block_size *= indexer_cp
        spec_cls = AscendMiniMaxM3Int8CacheSpec if self.kv_cache_torch_dtype == torch.int8 else FullAttentionSpec
        physical_head_dim = self.head_dim
        if getattr(self, "main_kv_cache_format", "native") == "a8c4":
            physical_head_dim = COMPACT_A8C4_PHYSICAL_HEAD_SIZE
        return spec_cls(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=physical_head_dim,
            head_size_v=physical_head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
        )

    def _insert_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        index_key: torch.Tensor,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return
        main_meta = attn_metadata[self.layer_name]
        index_meta = attn_metadata[self.indexer.index_cache.prefix]
        assert isinstance(main_meta, AscendMiniMaxM3SparseMetadata)
        assert isinstance(index_meta, AscendMiniMaxM3IndexerMetadata)

        from vllm_ascend.device.device_op import DeviceOperator

        key_cache, value_cache = self.kv_cache[:2]
        num_tokens = main_meta.num_actual_tokens
        k_insert = key[:num_tokens].view(-1, self.num_kv_heads, self.head_dim)
        v_insert = value[:num_tokens].view(-1, self.num_kv_heads, self.head_dim)
        slots = main_meta.slot_mapping[:num_tokens]
        if self.main_kv_cache_format == "a8c4":
            views = cached_compact_a8c4_cache_views(self, self.kv_cache)
            compact_cache_scatter(k_insert, v_insert, self.kv_cache, slots, views=views)
        else:
            if key_cache.dtype == torch.int8:
                k_insert, v_insert = self._quantize_kv_int8(k_insert, v_insert, self.kv_cache[2], slots)
            else:
                k_insert = _cast_for_cache(k_insert, key_cache)
                v_insert = _cast_for_cache(v_insert, value_cache)
            use_bnsd = self.main_kv_cache_format == "fp8_bnbd"
            if use_bnsd:
                key_cache, value_cache = fp8_bnbd_views(self.kv_cache)
            elif key_cache.dtype == torch.int8:
                use_bnsd = key_cache.shape[1] == self.num_kv_heads
            DeviceOperator.reshape_and_cache(k_insert, v_insert, key_cache, value_cache, slots, use_bnsd=use_bnsd)

        idx_caches = self.indexer.index_cache.kv_cache
        if self.indexer.impl.use_mxfp4:
            insert_mxfp4_index_cache(idx_caches, index_key[:num_tokens], index_meta.slot_mapping[:num_tokens])
            return
        idx_cache = idx_caches[0] if isinstance(idx_caches, (tuple, list)) else idx_caches
        idx_key = index_key[:num_tokens]
        idx_slots = index_meta.slot_mapping[:num_tokens]
        if idx_cache.dtype == torch.int8:
            idx_key, idx_scale = _quantize_index_int8(idx_key.reshape(-1, idx_cache.shape[-1]))
            _scatter_index_cache(idx_caches[1], idx_scale.reshape(-1, 1), idx_slots)
        _scatter_index_cache(idx_cache, idx_key, idx_slots)

    def _sparse_prepare(
        self,
        positions: torch.Tensor,
        qkv: torch.Tensor,
        index_qk: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        main_qkv_size = self.q_size + 2 * self.kv_size
        if index_qk is None:
            main_qkv = qkv.narrow(-1, 0, main_qkv_size)
            index_q = qkv.narrow(-1, main_qkv_size, self.index_q_size)
            index_k = qkv.narrow(
                -1,
                main_qkv_size + self.index_q_size,
                self.idx_head_dim,
            )
        else:
            main_qkv = qkv
            index_q, index_k = index_qk.split(
                [self.index_q_size, self.idx_head_dim],
                dim=-1,
            )

        if (
            get_ascend_device_type() == AscendDeviceType.A5
            or main_qkv.device.type != "npu"
            or main_qkv.dtype != torch.bfloat16
            or positions.ndim != 1
            or not getattr(self.rotary_emb, "is_neox_style", True)
        ):
            q, k, v = main_qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            v = v.contiguous()
            q, k = self._qk_norm(q, k)
            q, k = self.rotary_emb(positions, q, k)
        else:
            q, k, v = torch.ops.vllm.qkv_rmsnorm_rope(
                input=main_qkv.contiguous(),
                q_weight=1.0 + self.q_norm.weight,
                k_weight=1.0 + self.k_norm.weight,
                q_hidden_size=self.q_size,
                kv_hidden_size=self.kv_size,
                head_dim=self.head_dim,
                eps=self.q_norm.variance_epsilon,
                q_bias=None,
                k_bias=None,
                cos_sin_cache=self.rotary_emb.cos_sin_cache,
                positions=positions,
            )

        index_q, index_k = self._index_qk_norm(index_q, index_k)
        if self.indexer.index_cache.dtype == torch.float8_e4m3fn:
            index_q, index_k = self.rotary_emb(
                positions,
                index_q,
                index_k,
                out_dtype=torch.float8_e4m3fn,
            )
        else:
            index_q, index_k = self.rotary_emb(positions, index_q, index_k)

        return q, k, v, index_q, index_k

    def _run_sparse_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        index_query: torch.Tensor,
        index_key: torch.Tensor,
        attn_output: torch.Tensor | None,
    ) -> torch.Tensor:
        """Insert KV, build sparse top-k indices, then run sparse attention."""
        wait_for_kv_layer_from_connector(self.layer_name)
        self._insert_kv(key, value, index_key)
        with attention_transfer_window():
            topk_idx = self.indexer(index_query)
            result = self.impl.forward(self, query, self.kv_cache, topk_idx, attn_output)
        maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))
        return result

    def _can_fuse_sparse_prepare(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> bool:
        # The generic kernel launches one program per token. A3 measurements keep it
        # ahead of the separate prepare/cache chain through 256K-token prefill;
        # retain the fallback beyond the validated range.
        return (
            HAS_TRITON
            and hidden_states.shape[0] <= _MAX_FUSED_QKNORM_ROPE_CACHE_INSERT_TOKENS
            and self.kv_cache_torch_dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.int8)
            and hidden_states.device.type == "npu"
            and hidden_states.dtype == torch.bfloat16
            and (
                not self.indexer.impl.use_mxfp4
                or all(
                    norm.weight.dtype == torch.bfloat16
                    for norm in (self.q_norm, self.k_norm, self.index_q_norm, self.index_k_norm)
                )
            )
            and positions.ndim == 1
            and self.head_dim == self.idx_head_dim == 128
            and getattr(self.rotary_emb, "is_neox_style", False)
            and 0 < self.rotary_emb.rotary_dim <= self.head_dim
            and self.rotary_emb.rotary_dim % 2 == 0
            and self.q_norm.variance_epsilon
            == self.k_norm.variance_epsilon
            == self.index_q_norm.variance_epsilon
            == self.index_k_norm.variance_epsilon
        )

    def _can_reuse_prefill_output(self, num_tokens: int) -> bool:
        metadata = get_forward_context().attn_metadata
        prefill = _full_prefill(metadata.get(self.layer_name), num_tokens) if isinstance(metadata, dict) else None
        # Only A8C4 consumes the compact tables. The builder creates a batch
        # table for a single Union call, or per-split tables for chunked calls.
        return prefill is not None and (
            self.main_kv_cache_format != "a8c4"
            or (self.impl.use_union_attention and prefill.compact_block_table is not None)
        )

    def _run_fused_sparse_attention(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        attn_output: torch.Tensor | None,
        index_qk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Lazy-load Triton only for the supported NPU path.
        from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import (
            minimax_qknorm_rope_cache,
        )

        metadata = get_forward_context().attn_metadata
        main_meta = metadata[self.layer_name]
        index_meta = metadata[self.indexer.index_cache.prefix]
        key_cache, value_cache = self.kv_cache[:2]
        extras = None
        if self.main_kv_cache_format == "a8c4":
            (pk, sk), (pv, sv) = cached_compact_a8c4_cache_views(self, self.kv_cache)
            extras = (pk, pv, sk, sv)
        elif self.main_kv_cache_format == "fp8_bnbd":
            # The fused kernel addresses token and head strides independently.
            k, v = fp8_bnbd_views(self.kv_cache)
            key_cache, value_cache = k.transpose(1, 2), v.transpose(1, 2)
        elif key_cache.dtype == torch.int8 and key_cache.shape[1] == self.num_kv_heads:
            # The writer takes token-major views and uses their strides to write BNBD directly.
            key_cache, value_cache = key_cache.transpose(1, 2), value_cache.transpose(1, 2)
        index_pair = self.indexer.index_cache.kv_cache
        index_cache = index_pair[0] if isinstance(index_pair, (tuple, list)) else index_pair
        # INT8 C8 caches: quantize K/V/index K in-kernel and write the FP32
        # ledgers in the same launch, replacing the separate dynamic-quant +
        # scatter chain of _insert_kv.
        kv_int8 = key_cache.dtype == torch.int8
        index_int8 = index_cache.dtype == torch.int8
        index_key = None
        index_query_out = None
        index_qk_out = None
        mxfp4_scales = None
        if (
            self.indexer.impl.use_mxfp4
            and (
                (
                    self._wire_prefill
                    and main_meta.num_prefills > 0
                    and getattr(self.impl, "use_union_attention", False)
                    and qkv.shape[0] >= 4096
                    and qkv.shape[0] == main_meta.num_actual_tokens == index_meta.num_actual_tokens
                    and self.num_idx_heads == 1
                )
                or (
                    main_meta.num_prefills == 0
                    and self.num_idx_heads == 4
                    and torch.float8_e4m3fn == key_cache.dtype
                    and main_meta.num_actual_tokens == index_meta.num_actual_tokens
                )
            )
            and self.num_kv_heads == 1
            and self.rotary_emb.rotary_dim == 64
            and index_cache.dtype == torch.uint8
            and index_cache.shape[1:] == (128, 64)
            and index_pair[1].shape == (*index_cache.shape[:2], 2, 2)
            and index_cache.is_contiguous()
            and index_pair[1].is_contiguous()
        ):
            query_scales = torch.empty((qkv.shape[0], self.num_idx_heads, 4), dtype=torch.uint8, device=qkv.device)
            mxfp4_scales = (query_scales, index_pair[1].view(torch.uint8))
            fused_index_cache = index_cache
        elif self.indexer.impl.use_mxfp4:
            # Preserve fused norm/RoPE/main KV insertion. Only the index key
            # is materialized for the validated FP4 quantization adapter.
            query_rows = qkv.shape[0] * self.num_idx_heads
            index_qk_out = qkv.new_empty((qkv.shape[0] * (self.num_idx_heads + 1), self.idx_head_dim))
            index_query_out = index_qk_out[:query_rows].view(qkv.shape[0], self.num_idx_heads * self.idx_head_dim)
            index_key = index_qk_out[query_rows:]
            fused_index_cache = None
        else:
            fused_index_cache = index_cache
        wait_for_kv_layer_from_connector(self.layer_name)
        query, index_query = minimax_qknorm_rope_cache(
            qkv,
            self.rotary_emb.cos_sin_cache,
            positions,
            self.q_norm.weight,
            self.k_norm.weight,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            key_cache,
            value_cache,
            fused_index_cache,
            main_meta.slot_mapping,
            index_meta.slot_mapping,
            main_meta.num_actual_tokens,
            self.num_heads,
            self.num_kv_heads,
            self.num_idx_heads,
            self.q_norm.variance_epsilon,
            a8c4_cache=extras,
            compact_a8c4=self.main_kv_cache_format == "a8c4",
            has_prefill=main_meta.num_prefills > 0,
            tile_prefill=self._tile_qk and main_meta.num_prefills > 0 and main_meta.num_decodes == 0,
            tile_decode=self._tile_qk and main_meta.num_prefills == 0 and main_meta.num_decodes > 0,
            index_packed=index_qk,
            # Union prefill and decode consume FP8 Q on all FP8-backed layers.
            query_fp8=key_cache.dtype == torch.float8_e4m3fn
            and (main_meta.num_prefills == 0 or getattr(self.impl, "use_union_attention", False)),
            # _index_key_scale raises a clear error on a bare int8 tensor
            # (which has no scale companion) instead of failing the kernel
            # wrapper's paired-mode assertion downstream.
            index_scale=_index_key_scale(index_pair) if index_int8 else None,
            # the packed scale lane view from get_packed_cache_layout keeps a
            # trailing singleton dim; the kernel asserts a strict 3D scale
            k_scale=self.kv_cache[2].squeeze(-1) if kv_int8 else None,
            v_scale=self.int8_v_scale if kv_int8 else None,
            index_key_out=index_key,
            index_query_out=index_query_out,
            mxfp4_scales=mxfp4_scales,
        )
        # Window entry can record the last local layer's store event. Enqueue
        # the index key and scale writes before that event covers this layer.
        packed_query = None
        if index_qk_out is not None:
            packed_query = pack_mxfp4_query_and_insert_cache(
                index_pair,
                index_qk_out,
                self.num_idx_heads,
                index_meta.slot_mapping[: index_meta.num_actual_tokens],
            )
        elif mxfp4_scales is not None:
            packed = index_query.view(-1, self.num_idx_heads, 64)
            scales = mxfp4_scales[0]
            if main_meta.num_prefills == 0:
                actual = index_meta.num_actual_tokens
                packed, scales = packed[:actual], scales[:actual]
            packed_query = packed, scales
        with attention_transfer_window():
            topk_idx = self.indexer(index_query) if packed_query is None else self.indexer(index_query, packed_query)
            result = self.impl.forward(self, query, self.kv_cache, topk_idx, attn_output)
        maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))
        return result

    def agmm_with_residual(
        self, x: torch.Tensor, residual: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm, proj = self.agmm_modules
        full_num_tokens = positions.shape[0]
        v3_max_rows = getattr(self, "agmm_v3_max_rows", None)
        if v3_max_rows is not None and _AGMM_V3_MIN_LOCAL_TOKENS <= x.shape[0] <= v3_max_rows:
            normalized, residual = maybe_fused_add_norm_quant(x, residual, norm, proj)
            activation = as_quantized_activation(normalized, kMxfp8Dynamic)
            if activation is not None:
                qkv = all_gather_matmul_v3(activation.data, proj.agmm_v3_weight, activation.scale, proj.agmm_v3_scale)
                return qkv[:full_num_tokens], residual
        elif (
            v3_max_rows is None
            and x.shape[0] >= _AGMM_MIN_LOCAL_TOKENS
            and x.dtype == residual.dtype == norm.weight.dtype == torch.bfloat16
        ):
            normalized, residual = maybe_fused_add_norm_quant(x, residual, norm, proj)
            activation = as_quantized_activation(normalized, kInt8DynamicTokenSym)
            if activation is not None:
                qkv = all_gather_matmul(activation.data, proj.weight, activation.scale, proj.weight_scale_fp32)
                return qkv[:full_num_tokens], residual
            # Large speculative decode batches can also reach the BF16 row threshold.
            metadata = get_forward_context().attn_metadata if is_forward_context_available() else None
            batch = metadata.get(self.layer_name) if isinstance(metadata, dict) else None
            if (
                batch is not None
                and batch.num_prefills > 0
                and batch.num_decodes == 0
                and x.shape[0] >= _BF16_AGMM_MIN_LOCAL_TOKENS
                and full_num_tokens == x.shape[0] * proj.tp_size <= _A3_AGMM_MAX_TOKENS
                and proj.weight.dtype == torch.bfloat16
                and torch_npu.get_npu_format(proj.weight) == ACL_FORMAT_FRACTAL_ND
            ):
                group = get_tp_group()
                backend = group.device_group._get_backend(torch.device("npu"))
                hcom = backend.get_hccl_comm_name(group.rank_in_group)
                qkv, _ = torch_npu.npu_all_gather_base_mm(
                    normalized, proj.weight.t(), hcom, group.world_size, gather_output=True, comm_mode="aiv"
                )
                return qkv, residual
        else:
            normalized, residual = norm(x, residual)

        # The shared helper may have already normalized the shard without quantizing it.
        qkv, _ = proj(sp_all_gather(normalized)[:full_num_tokens])
        return qkv, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        precomputed_qkv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # A precomputed projection already has the global, unpadded token rows.
        if precomputed_qkv is None:
            qkv, _ = self.qkv_proj(hidden_states)
            attention_input = hidden_states
        else:
            qkv = attention_input = precomputed_qkv
        index_qk = self.indexer_proj(hidden_states)[0] if self.indexer_proj is not None else None
        reuse_output = _is_eager_forward() and self._can_reuse_prefill_output(attention_input.shape[0])
        if self._can_fuse_sparse_prepare(positions, attention_input):
            if reuse_output:
                attn_out = self._run_fused_sparse_attention(qkv, positions, None, index_qk)
            else:
                attn_out = attention_input.new_empty((attention_input.shape[0], self.q_size))
                torch.ops.vllm.minimax_m3_fused_sparse_forward(qkv, positions, attn_out, self.layer_name, index_qk)
        else:
            q, k, v, index_q, index_k = self._sparse_prepare(positions, qkv, index_qk)
            # Fused preparation already requires BF16. Here the original
            # destination follows q and may require a cast from the GBSA result.
            if reuse_output and q.dtype == torch.bfloat16:
                attn_out = self._run_sparse_attention(q, k, v, index_q, index_k, None)
            else:
                attn_out = torch.empty_like(q)
                torch.ops.vllm.minimax_m3_sparse_forward(q, k, v, index_q, index_k, attn_out, self.layer_name)
        projected, _ = self.o_proj(attn_out)
        return projected

    def _qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_shape = q.shape
        k_shape = k.shape
        q = q.reshape(-1, self.head_dim).contiguous()
        k = k.reshape(-1, self.head_dim).contiguous()
        q = self.q_norm(q).reshape(q_shape)
        k = self.k_norm(k).reshape(k_shape)
        return q, k

    def _index_qk_norm(self, idx_q: torch.Tensor, idx_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx_q_shape = idx_q.shape
        idx_k_shape = idx_k.shape
        idx_q = idx_q.reshape(-1, self.idx_head_dim)
        idx_k = idx_k.reshape(-1, self.idx_head_dim)
        idx_q = self.index_q_norm(idx_q).reshape(idx_q_shape)
        idx_k = self.index_k_norm(idx_k).reshape(idx_k_shape)
        return idx_q, idx_k


def _sparse_attention_layer_ids(config: PretrainedConfig) -> set[int]:
    cfg = getattr(config, "sparse_attention_config", None)
    if not cfg:
        return {
            i
            for i, layer_type in enumerate(getattr(config, "layer_types", None) or ())
            if layer_type == "minimax_m3_sparse"
        }
    freq = cfg.get("sparse_attention_freq")
    if freq is None:
        return set()
    return {i for i, f in enumerate(freq) if f != 0}


def _get_text_config(vllm_config: VllmConfig) -> PretrainedConfig:
    return vllm_config.model_config.hf_text_config


def _get_max_position_embeddings(config: PretrainedConfig) -> int:
    max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
    max_model_len = getattr(config, "max_model_len", None)
    if isinstance(max_model_len, int):
        max_position_embeddings = max(max_position_embeddings, max_model_len)
    return max_position_embeddings


def _get_rope_parameters(config: PretrainedConfig) -> dict[str, Any] | None:
    rope_parameters = getattr(config, "rope_parameters", None)
    if rope_parameters is not None:
        rope_parameters = dict(rope_parameters)
    else:
        rope_parameters = {
            "rope_theta": getattr(config, "rope_theta", 10000),
            "partial_rotary_factor": getattr(config, "partial_rotary_factor", 1.0),
        }
    return rope_parameters


def _is_w8a8_mxfp8_linear(layer: nn.Module) -> bool:
    quant_method = getattr(layer, "quant_method", None)
    quant_scheme = getattr(quant_method, "quant_method", quant_method)
    return quant_scheme is not None and quant_scheme.__class__.__name__ == "AscendW8A8MXFP8DynamicLinearMethod"


class MiniMaxM3SwiGLUOAI(nn.Module):
    """MiniMax-M3 SwiGLU-OAI activation for packed gate/up outputs."""

    def __init__(
        self,
        alpha: float,
        beta: float,
        limit: float,
        use_mx_quant: bool = False,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.limit = float(limit)
        self.use_mx_quant = use_mx_quant

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.use_mx_quant:
            quantized_x, scale = torch_npu.npu_swiglu_mx_quant(
                x,
                activate_left=True,
                swiglu_mode=2,
                clamp_limit=self.limit,
                glu_alpha=self.alpha,
                glu_bias=self.beta,
                dst_type=torch.float8_e4m3fn,
                scale_alg=get_dynamic_mx_quant_scale_alg(),
            )
            return quantized_x, maybe_normalize_mxfp_scale_layout(scale)

        return torch.ops.npu.npu_clipped_swiglu(
            x,
            dim=-1,
            alpha=self.alpha,
            limit=self.limit,
            bias=self.beta,
            interleaved=False,
        )


class MiniMaxM3MLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        intermediate_size: int | None = None,
        prefix: str = "",
        is_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        hidden_size = config.hidden_size
        hidden_act = config.hidden_act
        if intermediate_size is None:
            intermediate_size = config.intermediate_size

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False if is_sequence_parallel else reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        # Transformers uses silu for the pointwise fallback. The model's
        # gate/up projection still uses the SwiGLU-OAI clamp and scale.
        if hidden_act == "swigluoai" or (hidden_act == "silu" and getattr(config, "mlp_layer_types", None) is not None):
            use_mx_quant = (
                get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8)
                and _is_w8a8_mxfp8_linear(self.gate_up_proj)
                and _is_w8a8_mxfp8_linear(self.down_proj)
            )
            self.act_fn = MiniMaxM3SwiGLUOAI(
                alpha=config.swiglu_alpha,
                beta=getattr(config, "swiglu_beta", 1.0),
                limit=config.swiglu_limit,
                use_mx_quant=use_mx_quant,
            )
        else:
            raise ValueError(f"Unsupported activation: {hidden_act}. Only swigluoai is supported.")

    def forward(
        self,
        x,
    ):
        if self.is_sequence_parallel:
            # TP-sharded dense weights must see the same token rows on every
            # rank. Restore the padded full sequence for the MLP, then reduce
            # its TP partial output back to the rank-local SP shard.
            x = sp_all_gather(x)
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        if self.is_sequence_parallel:
            x = sp_reduce_scatter(x)
        return x


class MiniMaxM3MoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_sequence_parallel: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.n_shared_experts = getattr(config, "n_shared_experts", 0) or 0

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_local_experts

        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb
        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts

        if self.tp_size > config.num_local_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than the number of experts {config.num_local_experts}."
            )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.use_routing_bias = getattr(config, "use_routing_bias", False)
        if self.use_routing_bias:
            self.e_score_correction_bias = nn.Parameter(torch.empty(config.num_local_experts, dtype=torch.float32))
            self.e_score_correction_bias.weight_loader = MiniMaxM3MoE.ebias_weight_loader
        else:
            self.e_score_correction_bias = None

        self.shared_experts: MiniMaxM3MLP | None
        if self.n_shared_experts:
            intermediate_size = config.intermediate_size * self.n_shared_experts
            self.shared_experts = MiniMaxM3MLP(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_experts",
                reduce_results=False,
                intermediate_size=intermediate_size,
            )
        else:
            self.shared_experts = None

        self.gate = GateLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            is_sequence_parallel=is_sequence_parallel,
            num_experts=config.num_local_experts,
            gate=self.gate,
            top_k=config.num_experts_per_tok,
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            renormalize=True,
            activation="swigluoai_uninterleave",
            swiglu_limit=config.swiglu_limit,
            swiglu_alpha=config.swiglu_alpha,
            swiglu_beta=getattr(config, "swiglu_beta", 1.0),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            router_logits_dtype=self.gate.out_dtype,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.OUTPUT,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
        )

        # Ascend dispatch uses this metadata to size the global physical
        # expert space. The upstream V2 EPLB factory only updates moe_config.
        self.experts.global_redundant_expert_num = self.n_redundant_experts
        self.experts.moe_config.global_redundant_expert_num = self.n_redundant_experts

    def process_weights_after_loading(self) -> None:
        # The fused tensors exist only after both shared linears have been rebuilt.
        fusion = getattr(self.experts.routed_experts, "ascend_megamoe_shared_fusion", None)
        if fusion is None or fusion.weights is None:
            return
        for weight in (*fusion.weights.w1, *fusion.weights.w2):
            weight.data = maybe_trans_nz(weight.data)

    @staticmethod
    def ebias_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight.to(torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if self.experts.is_internal_router:
            final_hidden_states = self.experts(
                hidden_states=hidden_states,
                router_logits=hidden_states,
            )
        else:
            # router_logits: (num_tokens, n_experts)
            router_logits, _ = self.gate(hidden_states)
            final_hidden_states = self.experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
            )

        return final_hidden_states.view(num_tokens, hidden_dim)


class MiniMaxM3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rotary_dim: int,
        rope_parameters: dict[str, Any] | None = None,
        attn_window_size: int | None = None,
        max_position_embeddings: int = 8192,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or (hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.o_proj",
        )

        if rope_parameters is not None and "partial_rotary_factor" not in rope_parameters:
            rope_parameters["partial_rotary_factor"] = rotary_dim / self.head_dim
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
        )

        self.q_norm = GemmaRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=rms_norm_eps)

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            per_layer_sliding_window=attn_window_size,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        # Preserve upstream selection and its implementation; specialize only
        # the standard backend's M3 mixed-KV block declaration before planning.
        self.attn.attn_backend = _get_minimax_m3_dense_backend(self.attn.attn_backend)

    def _qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_shape = q.shape
        k_shape = k.shape
        q = q.reshape(-1, self.head_dim).contiguous()
        k = k.reshape(-1, self.head_dim).contiguous()
        q = self.q_norm(q).reshape(q_shape)
        k = self.k_norm(k).reshape(k_shape)
        return q, k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        v = v.contiguous()

        q, k = self._qk_norm(q, k)
        q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class MiniMaxM3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        prefix: str,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        max_position_embeddings = _get_max_position_embeddings(config)
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])

        self.layer_idx = layer_idx

        moe_layer_freq = getattr(config, "moe_layer_freq", None)
        # ``is_layer_sparse`` here means "this layer's MLP is a sparse MoE",
        # not anything about attention sparsity. The name is kept (instead of
        # the clearer ``is_layer_moe``) to match the convention used by the
        # rest of sglang -- ``OperationsStrategy``, ``LayerScatterModes``,
        # ``LayerCommunicator``, ``gpt_oss``, ``falcon_h1`` etc all access
        # ``layer.is_layer_sparse``.
        mlp_layer_types = getattr(config, "mlp_layer_types", None)
        if mlp_layer_types is not None:
            self.is_layer_sparse = mlp_layer_types[layer_idx] == "sparse"
        else:
            self.is_layer_sparse = moe_layer_freq is None or moe_layer_freq[layer_idx] != 0
        # Keep both dense and MoE layers sequence-sharded. Dense MLPs gather
        # around their TP-sharded weights; MoE layers use the SP-aware runner.
        # Pipeline stages close the SP region before handing tensors onward.
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe

        sparse_attention_config = getattr(config, "sparse_attention_config", None)

        attn_kwargs = dict(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rotary_dim=config.rotary_dim,
            rope_parameters=_get_rope_parameters(config),
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            reduce_results=not self.use_sequence_parallel,
        )
        if layer_idx in _sparse_attention_layer_ids(config):
            if not sparse_attention_config:
                sparse_attention_config = {
                    "sparse_num_index_heads": config.index_n_heads,
                    "sparse_index_dim": config.index_head_dim,
                    "sparse_topk_blocks": config.index_topk_blocks,
                    "sparse_block_size": config.index_block_size,
                    "sparse_local_block": config.index_local_blocks,
                }
                # The Transformers schema only supports index Q/K projections.
                disable_index_value = True
            else:
                disable_index_value = sparse_attention_config["sparse_disable_index_value"][layer_idx] == 1
            self.self_attn = MiniMaxM3SparseAttention(
                **attn_kwargs,
                sparse_cfg=sparse_attention_config,
                disable_index_value=disable_index_value,
            )
        else:
            self.self_attn = MiniMaxM3Attention(**attn_kwargs)

        # With sequence parallelism, transfer the post-attention ReduceScatter
        # to the O-projection: fused MMRS when possible, plain MM +
        # ReduceScatter otherwise; both paths return the SP token shard, so
        # no external ReduceScatter is needed here. Without SP the
        # O-projection keeps its plain GEMM forward.
        if self.use_sequence_parallel:
            self.self_attn.o_proj.custom_op = SequenceParallelMMReduceScatterOp(
                self.self_attn.o_proj,
                attention_layer_name=f"{prefix}.self_attn.attn",
                min_tokens=_MMRS_MIN_TOKENS,
                max_tokens=_MMRS_MAX_TOKENS,
            )

        if self.is_layer_sparse:
            self.block_sparse_moe = MiniMaxM3MoE(
                config=config,
                quant_config=quant_config,
                parallel_config=parallel_config,
                prefix=f"{prefix}.block_sparse_moe",
                is_sequence_parallel=self.use_sequence_parallel,
            )
        else:
            self.mlp = MiniMaxM3MLP(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                intermediate_size=config.dense_intermediate_size,
                is_sequence_parallel=self.use_sequence_parallel,
            )
        if self.is_layer_sparse and self.use_sequence_parallel:
            actual_sp = self.block_sparse_moe.experts.moe_config.is_sequence_parallel
            assert actual_sp, "MiniMax-M3 FlashComm requires an SP-enabled MoE runner"
            logger.info_once(
                "MiniMax-M3 FlashComm model wiring active: attention ReduceScatter, "
                "MoE sp_size=%s, residual remains sharded across dense and MoE layers",
                self.block_sparse_moe.experts.moe_config.sp_size,
            )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    _fuse_qkv_norm_quant = False

    def _fused_norm_qkv(self, x: torch.Tensor, residual: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse norm and MX quantization for a full-token QKV projection."""
        norm, proj = self.input_layernorm, self.self_attn.qkv_proj
        if residual is None:
            residual = x
            normalized = maybe_fused_rms_norm_quant(x, 1.0 + norm.weight, norm.variance_epsilon, proj)
        else:
            normalized, residual = maybe_fused_add_norm_quant(x, residual, norm, proj)
        qkv, _ = proj(normalized)
        return qkv, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        input_is_sequence_parallel: bool = False,
        prev_layer_aux: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Track layout explicitly: for a one-token batch the padded SP shard
        # and full input can have the same shape.
        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel and not input_is_sequence_parallel:
            # ACL Graph may expose the bucket-sized hidden input and the
            # actual-token positions as independent symbolic dimensions. Bind
            # the first SP shard to the positions dimension so hidden states,
            # residuals, and subsequent reduce-scatter outputs all use the same
            # token layout.
            assert hidden_states.shape[0] >= full_num_tokens, "MiniMax-M3 SP input has fewer rows than positions"
            hidden_states = hidden_states[:full_num_tokens]
            if residual is not None:
                residual = residual[:full_num_tokens]
        if input_is_sequence_parallel and not self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            assert residual is not None
            residual = sp_all_gather(residual)[:full_num_tokens]
            input_is_sequence_parallel = False
        # Self Attention
        qkv = None
        if hasattr(self.self_attn, "agmm_modules") and input_is_sequence_parallel and residual is not None:
            qkv, residual = torch.ops.vllm.agmm_with_residual(
                hidden_states,
                residual,
                positions,
                self.self_attn.layer_name,
                self.self_attn.qkv_proj.output_size_per_partition,
            )
        elif not input_is_sequence_parallel and hidden_states.dtype == torch.bfloat16 and self._fuse_qkv_norm_quant:
            qkv, residual = self._fused_norm_qkv(hidden_states, residual)
        elif residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        # Each input norm path returns the previous layer's residual sum before normalization.
        if prev_layer_aux is not None:
            prev_layer_aux.append(sp_all_gather(residual)[:full_num_tokens])

        if qkv is not None:
            hidden_states = self.self_attn(positions, hidden_states, precomputed_qkv=qkv)
        else:
            if input_is_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
            )

        # Fully Connected
        if self.use_sequence_parallel and not input_is_sequence_parallel:
            # The O projection already reduced and scattered the attention output.
            # Ascend AddRmsNorm reads the local slice and returns a new residual tensor.
            if (
                _is_eager_forward()
                and residual.shape[0] == hidden_states.shape[0] * get_tensor_model_parallel_world_size()
            ):
                rows = hidden_states.shape[0]
                residual = residual.narrow(0, get_tensor_model_parallel_rank() * rows, rows)
            else:
                residual = sp_shard(residual)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        if self.is_layer_sparse:
            hidden_states = self.block_sparse_moe(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


@support_torch_compile
class MiniMaxM3Model(nn.Module, EagleModelMixin):
    fall_back_to_pt_during_load = False
    # vLLM #50514 validates and relays the model's existing PP aux payload.
    supports_aux_hidden_states_over_pp = True
    AUX_HIDDEN_STATE_KEY = "pp_transport_aux_hidden_states_"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        model_config = vllm_config.model_config
        # Keep the shared HF config unchanged so KV pool namespace hashes match across processes.
        config = copy(_get_text_config(vllm_config))
        if hasattr(model_config, "max_model_len"):
            config.max_model_len = model_config.max_model_len
        text_config = config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self._enable_eagle3_aux_hidden_states = (
            vllm_config.speculative_config is not None and vllm_config.speculative_config.method in ("eagle3", "dspark")
        )
        self._reuse_gathered_aux = (
            self._enable_eagle3_aux_hidden_states
            and vllm_config.parallel_config.use_sequence_parallel_moe
            and getattr(get_tp_group().device_communicator, "custom_all_gather", None) is None
        )

        self.vocab_size = text_config.vocab_size
        self.num_hidden_layers = text_config.num_hidden_layers
        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                text_config.vocab_size,
                text_config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            text_config.num_hidden_layers,
            lambda prefix: MiniMaxM3DecoderLayer(
                config,
                prefix,
                model_config=model_config,
                parallel_config=vllm_config.parallel_config,
                cache_config=cache_config,
                quant_config=quant_config,
            ),
            prefix=f"{prefix}.layers",
        )

        self._init_m3_qkv_fusion(vllm_config)

        if get_pp_group().is_last_rank:
            self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_pp_empty_intermediate_tensors(
            self,
            make_empty_intermediate_tensors_factory(["hidden_states", "residual"], config.hidden_size),
        )

    def _init_m3_qkv_fusion(self, config: VllmConfig) -> None:
        """Bind local norm-quant fusion or AGMM for eligible packed QKV projections."""
        if config.lora_config is not None:
            return
        if is_rl_weight_update_enabled(config) or not isinstance(get_offloader(), NoopOffloader):
            return

        supports_mx_norm = get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION)
        use_sp = config.parallel_config.use_sequence_parallel_moe
        if not use_sp and not supports_mx_norm:
            return
        if supports_mx_norm:
            if config.model_config.dtype != torch.bfloat16 or not is_fused_add_norm_quant_enabled(kMxfp8Dynamic):
                return
            tp = config.parallel_config.tensor_parallel_size
            max_rows = cdiv(config.scheduler_config.max_num_batched_tokens, tp)
            v3_max_rows = None

        # A3 only binds AGMM to sharded inputs.
        start = self.start_layer if supports_mx_norm else self.start_layer + 1
        for index, layer in enumerate(islice(self.layers, start, self.end_layer), start):
            attn = layer.self_attn
            proj = attn.qkv_proj
            if not isinstance(proj, AscendMiniMaxM3QKVParallelLinearWithIndexer):
                continue
            if supports_mx_norm:
                if not _is_w8a8_mxfp8_linear(proj):
                    continue
                # Without SP every layer has full tokens. With SP only the PP stage entry does.
                if not use_sp or index == self.start_layer:
                    layer._fuse_qkv_norm_quant = True
                    continue
                if max_rows < _AGMM_V3_MIN_LOCAL_TOKENS or not is_agmm_v3_supported(proj):
                    continue
                # All packed QKV layers share the same hidden width and TP group.
                if v3_max_rows is None:
                    v3_max_rows = init_agmm_v3_context(proj.input_size_per_partition, _AGMM_V3_MIN_LOCAL_TOKENS)
                    if v3_max_rows is None:
                        return
                attn.agmm_v3_max_rows = v3_max_rows
                proj.register_buffer("agmm_v3_weight", None, persistent=False)
                proj.register_buffer("agmm_v3_scale", None, persistent=False)
            elif not is_agmm_supported(proj):
                continue

            # Keep references without registering the decoder's norm on attention a second time.
            attn.agmm_modules = (layer.input_layernorm, proj)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        pp_group = get_pp_group()
        if pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
            aux_hidden_states: list[torch.Tensor] = []
            self._maybe_add_hidden_state(aux_hidden_states, 0, hidden_states, residual)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            # Annotated in the first-rank branch above; mypy flags a redefinition.
            aux_hidden_states = []

        hidden_states_are_sp = False
        pending_aux: list[torch.Tensor] | None = None
        sp_forward_context = None
        original_is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            sp_forward_context = get_forward_context()
            original_is_padding = sp_forward_context.is_padding
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            if sp_forward_context is not None:
                if layer.use_sequence_parallel and not hidden_states_are_sp:
                    sp_forward_context.is_padding = sp_padding_mask(original_is_padding, positions)
                elif hidden_states_are_sp and not layer.use_sequence_parallel:
                    sp_forward_context.is_padding = original_is_padding
            if pending_aux is None:
                hidden_states, residual = layer(
                    positions, hidden_states, residual, input_is_sequence_parallel=hidden_states_are_sp
                )
            else:
                hidden_states, residual = layer(
                    positions, hidden_states, residual, input_is_sequence_parallel=True, prev_layer_aux=pending_aux
                )
                pending_aux = None
            hidden_states_are_sp = layer.use_sequence_parallel
            if idx + 1 not in self.aux_hidden_state_layers:
                continue
            if not hidden_states_are_sp:
                self._maybe_add_hidden_state(aux_hidden_states, idx + 1, hidden_states, residual)
                continue

            reuse_gather = self._reuse_gathered_aux and _is_eager_forward()
            # Only defer to a local norm. Non-final PP stages must capture before sending.
            if reuse_gather and (idx + 1 < self.end_layer or pp_group.is_last_rank):
                pending_aux = aux_hidden_states
                continue
            auxiliary = sp_all_gather(hidden_states + residual)[: positions.shape[0]]
            # The standard all-gather owns fresh storage for each snapshot.
            aux_hidden_states.append(auxiliary if reuse_gather else auxiliary.clone())

        if sp_forward_context is not None:
            # The forward context is reused by speculative steps and must not
            # retain the rank-local padding mask after the target forward.
            sp_forward_context.is_padding = original_is_padding

        if not pp_group.is_last_rank:
            if hidden_states_are_sp:
                # PP transport carries full-token tensors. The next stage can
                # start a fresh SP region after receiving them.
                assert residual is not None
                hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]
                residual = sp_all_gather(residual)[: positions.shape[0]]
            intermediate_tensors = IntermediateTensors({"hidden_states": hidden_states, "residual": residual})
            return IntermediateTensors(
                {**intermediate_tensors.tensors, **self.pack_local_aux_hidden_states(aux_hidden_states)}
            )
        hidden_states, residual = self.norm(hidden_states, residual)
        if pending_aux is not None:
            pending_aux.append(sp_all_gather(residual)[: positions.shape[0]])
        if hidden_states_are_sp:
            hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]

        # Order the states by global layer position: everything relayed by the
        # upstream stages comes before this stage's own captures.
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states

        return hidden_states

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if self._enable_eagle3_aux_hidden_states:
            EagleModelMixin._set_aux_hidden_state_layers(self, layers)
        else:
            EagleModelMixin._set_aux_hidden_state_layers(self, ())

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self._set_aux_hidden_state_layers(layers)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Redundant EPLB slots need their own mapping entries: without them the
        # loader never writes the replicated experts, and those physical slots
        # keep their uninitialized memory, so routed tokens read garbage.
        num_redundant_experts = next(
            (
                layer.block_sparse_moe.n_redundant_experts
                for layer in self.layers
                if isinstance(layer, MiniMaxM3DecoderLayer) and layer.is_layer_sparse
            ),
            0,
        )
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_local_experts,
            num_redundant_experts=num_redundant_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping: list[tuple[str, str, int | str]] = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".indexer_proj", ".index_q_proj", "index_q"),
            (".indexer_proj", ".index_k_proj", "index_k"),
            (".qkv_proj", ".index_q_proj", "index_q"),
            (".qkv_proj", ".index_k_proj", "index_k"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = self.get_expert_mapping()

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        loaded_tensors = 0
        skipped_tensors = 0
        skipped_reasons: dict[str, int] = {}

        def mark_loaded(param_name: str) -> None:
            nonlocal loaded_tensors
            loaded_params.add(param_name)
            loaded_tensors += 1

        def mark_skipped(reason: str) -> None:
            nonlocal skipped_tensors
            skipped_tensors += 1
            skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1

        for name, loaded_weight in weights:
            if name.startswith("model."):
                name = name[len("model.") :]
            if "mtp." in name:
                mark_skipped("mtp")
                continue
            if "weight_scale_inv" in name:
                name = name.replace("weight_scale_inv", "weight_scale")
            elif "scale_inv" in name:
                name = name.replace("scale_inv", "scale")
            if "rotary_emb.inv_freq" in name:
                mark_skipped("rotary_emb")
                continue

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                mark_skipped("spec_decode")
                continue  # skip spec decode layers for main model

            if name.endswith(".fa_v.scale"):
                name = name.removesuffix(".fa_v.scale").removesuffix(".mla_attn.mla_attn") + ".int8_v_scale"
                if name in params_dict:
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight)
                    mark_loaded(name)
                else:
                    mark_skipped("nonlocal_or_non_int8_v_scale")
                continue

            # Sparse layers fold index_q/index_k into fused qkv_proj (handled below).
            # Other index_* weights (e.g. index_v/index_o) load explicitly here.
            if ".index_" in name and ".index_q_proj" not in name and ".index_k_proj" not in name:
                if name.endswith(".bias") and name not in params_dict:
                    mark_skipped("missing_bias")
                    continue
                if is_pp_missing_parameter(name, self):
                    mark_skipped("pp_missing")
                    continue
                if name not in params_dict:
                    mark_skipped("missing_index_param")
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                mark_loaded(name)
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # Routed experts (w1/w2/w3) are handled below; don't let
                # stacked dense/shared-expert mappings rewrite them.
                if ("block_sparse_moe.experts." in name) and name not in params_dict:
                    continue
                param_name_full = name.replace(weight_name, param_name)
                if param_name_full.endswith(".bias") and param_name_full not in params_dict:
                    mark_skipped("missing_bias")
                    continue
                if is_pp_missing_parameter(param_name_full, self):
                    mark_skipped("pp_missing")
                    continue
                if param_name_full.endswith((".k_scale", ".v_scale")):
                    remapped_name = maybe_remap_kv_scale_name(param_name_full, params_dict)
                    if remapped_name is not None and remapped_name in params_dict:
                        param = params_dict[remapped_name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
                        mark_loaded(remapped_name)
                        break
                if param_name_full not in params_dict:
                    continue

                param = params_dict[param_name_full]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                mark_loaded(param_name_full)
                break
            else:
                is_expert_weight = False
                loaded_expert_weight = False
                pp_missing = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)

                    if is_pp_missing_parameter(name_mapped, self):
                        mark_skipped("pp_missing")
                        pp_missing = True
                        break
                    if name_mapped not in params_dict:
                        continue

                    param = params_dict[name_mapped]
                    weight_loader = param.weight_loader
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        # One logical expert can own several local physical
                        # slots with redundant experts: load every one of them
                        # and count the checkpoint tensor only once.
                        if not loaded_expert_weight:
                            mark_loaded(name_mapped)
                        loaded_expert_weight = True
                if pp_missing or loaded_expert_weight:
                    continue
                if is_expert_weight:
                    mark_skipped("nonlocal_or_unmapped_expert")
                    continue

                if name.endswith(".bias") and name not in params_dict:
                    mark_skipped("missing_bias")
                    continue

                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    mark_skipped("kv_scale_remap_missing")
                    continue

                if is_pp_missing_parameter(name, self):
                    mark_skipped("pp_missing")
                    continue
                if name not in params_dict:
                    mark_skipped("missing_param")
                    continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if getattr(weight_loader, "supports_moe_loading", False):
                    if loaded_weight.shape == param.shape:
                        default_weight_loader(param, loaded_weight)
                        mark_loaded(name)
                        continue
                    raise ValueError(
                        f"FusedMoE parameter {name!r} reached the "
                        "fallback loader with an incompatible shape: "
                        f"checkpoint={tuple(loaded_weight.shape)}, "
                        f"parameter={tuple(param.shape)}. Add an expert "
                        "mapping for this checkpoint weight instead."
                    )
                weight_loader(param, loaded_weight)
                mark_loaded(name)
        logger.warning(
            "MiniMax M3 text load_weights loaded %d checkpoint tensors into "
            "%d parameter names; skipped %d tensors by reason: %s",
            loaded_tensors,
            len(loaded_params),
            skipped_tensors,
            skipped_reasons,
        )
        return loaded_params


class MiniMaxM3SparseForCausalLM(
    nn.Module,
    SupportsLoRA,
    SupportsPP,
    SupportsEagle3,
    MixtureOfExperts,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "indexer_proj": ["index_q_proj", "index_k_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "experts": ["experts.0.w1", "experts.0.w2", "experts.0.w3"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.model.": "model.",
            "language_model.lm_head.": "lm_head.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        _validate_indexer_cp_config(vllm_config)
        self.model = MiniMaxM3Model(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        config = self.model.config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            self.logits_processor = LogitsProcessor(config.vocab_size)
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self._set_moe_parameters()

    def process_weights_after_loading(self) -> None:
        if get_pp_group().is_last_rank:
            self.lm_head.weight.data = maybe_trans_nz(self.lm_head.weight.data)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def _use_eager_prefill(self, num_tokens: int) -> bool:
        # FULL_DECODE_ONLY still compiles the backbone with a fixed attention
        # destination. Let long, unpadded prefills choose the output at runtime.
        if (
            num_tokens < _FDO_EAGER_PREFILL_MIN_TOKENS
            or not _is_eager_forward()
            or self.model.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            return False
        ctx = get_forward_context()
        if ctx.skip_compiled or not isinstance(ctx.attn_metadata, dict):
            return False
        return any(_full_prefill(md, num_tokens) is not None for md in ctx.attn_metadata.values())

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        if not self._use_eager_prefill(positions.shape[0]):
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

        ctx = get_forward_context()
        ctx.skip_compiled = True
        try:
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        finally:
            ctx.skip_compiled = False

    def _set_moe_parameters(self) -> None:
        self.expert_weights: MutableSequence[Sequence[torch.Tensor]] = []
        self.num_expert_groups = 1
        self.moe_layers = []
        self.moe_mlp_layers: list[MiniMaxM3MoE] = []

        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            assert isinstance(layer, MiniMaxM3DecoderLayer)
            if layer.is_layer_sparse:
                example_moe = layer.block_sparse_moe
                self.moe_mlp_layers.append(example_moe)
                self.moe_layers.append(example_moe.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()
            moe.experts.global_redundant_expert_num = self.num_redundant_experts
            moe.experts.moe_config.global_redundant_expert_num = self.num_redundant_experts

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        raw_tensors = 0
        text_tensors = 0
        skipped_multimodal_tensors = 0

        def text_weights() -> Iterable[tuple[str, torch.Tensor]]:
            nonlocal raw_tensors, text_tensors, skipped_multimodal_tensors
            for name, weight in weights:
                raw_tensors += 1
                if "vision_tower" in name or "multi_modal_projector" in name or "patch_merge_mlp" in name:
                    skipped_multimodal_tensors += 1
                    continue
                text_tensors += 1
                yield name, weight

        loaded_params = loader.load_weights(text_weights(), mapper=self.hf_to_vllm_mapper)
        logger.warning(
            "MiniMax M3 top-level load_weights saw %d checkpoint tensors, "
            "passed %d text tensors, skipped %d multimodal tensors, "
            "returned %d loaded parameter names",
            raw_tensors,
            text_tensors,
            skipped_multimodal_tensors,
            len(loaded_params),
        )
        return loaded_params

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


def get_spec_layer_idx_from_weight_name(config: PretrainedConfig, weight_name: str) -> int | None:
    if hasattr(config, "num_mtp_modules") and (config.num_mtp_modules > 0):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_mtp_modules):
            if weight_name.startswith(f"model.layers.{layer_idx + i}."):
                return layer_idx + i
    return None
