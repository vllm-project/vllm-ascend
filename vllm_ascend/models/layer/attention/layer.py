# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer."""

from typing import Any, cast

import torch
import torch.nn as nn
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.config.vllm import VllmConfig
from vllm.model_executor.layers.attention.attention import _init_kv_cache_quant
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

# from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_ascend.attention.dsa_attn_kv_plan import is_a5_bf16_kv_enabled
from vllm_ascend.attention.dsa_v1 import (
    AscendDSAC4Backend,
    AscendDSAC128Backend,
    AscendDSASWABackend,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.methods.kv_cache.turboquant import SLOT_BYTES, is_turboquant


def get_dsv4_block_sizes(use_a5_bf16_kv: bool = False):
    # cache_config.block_size: [mla, swa, c4 state, c128 state], [page_size_padded_t1, page_size_padded_t2]
    _DSV4_BLOCK_SIZES = {
        128: [[128, 128, 8, 32], [16640, 131072]],
        64: [[64, 64, 4, 16], [8320, 65536]],
        32: [[32, 32, 2, 8], [4160, 32768]],
    }
    _DSV4_COMPRESSED_BLOCK_SIZES = {
        128: [[128, 128, 8, 16], [16896, 77824]],
        64: [[64, 64, 4, 8], [8448, 38912]],
        32: [[32, 32, 2, 4], [4224, 19456]],
    }
    _DSV4_BLOCK_SIZES_A5_BF16 = {
        128: [[128, 128, 8, 16], [16896, 131072]],
        64: [[64, 64, 4, 8], [8448, 65536]],
        32: [[32, 32, 2, 4], [4224, 32768]],
    }
    if get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE):
        if use_a5_bf16_kv:
            return _DSV4_BLOCK_SIZES_A5_BF16
        return _DSV4_COMPRESSED_BLOCK_SIZES
    return _DSV4_BLOCK_SIZES


DSV4_BLOCK_SIZES = get_dsv4_block_sizes()
DSV4_BLOCK_SIZES_A5_BF16 = get_dsv4_block_sizes(use_a5_bf16_kv=True)


def dsv4_block_sizes(vllm_config: VllmConfig):
    """Return the A5 BF16 KV table when explicitly requested, else the upstream table."""
    if is_a5_bf16_kv_enabled(vllm_config):
        return DSV4_BLOCK_SIZES_A5_BF16
    return DSV4_BLOCK_SIZES


class DSAAttention(nn.Module, AttentionLayerBase):
    """Multi-Head Latent Attention layer.

    This class takes query, and compressed key/value tensors as input.
    The class does the following:

    1. Store the input key and value tensors in the KV cache.
    2. Perform (multi-head/multi-query/grouped-query) attention.
    3. Return the output tensor.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        scale: float,
        n_local_heads: int,
        q_lora_rank: int,
        o_lora_rank: int,
        head_dim: int,
        rope_head_dim: int | None,
        nope_head_dim: int,
        n_groups: int,
        n_local_groups: int,
        window_size: int,
        compress_ratio: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        register_attention: bool = True,
        **extra_impl_args,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.scale = scale
        self.n_local_heads = n_local_heads
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.nope_head_dim = nope_head_dim
        self.n_groups = n_groups
        self.n_local_groups = n_local_groups
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self.layer_name = prefix
        self.head_size = self.head_dim
        self.swa_cache_layer: DeepseekV4SWACache = extra_impl_args.get("swa_cache_layer")

        assert self.swa_cache_layer is not None

        if cache_config is not None:
            kv_cache_dtype = cache_config.cache_dtype
        else:
            kv_cache_dtype = "auto"

        # Initialize KV cache quantization attributes
        _init_kv_cache_quant(self, quant_config, prefix)

        if self.compress_ratio == 4:
            self.attn_backend = AscendDSAC4Backend
        elif self.compress_ratio == 128:
            self.attn_backend = AscendDSAC128Backend
        else:
            self.attn_backend = AscendDSASWABackend

        # These layers assign their backend here instead of asking the platform
        # selector, so they never reach ``get_attn_backend_cls``. Ask the backend the
        # same question it answers there.
        if not self.attn_backend.supports_kv_cache_dtype(kv_cache_dtype):
            # List what this backend accepts *here*: the device narrows the declared
            # set, and naming a dtype that was just refused would contradict it.
            supported = sorted(
                dtype
                for dtype in self.attn_backend.supported_kv_cache_dtypes
                if self.attn_backend.supports_kv_cache_dtype(dtype)
            )
            hint = f" Supported kv_cache_dtype values: {', '.join(supported)}." if supported else ""
            raise ValueError(
                f"KV cache dtype {kv_cache_dtype!r} is not supported by the attention "
                f"backend {self.attn_backend.__name__}. Reasons: kv_cache_dtype not supported.{hint}"
            )

        # NOTE(zxr): vllm_is_batch_invariant is delete during updating to v0.20.1
        if (
            cache_config is not None
            and cache_config.enable_prefix_caching
            and (self.attn_backend.get_name() == "TRITON_MLA" or self.attn_backend.get_name() == "FLASHINFER")
        ):
            cache_config.enable_prefix_caching = False

        impl_cls = cast(type[Any], self.attn_backend.get_impl_cls())
        self.impl = impl_cls(
            dim=self.dim,
            n_heads=self.n_heads,
            scale=self.scale,
            n_local_heads=self.n_local_heads,
            q_lora_rank=self.q_lora_rank,
            o_lora_rank=self.o_lora_rank,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            nope_head_dim=self.nope_head_dim,
            n_groups=self.n_groups,
            n_local_groups=self.n_local_groups,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            vllm_config=get_current_vllm_config(),
            **extra_impl_args,
        )

        self.use_direct_call = not current_platform.opaque_attention_op()

        if register_attention:
            context = get_current_vllm_config().compilation_config.static_forward_context
            if prefix in context:
                raise ValueError(f"Duplicate layer name: {prefix}")
            context[prefix] = self

        self.kv_cache = [
            torch.tensor([]) for _ in range(get_current_vllm_config().parallel_config.pipeline_parallel_size)
        ]
        self.kv_cache_dtype = kv_cache_dtype

        self.act_dtype = torch.get_default_dtype()
        self.use_sparse = True

    def forward(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        return q

    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None):
        # #57678 calls attention hooks without arguments on main.
        if act_dtype is None:
            act_dtype = self.act_dtype
        if hasattr(self.impl, "process_weights_after_loading"):
            self.impl.process_weights_after_loading(act_dtype)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        spec = self.get_kv_cache_spec(vllm_config)
        if spec is None:
            return None
        return FullAttentionManager.layer_config(spec)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        if self.compress_ratio <= 1:  # SWA part. Allocated separately as DeepseekV4SWACache.
            return None
        kv_cache_dtype = kv_cache_dtype_str_to_dtype(self.kv_cache_dtype, vllm_config.model_config)
        if is_turboquant(vllm_config):
            kv_cache_dtype = torch.uint8 if self.compress_ratio == 4 else torch.bfloat16
        use_bf16_kv = is_a5_bf16_kv_enabled(vllm_config)
        has_compressed_cache = get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE)

        cached_head_size = self.head_size + 96 if has_compressed_cache and not use_bf16_kv else self.head_size
        if is_turboquant(vllm_config) and self.compress_ratio == 4:
            cached_head_size = SLOT_BYTES
        cache_config = vllm_config.cache_config
        num_states = dsv4_block_sizes(vllm_config)[cache_config.block_size][0][0]
        # A5 permits sub-16 compressed pages. Keep C4 and the compressor
        # state caches unchanged while aligning C128 hits to 512 raw tokens.
        if (
            has_compressed_cache
            and self.compress_ratio == 128
            and num_states == 32
            and cache_config.enable_prefix_caching
        ):
            num_states = 4
        return AscendMLAAttentionSpec(
            # The scheduler operates in raw-token units. Ascend kernels keep
            # using the compressed page exposed by num_states.
            block_size=num_states * self.compress_ratio,
            num_query_heads=self.n_local_heads,
            num_kv_heads=1,
            head_size=cached_head_size,
            dtype=kv_cache_dtype,
            model_version="deepseek_v4",
            cache_dtype_str=vllm_config.cache_config.cache_dtype,
            tokens_per_state=self.compress_ratio,
        )
