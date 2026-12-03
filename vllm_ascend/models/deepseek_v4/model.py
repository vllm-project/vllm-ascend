# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
# Copyright 2023 The vLLM team.
# Copyright 2023 DeepSeek-AI and the HuggingFace Inc. team. All rights reserved.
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
#
"""[Role] DeepSeek V4 model integration.
[Invariants] Projection weights follow their linear method's layout policy.
[Timeouts & Locks] Model runner owns execution synchronization.
[Side-Effect Policy] Parameters are prepared at load time.
"""

import math
import typing
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path

import regex as re
import torch
import vllm.envs as envs
from torch import nn

# vLLM #61392 switched DeepseekV4Config to the upstream Transformers class.
from transformers import DeepseekV2Config, DeepseekV3Config, DeepseekV4Config
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ParallelConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader, maybe_remap_kv_scale_name
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    WeightsMapper,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache as VllmDeepseekV4SWACache
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.dsa_attn_kv_plan import get_dsv4_attn_kv_dtype
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl, OProjBufferPool
from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.model_loader.weight_utils import normalize_deepseek_v4_weight_name
from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.deepseek_v4.compressor import Compressor
from vllm_ascend.models.deepseek_v4.indexer import DeepseekV4Indexer
from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention, DSAModules
from vllm_ascend.ops.rope_dsv4 import ComplexExpRotaryEmbedding
from vllm_ascend.ops.triton.mul_add import muls_add_triton
from vllm_ascend.quantization.methods.kv_cache.turboquant import is_turboquant
from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_format import parse_vq2a8_expert_name
from vllm_ascend.utils import (
    dsv4_skips_indexer_topk,
    extract_dsv4_layer_index,
    get_dsv4_compress_ratio,
    speculator_uses_target_hidden_states,
    vllm_version_is,
)
from vllm_ascend.worker.v2.pp_transport import (
    PPTransportDataType,
    add_pp_transport_tensors,
    get_pp_transport_tensors,
)
from vllm_ascend.worker.v2.pp_transport import (
    make_empty_intermediate_tensors as make_pp_empty_intermediate_tensors,
)

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

sequence_parallel_chunk = sp_shard


class AscendDeepseekV4SWACache(VllmDeepseekV4SWACache):
    def __init__(
        self,
        head_dim: int,
        window_size: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config: CacheConfig,
    ):
        super().__init__(head_dim, window_size, torch.uint8, prefix, cache_config)
        from vllm_ascend.models.layer.attention.layer import DSV4_BLOCK_SIZES

        self.dtype = dtype

        self.block_size = DSV4_BLOCK_SIZES[cache_config.block_size][0][1]

    if not vllm_version_is("0.34.0"):

        def get_kv_cache_config(self, vllm_config: VllmConfig):
            spec = self.get_kv_cache_spec(vllm_config)
            return SlidingWindowManager.layer_config(spec, sliding_window=spec.sliding_window)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # FP8 SWA cache row: quantMode=1 layout = 608 B/token (rope 128 +
        # nope 448 + bf16 scale 14 + pad 18), i.e. head_dim + 96.
        cached_head_size = self.head_dim + 96 if self.dtype == torch.float8_e4m3fn else self.head_dim
        return AscendSlidingWindowMLASpec(
            block_size=self.block_size,
            num_kv_heads=1,
            head_size=cached_head_size,
            dtype=self.dtype,
            sliding_window=self.window_size,
            cache_dtype_str=self.cache_config.cache_dtype,
            model_version="deepseek_v4",
            alignment=None,
        )

    def forward(self): ...

    def get_attn_backend(self):
        from vllm_ascend.attention.dsa_v1 import AscendDSASWABackend

        return AscendDSASWABackend


def precompute_freqs_cis_cpu(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """
    Precomputes frequency-based complex exponential values for rotary positional embeddings.

    Args:
        args (ModelArgs): Model arguments containing positional embedding parameters.

    Returns:
        torch.Tensor: Precomputed complex exponential values for positional embeddings.
    """

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """
    Applies rotary positional embeddings to the input tensor.

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for positional embeddings.

    Returns:
        torch.Tensor: Tensor with rotary embeddings applied.
    """
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis.to(x.device)).flatten(-2)
    y.copy_(x)
    return y


def get_spec_layer_idx_from_weight_name(config: DeepseekV2Config | DeepseekV3Config, weight_name: str) -> int | None:
    if weight_name.startswith("mtp."):
        return 0
    return None


class DeepseekV2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        swiglu_limit: float | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel=False,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # If is_sequence_parallel, the input and output tensors are sharded
        # across the ranks within the tp_group. In this case the weights are
        # replicated and no collective ops are needed.
        # Otherwise we use standard TP with an allreduce at the end.
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Only silu is supported for now.")
        if swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit)
        else:
            self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class DeepseekV4MoE(nn.Module):
    def __init__(
        self,
        config: DeepseekV2Config | DeepseekV3Config | DeepseekV4Config,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_draft_layer: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        layer_idx = int(prefix.split(sep=".")[-2])
        self.layer_idx = layer_idx
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.5)
        self.swiglu_limit = getattr(config, "swiglu_limit", None)

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {config.hidden_act}. Only silu is supported for now.")

        if quant_config is not None and quant_config.get_name() == "vq2a8":
            self.gate = ReplicatedLinear(
                config.hidden_size,
                config.n_routed_experts,
                bias=False,
                quant_config=None,
                # Preserve FP32 checkpoint routers before the usual post-load cast.
                params_dtype=torch.float32,
                prefix=f"{prefix}.gate",
                return_bias=False,
            )
        else:
            self.gate = GateLinear(
                input_size=config.hidden_size,
                output_size=self.n_routed_experts,
                bias=False,
                out_dtype=torch.float32,
                force_fp32_compute=torch.get_default_dtype() != torch.bfloat16,
                prefix=f"{prefix}.gate",
                return_bias=False,
            )

        # Load balancing settings.
        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts

        self.is_rocm_aiter_moe_enabled = rocm_aiter_ops.is_fused_moe_enabled()
        self.is_fusion_moe_shared_experts_enabled = rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
        self.is_fusion_moe_shared_experts_enabled = getattr(get_ascend_config(), "mix_placement", False)
        if config.n_shared_experts is None or self.is_fusion_moe_shared_experts_enabled:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                swiglu_limit=self.swiglu_limit,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        # vLLM main folded `num_hash_layers` into the per-layer `mlp_layer_types`;
        # judge Hash-MoE per layer (it need not be a contiguous prefix) and fall
        # back to the legacy count for checkpoints without `mlp_layer_types`.
        if is_draft_layer:
            self.hash = False
        else:
            mlp_layer_types = getattr(config, "mlp_layer_types", None)
            if mlp_layer_types is not None:
                self.hash = layer_idx < len(mlp_layer_types) and mlp_layer_types[layer_idx] == "hash_moe"
            else:
                self.hash = layer_idx < getattr(config, "num_hash_layers", 0)
        self.gate.bias_vl = None
        if getattr(config, "vision_n_layers", 0) > 0:
            self.gate.bias_vl = nn.Parameter(
                torch.empty(
                    config.n_routed_experts,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
        if self.hash:
            # MC2 dispatch/combine fails
            # in the dummy profile run if a token repeats an expert id
            token_ids = torch.arange(config.vocab_size, dtype=torch.int32).unsqueeze(1)
            expert_offsets = torch.arange(config.num_experts_per_tok, dtype=torch.int32).unsqueeze(0)
            token_to_expert = (token_ids + expert_offsets) % config.n_routed_experts

            self.gate.tid2eid = nn.Parameter(
                token_to_expert,
                requires_grad=False,
            )
            self.gate.e_score_correction_bias = None
        else:
            self.gate.tid2eid = None
            self.gate.e_score_correction_bias = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "scoring_func", "softmax"),
            # Keep scaling outside the router path so the order matches
            # DeepSeek V4: normalize top-k weights, then scale routed output.
            # AITER applies routed_scaling_factor internally.
            routed_scaling_factor=self.routed_scaling_factor,
            # VQ preserves BF16 expert rounding before scaling the routed sum.
            apply_routed_scale_to_output=quant_config is not None and quant_config.get_name() == "vq2a8",
            swiglu_limit=self.swiglu_limit,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            bias_vl=self.gate.bias_vl,
            image_sentinel_lo=129257,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=config.n_shared_experts if self.is_fusion_moe_shared_experts_enabled else 0,
            hash_indices_table=self.gate.tid2eid,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.gate.tid2eid is not None and input_ids is None:
            raise ValueError("DeepSeek V4 hash MoE routing requires input_ids.")

        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        # An internal router applies the gate inside the MoE runner.
        router_logits = hidden_states if self.experts.is_internal_router else self.gate(hidden_states)
        fused_moe_out = self.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )

        fused_moe_out_is_tuple = isinstance(fused_moe_out, tuple)
        if fused_moe_out_is_tuple:
            shared_output, final_hidden_states = fused_moe_out
            if self.shared_experts is None:
                assert shared_output is None

            if hidden_states.dtype != torch.float16:
                if not self.is_rocm_aiter_moe_enabled:
                    if self.shared_experts is not None:
                        assert shared_output is not None
                        final_hidden_states = muls_add_triton(
                            final_hidden_states, shared_output, self.routed_scaling_factor
                        )
                    else:
                        final_hidden_states *= self.routed_scaling_factor
            elif self.shared_experts is not None:
                assert shared_output is not None
                final_hidden_states = muls_add_triton(
                    shared_output, final_hidden_states, 1.0 / self.routed_scaling_factor
                )
        else:
            final_hidden_states = fused_moe_out

        if not self.is_sequence_parallel and self.tp_size > 1 and fused_moe_out_is_tuple:
            # Legacy tuple outputs are reduced here. Tensor outputs from the
            # upstream MoERunner have already gone through its final reduction.
            final_hidden_states = self.experts.maybe_all_reduce_tensor_model_parallel(final_hidden_states)

        return final_hidden_states.view(num_tokens, hidden_dim)


def yarn_get_mscale(scale: float = 1, mscale: float = 1) -> float:
    import math

    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _get_llama_4_scaling(
    original_max_position_embeddings: int, scaling_beta: float, positions: torch.Tensor
) -> torch.Tensor:
    scaling = 1 + scaling_beta * torch.log(1 + torch.floor(positions / original_max_position_embeddings))
    # Broadcast over num_heads and head_dim
    return scaling[..., None, None]


class DeepseekV4Attention(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config | DeepseekV4Config,
        max_position_embeddings: int = 0,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        layer_idx = int(prefix.split(sep=".")[-2])
        self.layer_idx = layer_idx
        config_layer_idx = extract_dsv4_layer_index(config, prefix)
        tp_size = get_tensor_model_parallel_world_size()
        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_local_heads = config.num_attention_heads // tp_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.head_dim = config.head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = config.head_dim - config.qk_rope_head_dim
        self.n_groups = config.o_groups
        self.n_local_groups = self.n_groups // tp_size
        self.window_size = config.sliding_window
        self.eps = config.rms_norm_eps
        self.norm_eps = config.rms_norm_eps
        self.scale = self.head_dim**-0.5

        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))
        self.wq_a = ReplicatedLinear(
            self.dim,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_a",
            return_bias=False,
        )
        self.q_norm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_norm_without_weight = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
            return_bias=False,
        )

        self.wkv = ReplicatedLinear(
            self.dim,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wkv",
            return_bias=False,
        )
        self.kv_norm = RMSNorm(self.head_dim, self.norm_eps)
        self.wo_a = ColumnParallelLinear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * config.o_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wo_a",
            return_bias=False,
        )
        self.wo_b = RowParallelLinear(
            self.n_groups * config.o_lora_rank,
            self.dim,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.wo_b",
            return_bias=False,
        )
        self.compress_ratio = get_dsv4_compress_ratio(config, config_layer_idx)

        if self.compress_ratio > 1:
            rope_theta = config.compress_rope_theta
            rope_groups = ["default", f"c{self.compress_ratio}"]
        else:
            rope_theta = config.rope_theta
            rope_groups = ["default"]
        # Both supported lanes accept flat and per-group checkpoint RoPE dicts.
        # Use compressor (CSA/HCA) YaRN values when the nested group is present.
        yarn_rope_parameters = config.rope_parameters
        compress_rope_parameters = yarn_rope_parameters.get("compress")
        if isinstance(compress_rope_parameters, dict):
            yarn_rope_parameters = compress_rope_parameters
        self.rotary_emb = ComplexExpRotaryEmbedding(
            vllm_config=vllm_config,
            layername=f"{prefix}.attn",
            head_size=self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position_embeddings=max_position_embeddings,
            is_neox_style=False,
            scaling_factor=yarn_rope_parameters.get("factor", 1.0),
            base=rope_theta,
            beta_fast=yarn_rope_parameters.get("beta_fast", 32),
            beta_slow=yarn_rope_parameters.get("beta_slow", 1),
            rope_groups=rope_groups,
        )

        self.compressor: Compressor | None = None
        self.indexer: DeepseekV4Indexer | None = None

        use_index_cache = getattr(config, "use_index_cache", False)

        # IndexCache: decide whether this layer reuses topk from a previous
        # indexer-bearing layer. Refer: https://arxiv.org/abs/2603.12201
        # Only meaningful when this layer actually owns an Indexer (c4) and
        # IndexCache is enabled via hf-overrides. MTP layers are excluded
        # because spec_decode shares topk_indices_buffer at the model level
        # only, leaving impl-level references stale.
        skip_topk = False
        if self.compress_ratio == 4 and use_index_cache and ".mtp." not in prefix:
            pp_group = get_pp_group()
            pp_start_layer, _ = get_pp_indices(config.num_hidden_layers, pp_group.rank_in_group, pp_group.world_size)
            skip_topk = dsv4_skips_indexer_topk(config, config_layer_idx, pp_start_layer)

        if self.compress_ratio > 1:
            self.compressor = Compressor(
                vllm_config,
                config,
                self.compress_ratio,
                head_dim=self.head_dim,
                quant_config=quant_config,
                cache_config=cache_config,
                prefix=f"{prefix}.compressor",
            )  # Compressor(4, 128)

            if self.compress_ratio == 4:
                self.indexer = DeepseekV4Indexer(
                    vllm_config,
                    config,
                    self.compress_ratio,
                    skip_topk=skip_topk,
                    use_index_cache=use_index_cache,
                    quant_config=quant_config,
                    cache_config=cache_config,
                    prefix=f"{prefix}.indexer",
                    topk_indices_buffer=topk_indices_buffer,
                )

        if is_turboquant(vllm_config):
            kv_cache_dtype = torch.bfloat16
        else:
            kv_cache_dtype = get_dsv4_attn_kv_dtype(vllm_config)
        swa_cache_layer = AscendDeepseekV4SWACache(
            head_dim=self.head_dim,
            window_size=self.window_size,
            dtype=kv_cache_dtype,
            prefix=f"{prefix}.swa_cache",
            cache_config=cache_config,
        )

        dsa_modules = DSAModules(
            wq_a=self.wq_a,
            q_norm=self.q_norm,
            q_norm_without_weight=self.q_norm_without_weight,
            wq_b=self.wq_b,
            wkv=self.wkv,
            kv_norm=self.kv_norm,
            wo_a=self.wo_a,
            wo_b=self.wo_b,
            attn_sink=self.attn_sink,
            indexer=self.indexer,
            compressor=self.compressor,
            swa_cache_layer=swa_cache_layer,
        )

        self.dsa_attn = AscendDeepseekSparseAttention(
            dim=self.dim,
            n_heads=self.n_heads,
            scale=self.scale,
            n_local_heads=self.n_local_heads,
            q_lora_rank=self.q_lora_rank,
            o_lora_rank=self.o_lora_rank,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            nope_head_dim=self.nope_head_dim,
            eps=self.eps,
            n_groups=self.n_groups,
            n_local_groups=self.n_local_groups,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            dsa_modules=dsa_modules,
            cache_config=cache_config,
            quant_config=quant_config,
            # prefix=f'{prefix}.attn',
            prefix=f"{prefix}",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.dsa_attn(positions, hidden_states, llama_4_scaling)


class DeepseekV4DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config: DeepseekV2Config | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        is_draft_layer: bool = False,
    ) -> None:
        super().__init__()

        if config is None:
            config = vllm_config.model_config.hf_config
        # vLLM #61392 folded `compress_ratios` into `layer_types`; the
        # Ascend helpers and the KV-store metadata still index the legacy
        # field, so restore it.
        if getattr(config, "compress_ratios", None) is None:
            # `vllm.transformers_utils.deepseek_v4_utils` only exists on
            # main (added by #61392), so keep the import lazy.
            from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios

            compress_ratios = get_compress_ratios(config)
            if compress_ratios:
                config.compress_ratios = list(compress_ratios)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        # Both supported lanes accept flat and per-group checkpoint RoPE dicts.
        # Use compressor (CSA/HCA) YaRN values when the nested group is present.
        yarn_rope_parameters = config.rope_parameters
        compress_rope_parameters = yarn_rope_parameters.get("compress")
        if isinstance(compress_rope_parameters, dict):
            yarn_rope_parameters = compress_rope_parameters
        max_position_embeddings = yarn_rope_parameters.get(
            "original_max_position_embeddings", config.max_position_embeddings
        )
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx
        self.norm_eps = config.rms_norm_eps
        self.use_sequence_parallel_moe = parallel_config.use_sequence_parallel_moe

        attn_cls = DeepseekV4Attention

        self.self_attn = attn_cls(
            vllm_config=vllm_config,
            config=config,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=not self.use_sequence_parallel_moe,
        )

        self.mlp = DeepseekV4MoE(
            config=config,
            parallel_config=parallel_config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            is_draft_layer=is_draft_layer,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=self.norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=self.norm_eps)
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

    def hc_pre(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        y = torch.ops._C_ascend.npu_hc_pre_v2(
            x, hc_fn, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
        )
        return y

    def hc_post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        y = torch.ops._C_ascend.npu_hc_post(
            x.unsqueeze(dim=0), residual.unsqueeze(dim=0), post.unsqueeze(dim=0), comb.unsqueeze(dim=0)
        )
        return y.squeeze(dim=0)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states.clone()
        full_num_tokens = positions.shape[0]
        hidden_states, post, comb = self.hc_pre(hidden_states, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        hidden_states = self.input_layernorm(hidden_states)

        if self.use_sequence_parallel_moe:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        attn_kwargs = {"positions": positions, "hidden_states": hidden_states, "llama_4_scaling": llama_4_scaling}
        hidden_states = self.self_attn(**attn_kwargs)

        if self.use_sequence_parallel_moe:
            hidden_states = sp_reduce_scatter(hidden_states)

        hidden_states = self.hc_post(hidden_states, residual, post, comb)

        residual = hidden_states.clone()
        hidden_states, post, comb = self.hc_pre(hidden_states, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, input_ids=input_ids)
        hidden_states = self.hc_post(hidden_states, residual, post, comb)

        return hidden_states, residual


@support_torch_compile
class DeepseekV4Model(nn.Module, EagleModelMixin):
    fall_back_to_pt_during_load = False
    # vLLM #50514 validates and relays the model's existing PP aux payload.
    supports_aux_hidden_states_over_pp = True
    AUX_HIDDEN_STATE_KEY = "pp_transport_aux_hidden_states_"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.device = current_platform.device_type
        self.use_sequence_parallel_moe = vllm_config.parallel_config.use_sequence_parallel_moe

        self.vocab_size = config.vocab_size
        self.is_v32 = hasattr(config, "index_topk")
        if self.is_v32:
            topk_tokens = config.index_topk
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                topk_tokens,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            topk_indices_buffer = None

        # Expose at model level so spec_decode/llm_base_proposer can share
        # this buffer with the MTP draft via attribute replacement.
        self.topk_indices_buffer = topk_indices_buffer

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV4DecoderLayer(vllm_config, prefix, topk_indices_buffer=topk_indices_buffer),
            prefix=f"{prefix}.layers",
        )
        # Decoder layers run in order, so their OTP collectives can reuse the
        # same address-stable scratch storage during profiling and graph replay.
        self._oproj_buffer_pool = OProjBufferPool()
        for layer in self.layers:
            if isinstance(layer, DeepseekV4DecoderLayer):
                impl = layer.self_attn.dsa_attn.dsa_attn.impl
                if not isinstance(impl, AscendDSAImpl):
                    continue
                impl._oproj_buffer_pool = self._oproj_buffer_pool
                impl.reserve_oproj_buffers(torch.device(self.device), vllm_config.model_config.dtype)

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        def make_empty_intermediate_tensors(
            batch_size: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> IntermediateTensors:
            return IntermediateTensors(
                {
                    "hidden_states": torch.zeros(
                        (batch_size, self.hc_mult, config.hidden_size),
                        dtype=dtype,
                        device=device,
                    ),
                }
            )

        self.make_empty_intermediate_tensors = make_pp_empty_intermediate_tensors(
            self,
            make_empty_intermediate_tensors,
        )

        self.norm_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        hc_dim = hc_mult * config.hidden_size

        self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim, dtype=torch.float32))
        self.hc_head_base = nn.Parameter(torch.empty(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))
        self.hc_norm = RMSNorm(hc_dim, eps=config.rms_norm_eps, has_weight=False, dtype=torch.float32)

        # Pre-hc_head residual stream buffer for the speculative draft
        # (MTP / DSpark / DFlash). Only needed when the decoder consumes
        # target-model hidden states; allocating it unconditionally would
        # permanently cost max_num_batched_tokens * hc_dim per rank.
        # Aligned with upstream DeepSeekV4 (see vllm PR #50312).
        spec_config = vllm_config.speculative_config
        self._mtp_hidden_buffer: torch.Tensor | None = None
        if (
            get_pp_group().is_last_rank
            and spec_config is not None
            and (
                speculator_uses_target_hidden_states(spec_config)
                or (vllm_version_is("0.34.0") and spec_config.uses_draft_model())
            )
        ):
            # Bind the buffer before compilation: lazy allocation in forward
            # can leave FULL graph replay writing a different tensor from the
            # model-owned residual restored for the replicated PCP draft.
            self._mtp_hidden_buffer = torch.empty(
                (vllm_config.scheduler_config.max_num_batched_tokens, hc_dim),
                dtype=vllm_config.model_config.dtype,
                device=self.device,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def hc_head(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        shape, dtype = x.size(), x.dtype
        x = x.flatten(1).float()
        x_norm = self.hc_norm(x)
        mixes = torch.nn.functional.linear(x_norm, hc_fn)
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)
        return y.to(dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        pp_group = get_pp_group()
        if pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = None
        aux_hidden_states = get_pp_transport_tensors(
            intermediate_tensors,
            PPTransportDataType.AUX_HIDDEN_STATES,
        )

        if self.use_sequence_parallel_moe:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(forward_context.is_padding, hidden_states)
            hidden_states = sp_shard(hidden_states)
            # Non-first PP ranks receive None input_ids (the embedding was
            # done upstream); only shard on the rank that owns the tokens.
            if input_ids is not None:
                input_ids = sp_shard(input_ids)

        # Compute llama 4 scaling once per forward pass if enabled
        llama_4_scaling_config = None
        llama_4_scaling: torch.Tensor | None
        if llama_4_scaling_config is not None:
            llama_4_scaling = _get_llama_4_scaling(
                original_max_position_embeddings=llama_4_scaling_config["original_max_position_embeddings"],
                scaling_beta=llama_4_scaling_config["beta"],
                positions=positions,
            )
        else:
            llama_4_scaling = None

        if pp_group.is_first_rank:
            hidden_states = hidden_states.unsqueeze(1).repeat(1, self.hc_mult, 1)  # (b, s, h) -> (b, s, c, h)
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                llama_4_scaling,
                input_ids=input_ids,
            )
            if layer.layer_idx + 1 in self.aux_hidden_state_layers:
                aux_hidden_state = hidden_states.mean(dim=1)
                if self.use_sequence_parallel_moe:
                    aux_hidden_state = sp_all_gather(aux_hidden_state)[: positions.shape[0]]
                aux_hidden_states.append(aux_hidden_state)

        if not pp_group.is_last_rank:
            # The next PP rank expects full-sequence hidden states; undo the
            # sequence sharding applied above before crossing the PP boundary.
            if self.use_sequence_parallel_moe:
                hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]
            intermediate_tensors = IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                }
            )
            return add_pp_transport_tensors(
                intermediate_tensors,
                PPTransportDataType.AUX_HIDDEN_STATES,
                aux_hidden_states,
            )

        if self.use_sequence_parallel_moe:
            hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]

        # Stash pre-hc_head residual for the MTP draft (captured copy_).
        if self._mtp_hidden_buffer is not None:
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        hidden_states = self.hc_head(hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base)

        hidden_states = self.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


class DeepseekV2MixtureOfExperts(MixtureOfExperts):
    moe_mlp_layers: list[DeepseekV4MoE]
    """
    List of MoE MLP layers in the model.
    """

    def extract_moe_parameters(self, example_moe: DeepseekV4MoE | None):
        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
        else:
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


class AscendDeepseekV4ForCausalLM(nn.Module, SupportsPP, DeepseekV2MixtureOfExperts, SupportsLoRA, SupportsEagle3):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    model_cls = DeepseekV4Model

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={re.compile(r"^(?!model)"): "model."},
        orig_to_new_substr={
            ".w1.": ".gate_proj.",
            ".w2.": ".down_proj.",
            ".w3.": ".up_proj.",
            ".attn.": ".self_attn.",
            ".ffn.": ".mlp.",
            ".ffn_norm.": ".post_attention_layernorm.",
            ".attn_norm.": ".input_layernorm.",
        },
        orig_to_new_prefix={
            # Nested DSpark embeddings must not be mistaken for the model's embedding.
            "model.embed.": "model.embed_tokens.",
            "model.head.": "lm_head.",
            "model.lm_head.": "lm_head.",
        },
        orig_to_new_suffix={".scale": ".weight_scale"},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        if quant_config is not None and quant_config.get_name() == "vq2a8":
            # Schemes allocate FP8 roots and typed expert banks from the v3
            # inventory, so bind it before constructing any model parameters.
            quant_config.bind_checkpoint(vllm_config.model_config)
            # DefaultModelLoader uses non-recursive glob and stops after its
            # first matching pattern. One depth-aware pattern must find both
            # rest/ and vq2_mixed_gs32/ before the standard index filter runs.
            shard_depths = {len(Path(shard).parts) - 1 for shard in quant_config.weight_map.values()}
            if len(shard_depths) != 1:
                raise ValueError(
                    "Source-v3 safetensors shards must use a uniform directory depth for the default vLLM loader."
                )
            self.allow_patterns_overrides = ["*/" * shard_depths.pop() + "*.safetensors"]

        if getattr(quant_config, "is_gs32", False) or get_current_hardware_profile().supports(
            HardwareCapability.DSV4_COMPRESSED_CACHE
        ):
            # A5 disables generic custom-op replacements; this model still
            # needs its HC/attention bindings in each executing worker,
            # including original checkpoints without GS32 quantization.
            from vllm_ascend.models.deepseek_v4.native_ops import require_deepseek_v4_native_ops

            require_deepseek_v4_native_ops()

        self.model = self.model_cls(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        # Set MoE hyperparameters
        self.num_moe_layers = self.config.num_hidden_layers
        self.set_moe_parameters()

    def set_moe_parameters(self):
        self.expert_weights = []

        num_expert_groups = getattr(self.config, "n_group", None)
        self.num_expert_groups = 1 if num_expert_groups is None else num_expert_groups

        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue

            assert isinstance(layer, DeepseekV4DecoderLayer)
            if isinstance(layer.mlp, DeepseekV4MoE):
                # Pick last one layer since the first ones may be dense layers.
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        return hidden_states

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

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self.model,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts
            + (self.config.n_shared_experts if getattr(get_ascend_config(), "mix_placement", False) else 0),
            num_redundant_experts=0,
        )

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-hc_head residual stream buffer (max_num_batched_tokens,
        hc_mult * hidden_size) for the MTP draft model. Populated by
        forward(); valid after each target step."""
        return getattr(self.model, "_mtp_hidden_buffer", None)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model._set_aux_hidden_state_layers(layers)

    def _prepare_vq2a8_root(self, param, value, name, spec):
        dtypes = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "I64": torch.int64,
            "F8_E4M3": torch.float8_e4m3fn,
            "F8_E8M0": torch.float8_e8m0fnu,
        }
        if value.dtype != dtypes.get(spec["dtype"]) or tuple(value.shape) != tuple(spec["shape"]):
            raise ValueError(f"Source-v3 root tensor disagrees with its header: {spec['source_name']}.")
        if name == "model.norm.weight" and getattr(self.quant_config, "folded_output_head", False):
            # Load-time contract check only. Keep RMS normalization in forward;
            # gamma and rotations are already folded into the saved head.
            if not bool((value == 1).all()):
                raise ValueError(
                    "Folded source-v3 requires all-one final norm.weight; load the dedicated head as saved."
                )
        if name.endswith(".weight_scale"):
            if value.dtype not in (torch.float8_e8m0fnu, torch.float32) or param.dtype != torch.float32:
                raise ValueError(f"Invalid source-v3 FP8 block scale {name}.")
            # Convert scale *values*, not raw exponent bytes. DS's existing
            # post-load transform recovers the exponent and expands block128
            # scales to K32. The E4M3 weight itself is never dequantized here.
            value = value.to(torch.float32)
            mantissa, _ = torch.frexp(value)
            if not bool((torch.isfinite(value) & (value > 0) & (mantissa == 0.5)).all()):
                raise ValueError(f"Source-v3 FP8 scale must contain finite positive powers of two: {name}.")
        if name.endswith(".gate.tid2eid"):
            layer_index = int(name.split(".")[2])
            inventory = value.new_tensor(self.quant_config.layer_spec(layer_index).expert_ids)
            if param.dtype not in (torch.int32, torch.int64) or not bool(torch.isin(value, inventory).all()):
                raise ValueError(f"Hash table {name} refers to an invalid source-v3 expert.")
            return value.to(param.dtype)
        if (
            value.dtype == torch.float32
            and param.dtype == torch.bfloat16
            and name.endswith(
                (
                    ".norm.weight",
                    ".q_norm.weight",
                    ".kv_norm.weight",
                    ".input_layernorm.weight",
                    ".post_attention_layernorm.weight",
                )
            )
        ):
            # Keep the Parameter and its TP loader attributes intact.
            param.data = param.data.float()
        if value.dtype != param.dtype and not (
            value.dtype == torch.bfloat16
            and param.dtype == torch.float32
            and (".gate." in name or ".compressor.norm." in name)
        ):
            raise ValueError(f"Unsupported source-v3 root dtype conversion for {name}.")
        return value

    def _load_vq2a8_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        expert_layers = {}
        for layer_index, decoder in enumerate(self.model.layers):
            experts = decoder.mlp.experts
            routed = getattr(experts, "routed_experts", experts)
            prefix = f"model.layers.{layer_index}.mlp.experts"
            if routed is not experts:
                prefix += ".routed_experts"
            expert_layers[layer_index] = (prefix, routed, routed.quant_method.quant_method)

        loaded_params: set[str] = set()
        loaded_sources: set[str] = set()
        root_shards: dict[int, set[int | None]] = {}
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        heads_per_rank = self.config.num_attention_heads // tp_size
        for source_name, value in weights:
            if source_name not in self.quant_config.weight_map:
                raise ValueError(f"Unknown source-v3 checkpoint tensor {source_name}.")
            if source_name in loaded_sources:
                raise ValueError(f"Duplicate source-v3 tensor {source_name}.")
            loaded_sources.add(source_name)
            if source_name in self.quant_config.mtp_tensors:
                # Original DSpark/MTP tensors remain in the checkpoint, but
                # the main model does not allocate draft-model parameters.
                continue
            expert = parse_vq2a8_expert_name(source_name)
            if expert is not None:
                layer_index, expert_id, projection, field = expert
                if layer_index not in expert_layers:
                    raise ValueError(f"Unknown source-v3 expert layer {layer_index}.")
                _, layer, scheme = expert_layers[layer_index]
                if scheme.is_local_expert(expert_id):
                    if not scheme.load_expert_tensor(layer, expert_id, projection, field, value):
                        raise ValueError(f"Failed to load local source-v3 expert tensor {source_name}.")
                continue

            spec = self.quant_config.root_tensor_spec(source_name)
            name = self.quant_config.normalize_root_name(source_name)
            shard_id = None
            for projection, shard in (("gate_proj", 0), ("up_proj", 1)):
                fragment = f".shared_experts.{projection}."
                if fragment in name:
                    name = name.replace(fragment, ".shared_experts.gate_up_proj.")
                    shard_id = shard
                    break
            if name not in params:
                raise ValueError(f"Source-v3 root has no model parameter: {source_name} -> {name}.")
            param = params[name]
            shards = root_shards.setdefault(id(param), set())
            if shard_id in shards or None in shards or shard_id is None and shards:
                raise ValueError(f"Duplicate source-v3 root parameter {name}.")
            value = self._prepare_vq2a8_root(param, value, name, spec)
            if name.endswith(".attn_sink"):
                param.data.copy_(value.narrow(0, tp_rank * heads_per_rank, heads_per_rank))
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                if shard_id is None:
                    loader(param, value)
                else:
                    loader(param, value, shard_id)
            shards.add(shard_id)
            loaded_params.add(name)

        for prefix, layer, scheme in expert_layers.values():
            loaded_params.update(f"{prefix}.{name}" for name in scheme.validate_loaded(layer))
        missing = set(params) - loaded_params
        missing.update(
            name for name, param in params.items() if id(param) in root_shards and root_shards[id(param)] == {0}
        )
        missing.update(
            name for name, param in params.items() if id(param) in root_shards and root_shards[id(param)] == {1}
        )
        missing.update(set(self.quant_config.weight_map) - loaded_sources)
        if missing:
            raise ValueError(f"Incomplete source-v3 checkpoint: {sorted(missing)}.")
        return loaded_params

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.quant_config is not None and self.quant_config.get_name() == "vq2a8":
            return self._load_vq2a8_weights(weights)
        rocm_aiter_moe_shared_expert_enabled = rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
        rocm_aiter_moe_shared_expert_enabled = getattr(get_ascend_config(), "mix_placement", False)
        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self.model,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts
            + (self.config.n_shared_experts if rocm_aiter_moe_shared_expert_enabled else 0),
            num_redundant_experts=self.num_redundant_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        # Attention heads per rank
        heads_per_rank = self.config.num_attention_heads // tp_size
        head_start = tp_rank * heads_per_rank

        for name, loaded_weight in weights:
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model

            mapped_name = self.hf_to_vllm_mapper._map_name(name)
            if mapped_name is None:
                continue  # mapper-declared drop (none today; parity with AutoWeightsLoader)
            name = mapped_name

            name = normalize_deepseek_v4_weight_name(name)
            if "rotary_emb.inv_freq" in name:
                continue

            # Hash-router layers route text tokens through ``tid2eid`` and keep
            # ``e_score_correction_bias`` unset, but the checkpoint still ships
            # a router bias for them. Skip it instead of raising a KeyError.
            if name.endswith(".gate.e_score_correction_bias") and name not in params_dict:
                continue

            if "sink" in name:
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                # Route the write through the parameter's loader. A live weight
                # update runs inside vLLM's layerwise reload, which parks the
                # layer on the meta device and buffers every load made through
                # ``weight_loader`` so it can replay it onto the materialized
                # layer. A direct ``param.data.copy_`` bypasses that buffer: it
                # lands on the meta tensor (a no-op), so attention sinks would
                # silently keep their dummy values after an update.
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                # Handle attention sinks (distributed across ranks)
                narrow_weight = loaded_weight.narrow(0, head_start, heads_per_rank)
                weight_loader(param, narrow_weight)
                loaded_params.add(name)
                continue

            is_fusion_moe_shared_experts_layer = rocm_aiter_moe_shared_expert_enabled and ("mlp.shared_experts" in name)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                if is_fusion_moe_shared_experts_layer:
                    continue
                name_mapped = name.replace(weight_name, param_name)

                # QKV fusion is optional, fall back to normal
                # weight loading if it's not enabled
                # if go with fusion option, then update name
                if (param_name == "fused_qkv_a_proj") and name_mapped not in params_dict:
                    continue
                else:
                    name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False

                # Special handling: when AITER fusion_shared_experts is enabled,
                # checkpoints may provide a single widened shared_experts tensor
                # without explicit expert indices
                # (e.g. ...mlp.shared_experts.gate_proj.weight).
                # For models with multiple shared experts, split that tensor
                # evenly into per-shared-expert slices and load them into
                # appended expert slots mlp.experts.{n_routed_experts + j}.*
                # accordingly.
                num_chunks = 1
                if is_fusion_moe_shared_experts_layer:
                    num_chunks = getattr(self.config, "n_shared_experts", 1) or 1
                    # Determine split axis based on op type
                    # gate/up: ColumnParallel → split along dim 0
                    # down: RowParallel → split along dim 1
                    split_dim = 1 if "down_proj.weight" in name else 0
                    total = loaded_weight.shape[split_dim]
                    assert total % num_chunks == 0, (
                        f"Shared expert weight dim {total} not divisible by num_chunks {num_chunks}"
                    )
                    chunk_size = total // num_chunks

                for j in range(num_chunks):
                    chunk_name = name
                    weight_to_load = loaded_weight

                    if is_fusion_moe_shared_experts_layer:
                        if split_dim == 0:
                            weight_to_load = loaded_weight[j * chunk_size : (j + 1) * chunk_size, :]
                        else:
                            weight_to_load = loaded_weight[:, j * chunk_size : (j + 1) * chunk_size]
                        # Synthesize an expert-style name so expert mapping
                        # can route it
                        chunk_name = name.replace(
                            "mlp.shared_experts",
                            f"mlp.experts.{self.config.n_routed_experts + j}",
                        )

                    # Use expert_params_mapping to locate the destination
                    # param and delegate to its expert-aware weight_loader
                    # with expert_id.
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping
                        if weight_name not in chunk_name:
                            continue

                        # Anyway, this is an expert weight and should not be
                        # attempted to load as other weights later
                        is_expert_weight = True

                        # Do not modify `name` since the loop may continue here
                        # Instead, create a new variable
                        name_mapped = chunk_name.replace(weight_name, param_name)

                        if is_pp_missing_parameter(name_mapped, self):
                            continue

                        param = params_dict[name_mapped]
                        # We should ask the weight loader to return success or
                        # not here since otherwise we may skip experts with
                        # other available replicas.
                        weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
                        success = weight_loader(
                            param,
                            weight_to_load,
                            name_mapped,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            if not is_fusion_moe_shared_experts_layer:
                                name = name_mapped
                            else:
                                loaded_params.add(name_mapped)
                            break
                    else:
                        if is_expert_weight:
                            # We've checked that this is an expert weight
                            # However it's not mapped locally to this rank
                            # So we simply skip it
                            continue

                        # Skip loading extra bias for GPTQ models.
                        if name.endswith(".bias") and name not in params_dict:
                            continue

                        # Remapping the name of FP8 kv-scale.
                        name = maybe_remap_kv_scale_name(name, params_dict)
                        if name is None:
                            continue

                        if is_pp_missing_parameter(name, self):
                            continue

                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
            if not is_fusion_moe_shared_experts_layer:
                loaded_params.add(name)

        return loaded_params
