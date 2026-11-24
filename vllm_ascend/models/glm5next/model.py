# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import Any, ClassVar, Literal

import torch
from torch import nn
from transformers import Glm5NextTextConfig
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import logger
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    scaled_dequantize,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MixtureOfExperts, _get_moe_router_dtype
from vllm.model_executor.models.glm4_1v import (
    Glm4vDummyInputsBuilder,
    Glm4vForConditionalGeneration,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
    spec_decode_needs_target_embed,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.fused_norm_quant import maybe_fused_rms_norm_quant
from vllm_ascend.utils import pad_sequence_parallel_tokens, vllm_version_is

from .attention import Glm5NextMLAAttention
from .kda import Glm5NextLinearAttention, get_kda_parallel_size
from .multimodal import (
    Glm5NextMultiModalProcessor,
    Glm5NextProcessingInfo,
    Glm5NextVisionTransformer,
)
from .ops.mhc_ops import hc_contract, hc_expand

# Trained GLM-5.3-Flash values formerly supplied by vLLM's vendored config.
_MHC_TAU = 0.05
_MHC_POST_MULT_VALUE = 2.0
_MEGA_MHC_HC_MULT = 4
_MEGA_MHC_MIN_HIDDEN_SIZE = 16
_MEGA_MHC_MAX_HIDDEN_SIZE = 16384
_MEGA_MHC_HIDDEN_ALIGNMENT = 16
_MEGA_MHC_SUPPORTED_SINKHORN_ITERS = (0, 20)
_LOGIT_SCALE = 1.0


def _is_moe(config: Glm5NextTextConfig) -> bool:
    return config.n_routed_experts is not None


def _is_kda_layer(config: Glm5NextTextConfig, layer_idx: int) -> bool:
    layer_types = config.layer_types
    return layer_types is not None and layer_idx < len(layer_types) and layer_types[layer_idx] == "linear_attention"


def _is_linear_attn(config: Glm5NextTextConfig) -> bool:
    return config.layer_types is not None and "linear_attention" in config.layer_types


def _validate_supported_config(config: Glm5NextTextConfig) -> None:
    if config.index_topk is not None and not config.index_kpool_always_select_tail:
        raise NotImplementedError("GLM-5.3 sparse indexer requires index_kpool_always_select_tail=True")


def _log_mega_mhc_status(layers) -> None:
    mhc_layers = [layer for layer in layers if getattr(layer, "mhc", False)]
    if not mhc_layers:
        return
    enabled_count = sum(bool(getattr(layer, "_use_mega_mhc", False)) for layer in mhc_layers)
    logger.info(
        "MegaMhc enabled for %d/%d GLM mHC layers (requires ops-transformer PR16270+ with fused Sinkhorn).",
        enabled_count,
        len(mhc_layers),
    )
    fallback_reasons = sorted(
        {
            getattr(layer, "_mega_mhc_fallback_reason", None) or "unsatisfied runtime prerequisites"
            for layer in mhc_layers
            if not getattr(layer, "_use_mega_mhc", False)
        }
    )
    if fallback_reasons:
        logger.info("MegaMhc legacy fallback reasons: %s", "; ".join(fallback_reasons))


class Glm5NextMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel=False,
        prefix: str = "",
        swiglu_limit: float | None = None,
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

        self.swiglu_limit = swiglu_limit
        if self.swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit=self.swiglu_limit)
        else:
            self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Glm5NextMoE(nn.Module):
    def __init__(
        self,
        config: Glm5NextTextConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        apply_routed_scale_to_output: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        self.routed_scaling_factor = config.routed_scaling_factor

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {config.hidden_act}. Only silu is supported for now.")

        self.router_dtype = _get_moe_router_dtype(config)
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=self.router_dtype,
            prefix=f"{prefix}.gate",
        )
        if config.topk_method == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        else:
            self.gate.e_score_correction_bias = None

        # Load balancing settings.
        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts

        swiglu_limit = config.swiglu_limit
        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = Glm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                swiglu_limit=swiglu_limit,
            )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scale_to_output=apply_routed_scale_to_output,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=None,
            router_logits_dtype=self.gate.out_dtype,
            swiglu_limit=swiglu_limit,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape

        # Chunk the hidden states so they aren't replicated across TP ranks.
        # This avoids duplicate computation in self.experts.
        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        if self.experts.is_internal_router:
            # The Ascend MoE runner owns the gate in this mode. Pass hidden
            # states through the router_logits slot so it can compute routing
            # exactly once inside the fused path.
            final_hidden_states = self.experts(
                hidden_states=hidden_states,
                router_logits=hidden_states,
            )
        else:
            router_logits, _ = self.gate(hidden_states)
            final_hidden_states = self.experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
            )

        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(final_hidden_states, 0)
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(num_tokens, hidden_dim)


class Glm5NextDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Glm5NextTextConfig,
        layer_idx: int,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        is_mtp_layer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()

        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.is_moe = _is_moe(config)
        self.num_hidden_layers = config.num_hidden_layers
        self.rms_norm_eps = config.rms_norm_eps
        self.num_experts = config.n_routed_experts
        self.is_mtp_layer = is_mtp_layer
        self.mhc = config.mhc
        is_kda_layer = not is_mtp_layer and _is_kda_layer(config, layer_idx)
        self.layer_kind = "kda" if is_kda_layer else "mla"
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe

        if is_kda_layer:
            self.self_attn = Glm5NextLinearAttention(
                config=config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            # MLA layers require the latent head dims, which are guaranteed set
            # on MLA configs; narrow away the `int | None`.
            assert config.v_head_dim is not None
            assert config.kv_lora_rank is not None
            self.self_attn = Glm5NextMLAAttention(
                vllm_config=vllm_config,
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=config.kv_lora_rank,
                max_position_embeddings=config.max_position_embeddings,
                cache_config=cache_config,
                quant_config=quant_config,  # keep MLA projections quantized when checkpoint weights are quantized
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                skip_rope=config.mla_use_nope,
            )

        # MTP layers sit past the base model's hidden layers (layer_idx >=
        # num_hidden_layers), so they're outside mlp_layer_types; default them
        # to the last base layer's MLP type (sparse/MoE for these checkpoints).
        mlp_layer_types = config.mlp_layer_types
        mlp_type = (
            mlp_layer_types[layer_idx]
            if layer_idx < len(mlp_layer_types)
            else (mlp_layer_types[-1] if mlp_layer_types else "sparse")
        )
        if self.is_moe and self.num_experts is not None and mlp_type == "sparse":
            self.mlp = Glm5NextMoE(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = Glm5NextMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                reduce_results=not self.is_sequence_parallel,
                prefix=f"{prefix}.mlp",
                swiglu_limit=config.swiglu_limit,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Cached for the hot forward path (isinstance per layer per step).
        self._mlp_is_moe = isinstance(self.mlp, Glm5NextMoE)
        # In SP, the attention output projection leaves a partial sum; the
        # decoder-layer reduce_scatter after attention completes it (DSv4 pattern).
        if self.is_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._fuse_mhc_dense_norm_quant = not self._mlp_is_moe and vllm_config.lora_config is None

        if self.mhc and not is_mtp_layer:
            # mhc config
            self.mhc_num_residual_streams = config.hc_mult
            self.mhc_tau = _MHC_TAU
            self.hc_eps = config.hc_eps
            self.mhc_sinkhorn_iterations = config.hc_sinkhorn_iters
            self.mhc_post_mult_value = _MHC_POST_MULT_VALUE

            n = config.hc_mult
            d_model = n * self.hidden_size
            mix_hc = (2 + n) * n

            self.n = n
            self._mega_mhc_fallback_reason = None
            if n != _MEGA_MHC_HC_MULT:
                self._mega_mhc_fallback_reason = f"requires hc_mult=4, got {n}"
            elif not (
                _MEGA_MHC_MIN_HIDDEN_SIZE <= self.hidden_size <= _MEGA_MHC_MAX_HIDDEN_SIZE
                and self.hidden_size % _MEGA_MHC_HIDDEN_ALIGNMENT == 0
            ):
                self._mega_mhc_fallback_reason = f"unsupported hidden_size {self.hidden_size}"
            elif self.mhc_sinkhorn_iterations not in _MEGA_MHC_SUPPORTED_SINKHORN_ITERS:
                self._mega_mhc_fallback_reason = (
                    f"requires Sinkhorn iterations 0 or 20, got {self.mhc_sinkhorn_iterations}"
                )
            elif not get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMHC):
                self._mega_mhc_fallback_reason = "requires A5 hardware capability"
            elif not hasattr(torch.ops._C_ascend, "npu_mega_mhc"):
                self._mega_mhc_fallback_reason = "npu_mega_mhc binding is missing; rebuild vLLM-Ascend"
            elif not hasattr(torch.ops._C_ascend, "is_mega_mhc_available"):
                self._mega_mhc_fallback_reason = "MegaMhc availability query is missing; rebuild vLLM-Ascend"
            elif not torch.ops._C_ascend.is_mega_mhc_available():
                self._mega_mhc_fallback_reason = (
                    "CANN MegaMhc symbols are missing or from different libraries; ops-transformer PR16270+ is required"
                )
            self._use_mega_mhc = self._mega_mhc_fallback_reason is None
            self.register_buffer("_input_layernorm_weight_fp32", None, persistent=False)
            self.register_buffer("_post_attention_layernorm_weight_fp32", None, persistent=False)

            # attn hc
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, d_model, dtype=torch.float32))
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

            # ffn hc
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, d_model, dtype=torch.float32))
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

    @torch.inference_mode()
    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        """Cache FP32 norm weights and refill them in place after weight reloads."""
        if not getattr(self, "_use_mega_mhc", False):
            return
        for norm, buffer_name in (
            (self.input_layernorm, "_input_layernorm_weight_fp32"),
            (self.post_attention_layernorm, "_post_attention_layernorm_weight_fp32"),
        ):
            weight_fp32 = norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
            cached_weight = getattr(self, buffer_name, None)
            if cached_weight is not None:
                cached_weight.copy_(weight_fp32)
            elif buffer_name in self._buffers:
                setattr(self, buffer_name, weight_fp32)
            else:
                self.register_buffer(buffer_name, weight_fp32, persistent=False)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        # 70B or MTP layers: KDA + MoE without HC.
        if not self.mhc or self.is_mtp_layer:
            mtp_sequence_parallel = self.is_mtp_layer and self.is_sequence_parallel
            if mtp_sequence_parallel:
                hidden_states = sp_shard(pad_sequence_parallel_tokens(hidden_states))
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

            if mtp_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]

            attn_output = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
            if mtp_sequence_parallel:
                attn_output = sp_reduce_scatter(pad_sequence_parallel_tokens(attn_output))
            hidden_states, residual = self.post_attention_layernorm(attn_output, residual=residual)
            if self._mlp_is_moe:
                hidden_states = self.mlp(hidden_states, already_sequence_parallel=mtp_sequence_parallel)
            else:
                hidden_states = self.mlp(hidden_states)
            if self.is_mtp_layer:
                if mtp_sequence_parallel:
                    # Restore MTP's full-token output contract, gathering both
                    # inputs to shared_head's fused add + RMSNorm together.
                    combined_states = torch.cat([hidden_states, residual], dim=-1)
                    combined_states = sp_all_gather(combined_states)[: positions.shape[0]]
                    hidden_states, residual = combined_states.split(self.hidden_size, dim=-1)
                    residual = residual.contiguous()
                # Return the unsummed pair: the MTP caller feeds it straight
                # into shared_head's fused_add_rms_norm (one kernel instead of
                # a separate residual-add + norm). The sum itself is unchanged
                # (fp32-accumulated inside the fused kernel).
                return hidden_states, residual, None, None
            hidden_states = residual + hidden_states
            return hidden_states, residual, None, None

        # mHC start. `post`/`comb` carry the previous layer's deferred
        # hc_post inputs (its ffn-pre outputs); apply the existing HcPost and
        # HcPre kernels before attention. Layer 0 has no incoming state.
        x = hidden_states
        if post is None:
            if self.layer_idx == 0:
                x = hc_expand(x, self.n)
            residual = x
            post, comb, x = self.hc_pre(
                x,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
            )
        else:
            residual, post, comb, x = self.hc_post_pre(
                x,
                residual,
                post,
                comb,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
                norm_weight_fp32=self._input_layernorm_weight_fp32,
            )

        # Attention needs the full token sequence; mHC above ran on the SP
        # shard. Gather for attention, scatter back afterward (DSv4 pattern).
        if self.is_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]

        x = self.self_attn(
            hidden_states=x,
            positions=positions,
        )

        if self.is_sequence_parallel:
            x = sp_reduce_scatter(pad_sequence_parallel_tokens(x))

        # Apply post-attention mixing, pre-FFN mixing, then input RMSNorm.
        residual, post, comb, x = self.hc_post_pre(
            x,
            residual,
            post,
            comb,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_weight=self.post_attention_layernorm.weight.data,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
            norm_linear=self.mlp.gate_up_proj if self._fuse_mhc_dense_norm_quant else None,
            norm_weight_fp32=self._post_attention_layernorm_weight_fp32,
        )

        # Fully Connected
        if self._mlp_is_moe:
            x = self.mlp(x, already_sequence_parallel=self.is_sequence_parallel)
        else:
            x = self.mlp(x)

        # mHC end. The last mHC layer materializes its final hc_post (nothing
        # to fuse with) then contracts; every other layer defers its hc_post to
        # the next layer's pre, returning the state.
        if self.layer_idx == self.num_hidden_layers - 1:
            x = self.hc_post(x, residual, post, comb)
            x = hc_contract(x, self.n)
            return x, None, None, None

        return x, residual, post, comb

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        norm_linear: MergedColumnParallelLinear | None = None,
    ):
        layer_input, post_mix, res_mix = torch.ops._C_ascend.npu_hc_pre_v2(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            self.n,
            self.mhc_sinkhorn_iterations,
            self.rms_norm_eps,
            self.hc_eps,
        )
        # HcPre uses 2 * sigmoid for post mixing; retain the model's scale.
        if self.mhc_post_mult_value != 2.0:
            post_mix = post_mix * (self.mhc_post_mult_value / 2.0)
        if norm_weight is not None:
            layer_input = maybe_fused_rms_norm_quant(layer_input, norm_weight, norm_eps, norm_linear)
        return post_mix.unsqueeze(-1), res_mix, layer_input

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        return torch.ops._C_ascend.npu_hc_post(
            x.unsqueeze(0), residual.unsqueeze(0), post.squeeze(-1).unsqueeze(0), comb.unsqueeze(0)
        ).squeeze(0)

    def hc_post_pre(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        norm_linear: MergedColumnParallelLinear | None = None,
        norm_weight_fp32: torch.Tensor | None = None,
    ):
        if (
            getattr(self, "_use_mega_mhc", False)
            and norm_weight is not None
            and x.dtype == torch.bfloat16
            and residual.dtype == x.dtype
        ):
            if norm_weight_fp32 is None:
                norm_weight_fp32 = norm_weight if norm_weight.dtype == torch.float32 else norm_weight.float()
            return torch.ops._C_ascend.npu_mega_mhc(
                x,
                residual,
                post,
                comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight_fp32,
                self.n,
                self.mhc_sinkhorn_iterations,
                norm_eps,
                self.rms_norm_eps,
                self.hc_eps,
                self.mhc_post_mult_value,
            )
        residual = self.hc_post(x, residual, post, comb)
        post, comb, layer_input = self.hc_pre(
            residual,
            hc_fn,
            hc_scale,
            hc_base,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_linear=norm_linear,
        )
        return residual, post, comb, layer_input


class Glm5NextModel(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        _validate_supported_config(config)
        self.config = config

        self.vocab_size = config.vocab_size
        self.device = current_platform.device_type

        self.is_v32 = config.index_topk is not None
        if self.is_v32:
            topk_tokens = config.index_topk
            assert topk_tokens is not None
            # Reserve room for the incomplete pool tail.
            kpool = config.index_kpool
            assert kpool is not None
            buffer_width = topk_tokens + (kpool - 1 if kpool > 1 else 0)
            # Sparse MLA tiles top-k in 128 columns; padded slots remain masked.
            sparse_topk_block_n = 128
            buffer_width = ((buffer_width + sparse_topk_block_n - 1) // sparse_topk_block_n) * sparse_topk_block_n
            # Align to 128 for Sparse MLA, but keep padding columns as -1 so
            # MTP skip_topk reuse never feeds uninitialized indices into QSFA
            # after TP indexer row sharding.
            topk_indices_buffer = torch.full(
                (vllm_config.scheduler_config.max_num_batched_tokens, buffer_width),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            # Full-MLA config (no kpool sparse indexer): no topk buffer.
            topk_indices_buffer = None

        # Load the target embedding on the last PP stage before draft sharing.
        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str):
            layer_idx = int(prefix.rsplit(".", 1)[1])
            return Glm5NextDecoderLayer(
                vllm_config=vllm_config,
                config=config,
                layer_idx=layer_idx,
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )
        # The active slice is fixed after construction; cache it so forward
        # doesn't rebuild the slice (a fresh list) every step.
        self._active_layers = self.layers[self.start_layer : self.end_layer]
        _log_mega_mhc_status(self._active_layers)

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.is_sequence_parallel = vllm_config.parallel_config.use_sequence_parallel_moe
        if self.is_sequence_parallel and get_pp_group().world_size > 1:
            # SP shards the activations once per TP rank and sp_shard is not
            # idempotent, so crossing a PP boundary would re-shard an already
            # sharded tensor. Keep the two features mutually exclusive.
            raise NotImplementedError(
                "Sequence parallelism (use_sequence_parallel_moe) is not supported together with "
                "pipeline parallelism for GLM-5.3-Flash."
            )

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, "num_attention_heads must be divisible by world_size"

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _aux_hidden_state(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
    ) -> torch.Tensor:
        """Completed residual stream entering a layer, as one hidden vector.

        mHC layers defer their final ``hc_post`` into the next layer's fused
        pre-op, so ``hidden_states`` holds the raw layer output while the
        widened stream is completed here and contracted back to
        ``hidden_size``. Non-mHC layers already return the summed stream.
        """
        if post is None:
            return hidden_states
        assert residual is not None and comb is not None
        completed = torch.ops._C_ascend.npu_hc_post(
            hidden_states.unsqueeze(0),
            residual.unsqueeze(0),
            post.squeeze(-1).unsqueeze(0),
            comb.unsqueeze(0),
        ).squeeze(0)
        return hc_contract(completed, self.config.hc_mult)

    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        if not vllm_version_is("0.33.0"):
            return
        for layer in self._active_layers:
            layer.process_weights_after_loading(act_dtype)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        """Placeholder inputs for PP ranks > 0 (profiling / dummy runs).

        The tensors must mirror exactly what the previous rank sends. With mHC
        the per-token stream stays 2D while ``residual`` carries the ``n``
        hyper-connection streams, and the deferred hc_post state travels as
        ``post`` / ``comb`` (FP32, matching the hc_pre kernel outputs).
        Non-mHC configs only ship ``hidden_states`` / ``residual``.
        """
        config = self.config
        if not config.mhc:
            return IntermediateTensors(
                {
                    "hidden_states": torch.zeros((batch_size, config.hidden_size), dtype=dtype, device=device),
                    "residual": torch.zeros((batch_size, config.hidden_size), dtype=dtype, device=device),
                }
            )
        n = config.hc_mult
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros((batch_size, config.hidden_size), dtype=dtype, device=device),
                "residual": torch.zeros((batch_size, n, config.hidden_size), dtype=dtype, device=device),
                "post": torch.zeros((batch_size, n, 1), dtype=torch.float32, device=device),
                "comb": torch.zeros((batch_size, n, n), dtype=torch.float32, device=device),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        pp_group = get_pp_group()
        if pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
            post = None
            comb = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            # Continue the previous rank's deferred mHC state so this rank's
            # first layer runs hc_post_pre, identical to the single-stage math.
            post = intermediate_tensors["post"] if self.config.mhc else None
            comb = intermediate_tensors["comb"] if self.config.mhc else None

        full_num_tokens = positions.shape[0]
        if self.is_sequence_parallel:
            hidden_states = sp_shard(pad_sequence_parallel_tokens(hidden_states))

        aux_hidden_states: list[torch.Tensor] = []
        if pp_group.is_first_rank and 0 in self.aux_hidden_state_layers:
            aux_hidden_state = hidden_states
            if self.is_sequence_parallel:
                aux_hidden_state = sp_all_gather(aux_hidden_state)[:full_num_tokens]
            aux_hidden_states.append(aux_hidden_state)

        # EagleModelMixin assigns a boundary snapshot to the preceding stage.
        # Complete the deferred mHC state before gathering token shards.
        for layer_idx, layer in enumerate(self._active_layers, start=self.start_layer):
            hidden_states, residual, post, comb = layer(positions, hidden_states, residual, post, comb)
            if layer_idx + 1 in self.aux_hidden_state_layers:
                aux_hidden_state = self._aux_hidden_state(hidden_states, residual, post, comb)
                if self.is_sequence_parallel:
                    aux_hidden_state = sp_all_gather(aux_hidden_state)[:full_num_tokens]
                aux_hidden_states.append(aux_hidden_state)

        if not pp_group.is_last_rank:
            # Ship the deferred mHC state produced by this rank's last layer so
            # the next stage can continue exactly where this one stopped.
            tensors = {"hidden_states": hidden_states, "residual": residual}
            if self.config.mhc:
                tensors["post"] = post
                tensors["comb"] = comb
            tensors.update(self.pack_local_aux_hidden_states(aux_hidden_states))
            return IntermediateTensors(tensors)

        if self.is_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        hidden_states = self.norm(hidden_states)
        aux_hidden_states = self.collect_remote_aux_hidden_states(intermediate_tensors) + aux_hidden_states
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    # Entries are (name, weight) or (name, weight, kwargs); the optional third
    # element carries per-weight loader arguments used by the fused FP8 paths.
    def load_weights(self, weights: Iterable[tuple[Any, ...]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".conv1d", ".q_conv1d", 0),
            (".conv1d", ".k_conv1d", 1),
            (".conv1d", ".v_conv1d", 2),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
            # MLA: fuse q_a_proj and kv_a_proj_with_mqa
            (".fused_qkv_a_proj", ".q_a_proj", 0),
            (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
            # Indexer: fuse wk and weights_proj
            (".wk_weights_proj", ".wk", 0),
            (".wk_weights_proj", ".weights_proj", 1),
            # KDA: merge q, k, v, b, f_a, g_a projections into one GEMM
            (".in_proj_qkvbfg_a", ".q_proj", 0),
            (".in_proj_qkvbfg_a", ".k_proj", 1),
            (".in_proj_qkvbfg_a", ".v_proj", 2),
            (".in_proj_qkvbfg_a", ".b_proj", 3),
            (".in_proj_qkvbfg_a", ".f_a_proj", 4),
            (".in_proj_qkvbfg_a", ".g_a_proj", 5),
        ]
        if _is_moe(self.config):
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            num_redundant_experts = next(
                (
                    layer.mlp.n_redundant_experts
                    for layer in self.layers
                    if isinstance(layer, Glm5NextDecoderLayer) and isinstance(layer.mlp, Glm5NextMoE)
                ),
                0,
            )
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.config.n_routed_experts,
                num_redundant_experts=num_redundant_experts,
            )
        else:
            expert_params_mapping = []
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # Reordering loaders can split an FP8 indexer wk weight/scale pair
        # across load_weights() calls; keep the pending buffer on the model.
        _pending_wk_fp8 = getattr(self, "_pending_indexer_wk_fp8", {})
        self._pending_indexer_wk_fp8 = _pending_wk_fp8

        for args in weights:
            name, loaded_weight = args[:2]
            kwargs: dict = args[2] if len(args) > 2 else {}
            if "rotary_emb.inv_freq" in name:
                continue

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue

            # Skip both halves of a non-local FP8 pair before buffering either.
            if "indexer.wk." in name and is_pp_missing_parameter(name, self):
                continue

            # Handle FP8 indexer WK: dequantize to BF16 for fusion with
            # weights_proj into wk_weights_proj.
            if _try_load_fp8_indexer_wk(
                name,
                loaded_weight,
                _pending_wk_fp8,
                params_dict,
                loaded_params,
            ):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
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
                name_mapped = name.replace(weight_name, param_name)
                # QKV fusion: skip if fused module doesn't exist in model
                if param_name == ".fused_qkv_a_proj" and name_mapped not in params_dict:
                    continue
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
                for param_name, weight_name, expert_id, expert_shard_id in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = param.weight_loader
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        continue
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict and not _is_linear_attn(self.config):  # noqa: E501
                        continue
                    # Remapping the name of FP8 kv-scale.
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is None:
                        continue
                    name = remapped_name
                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight, **kwargs)
            loaded_params.add(name)
        return loaded_params


class Glm5NextForCausalLM(nn.Module, HasInnerState, SupportsPP, DeepseekV2MixtureOfExperts, IsHybrid, SupportsEagle3):
    supports_replayssm: ClassVar[Literal[True]] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = Glm5NextModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(self.config.vocab_size, scale=_LOGIT_SCALE)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self.set_moe_parameters()

    def set_moe_parameters(self):
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if isinstance(layer.mlp, Glm5NextMoE):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def set_embedding_num_tokens_padded(self, num_tokens_padded: int) -> None:
        # MRV2 prepares embeddings before ForwardContext is available.
        # Use the current PCP batch span instead of the static token capacity.
        if not isinstance(self.model.embed_tokens, PPMissingLayer):
            self.model.embed_tokens.set_embedding_num_tokens_padded(num_tokens_padded)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = get_kda_parallel_size(parallel_config)
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_num_heads,
            hf_config.linear_head_dim,
            conv_kernel_size=hf_config.linear_conv_kernel_dim,
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        if vllm_version_is("0.33.0"):
            self.model.process_weights_after_loading(act_dtype)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextMultiModalProcessor,
    info=Glm5NextProcessingInfo,
    dummy_inputs=Glm4vDummyInputsBuilder,
)
class Glm5NextForConditionalGeneration(Glm4vForConditionalGeneration, HasInnerState, IsHybrid, SupportsEagle3):
    supports_replayssm: ClassVar[Literal[True]] = True
    # The text model (KDA + dense-MLA + MoE) is a hybrid mamba model. The
    # multimodal wrapper must declare the same interfaces so vLLM treats it as
    # hybrid (auto-aligns mamba/attention block sizes, sizes the mamba state
    # cache); the mamba-state classmethods delegate to the text model.
    has_inner_state: ClassVar[Literal[True]] = True
    is_hybrid: ClassVar[Literal[True]] = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
            "model.visual.": "visual.",
        },
        # ModelSlim W8A8 checkpoints group the KDA forget-gate tensors under
        # ``forget_gate``; the runtime KDA module keeps those parameters flat.
        orig_to_new_substr={
            ".forget_gate.": ".",
            ".attn_hc.fn": ".hc_attn_fn",
            ".attn_hc.base": ".hc_attn_base",
            ".attn_hc.scale": ".hc_attn_scale",
            ".ffn_hc.fn": ".hc_ffn_fn",
            ".ffn_hc.base": ".hc_ffn_base",
            ".ffn_hc.scale": ".hc_ffn_scale",
        },
    )

    # NOTE: weight-prefix mapping is inherited from Glm4vForConditionalGeneration
    # (``model.visual.`` -> ``visual.``, ``model.language_model.`` ->
    # ``language_model.model.``, ``lm_head.`` -> ``language_model.lm_head.``),
    # matching the GLM-OCR / GLM-4V serialization convention. If the real
    # checkpoint's safetensors keys differ (e.g. ``language_model.model.`` with
    # no outer ``model.``), override ``hf_to_vllm_mapper`` accordingly.

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        from .model import Glm5NextForCausalLM

        return Glm5NextForCausalLM.get_mamba_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super(Glm4vForConditionalGeneration, self).__init__()
        config = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        assert multimodal_config is not None

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = multimodal_config.is_multimodal_pruning_enabled()

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Glm5NextVisionTransformer(
                config.text_config,
                config.vision_config,
                # Read eps from the VISION sub-config, not the top-level
                # `config.rms_norm_eps`: Glm5NextConfig.__getattribute__ mirrors
                # the latter onto text_config (1e-5), silently ignoring the
                # vision tower's own (1e-6) rms_norm_eps.
                norm_eps=config.vision_config.rms_norm_eps,
                # Vision tower ships BF16 weights in this fp8 checkpoint (no
                # weight_scale_inv for visual.*), so it must NOT inherit the
                # global fp8 quant_config -- doing so incorrectly quantizes
                # the tower
                # and yields NaN image features. Mirrors the MLA/KDA proj
                # pattern (quant_config=None for BF16 submodules).
                quant_config=None,
                prefix=maybe_prefix(prefix, "visual"),
                input_norm=build_mm_input_norm(self.model_config),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Glm5NextForCausalLM"],
            )

        # The language model owns the PP contract; expose it on the multimodal
        # wrapper so PP ranks > 0 can materialize placeholder intermediate
        # tensors (the vision tower only executes on the first rank).
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def set_embedding_num_tokens_padded(self, num_tokens_padded: int) -> None:
        self.language_model.set_embedding_num_tokens_padded(num_tokens_padded)

    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        if vllm_version_is("0.33.0"):
            self.language_model.process_weights_after_loading(act_dtype)

    def load_weights(self, weights: Iterable[tuple[Any, ...]]) -> set[str]:
        # The visual merger's down_proj already contains the exported rotation.
        # Ignore the standalone QuaRot tensor to avoid applying it a second time.
        loader = AutoWeightsLoader(self)
        mapper = self.hf_to_vllm_mapper | WeightsMapper(orig_to_new_prefix={"rot.": None})
        return loader.load_weights(weights, mapper=mapper)

    def get_encoder_cudagraph_config(self):
        # This vision tower does not produce the absolute position embedding
        # buffer used by GLM4V.
        config = super().get_encoder_cudagraph_config()
        config.buffer_keys = [k for k in config.buffer_keys if k != "pos_embeds"]
        return config


def get_spec_layer_idx_from_weight_name(config: Glm5NextTextConfig, weight_name: str) -> int | None:
    if hasattr(config, "num_nextn_predict_layers") and (config.num_nextn_predict_layers > 0):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_nextn_predict_layers):
            if weight_name.startswith(f"model.layers.{layer_idx + i}.") or weight_name.startswith(
                f"layers.{layer_idx + i}."
            ):
                return layer_idx + i
    return None


def _try_load_fp8_indexer_wk(name, tensor, buf, params_dict, loaded_params):
    if "indexer.wk." not in name or "wk_weights" in name:
        return False
    is_weight = name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn
    is_scale = "weight_scale_inv" in name
    if not is_weight and not is_scale:
        return False
    layer_prefix = name.rsplit(".wk.", 1)[0]
    entry = buf.setdefault(layer_prefix, {})
    entry["weight" if is_weight else "scale"] = tensor
    if "weight" not in entry or "scale" not in entry:
        return True

    weight_fp8, scale_inv = entry["weight"], entry["scale"]
    del buf[layer_prefix]
    block_size = weight_fp8.shape[1] // scale_inv.shape[1]
    weight_bf16 = scaled_dequantize(
        weight_fp8,
        scale_inv,
        group_shape=GroupShape(block_size, block_size),
        out_dtype=torch.bfloat16,
    )

    fused_name = f"{layer_prefix}.wk_weights_proj.weight"
    param = params_dict[fused_name]
    param.weight_loader(param, weight_bf16, 0)
    loaded_params.add(fused_name)
    return True
