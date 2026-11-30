# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 model adapters for vLLM 0.27 on Ascend.

vLLM owns Kimi's configuration, multimodal processor, weight mappings, and
model-level forward contract.  This module composes those upstream pieces with
the generic MLA/MoE implementation and the Ascend KDA backend.
"""

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from typing import Any, TypeVar, cast

import torch
import vllm.envs as envs
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLAAttention
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.model_executor.models.kimi_k25_vit import (
    KimiK25MultiModalProjector,
    MoonViT3dPretrainedModel,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    init_vllm_registered_model,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.kimi_k3.amd.linear import (
    KimiDecoderLayer as UpstreamKimiDecoderLayer,
)
from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM as UpstreamKimiLinearForCausalLM
from vllm.models.kimi_k3.amd.linear import KimiLinearModel as UpstreamKimiLinearModel
from vllm.models.kimi_k3.amd.linear import (
    KimiMLAAttention as UpstreamKimiMLAAttention,
)
from vllm.models.kimi_k3.amd.linear import (
    KimiMLP,
    KimiRoutedOutputTransform,
)
from vllm.models.kimi_k3.amd.model import (
    KimiK3ForConditionalGeneration as UpstreamKimiK3ForConditionalGeneration,
)
from vllm.models.kimi_k3.common.mm_preprocess import (
    KimiK3DummyInputsBuilder,
    KimiK3MultiModalProcessor,
    KimiK3ProcessingInfo,
)
from vllm.models.kimi_k3.nvidia.model import (
    KimiLinearModel as UpstreamPackedKimiLinearModel,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv

from vllm_ascend import envs as ascend_envs
from vllm_ascend.ascend_config import get_ascend_config, is_kimi_c8_config
from vllm_ascend.ascend_forward_context import register_kimi_moe_quant_type
from vllm_ascend.attention.utils import mark_fused_preprocess_weights
from vllm_ascend.core.kv_cache_interface import uses_kimi_k31_bf16_cache, uses_kimi_k31_gqa_draft
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedSparseSituAndMul
from vllm_ascend.ops.kda_parallel import KDARowParallelLinear, get_kda_parallel_size, get_kda_state_shape
from vllm_ascend.ops.kimi_attn_res import (
    AttnResBackend,
    AttnResQueryPlan,
    load_attn_res_fused_ops,
    resolve_attn_res_mode,
)
from vllm_ascend.ops.kimi_kda import (
    AscendKimiK3DeltaAttention as AscendKimiK3DeltaAttentionBase,
)
from vllm_ascend.ops.kimi_situ import initialize_kimi_situ_ops
from vllm_ascend.ops.linear_op import KimiOProjMMReduceScatterOp
from vllm_ascend.ops.rotary_embedding import kimi_k31_rope_cache_length
from vllm_ascend.ops.triton.flash_attention_output import register_flash_attention_gate_warmup
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.utils import (
    get_rotation_path,
    is_950,
    model_uses_kpool_indexer,
    shared_experts_calculation_stream,
    should_reuse_topk,
)
from vllm_ascend.worker.v2.pp_transport import (
    PPTransportDataType,
    add_pp_transport_tensors,
    get_pp_transport_tensors,
)
from vllm_ascend.worker.v2.pp_transport import (
    make_empty_intermediate_tensors as make_pp_empty_intermediate_tensors,
)


class AscendKimiK3RoutedLinear(ReplicatedLinear):
    """Dispatch eager Kimi K3 MXFP8 projections through single-group GMM."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MXFP8 NZ weights need a leading single-group dimension before the
        # format cast so GroupedMatmulWeightNz receives its 5-D contract.
        self._single_group_gmm_nz = True

    @staticmethod
    def apply_projection(
        layer: nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select GMM for eager Kimi K3 QKV and routed down/up projections.

        This normally covers prefill; graph-mode decode keeps the existing
        quantization apply path. Eager decode uses the same eligibility check.
        MRV2 captures FULL graphs with runtime mode NONE, so also check the
        device stream before selecting an eager-only operator.
        Compiled projections use QMM without tracing the NPU capture query.
        """
        quant_method = layer.quant_method
        inner_method = getattr(quant_method, "quant_method", quant_method)
        if isinstance(x, PreparedLinearInput):
            can_use_gmm = x.quantized.ndim == 2 and x.scale is not None
        elif isinstance(x, tuple):
            can_use_gmm = x[0].ndim == 2
        else:
            can_use_gmm = x.ndim == 2
        if (
            bias is None
            and isinstance(inner_method, AscendW8A8MXFP8DynamicLinearMethod)
            and is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
            and not torch.compiler.is_compiling()
            and not torch.npu.is_current_stream_capturing()
            and can_use_gmm
        ):
            return inner_method.apply_single_group_gmm(layer, x)
        output = quant_method.apply(layer, x, bias=bias)
        if getattr(layer, "_mxfp8_gmm_nz_layout", False) and can_use_gmm and output.dim() == 3 and output.shape[0] == 1:
            output = output.squeeze(0)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, nn.Parameter | None]:
        bias = self.bias if not self.skip_bias_add else None
        output = self.apply_projection(self, x, bias)
        if not self.return_bias:
            return output
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class AscendKimiK3DeltaAttention(AscendKimiK3DeltaAttentionBase):
    """Select the Kimi K3 projection path around the Ascend KDA backend."""

    def __init__(self, config, vllm_config, prefix: str = "") -> None:
        super().__init__(config, vllm_config, prefix)
        if self.uses_mixed_projection:
            # Keep the single-group NZ layout for the eager fused QKV path.
            # Latent MoE projections use ordinary NZ Quant Matmul instead.
            self.in_proj_qkvgfab._single_group_gmm_nz = True

    def _matmul_fused_qkv(
        self,
        qkv_input: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if self.in_proj_qkvgfab.quant_method is None:
            raise RuntimeError("KDA fused QKV quantization method is not initialized")
        return AscendKimiK3RoutedLinear.apply_projection(self.in_proj_qkvgfab, qkv_input)


def _use_attn_res_prefill_cache() -> bool:
    """Enable weight caching only for explicit pure-prefill A5 requests."""
    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return False
    for layer_metadata in metadata.values():
        prefills = getattr(layer_metadata, "num_prefills", None)
        decodes = getattr(layer_metadata, "num_decodes", None)
        if type(prefills) is not int or type(decodes) is not int or prefills <= 0 or decodes != 0:
            return False
        if getattr(layer_metadata, "spec_sequence_masks", None) is not None:
            return False
    return is_950()


class AscendKimiRoutedOutputTransform(KimiRoutedOutputTransform):
    """Fuse latent RMSNorm with A5 MXFP8 or A3 per-token INT8 quantization."""

    def __init__(self, norm: RMSNorm | None, up_proj: ReplicatedLinear) -> None:
        super().__init__(norm, up_proj)
        self._supports_mx_norm_fusion = get_current_hardware_profile().supports(
            HardwareCapability.DYNAMIC_MX_QUANT_FUSION
        ) and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
        self._supports_int8_norm_fusion = (
            get_current_hardware_profile().supports(HardwareCapability.RMS_NORM_DYNAMIC_QUANT)
            and hasattr(torch.ops._C_ascend, "npu_rms_norm_dynamic_quant")
            and get_current_vllm_config().lora_config is None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scheme = getattr(getattr(self.up_proj, "quant_method", None), "quant_method", None)
        if (
            self.norm is not None
            and self._supports_mx_norm_fusion
            and isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod)
            and scheme.group_size == 32
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] % 64 == 0
            # AscendRMSNorm reserves bias for every layer when any checkpoint
            # norm has one (e.g. the K3.1 indexer's LayerNorm). Its native
            # forward only adds that parameter after the bias loader ran.
            and (getattr(self.norm, "bias", None) is None or not getattr(self.norm, "bias_loaded", True))
        ):
            quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
                hidden_states,
                self.norm.weight,
                epsilon=self.norm.variance_epsilon,
                scale_alg=scheme.dynamic_mx_quant_scale_alg,
                dst_type=torch.float8_e4m3fn,
            )
            hidden_states, _ = self.up_proj((quantized, scale))
            return hidden_states
        if (
            self.norm is not None
            and self._supports_int8_norm_fusion
            and type(scheme) is AscendW8A8DynamicLinearMethod
            and scheme.act_quant_type == torch.int8
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and self.norm.weight.dtype == hidden_states.dtype
            and hidden_states.ndim == 2
            and hidden_states.numel() > 0
            and (getattr(self.norm, "bias", None) is None or not getattr(self.norm, "bias_loaded", True))
        ):
            # The existing INT8 kernel quantizes the FP32 norm result without
            # the split path's intermediate BF16/FP16 rounding.
            quantized, scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
                hidden_states, self.norm.weight, epsilon=self.norm.variance_epsilon
            )
            hidden_states, _ = self.up_proj(PreparedLinearInput(quantized, scale, hidden_states.dtype))
            return hidden_states
        return super().forward(hidden_states)


class AscendKimiMLP(KimiMLP):
    """Keep TP-sharded dense weights compatible with sequence-sharded tokens."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act=hidden_act,
            quant_config=quant_config,
            reduce_results=False if use_sequence_parallel else reduce_results,
            prefix=prefix,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
        )
        self.use_sequence_parallel = use_sequence_parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_sequence_parallel:
            # All weight shards must operate on the same tokens. Reducing
            # different sequence shards would mix live and padding rows.
            x = sp_all_gather(x)
        x = super().forward(x)
        if self.use_sequence_parallel:
            x = sp_reduce_scatter(x)
        return x


_WeightT = TypeVar("_WeightT", bound=tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]])


def load_eplb_expert_weights(
    model: nn.Module,
    weights: Iterable[_WeightT],
    num_redundant_experts: int,
    map_weight_name: Callable[[str], str | None] | None = None,
) -> Iterable[_WeightT]:
    """Stream expert weights according to the complete initial EPLB layout.

    Upstream Kimi loaders stop at the first matching expert mapping, so simply
    adding redundant entries to that mapping would leave replicas uninitialized.
    Remap the first logical-expert-count slots for the upstream loader and load
    the remaining slots directly. MRV2 can place replicas in either range.
    """
    if not num_redundant_experts or not model.config.is_moe:
        yield from weights
        return

    params_dict = dict(model.named_parameters())
    expert_mapping = fused_moe_make_expert_params_mapping(
        model,
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
        num_experts=model.config.num_experts,
        num_redundant_experts=num_redundant_experts,
    )
    experts_unpacked = not any(name.endswith("w13_weight_packed") for name in params_dict)
    for args in weights:
        checkpoint_name = cast(str, args[0])
        name = map_weight_name(checkpoint_name) if map_weight_name else checkpoint_name
        handled = False
        if name is not None:
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")
            for param_name, weight_name, expert_id, shard_id in expert_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if mapped_name not in params_dict:
                    continue
                handled = True
                if expert_id < model.config.num_experts:
                    # The upstream mapping is identity and still owns loaded
                    # parameter tracking and MTP checkpoint validation.
                    logical_id = weight_name.split(".", 2)[1]
                    physical_name = checkpoint_name.replace(f"experts.{logical_id}.", f"experts.{expert_id}.")
                    yield cast(_WeightT, (physical_name, *args[1:]))
                else:
                    param = params_dict[mapped_name]
                    param.weight_loader(param, args[1], mapped_name, expert_id=expert_id, shard_id=shard_id)
        if not handled:
            yield args


def is_moe_layer_idx(config, layer_idx: int) -> bool:
    """Whether the Kimi layer at ``layer_idx`` hosts routed experts."""
    return bool(
        config.is_moe
        and config.num_experts is not None
        and layer_idx >= config.first_k_dense_replace
        and layer_idx % config.moe_layer_freq == 0
    )


def _get_kimi_router_stream(vllm_config: VllmConfig) -> torch.npu.Stream | None:
    if not get_ascend_config().multistream_overlap_shared_expert:
        return None
    if not hasattr(vllm_config, "_kimi_router_stream"):
        vllm_config._kimi_router_stream = torch.npu.Stream()
    return vllm_config._kimi_router_stream


class AscendKimiMoE(nn.Module):
    """Kimi K3 MoE assembled from the standard vLLM MoE interfaces."""

    def __init__(
        self,
        *,
        config,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None

        parallel_config = vllm_config.parallel_config
        num_redundant_experts = parallel_config.eplb_config.num_redundant_experts if parallel_config.enable_eplb else 0

        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = routed_expert_hidden_size or hidden_size
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_shared_experts = config.num_shared_experts
        activation_situ_beta = config.activation_situ_beta if config.hidden_act == "situ" else None
        activation_situ_linear_beta = config.activation_situ_linear_beta if config.hidden_act == "situ" else None

        if config.hidden_act == "situ" and get_current_hardware_profile().supports(
            HardwareCapability.CANN_MEGAMOE_MXFP
        ):
            initialize_kimi_situ_ops()

        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32))

        if self.num_shared_experts is not None:
            self.shared_experts = KimiMLP(
                hidden_size=hidden_size,
                intermediate_size=moe_intermediate_size * self.num_shared_experts,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
            if (
                config.hidden_act == "situ"
                and activation_situ_linear_beta is not None
                and get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP)
            ):
                self.shared_experts.act_fn = AscendSharedSparseSituAndMul(
                    self.shared_experts.act_fn.beta,
                    self.shared_experts.act_fn.linear_beta,
                )
        else:
            self.shared_experts = None

        latent_quant_config = quant_config if quant_config is not None and quant_config.get_name() == "ascend" else None
        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_up_proj: ReplicatedLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            # Match recipes: use Quant Matmul in both warmup and graph capture.
            # Ordinary ReplicatedLinear keeps the logical weight [K, N] before
            # the configured NZ conversion, without a singleton GMM dimension.
            self.routed_expert_down_proj = ReplicatedLinear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=latent_quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps) if self.latent_moe_use_norm else None
            )
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                hidden_size,
                bias=False,
                quant_config=latent_quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
            self.routed_output_transform = AscendKimiRoutedOutputTransform(
                self.routed_expert_norm,
                self.routed_expert_up_proj,
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
            renormalize=config.moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_input_transform=self.routed_expert_down_proj,
            routed_output_transform=self.routed_output_transform,
            is_sequence_parallel=use_sequence_parallel,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=num_redundant_experts,
        )

        # Keep routing and stream decisions inside the runtime MoE op. The
        # gate remains registered only here for checkpoint compatibility.
        object.__setattr__(self.experts, "_kimi_gate", self.gate)
        object.__setattr__(
            self.experts,
            "_kimi_router_stream",
            _get_kimi_router_stream(vllm_config),
        )
        if self.shared_experts is not None and get_ascend_config().multistream_overlap_shared_expert:
            # Share a communication stream across this model's MoE layers;
            # keep it separate from both Router and shared Cube/Vector work.
            if not hasattr(vllm_config, "_kimi_shared_compute_stream"):
                vllm_config._kimi_shared_compute_stream = shared_experts_calculation_stream()
            if not hasattr(vllm_config, "_kimi_shared_comm_stream"):
                vllm_config._kimi_shared_comm_stream = torch.npu.Stream()
            object.__setattr__(self.experts, "_kimi_shared_comm_stream", vllm_config._kimi_shared_comm_stream)

        # Use the factory's validated counts, including its effective EP size.
        moe_config = self.experts.moe_config
        self.n_routed_experts = num_experts
        self.n_logical_experts = moe_config.num_logical_experts
        self.n_physical_experts = moe_config.num_experts
        self.n_local_physical_experts = moe_config.num_local_experts
        self.n_redundant_experts = num_redundant_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router_logits=hidden_states,
        )
        return final_hidden_states.view(num_tokens, hidden_size)


class AscendKimiMLAAttention(UpstreamKimiMLAAttention):
    """Extend vLLM's generic Kimi MLA only for DSpark RoPE metadata."""

    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        use_output_gate: bool,
        use_rope: bool,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        non_causal_multi_token_decode: bool = False,
        disable_mlapo: bool = False,
    ) -> None:
        upstream_config = copy(config)
        upstream_config.mla_use_output_gate = use_output_gate
        super().__init__(
            config=upstream_config,
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            use_nope=True,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        attention_layer = self._attention_layer
        if disable_mlapo:
            attention_layer.impl.enable_mlapo = False
            mark_fused_preprocess_weights(attention_layer.impl)
        if not use_rope and not non_causal_multi_token_decode:
            return

        rotary_emb = None
        if use_rope:
            rope_parameters = dict(config.rope_parameters)
            if rope_parameters["rope_type"] != "default":
                rope_parameters["rope_type"] = (
                    "deepseek_yarn" if rope_parameters.get("apply_yarn_scaling", True) else "deepseek_llama_scaling"
                )
            rotary_emb = get_rope(
                qk_rope_head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=False,
            )
            if rope_parameters["rope_type"] == "deepseek_yarn":
                scaling_factor = float(rope_parameters["factor"])
                mscale_all_dim = float(rope_parameters.get("mscale_all_dim", 0.0))
                if scaling_factor > 1 and mscale_all_dim:
                    mscale = 0.1 * mscale_all_dim * math.log(scaling_factor) + 1.0
                    self.scaling *= mscale * mscale

        # The upstream Kimi module has already constructed the platform-
        # registered MLA wrapper, including all projections and weight loaders.
        # Configure that existing Ascend attention layer for DSpark instead of
        # constructing and registering a second wrapper with the same prefix.
        attention_layer.scale = self.scaling
        attention_layer.non_causal_multi_token_decode = non_causal_multi_token_decode
        attention_layer.impl.scale = float(self.scaling)
        attention_layer.impl.rotary_emb = rotary_emb
        attention_layer.impl.use_mla_rope = use_rope
        if getattr(attention_layer.impl, "is_draft_cache", False):
            attention_layer.impl.non_causal_multi_token_decode = non_causal_multi_token_decode
            attention_layer.impl.use_flashmla = attention_layer.impl._can_use_flashmla()

    @property
    def _attention_layer(self):
        return self.mla_attn.mla_attn

    @property
    def is_vl_first_layer(self) -> bool:
        return self.mla_attn.is_vl_first_layer

    @property
    def layer_name(self) -> str:
        return self._attention_layer.layer_name

    @property
    def impl(self):
        return self._attention_layer.impl

    @property
    def kv_cache(self):
        return self._attention_layer.kv_cache

    @kv_cache.setter
    def kv_cache(self, value):
        self._attention_layer.kv_cache = value

    @property
    def kv_cache_dtype(self):
        return self._attention_layer.kv_cache_dtype

    @property
    def _k_scale(self):
        return self._attention_layer._k_scale

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)


def _needs_topk_indices_buffer(config, vllm_config) -> bool:
    if getattr(config, "dsa_config", None) is None:
        return False
    if not (
        vllm_config.use_v2_model_runner
        and uses_kimi_k31_gqa_draft(vllm_config)
        and uses_kimi_k31_bf16_cache(vllm_config)
        and vllm_config.parallel_config.pipeline_parallel_size == 1
        and vllm_config.attention_config.backend is None
        and not getattr(vllm_config.attention_config, "backend_per_kind", None)
        and not model_uses_kpool_indexer(vllm_config.model_config)
        and not get_ascend_config().sparse_kv_offload_config.enabled
    ):
        return True
    from vllm_ascend.attention.sfa_v1 import sfa_index_cache_enabled

    # In this backend each indexer returns its own top-k to attention. The
    # model-wide buffer is only needed to pass those results between layers.
    return sfa_index_cache_enabled(vllm_config.model_config) or any(
        config.is_dsa_layer(i) and should_reuse_topk(config, i) for i in range(config.num_hidden_layers)
    )


class AscendKimiDSAAttention(AscendKimiMLAAttention):
    """Kimi projections and output gate on the shared GLM/DeepSeek SFA stack."""

    def __init__(self, config, vllm_config: VllmConfig, prefix: str, topk_indices_buffer) -> None:
        # This constructor is patched by Ascend: it builds the same indexer,
        # cache layers, MLA wrapper, and sparse backend used by GLM DSA.
        rope_length = (
            kimi_k31_rope_cache_length(config, vllm_config)
            if uses_kimi_k31_gqa_draft(vllm_config)
            else config.max_position_embeddings
        )
        DeepseekV2MLAAttention.__init__(
            self,
            vllm_config=vllm_config,
            config=copy(config),
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=rope_length,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
        )
        if config.mla_use_output_gate:
            self.g_proj = ColumnParallelLinear(
                config.hidden_size,
                config.num_attention_heads * config.v_head_dim,
                bias=False,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.g_proj",
            )
            self.impl.g_proj = self.g_proj
            # The shared SFA backend was constructed before this Kimi gate.
            # Register its layout now, inside the model-construction window.
            register_flash_attention_gate_warmup(
                vllm_config.model_config.dtype, self.impl.local_num_heads * config.v_head_dim
            )


class AscendKimiDecoderLayer(UpstreamKimiDecoderLayer):
    """Upstream Kimi decoder structure with Ascend attention backends."""

    def __init__(
        self,
        config,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        """Select KDA or no-RoPE MLA and configure the layer residual path."""
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.is_moe = config.is_moe
        self.use_sequence_parallel = use_sequence_parallel
        layer_idx = self.layer_idx
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        if config.is_kda_layer(layer_idx):
            self.self_attn = AscendKimiK3DeltaAttention(
                config,
                vllm_config,
                prefix=f"{prefix}.self_attn",
            )
        elif getattr(config, "dsa_config", None) is not None and config.is_dsa_layer(layer_idx):
            self.self_attn = AscendKimiDSAAttention(config, vllm_config, f"{prefix}.self_attn", topk_indices_buffer)
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert config.mla_use_nope is True
            self.self_attn = AscendKimiMLAAttention(
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                use_output_gate=bool(config.mla_use_output_gate),
                use_rope=False,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )

        self.is_moe_layer = is_moe_layer_idx(config, layer_idx)
        if self.is_moe_layer:
            self.block_sparse_moe = AscendKimiMoE(
                config=config,
                vllm_config=vllm_config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                use_sequence_parallel=use_sequence_parallel,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = AscendKimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=not use_sequence_parallel,
                prefix=f"{prefix}.mlp",
                use_sequence_parallel=use_sequence_parallel,
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_residuals = attn_res_block_size is not None
        if attn_res_block_size is not None:
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % attn_res_block_size == 0
            self.block_write_idx = layer_idx // attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, attn_res_block_size)
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            self.mlp_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )

        if self.use_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False

        self.fuse_o_proj_mm_reduce_scatter = self._enable_o_proj_mm_reduce_scatter(vllm_config)

    def _enable_o_proj_mm_reduce_scatter(self, vllm_config: VllmConfig) -> bool:
        if not self.use_sequence_parallel or not self.use_attn_residuals:
            return False
        # Fusion uses each PP stage's existing TP group and returns the same
        # SP token shard as the separate projection and ReduceScatter.
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE):
            return False
        if get_ascend_config().weight_nz_mode == 2:
            return False
        if vllm_config.lora_config is not None:
            return False
        o_proj = self.self_attn.o_proj
        # PCP KDA owns combined TP/PCP head shards and its own reductions.
        if isinstance(o_proj, KDARowParallelLinear):
            return False
        if KimiOProjMMReduceScatterOp.unsupported_reason(o_proj) is not None:
            return False
        o_proj.custom_op = KimiOProjMMReduceScatterOp(o_proj)
        if isinstance(self.self_attn, AscendKimiMLAAttention):
            # The MLA custom op writes into a caller-owned output buffer. Its
            # token dimension must match the fused projection's TP shard.
            self.self_attn.mla_attn.output_token_shard_size = o_proj.tp_size
        return True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        prepared_attn_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        defer_mlp_add: bool = False,
        optimize_prefill: bool = False,
        attn_res_op=None,
        **kwargs,
    ):
        if self.use_attn_residuals:
            assert residual is not None
            return self.forward_attn_residual(
                positions,
                hidden_states,
                residual,
                prepared_attn_input=prepared_attn_input,
                defer_mlp_add=defer_mlp_add,
                optimize_prefill=optimize_prefill,
                attn_res_op=attn_res_op,
            )
        return super().forward(positions, hidden_states, residual, **kwargs)

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # Ascend attention returns its output instead of filling an AMD buffer.
        return self.self_attn(positions=positions, hidden_states=hidden_states)

    def prepare_attn_residual(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        addend: torch.Tensor | None = None,
        return_materialized: bool = False,
        optimize_prefill: bool = False,
        attn_res_op=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The previous MLP add is rounded to BF16 before it becomes either a
        # DSpark raw prefix or an AttnRes input. A block boundary stores that
        # same prefix, while the mixture reads only the older valid slots.
        op = torch.ops._C_ascend.attn_res_fwd if attn_res_op is None else attn_res_op
        return op(
            prefix_sum,
            addend,
            block_residual,
            self.self_attention_res_proj.weight,
            self.self_attention_res_norm.weight,
            self.self_attention_res_norm.variance_epsilon,
            self.prev_valid_blocks,
            self.input_layernorm.weight,
            self.input_layernorm.variance_epsilon,
            self.block_write_idx if self.is_block_write_layer else -1,
            return_materialized,
            optimize_prefill=optimize_prefill,
        )

    def forward_attn_residual(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        prepared_attn_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        defer_mlp_add: bool = False,
        optimize_prefill: bool = False,
        attn_res_op=None,
    ):
        """Run each residual point through the selected add/AttnRes/RMSNorm backend."""
        if prepared_attn_input is None:
            prepared_attn_input = self.prepare_attn_residual(
                hidden_states, block_residual, optimize_prefill=optimize_prefill, attn_res_op=attn_res_op
            )
        hidden_states, prefix_sum, _ = prepared_attn_input
        if self.is_block_write_layer:
            prefix_sum = None

        if self.use_sequence_parallel and getattr(self.self_attn, "overlap_mega_kda_commit", False):
            hidden_states = self.self_attn.forward_with_all_gather(hidden_states, positions)
        else:
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)
                hidden_states = hidden_states[: positions.shape[0]]
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
        if self.use_sequence_parallel and not self.fuse_o_proj_mm_reduce_scatter:
            hidden_states = sp_reduce_scatter(hidden_states)

        mlp_valid_blocks = self.prev_valid_blocks + int(self.is_block_write_layer)
        op = torch.ops._C_ascend.attn_res_fwd if attn_res_op is None else attn_res_op
        hidden_states, prefix_sum, _ = op(
            hidden_states if prefix_sum is None else prefix_sum,
            None if prefix_sum is None else hidden_states,
            block_residual,
            self.mlp_res_proj.weight,
            self.mlp_res_norm.weight,
            self.mlp_res_norm.variance_epsilon,
            mlp_valid_blocks,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
            optimize_prefill=optimize_prefill,
        )
        mlp_output = self.mlp(hidden_states)
        if defer_mlp_add:
            # Only the enclosing model uses this contract. It materializes the
            # prefix in the next fused residual point before any aux capture,
            # or at the PP/final-output boundary before publishing a tensor.
            return prefix_sum, block_residual, mlp_output
        # Standalone decoder calls have no next residual point to absorb this.
        hidden_states, _, _ = op(
            prefix_sum,
            mlp_output,
            block_residual,
            self.mlp_res_proj.weight,
            self.mlp_res_norm.weight,
            self.mlp_res_norm.variance_epsilon,
            0,
            mix=False,
            optimize_prefill=optimize_prefill,
        )
        return hidden_states, block_residual


@support_torch_compile
class AscendKimiLinearModel(UpstreamKimiLinearModel):
    """Kimi text model assembled from the Ascend decoder layer."""

    # The Ascend forward path carries cumulative auxiliary states across PP
    # via IntermediateTensors (see pp_transport.PPTransportDataType).
    supports_aux_hidden_states_over_pp = True
    # Upstream's reserve_aux_intermediate_tensor_slots / relay_aux_hidden_states
    # read this via getattr to name and forward the receive-buffer aux slots;
    # it must equal pp_transport's transport key prefix so both sides agree.
    AUX_HIDDEN_STATE_KEY = "pp_transport_aux_hidden_states_"

    packed_modules_mapping = {
        name: list(shards) for name, shards in UpstreamPackedKimiLinearModel.packed_modules_mapping.items()
    }
    packed_modules_mapping["fused_bfg_proj"] = [
        "b_proj",
        "f_a_proj",
        "g_proj",
    ]
    packed_modules_mapping["wk_weights_proj"] = ["wk", "weights_proj"]
    # Legacy Qwen3 GQA DSpark checkpoints consume the materialized input
    # to each selected Kimi layer. MLA DSpark checkpoints consume the raw
    # prefix-sum stream used by upstream vLLM, so keep that as the default.
    dspark_aux_capture_materialized = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.attn_res_fused_ops = None
        if (
            config.attn_res_block_size is not None
            and getattr(config, "attn_res_mode", "fused") == "fused"
            and ascend_envs.VLLM_ASCEND_KIMI_K3_ATTNRES_FUSED_ENABLED
        ):
            self.attn_res_fused_ops = load_attn_res_fused_ops()
        self.attn_res_mode = resolve_attn_res_mode(config, fused_available=self.attn_res_fused_ops is not None)
        if config.attn_res_block_size is not None:
            if getattr(config, "attn_res_mode", "fused") == "fused" and self.attn_res_mode == "two_phase":
                logger.warning_once("Kimi K3 fused AttnRes unavailable or disabled; falling back to two_phase")
            logger.info("Kimi K3 AttnRes mode: %s", self.attn_res_mode)
            if self.attn_res_fused_ops is not None:
                logger.info(
                    "Kimi K3 AttnRes Update+RMSNorm fusion: %s", self.attn_res_fused_ops.update_rms_norm is not None
                )
        self.attn_res_query_plan: AttnResQueryPlan | None = None
        self.vocab_size = config.vocab_size
        # Only the last PP stage loads the drafter. Select its aux contract
        # on every stage before upstream reserves receive buffers/relay slots.
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.method == "dspark":
            draft_config = spec_config.draft_model_config.hf_config
            self.dspark_aux_capture_materialized = draft_config.model_type == "qwen3" and any(
                arch in ("DSparkDraftModel", "Qwen3DSparkModel") for arch in (draft_config.architectures or ())
            )
        # vLLM's generic MoE SP switch currently requires DP > 1. K3 also
        # needs the same rank-local token layout for the TP/EP, DP=1 topology
        # that FlashComm used before the standard SP operators were available.
        parallel_config = vllm_config.parallel_config
        # Physical expert slots appended by EPLB; load_weights needs the count
        # so the duplicated initial expert placements receive weights.
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if parallel_config.enable_eplb else 0
        )
        self.use_sequence_parallel = (
            (parallel_config.pipeline_parallel_size == 1 or vllm_config.use_v2_model_runner)
            and parallel_config.enable_expert_parallel
            and parallel_config.tensor_parallel_size > 1
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        topk_indices_buffer = (
            torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )
            if _needs_topk_indices_buffer(config, vllm_config)
            else None
        )
        if getattr(config, "dsa_config", None) is not None:
            logger.info(
                "Kimi shared top-k buffer: index_topk=%d, max_batched_tokens=%d, allocated_bytes=%d",
                config.index_topk,
                vllm_config.scheduler_config.max_num_batched_tokens,
                topk_indices_buffer.nbytes if topk_indices_buffer is not None else 0,
            )

        def get_layer(prefix: str):
            return AscendKimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                use_sequence_parallel=self.use_sequence_parallel,
                topk_indices_buffer=topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size,
                    eps=config.rms_norm_eps,
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, "num_attention_heads must be divisible by world_size"
        if is_kimi_c8_config(vllm_config):
            self._bind_c8_metadata_prelaunch()

    def _bind_c8_metadata_prelaunch(self) -> None:
        # Bind once; launch inside KDA's existing eager-break, never traced Python.
        first_kda = None
        for layer in self.layers:
            attention = getattr(layer, "self_attn", None)
            if isinstance(attention, AscendKimiK3DeltaAttention) and first_kda is None:
                first_kda = attention
            impl = getattr(attention, "impl", None)
            if getattr(impl, "kimi_c8_mode", False):
                if first_kda is not None:
                    first_kda._kimi_c8_metadata_prelaunch = impl._prelaunch_kimi_c8_metadata
                return

    def _cache_aux_pp_layout(self) -> None:
        super()._cache_aux_pp_layout()
        if (
            self.config.attn_res_block_size is None
            or not self.dspark_aux_capture_materialized
            or not model_parallel_is_initialized()
        ):
            return
        pp = get_pp_group()
        if not pp.is_first_rank:
            # A materialized state at start_layer belongs to this stage,
            # unlike the raw state emitted by the preceding stage.
            self._aux_slot_base_cached = bisect_left(self.aux_hidden_state_layers, self.start_layer)
        if pp.is_last_rank:
            self._aux_upstream_total_cached = self._aux_slot_base_cached

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        if self.config.attn_res_block_size is None:
            return super().make_empty_intermediate_tensors(batch_size, dtype, device)
        # Materialized DSpark states are captured before a layer; raw states
        # are captured after the preceding layer. Handle a PP cut at either.
        return make_pp_empty_intermediate_tensors(
            self,
            super().make_empty_intermediate_tensors,
            include_start_layer=not self.dspark_aux_capture_materialized,
        )(batch_size, dtype, device)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]]],
    ) -> set[str]:
        """Load standalone gates before upstream packed mappings and EPLB."""
        params_dict = dict(self.named_parameters())
        standalone_gate_params: set[str] = set()
        gate_mapping = (
            (".indexer.wk.", ".indexer.wk_weights_proj.", 0),
            (".indexer.weights_proj.", ".indexer.wk_weights_proj.", 1),
            (".b_proj.weight", ".fused_bfg_proj.weight", 0),
            (".f_a_proj.weight", ".fused_bfg_proj.f_a_weight", None),
            (".f_b_proj.weight", ".fused_bfg_proj.f_b_weight", None),
            (".g_proj.weight", ".fused_bfg_proj.weight", 2),
        )

        def remap_mixed_gate_weights():
            for args in weights:
                name, loaded_weight = args[:2]
                # DSA retains an independent G projection. Newer upstream
                # loaders otherwise map it to shard 2 of the two-shard Q/KV
                # projection. Match registered parameters, including scales
                # and offsets, and preserve their own TP/quantization loaders.
                # Missing PP layers and fused MLA/KDA gates stay upstream.
                if ".g_proj." in name and name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    kwargs = args[2] if len(args) > 2 else {}
                    weight_loader(param, loaded_weight, **kwargs)
                    standalone_gate_params.add(name)
                    continue
                for source, target, shard_id in gate_mapping:
                    if source not in name:
                        continue
                    mapped_name = name.replace(source, target)
                    if mapped_name in params_dict:
                        kwargs = dict(args[2]) if len(args) > 2 else {}
                        kwargs["loaded_shard_id"] = shard_id
                        yield mapped_name, loaded_weight, kwargs
                        break
                else:
                    yield args

        result = super().load_weights(
            load_eplb_expert_weights(self, remap_mixed_gate_weights(), self.n_redundant_experts)
        )
        if self.config.attn_res_block_size is not None and self.attn_res_mode != "native":
            self._prepare_attn_res_query_plan()
        return result | standalone_gate_params

    def _prepare_attn_res_query_plan(self) -> None:
        specs = []
        for layer in self.layers[self.start_layer : self.end_layer]:
            specs.append((layer.self_attention_res_proj, layer.self_attention_res_norm, layer.prev_valid_blocks))
            specs.append(
                (
                    layer.mlp_res_proj,
                    layer.mlp_res_norm,
                    layer.prev_valid_blocks + int(layer.is_block_write_layer),
                )
            )
        if get_pp_group().is_last_rank:
            specs.append(
                (
                    self.output_attn_res_proj,
                    self.output_attn_res_norm,
                    cdiv(self.end_layer, self.config.attn_res_block_size),
                )
            )
        if self.attn_res_query_plan is None:
            self.attn_res_query_plan = AttnResQueryPlan(specs)
        else:
            self.attn_res_query_plan.refresh(specs)

    def _start_flash_mla_metadata(self) -> None:
        """Start all shared FlashMLA metadata builds before the layer loop."""
        if not is_forward_context_available():
            return
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return
        started = set()
        for layer in self.layers:
            self_attn = getattr(layer, "self_attn", None)
            impl = getattr(self_attn, "impl", None)
            if impl is None or not hasattr(impl, "start_flash_mla_metadata"):
                continue
            layer_name = getattr(self_attn, "layer_name", None) or getattr(impl, "layer_name", None)
            layer_metadata = attn_metadata.get(layer_name)
            flash = (
                layer_metadata.get_external_flashmla(getattr(impl, "flash_mla_layout", None))
                if layer_metadata is not None
                else None
            )
            if (
                flash is None
                or not getattr(flash, "metadata_async", False)
                or getattr(layer_metadata, "num_decode_tokens", 0) <= 0
                or id(flash) in started
            ):
                continue
            impl.start_flash_mla_metadata(layer_metadata)
            started.add(id(flash))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        # Launch the shared metadata build before embedding, attention-residual
        # preparation, and MoE router/GMM/TopK work.  The builder owns a
        # dedicated metadata stream; attention waits on its ready event at the
        # consumer, so the MoE streams remain independent.
        self._start_flash_mla_metadata()
        if self.config.attn_res_block_size is None:
            return super().forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        full_num_tokens = positions.shape[0]
        if get_pp_group().is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        materialized_aux = self.dspark_aux_capture_materialized
        aux_hidden_states = get_pp_transport_tensors(intermediate_tensors, PPTransportDataType.AUX_HIDDEN_STATES)
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                # Every stage starts with a full-token padding mask, even
                # though only the first stage starts with full activations.
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding,
                    positions,
                )
            # Every stage starts from full-sequence tensors - the previous
            # stage closed its sequence-parallel region at the boundary -
            # and keeps its own shard afterwards, matching DeepSeek V4.
            hidden_states = sp_shard(hidden_states)
            if residual is not None:
                residual = sp_shard(residual)
            aux_hidden_states = [sp_shard(aux) for aux in aux_hidden_states]
        if not materialized_aux and get_pp_group().is_first_rank:
            aux_hidden_states = self._maybe_add_hidden_state(
                aux_hidden_states,
                self.start_layer,
                hidden_states,
                residual,
            )
        attn_res_block_num = cdiv(
            self.end_layer,
            self.config.attn_res_block_size,
        )
        block_residual = hidden_states.new_empty(
            hidden_states.size(0),
            attn_res_block_num,
            hidden_states.size(1),
        )
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        residual = block_residual

        optimize_attn_res_prefill = _use_attn_res_prefill_cache()
        attn_res_op = None
        if self.attn_res_mode != "native":
            if self.attn_res_query_plan is None:
                # Dummy/model warmup may precede checkpoint loading.
                self._prepare_attn_res_query_plan()
            attn_res_op = AttnResBackend(self.attn_res_mode, self.attn_res_query_plan, self.attn_res_fused_ops)
        pending_mlp_output = None
        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            prepared = layer.prepare_attn_residual(
                hidden_states,
                residual,
                pending_mlp_output,
                return_materialized=materialized_aux and layer_idx in self.aux_hidden_state_layers,
                optimize_prefill=optimize_attn_res_prefill,
                attn_res_op=attn_res_op,
            )
            if layer_idx > self.start_layer and not materialized_aux:
                self._maybe_add_hidden_state(aux_hidden_states, layer_idx, prepared[1], None)
            if materialized_aux and layer_idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(prepared[2])
            hidden_states, residual, pending_mlp_output = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
                prepared_attn_input=prepared,
                defer_mlp_add=True,
                optimize_prefill=optimize_attn_res_prefill,
                attn_res_op=attn_res_op,
            )

        if not get_pp_group().is_last_rank and pending_mlp_output is not None:
            hidden_states = (
                attn_res_op.finish_partial(hidden_states, pending_mlp_output)
                if self.attn_res_mode == "fused"
                else hidden_states + pending_mlp_output
            )
            if not materialized_aux:
                # Publish the completed raw prefix at the PP boundary once.
                self._maybe_add_hidden_state(aux_hidden_states, self.end_layer, hidden_states, None)
        if not get_pp_group().is_last_rank:
            if self.use_sequence_parallel:
                # The next PP rank expects full-sequence tensors; close the
                # sequence-parallel region before crossing the boundary so the
                # upstream PP transport only sees replicated tensors.
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                residual = sp_all_gather(residual)[:full_num_tokens]
                aux_hidden_states = [sp_all_gather(aux)[:full_num_tokens] for aux in aux_hidden_states]
            return add_pp_transport_tensors(
                IntermediateTensors({"hidden_states": hidden_states, "residual": residual}),
                PPTransportDataType.AUX_HIDDEN_STATES,
                aux_hidden_states,
            )

        final_op = torch.ops._C_ascend.attn_res_fwd if attn_res_op is None else attn_res_op
        hidden_states, final_prefix, _ = final_op(
            hidden_states,
            pending_mlp_output,
            residual,
            self.output_attn_res_proj.weight,
            self.output_attn_res_norm.weight,
            self.output_attn_res_norm.variance_epsilon,
            attn_res_block_num,
            optimize_prefill=optimize_attn_res_prefill,
        )
        if not materialized_aux and pending_mlp_output is not None:
            self._maybe_add_hidden_state(aux_hidden_states, self.end_layer, final_prefix, None)
        capture_final = materialized_aux and self.end_layer in self.aux_hidden_state_layers
        if capture_final:
            aux_hidden_states.append(hidden_states)
        if self.use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                # When the last boundary is captured, the final hidden state
                # is already the last aux column. Gather it only once.
                packed_hidden_states = torch.cat(
                    aux_hidden_states if capture_final else [hidden_states, *aux_hidden_states], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)
                packed_hidden_states = packed_hidden_states[:full_num_tokens]
                gathered = list(packed_hidden_states.split(hidden_size, dim=-1))
                if capture_final:
                    aux_hidden_states = gathered
                    hidden_states = gathered[-1]
                else:
                    hidden_states, *aux_hidden_states = gathered
            else:
                hidden_states = sp_all_gather(hidden_states)
                hidden_states = hidden_states[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class KimiMixtureOfExperts(MixtureOfExperts):
    """MoE bookkeeping shared by the Ascend Kimi K3 adapters."""

    moe_mlp_layers: list[AscendKimiMoE]

    def extract_moe_parameters(self) -> None:
        self.expert_weights: list[Sequence[torch.Tensor]] = []
        self.num_expert_groups = getattr(self.config, "num_expert_group", None) or 1
        self.moe_layers = [moe.experts for moe in self.moe_mlp_layers]
        # EPLB state and transfers operate within this PP stage.
        self.num_moe_layers = len(self.moe_layers)
        example_moe = self.moe_mlp_layers[-1] if self.moe_mlp_layers else None
        if example_moe is None:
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
            self.num_shared_experts = example_moe.num_shared_experts or 0
            self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        # Rebalancing and elastic EP reuse the allocated per-rank weight slots.
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class AscendKimiLinearForCausalLM(UpstreamKimiLinearForCausalLM, KimiMixtureOfExperts):
    """Causal-LM wrapper retaining vLLM 0.27 state/cache interfaces."""

    packed_modules_mapping = AscendKimiLinearModel.packed_modules_mapping

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        """Return the Ascend MegaKDA page state dtypes.

        The upstream Kimi class only describes conv/checkpoint (and its
        CUDA RecoverSSM records). ReplaySSM is an Ascend-only ABI, so its
        three page records must be included here before KV cache allocation.
        """
        additional = getattr(vllm_config, "additional_config", None) or {}
        if not additional.get("enable_mega_kda_replayssm", False):
            return super().get_mamba_state_dtype_from_config(vllm_config)
        base = MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )
        return (*base, torch.float32, torch.float16, torch.float32)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        additional = getattr(vllm_config, "additional_config", None) or {}
        if not additional.get("enable_mega_kda_replayssm", False):
            return get_kda_state_shape(vllm_config, super().get_mamba_state_shape_from_config)
        hf_config = vllm_config.model_config.hf_config
        tp_size = get_kda_parallel_size(vllm_config.parallel_config)
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        base = MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_attn_config["num_heads"],
            hf_config.linear_attn_config["head_dim"],
            conv_kernel_size=hf_config.linear_attn_config["short_conv_kernel_size"],
            num_spec=num_spec,
        )
        local_heads = hf_config.linear_attn_config["num_heads"] // tp_size
        record = (local_heads, 1 + num_spec, hf_config.linear_attn_config["head_dim"])
        return (*base, record, record, record)

    def process_weights_after_loading(self) -> None:
        # vLLM invokes this model hook after every per-module quant finalizer,
        # before memory profiling. Conv's callback alone is too early: F/OProj
        # can still be awaiting processing when that callback runs.
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        for module in self.model.modules():
            if isinstance(module, AscendKimiK3DeltaAttentionBase):
                if get_ascend_config().enable_mega_kda_replayssm:
                    module._prepare_mega_weights()
                module._prepare_kda_prolog_weights()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = AscendKimiLinearModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size,
            scale=getattr(self.config, "logit_scale", 1.0),
        )
        # Set MoE hyperparameters for the EPLB registration.
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.moe_mlp_layers = []
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            assert isinstance(layer, AscendKimiDecoderLayer)
            if isinstance(layer.mlp, AscendKimiMoE):
                self.moe_mlp_layers.append(layer.mlp)
        self.extract_moe_parameters()

    def set_dspark_aux_capture_materialized(self, enabled: bool) -> None:
        self.model.dspark_aux_capture_materialized = enabled


class AscendKimiK3MultiModalProjector(KimiK25MultiModalProjector):
    """Kimi projector with the optional ModelSlim output rotation."""

    def __init__(
        self,
        config,
        *args,
        prefix: str = "",
        enable_rotation: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(config, *args, prefix=prefix, **kwargs)
        self.rot_proj: ReplicatedLinear | None = None
        if enable_rotation:
            output_size = config.text_hidden_size
            self.rot_proj = ReplicatedLinear(
                output_size,
                output_size,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.rot_proj",
            )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = super().forward(image_features)
        rot_proj = self.rot_proj
        if rot_proj is not None:
            hidden_states = rot_proj(hidden_states)[0]
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    KimiK3MultiModalProcessor,
    info=KimiK3ProcessingInfo,
    dummy_inputs=KimiK3DummyInputsBuilder,
)
class AscendKimiK3ForConditionalGeneration(UpstreamKimiK3ForConditionalGeneration):
    """Upstream Kimi K3 multimodal wrapper with Ascend text/projector layers."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        self.config = model_config.hf_config
        self.quant_config = vllm_config.quant_config
        multimodal_config = model_config.multimodal_config
        assert multimodal_config is not None

        self.use_data_parallel = is_vit_use_data_parallel(
            self.config.vision_config.num_attention_heads,
        )
        self.hidden_size = self.config.text_config.hidden_size
        self.device = current_platform.current_device()
        vision_quant_config = self._maybe_ignore_quant_config(self.quant_config)

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_tower = MoonViT3dPretrainedModel(
                self.config.vision_config,
                quant_config=vision_quant_config,
                prefix=maybe_prefix(prefix, "vision_tower"),
            )
            if vision_quant_config is not None:
                self.vision_tower = self.vision_tower.to(device=self.device)
            else:
                self.vision_tower = self.vision_tower.to(
                    device=self.device,
                    dtype=model_config.dtype,
                )

            self.mm_projector = AscendKimiK3MultiModalProjector(
                self.config.vision_config,
                use_data_parallel=self.use_data_parallel,
                quant_config=vision_quant_config,
                prefix=maybe_prefix(prefix, "mm_projector"),
                enable_rotation=get_rotation_path(vllm_config) is not None,
            )
        if vision_quant_config is not None:
            self.mm_projector = self.mm_projector.to(device=self.device)
        else:
            self.mm_projector = self.mm_projector.to(
                device=self.device,
                dtype=model_config.dtype,
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["KimiLinearForCausalLM"],
            )
        language_layouts = getattr(self.language_model.model_config, "_ascend_kimi_moe_quant_types", ())
        for quant_type in language_layouts:
            register_kimi_moe_quant_type(vllm_config, quant_type)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )
        self.media_placeholder = self.config.media_placeholder_token_id

    def get_language_model(self) -> AscendKimiLinearForCausalLM:
        return self.language_model

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        """Delegate to the Ascend text model, not the upstream one.

        ``Platform._align_mamba_and_attn_page_size`` resolves this hook on the
        configured architecture (this VL class) to size the Mamba page before
        the KV cache is allocated. The upstream delegator targets
        ``vllm.models.kimi_k3.nvidia.model.KimiLinearForCausalLM``, which does
        not know about the Ascend ReplaySSM states; the worker would then build
        a larger MambaSpec than ``cache_config.mamba_page_size_padded`` and the
        page-size assertion would fire.
        """
        text_config = vllm_config.model_config.hf_config.text_config
        return AscendKimiLinearForCausalLM.get_mamba_state_dtype_from_config(vllm_config.with_hf_config(text_config))

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        """Delegate to the Ascend text model; see the dtype hook above."""
        additional = getattr(vllm_config, "additional_config", None) or {}
        if not additional.get("enable_mega_kda_replayssm", False):
            return get_kda_state_shape(vllm_config, super().get_mamba_state_shape_from_config)
        text_config = vllm_config.model_config.hf_config.text_config
        return AscendKimiLinearForCausalLM.get_mamba_state_shape_from_config(vllm_config.with_hf_config(text_config))

    def process_weights_after_loading(self) -> None:
        # The loader invokes only the outer model-level hook for VL models.
        self.language_model.process_weights_after_loading()

    def set_dspark_aux_capture_materialized(self, enabled: bool) -> None:
        self.language_model.set_dspark_aux_capture_materialized(enabled)
