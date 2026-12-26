# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark on Ascend reuses the upstream decoder and adapts attention and routed experts."""

from collections.abc import Callable
from typing import Any

import torch
import torch_npu
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_ep_group
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.models.muse_spark.amd.model import (
    MuseSparkAttention,
    MuseSparkDecoderLayer,
    MuseSparkForCausalLM,
    MuseSparkMoE,
    MuseSparkTorchLinearMethod,
)
from vllm.models.muse_spark.common.layers import (
    MuseSparkRMSNorm,
    MuseSparkRMSNormWithInputScale,
)
from vllm.models.muse_spark.common.moe import (
    MuseSparkConsolidatedRoutedExperts,
    MuseSparkRouter,
    needs_pre_norm_all_reduce,
)
from vllm.models.muse_spark.common.omni import (
    OMNI_WEIGHTS_MAPPER,
    MuseSparkOmniMixin,
    register_omni_processor,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD

ROUTER_DTYPE = torch.float32
ROUTER_SCORE_NORMALIZATION = "sigmoid"
ROUTER_SCORE_DIVISION_EPS = 1e-15


class AscendMuseSparkAttention(MuseSparkAttention):
    """Muse Spark attention with Ascend QK-norm and RoPE handling."""

    def _qk_norm_rope_kv_insert(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.use_o_gate:
            q, k, v, og = qkv.split([self.q_size, self.kv_size, self.kv_size, self.q_size], dim=-1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            og = None

        # Like the upstream kernel, norm and rotate in fp32 and round once at
        # the end; rounding the norm output before RoPE would round twice.
        if self.qk_norm is not None:
            q = self.qk_norm(q.reshape(-1, self.head_dim), out_dtype=torch.float32).reshape(-1, self.q_size)
            k = self.qk_norm(k.reshape(-1, self.head_dim), out_dtype=torch.float32).reshape(-1, self.kv_size)

        if self.use_attn_temperature_tuning:
            q = q * self._get_attn_temperature_scale(positions)

        if self.rotary_emb is not None:
            # Rotate in FP32 and round only once, after RoPE.
            q, k = self.rotary_emb(positions, q.float(), k.float())
        return q.to(v.dtype), k.to(v.dtype), v, og


# Swap stateless subclasses after upstream constructs the modules.
ASCEND_MODULE_CLASSES: dict[type[nn.Module], type[nn.Module]] = {
    MuseSparkAttention: AscendMuseSparkAttention,
}


def adopt_ascend_modules(model: nn.Module) -> None:
    """Use Ascend attention and let the backend write the KV cache."""
    for module in model.modules():
        ascend_cls = ASCEND_MODULE_CLASSES.get(type(module))
        if ascend_cls is None:
            continue
        module.__class__ = ascend_cls
        if isinstance(module, AscendMuseSparkAttention):
            # The Ascend attention backend owns the KV cache write.
            module.fused_qk_norm_rope_kv_insert = False
            module.attn.kv_cache_update_bypass = False
            # Use the upstream RMSNorm and sigmoid operations separately.
            module.fuse_o_norm_gate = False


_POST_EXPERT_NORM_MARKER = "_muse_spark_post_expert_norm"
_ROUTED_OUTPUT_DTYPE_MARKER = "_muse_spark_routed_output_dtype"


def has_post_expert_norm(obj: Any) -> bool:
    """Whether the Muse Spark per-route norm is installed on *obj*."""
    return bool(getattr(obj, _POST_EXPERT_NORM_MARKER, False))


def adopt_post_expert_norm(method: Any) -> Any:
    """Apply the per-route norm after GEMM2, before routing weights combine the rows.

    The MLP stage lives on the method itself or its wrapped quantization scheme.
    Install the hook once because the factory can revisit the same method.
    """
    target = method
    if not hasattr(type(target), "apply_gmm2"):
        # Quantized adapters delegate GEMM2 to their scheme.
        target = getattr(target, "quant_method", None)
        if target is None or not hasattr(type(target), "apply_gmm2"):
            raise RuntimeError(
                "Muse Spark could not find the MoE method that runs the MLP stage, so its "
                f"per-route output norm has nowhere to go; got {type(method).__name__}."
            )
    if not getattr(method, _ROUTED_OUTPUT_DTYPE_MARKER, False):
        original_apply = method.apply

        def apply(layer, x, *args, **kwargs):
            result = original_apply(layer, x, *args, **kwargs)
            # Combine normalized routes in FP32, then restore the activation
            # dtype before the common finalization collectives.
            result.routed_out = result.routed_out.to(x.dtype)
            return result

        method.apply = apply
        setattr(method, _ROUTED_OUTPUT_DTYPE_MARKER, True)
    if has_post_expert_norm(target):
        return target

    # Bind the original method before wrapping it.
    inner = target.apply_gmm2

    def apply_gmm2(mlp_compute_input, hidden_states, act_out_scale, _owner=target, _inner=inner):
        routed_rows = _inner(mlp_compute_input, hidden_states, act_out_scale)
        if _owner.post_expert_norm_fn is None:
            raise RuntimeError("Muse Spark routed experts ran without their post-expert norm.")
        if _owner.pre_norm_all_reduce:
            routed_rows = tensor_model_parallel_all_reduce(routed_rows)
        norm_dtype = routed_rows.dtype
        if _EXTRA_CTX.moe_comm_type in (MoECommType.ALLGATHER, MoECommType.ALLTOALL):
            norm_dtype = torch.float32
        return _owner.post_expert_norm_fn(routed_rows, out_dtype=norm_dtype)

    # Store the bound method to avoid registering the norm weights twice.
    target.post_expert_norm_fn = None
    target.pre_norm_all_reduce = False
    target.apply_gmm2 = apply_gmm2
    setattr(target, _POST_EXPERT_NORM_MARKER, True)
    return target


class AscendMuseSparkRoutedExperts(MuseSparkConsolidatedRoutedExperts, AscendRoutedExperts):
    """Load consolidated expert weights and normalize routed outputs before combine."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adopt_mlp_stage()

    def adopt_mlp_stage(self) -> Any:
        """Reduce TP partial rows before applying the nonlinear norm."""
        method = adopt_post_expert_norm(self.quant_method)
        method.pre_norm_all_reduce = needs_pre_norm_all_reduce(self.moe_config)
        return method

    def mlp_stage_method(self) -> Any:
        """Resolve the live method without registering a duplicate submodule."""
        return adopt_post_expert_norm(self.quant_method)

    def attach_post_expert_norm(self, norm_fn: Callable[..., torch.Tensor]) -> None:
        """Hand the per-route norm to the MLP stage; it raises without one."""
        self.mlp_stage_method().post_expert_norm_fn = norm_fn


class AscendMuseSparkMoERunner(AscendMoERunner):
    """Skip the final TP reduction when rows were already reduced before normalization."""

    @property
    def _fused_output_is_reduced(self) -> bool:
        return needs_pre_norm_all_reduce(self.moe_config) or super()._fused_output_is_reduced

    def _maybe_reduce_final_output(
        self,
        states: torch.Tensor,
        trunc_size: int | None,
        output_is_reduced: bool | None = None,
    ) -> torch.Tensor:
        if not needs_pre_norm_all_reduce(self.moe_config):
            return super()._maybe_reduce_final_output(states, trunc_size, output_is_reduced)
        if trunc_size is not None and trunc_size > 0:
            return states[..., :trunc_size]
        return states


class AscendMuseSparkRouter(MuseSparkRouter):
    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            router_logits.device.type != "npu"
            or self.router_score_normalization != "sigmoid"
            # With one group and group_select_mode=1, CANN requires at
            # least two experts and supports at most 2048.
            or not 2 <= router_logits.shape[-1] <= 2048
        ):
            return self._compute_routing_native(router_logits, indices_type)
        logits = router_logits
        if self.router_output_multiplier is not None:
            logits = logits * self.router_output_multiplier
        weights, ids, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            k=self.top_k,
            k_group=1,
            group_count=1,
            group_select_mode=1,
            renorm=1,
            norm_type=1,
            out_flag=False,
            routed_scaling_factor=self.route_scale,
            eps=self.router_score_division_eps or 0.0,
            bias=self.expert_bias,
        )
        return weights, ids.to(indices_type or torch.int32)


class AscendMuseSparkMoE(MuseSparkMoE):
    """Route at full width and run the experts at the pooled width."""

    def __init__(self, vllm_config: VllmConfig, layer_idx: int, prefix: str = "") -> None:
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        if self.is_sequence_parallel:
            raise NotImplementedError("Muse Spark on Ascend does not support sequence-parallel MoE yet.")
        # Fused MC2 exposes no boundary for the per-route norm.
        if get_ascend_config().enable_fused_mc2 == 1:
            raise NotImplementedError(
                "Muse Spark on Ascend does not support enable_fused_mc2 yet: that path fuses "
                "dispatch, the MLP stage and the combine into a single operator, leaving nowhere "
                "to apply the per-expert output norm."
            )
        if parallel_config.enable_eplb:
            raise NotImplementedError("Muse Spark on Ascend does not support EPLB yet.")

        # An EP group can span TP ranks even when expert parallelism is disabled.
        self.use_ep = parallel_config.enable_expert_parallel
        ep_group = get_ep_group()
        self.ep_group = ep_group.device_group
        self.ep_rank = ep_group.rank_in_group if self.use_ep else 0
        self.ep_size = self.ep_group.size() if self.use_ep else 1
        # The pre-norm reduction covers only the TP group.
        if not self.use_ep and (
            parallel_config.data_parallel_size > 1 or parallel_config.prefill_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Muse Spark on Ascend needs expert parallelism under data or prefill context parallelism."
            )

        self.layer_idx = layer_idx
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.n_routed_experts = config.num_local_experts
        self.n_logical_experts = config.num_local_experts
        # EPLB is rejected above, so there are no redundant experts to place.
        self.n_redundant_experts = 0
        self.n_physical_experts = self.n_logical_experts
        if self.n_physical_experts % self.ep_size:
            raise ValueError(
                f"Muse Spark on Ascend needs the {self.n_physical_experts} experts to divide "
                f"evenly across the {self.ep_size}-rank expert-parallel group."
            )
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts
        self.n_shared_experts = config.num_shared_experts

        self.router_dtype = ROUTER_DTYPE
        self.router = GateLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            out_dtype=self.router_dtype,
            params_dtype=self.router_dtype,
            prefix=f"{prefix}.router",
        )
        self.register_buffer(
            "expert_bias",
            torch.zeros(config.num_local_experts, dtype=torch.float32),
        )
        self.route_scale = config.routed_scaling_factor
        self.router_output_multiplier = config.output_multiplier
        self._router_multiplier_folded = False
        self.router.weight.weight_loader = self._load_router_weight
        self.moe_router = AscendMuseSparkRouter(
            top_k=config.num_experts_per_tok,
            num_experts=config.num_local_experts,
            expert_bias=self.expert_bias,
            route_scale=self.route_scale,
            router_output_multiplier=self.router_output_multiplier,
            router_score_normalization=ROUTER_SCORE_NORMALIZATION,
            router_score_division_eps=ROUTER_SCORE_DIVISION_EPS,
        )

        moe_hidden_size = config.moe_hidden_size
        self.pooler = ReplicatedLinear(
            config.hidden_size,
            moe_hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.pooler",
        )
        self.pooler.quant_method = MuseSparkTorchLinearMethod()
        self.unpooler = ReplicatedLinear(
            moe_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.unpooler",
        )
        self.unpooler.quant_method = MuseSparkTorchLinearMethod()
        self.pre_expert_norm = MuseSparkRMSNorm(
            hidden_size=moe_hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            is_post_norm=False,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 2,
            output_norm_gain_center_type="zero",
        )
        self.post_expert_norm = MuseSparkRMSNormWithInputScale(
            hidden_size=moe_hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=None,
            output_norm_gain_center_type="zero",
        )

        self.intermediate_size = config.moe_intermediate_size
        # The experts run at the pooled width; the router still reads the full
        # hidden size, so its logits are computed here and passed in.
        self.experts = FusedMoEFactory(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=moe_hidden_size,
            intermediate_size=self.intermediate_size,
            renormalize=True,
            router=self.moe_router,
            # Only routed experts use the checkpoint quantization scheme.
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            is_sequence_parallel=self.is_sequence_parallel,
            router_logits_dtype=self.router_dtype,
            scoring_func=ROUTER_SCORE_NORMALIZATION,
            e_score_correction_bias=self.expert_bias,
            routed_scaling_factor=self.route_scale,
            routed_experts_cls=AscendMuseSparkRoutedExperts,
            runner_cls=AscendMuseSparkMoERunner,
        )
        self.experts.routed_experts.attach_post_expert_norm(self.post_expert_norm.forward)

    def _pool(self, hidden_states: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.pooler(hidden_states)
        return self.pre_expert_norm(pooled)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = self._router_logits(hidden_states)  # [T, E] fp32, full width
        pooled = self._pool(hidden_states)  # [T, moe_hidden]
        experts_out = self.experts(hidden_states=pooled, router_logits=router_logits)
        output, _ = self.unpooler(experts_out)
        return output


class AscendMuseSparkDecoderLayer(MuseSparkDecoderLayer):
    moe_cls = AscendMuseSparkMoE


class AscendMuseSparkForCausalLM(MuseSparkForCausalLM):
    decoder_layer_cls = AscendMuseSparkDecoderLayer
    # Core reads this class mapping for quantization before construction.
    # The upstream instance still excludes the four-way projection from LoRA.
    packed_modules_mapping = {
        **MuseSparkForCausalLM.packed_modules_mapping,
        "qkv_proj": ["q_proj", "k_proj", "v_proj", "gate_proj"],
        "experts": ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"],
    }
    # Declare the accepted config before upstream validates the checkpoint.
    supported_quantization_configs = (AscendModelSlimConfig,)
    supported_quantization_description = f"ModelSlim ({ASCEND_QUANTIZATION_METHOD})"

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[MuseSparkDecoderLayer] | None = None,
    ) -> None:
        quant_config = vllm_config.quant_config
        if quant_config is not None and quant_config.get_name() != ASCEND_QUANTIZATION_METHOD:
            raise NotImplementedError(
                "Muse Spark on Ascend supports unquantized (BF16) checkpoints and ModelSlim "
                f"({ASCEND_QUANTIZATION_METHOD!r}) ones; got {quant_config.get_name()!r}."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)
        # Ascend MoE expects the full token stream on each TP rank.
        self.model.token_shard_min_tokens = 0
        self.model.ulysses_prefill = False
        adopt_ascend_modules(self)


@register_omni_processor
class AscendMuseSparkForConditionalGeneration(MuseSparkOmniMixin, AscendMuseSparkForCausalLM, SupportsMultiModal):
    """Muse Spark Omni: the upstream vision and audio towers over the Ascend text stack."""

    hf_to_vllm_mapper = MuseSparkForCausalLM.hf_to_vllm_mapper | OMNI_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Adapt attention in the newly constructed towers.
        adopt_ascend_modules(self)


__all__ = [
    "AscendMuseSparkForCausalLM",
    "AscendMuseSparkForConditionalGeneration",
]
