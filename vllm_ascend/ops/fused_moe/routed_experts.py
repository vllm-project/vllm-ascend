#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
from collections.abc import Iterable
from functools import lru_cache
from typing import cast

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.utils import is_weak_contiguous
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoERouter, RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import (
    _EXTRA_CTX,
    MoECommType,
    bind_draft_moe_layer,
    get_moe_comm_type_for_layer,
    get_mrv2_draft_routing_config,
    use_cann_megamoe,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import expert_offload_weights
from vllm_ascend.lora.fused_moe import sync_lora_context
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.eplb import use_allgather_eplb
from vllm_ascend.ops.fused_moe.force_eplb import get_force_eplb_topk
from vllm_ascend.ops.fused_moe.moe_comm_method import (
    AllGatherCommImpl,
    DeepGemmFusedMC2CommImpl,
    FusedExpertsResult,
    get_moe_comm_method,
)
from vllm_ascend.ops.fused_moe.moe_utils import get_moe_num_logical_experts
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    _should_trans_nz,
    maybe_trans_nz,
    npu_stream_switch,
    transpose_expert_weight_last_two_dims,
)


@lru_cache(maxsize=1)
def _latent_moe_routing_stream() -> torch.npu.Stream:
    """Keep TopK off the stream that waits for the TP gather."""
    return torch.npu.Stream()


class AscendUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Unquantized MoE method with Ascend-specific kernels.

    The MLP stage is orchestrated by ``MoeActionMethod`` through the same
    gmm1 / act_quant / gmm2 hooks as the quantized schemes. This class
    duck-types the hook interface instead of inheriting ``AscendMoEScheme``
    because it must extend the upstream ``UnquantizedFusedMoEMethod``.
    """

    quant_type = QuantType.NONE

    def __init__(self, moe: FusedMoEConfig = None):
        super().__init__(moe=moe)
        self.lora_context = None
        self._lora_routing = None

    def set_lora_context(self, lora_context) -> None:
        self.lora_context = lora_context

    @property
    def is_monolithic(self) -> bool:
        return False

    def maybe_make_prepare_finalize(self, routing_tables=None):
        # Ascend uses its own MoE communication and forward_impl path.
        # Do not let upstream modular-kernel initialization replace it.
        return None

    @staticmethod
    def get_eplb_weight_views(layer) -> list[torch.Tensor]:
        w13 = getattr(layer, "w13_weight_list", None) or getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight_list", None) or getattr(layer, "w2_weight", None)
        weights = []
        if w13 is not None:
            weights.append(w13)
        if w2 is not None:
            weights.append(w2)
        w13_bias = getattr(layer, "w13_bias", None)
        w2_bias = getattr(layer, "w2_bias", None)
        if w13_bias is not None:
            weights.append(w13_bias)
        if w2_bias is not None:
            weights.append(w2_bias)
        return weights

    def supports_fused_activation(self, activation) -> bool:
        return False

    def process_weights_after_loading(self, layer):
        super(UnquantizedFusedMoEMethod, self).process_weights_after_loading(layer)

        # Keep expert-aware loaders attached for later online weight updates.
        enable_fused_mc2 = get_ascend_config().enable_fused_mc2
        # TODO: Revisit how this check is structured. For example, decide whether to
        # reuse storage in the same place that chooses the expert weight format.
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, name)
            transposed = transpose_expert_weight_last_two_dims(self._maybe_pad_weight(weight.data))
            if weight.shape != transposed.shape and (enable_fused_mc2 or _should_trans_nz(transposed)):
                # NZ packing reads the NPU storage's base shape. Reusing the
                # pre-transpose storage here would pack a rectangular matrix
                # with its old dimensions.
                weight.data = transposed
            else:
                # Preserve the storage used by captured graphs across direct reloads.
                replace_parameter(layer, name, transposed)

        # TODO: Current dispatch_ffn_combine/mega_moe fusion operator ONLY supports NZ format.
        # Therefore, we must cast weights to NZ when fusion is enabled.
        # Once the underlying dispatch_ffn_combine/mega_moe operator is updated to support
        # ND format (or other formats), remove this specific 'if' check and the forced
        # npu_format_cast. At that point, the operator should be able to handle weights
        # in their native format without explicit casting here.
        if enable_fused_mc2:
            use_megamoe = use_cann_megamoe(get_current_vllm_config())
            if not use_megamoe:
                layer.w13_weight.data = torch_npu.npu_format_cast(layer.w13_weight.data, ACL_FORMAT_FRACTAL_NZ)
                layer.w2_weight.data = torch_npu.npu_format_cast(layer.w2_weight.data, ACL_FORMAT_FRACTAL_NZ)
            if use_megamoe:
                if use_megamoe and get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP):
                    logger.warning_once(
                        "Unquantized MoE weights are not supported by the A5 mega moe "
                        "(FUSED_MC2) operator. Falling back to the original MoE "
                        "computation for this layer."
                    )
                    layer.w13_weight.data = maybe_trans_nz(layer.w13_weight.data)
                    layer.w2_weight.data = maybe_trans_nz(layer.w2_weight.data)
                else:
                    layer.w13_weight_list = [weight.clone() for weight in layer.w13_weight.data.unbind(dim=0)]
                    layer.w2_weight_list = [weight.clone() for weight in layer.w2_weight.data.unbind(dim=0)]
                    del layer.w13_weight
                    del layer.w2_weight
                    torch.npu.empty_cache()
        else:
            layer.w13_weight.data = maybe_trans_nz(layer.w13_weight.data)
            layer.w2_weight.data = maybe_trans_nz(layer.w2_weight.data)

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        activation = getattr(layer, "activation", "silu")
        if getattr(layer, "swigluoai_uninterleave", False):
            activation = "swigluoai_uninterleave"

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=activation,
                lora_context=getattr(layer, "_ascend_moe_lora_context", None),
            ),
            quant_method=self,
        )

    def get_fused_mc2_weights(self, layer):
        """Normalized weight payload for the FUSED_MC2 comm path."""
        w13_weight_list = getattr(layer, "w13_weight_list", None)
        w2_weight_list = getattr(layer, "w2_weight_list", None)
        if _EXTRA_CTX.use_mega_moe:
            w1 = w13_weight_list if isinstance(w13_weight_list, list) else [layer.w13_weight]
            w2 = w2_weight_list if isinstance(w2_weight_list, list) else [layer.w2_weight]
            w1_scale = None
            w2_scale = None
            w1_scale_bias = None
            w2_scale_bias = None
        else:
            w1 = w13_weight_list if isinstance(w13_weight_list, list) else [layer.w13_weight]
            w2 = w2_weight_list if isinstance(w2_weight_list, list) else [layer.w2_weight]
            w1_scale = [torch.tensor([], dtype=torch.int64)]
            w2_scale = [torch.tensor([], dtype=torch.int64)]
            w1_scale_bias = [torch.tensor([], dtype=torch.float32)]
            w2_scale_bias = [torch.tensor([], dtype=torch.float32)]
        return MoEWeights(
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_scale_bias=w1_scale_bias,
            w2_scale_bias=w2_scale_bias,
        )

    def get_mlp_weights(self, layer):
        w13_weight_list = getattr(layer, "w13_weight_list", None)
        w2_weight_list = getattr(layer, "w2_weight_list", None)
        w1 = w13_weight_list if isinstance(w13_weight_list, list) else layer.w13_weight
        w2 = w2_weight_list if isinstance(w2_weight_list, list) else layer.w2_weight
        return w1, w2

    def _maybe_transpose(self, weight, need_trans: bool):
        if not need_trans:
            return weight
        if isinstance(weight, list):
            return [w.transpose(1, 2) for w in weight]
        return weight.transpose(1, 2)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        layer = mlp_compute_input.layer
        assert layer is not None
        w1, _ = self.get_mlp_weights(layer)
        w1 = self._maybe_transpose(w1, mlp_compute_input.need_trans)
        hidden_states = mlp_compute_input.hidden_states
        w1_bias = layer.w13_bias if self.moe.has_bias else None
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w1 if isinstance(w1, list) else [w1],
            bias=[w1_bias.to(dtype=torch.float32)] if w1_bias is not None else None,
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]

        # MoE LoRA: only attempt injection when an adapter wraps this layer and
        # the comm method provided routing metadata in lora_context.
        self._lora_routing = None
        lora_context = mlp_compute_input.lora_context
        if lora_context is not None:  # LoRA applied
            from vllm_ascend.lora.fused_moe import (
                _recover_moe_lora_routing_all2all,
                _recover_moe_lora_routing_allgather,
                moe_lora_apply_w13,
            )

            if mlp_compute_input.expanded_row_idx is not None and mlp_compute_input.topk_ids is not None:
                # AllGather path: use npu_moe_init_routing's expanded_row_idx.
                self._lora_routing = _recover_moe_lora_routing_allgather(
                    lora_context,
                    mlp_compute_input.expanded_row_idx,
                    mlp_compute_input.topk_ids,
                )
            elif getattr(lora_context, "exchanged_lora_indices", None) is not None:
                # AlltoAll path: tokens already sorted by expert after exchange.
                self._lora_routing = _recover_moe_lora_routing_all2all(
                    lora_context,
                    group_list=mlp_compute_input.group_list,
                )
            else:
                raise AssertionError(
                    "MoE LoRA requires either expanded_row_idx+topk_ids "
                    "(AllGather) or lora_context.exchanged_lora_indices "
                    "(AlltoAll). Neither was provided."
                )

            moe_lora_apply_w13(
                lora_context,
                gate_up_out=gate_up_out,
                hidden_states=hidden_states,
                lora_routing=self._lora_routing,
            )
        return gate_up_out

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        # Apply router weights between activation and down-proj, then keep the
        # activation unquantized.
        if mlp_compute_input.topk_scales is not None:
            hidden_states = hidden_states * mlp_compute_input.topk_scales
        return hidden_states, None

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        assert layer is not None
        _, w2 = self.get_mlp_weights(layer)
        w2 = self._maybe_transpose(w2, mlp_compute_input.need_trans)
        w2_bias = layer.w2_bias if self.moe.has_bias else None
        silu_out = hidden_states
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w2 if isinstance(w2, list) else [w2],
            bias=[w2_bias.to(dtype=torch.float32)] if w2_bias is not None else None,
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]

        # LoRA w2 delta: applied to the down-proj output, with the activation
        # output as the lora_a input.
        if self._lora_routing is not None:
            from vllm_ascend.lora.fused_moe import moe_lora_apply_w2

            moe_lora_apply_w2(
                self.lora_context,
                down_out=hidden_states,
                silu_out=silu_out,
                lora_routing=self._lora_routing,
            )
            self._lora_routing = None
        return hidden_states


def _empty_like_preserving_npu_format(tensor: torch.Tensor) -> torch.Tensor:
    """Allocate an EPLB buffer with the source tensor's NPU storage format."""
    if tensor.device.type != "npu":
        return torch.empty_like(tensor)

    # ACLNN-only devices force allow_internal_format=False, so torch.empty_like
    # silently converts internal formats such as FRACTAL_NZ_C0_16 to ND. Use
    # the explicit NPU allocator to preserve the expert's storage format.
    assert tensor.storage_offset() == 0, (
        "EPLB expert buffer allocation requires an offset-0 source "
        f"tensor, but got storage_offset={tensor.storage_offset()}"
    )

    result = torch_npu.empty_with_format(
        size=tensor.size(),
        dtype=tensor.dtype,
        layout=tensor.layout,
        device=tensor.device,
        acl_format=int(torch_npu.get_npu_format(tensor)),
    )

    assert result.stride() == tensor.stride(), (
        "EPLB expert buffer allocation must preserve the source stride, "
        f"but got source={tensor.stride()} and buffer={result.stride()}"
    )
    return result


class EplbExpertTensorList(list[torch.Tensor]):
    """Per-expert tensors exposed through the upstream EPLB weight contract."""

    def __init__(
        self,
        tensors: Iterable[torch.Tensor] = (),
        nz_cast_spec: NzCastSpec | None = None,
    ) -> None:
        super().__init__(tensors)
        # The cast these tensors were built with, when it was parameterized. A
        # cast with customize_dtype/input_dtype lands on a C0 variant of
        # FRACTAL_NZ, and whatever rebuilds these weights elsewhere has to
        # reproduce it. The receive buffers inherit it through empty_like.
        self.nz_cast_spec: NzCastSpec | None = nz_cast_spec

    @property
    def is_cuda(self) -> bool:
        # NPU expert lists take the native per-row copy path rather than the
        # CUDA kernel, which requires a single contiguous weight allocation.
        return self[0].is_cuda

    @property
    def shape(self) -> torch.Size:
        return torch.Size((len(self), *self[0].shape))

    def element_size(self) -> int:
        # Upstream registers expert weights via
        # `w.view(torch.uint8) if w.element_size() == 1 else w`, so the
        # container must expose the underlying per-expert item size.
        return self[0].element_size()

    def view(self, dtype: torch.dtype) -> "EplbExpertTensorList":
        # Mirror Tensor.view for a 1-byte dtype reinterpretation while keeping
        # the per-expert container (and its aliasing semantics) intact. The
        # reinterpretation is where upstream registers the weights, so the cast
        # parameters have to survive it.
        return type(self)((tensor.view(dtype) for tensor in self), self.nz_cast_spec)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.empty_like and not kwargs:
            source = args[0]
            return cls(
                (_empty_like_preserving_npu_format(tensor) for tensor in source),
                source.nz_cast_spec,
            )
        return NotImplemented


class AscendRoutedExperts(RoutedExperts):  # type: ignore[no-redef]
    """Ascend-owned routed expert container.

    This keeps Ascend quant-method selection with the expert weight owner,
    matching upstream vLLM's RoutedExperts responsibility split.
    """

    def __init__(
        self,
        *args,
        n_shared_experts: int = 0,
        **kwargs,
    ):
        with expert_offload_weights(self, get_ascend_config()):
            super().__init__(*args, **kwargs)
        if self.quant_config is None:
            # Preserve the pre-refactor BF16 lifecycle: let upstream create
            # weights first, then install the Ascend execution method.
            self._replace_quant_method(AscendUnquantizedFusedMoEMethod(self.moe_config))
        self.router: FusedMoERouter | None = None
        ascend_config = get_ascend_config()
        vllm_config = get_current_vllm_config()
        self.n_shared_experts = n_shared_experts
        self.mix_placement = getattr(ascend_config, "mix_placement", False)
        self.enable_npugraph_ex_static_kernel = ascend_config.ascend_compilation_config.enable_static_kernel
        self.global_redundant_expert_num: int = 0
        self.ascend_pertoken_scale: torch.Tensor | None = None
        self.ascend_mc2_mask: torch.Tensor | None = None
        self.return_with_event = False

        runner_type = getattr(vllm_config.model_config, "runner_type", None)
        if runner_type is None:
            logger.warning_once("The runner_type is not set when initializing the model config in the prefill stage")
        elif runner_type == "draft" and get_mrv2_draft_routing_config() is None:
            draft_model_config = vllm_config.speculative_config.draft_model_config
            draft_model_config.draft_moe_quant_type = self.quant_type

    def get_expert_weights(self) -> Iterable[torch.Tensor | EplbExpertTensorList]:
        try:
            get_weight_views = self.quant_method.get_eplb_weight_views
        except AttributeError as exc:
            raise NotImplementedError(
                f"{self.quant_method.__class__.__name__} must implement get_eplb_weight_views() for Ascend EPLB."
            ) from exc
        weights = list(get_weight_views(self))
        if not weights:
            raise NotImplementedError(f"EPLB weight views are not defined for {self.quant_method.__class__.__name__}.")
        flattened_weights = []
        for weight in weights:
            if isinstance(weight, (list, tuple)):
                if len(weight) != self.local_num_experts:
                    raise ValueError(
                        "Every EPLB expert tensor list must contain "
                        f"local_num_experts ({self.local_num_experts}) tensors, got {len(weight)}."
                    )
                if not all(is_weak_contiguous(expert_weight) for expert_weight in weight):
                    raise ValueError("Every tensor in an Ascend EPLB expert tensor list must be weakly contiguous.")
                # A quant method that casts its experts with parameters hands
                # the cast over on the view itself; keep it rather than
                # rewrapping the tensors into a bare container.
                flattened_weights.append(
                    weight if isinstance(weight, EplbExpertTensorList) else EplbExpertTensorList(weight)
                )
                continue
            if weight.shape[0] != self.local_num_experts:
                raise ValueError(
                    "The first dimension of every EPLB weight view must equal "
                    f"local_num_experts ({self.local_num_experts}), got {tuple(weight.shape)}."
                )
            if not is_weak_contiguous(weight):
                raise ValueError("Every Ascend EPLB weight view must be weakly contiguous.")
            try:
                flattened_weights.append(weight.view(self.local_num_experts, -1))
            except RuntimeError as exc:
                raise ValueError("Every Ascend EPLB expert row must be flattenable without a copy.") from exc
        return flattened_weights

    @property
    def ascend_expert_map(self) -> torch.Tensor | None:
        """Return the global-to-local map used by Ascend MoE execution.

        Ascend does not use the AITER expert-mask variant, so the upstream
        ``expert_map`` property resolves to the registered ``_expert_map``
        buffer. Read the buffer directly so partial instances used by tests do
        not need the full ``quant_method`` graph.
        """
        return getattr(self, "_expert_map", None)

    @property
    def ep_rank(self) -> int:
        return self.moe_config.ep_rank

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        static_slots = getattr(self, "_static_logical_to_local_slot", None)
        if static_slots is not None:
            if expert_id < self.moe_config.num_logical_experts:
                return static_slots.get(expert_id, -1)
            redundant = self.moe_config.num_experts - self.moe_config.num_logical_experts
            return super()._map_global_expert_id_to_local_expert_id(expert_id + redundant)
        return super()._map_global_expert_id_to_local_expert_id(expert_id)

    @property
    def quant_type(self) -> QuantType:
        quant_type = QuantType.NONE
        method = getattr(self.quant_method, "quant_method", None)
        if method is not None:
            quant_type = getattr(method, "quant_type", QuantType.NONE)
        return quant_type

    def _select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        enable_force_load_balance: bool,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.router is None:
            raise RuntimeError("AscendRoutedExperts requires a router for expert selection.")
        topk_weights, topk_ids = self.router._select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )
        num_shared_experts = self.n_shared_experts
        if num_shared_experts is None:
            num_shared_experts = 0
        num_logical_experts = get_moe_num_logical_experts(
            self,
            self.moe_config.num_experts,
            global_redundant_expert_num=self.global_redundant_expert_num,
            num_shared_experts=num_shared_experts,
        )

        if getattr(self, "mix_placement", False):
            batch_size = topk_ids.shape[0]
            shared_expert_ids = torch.arange(
                num_logical_experts,
                num_logical_experts + num_shared_experts,
                dtype=topk_ids.dtype,
                device=topk_ids.device,
            ).repeat(batch_size, 1)
            shared_expert_weights = torch.ones(
                topk_weights.shape[0],
                num_shared_experts,
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            topk_ids = torch.cat([topk_ids, shared_expert_ids], dim=1)
            topk_weights = torch.cat([topk_weights, shared_expert_weights], dim=1)
        ascend_config = get_ascend_config()
        if ascend_config.enable_force_eplb:
            topk_ids = get_force_eplb_topk(
                topk_ids,
                num_logical_experts,
                peak_to_mean=ascend_config.force_eplb_peak_to_mean,
                replicated_tokens=isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl),
            )
        elif enable_force_load_balance:
            random_matrix = torch.rand(
                topk_ids.size(0),
                num_logical_experts,
                device=topk_ids.device,
            )
            topk_ids = torch.argsort(random_matrix, dim=1)[:, : topk_ids.size(1)].to(topk_ids.dtype)

        return topk_weights, topk_ids

    def _select_experts_with_overlap(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        enable_force_load_balance: bool,
        topk_after: torch.npu.Event,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.npu.Event]:
        router = self.router
        main = torch.npu.current_stream()
        # The native fused router uses only the metadata of the routed
        # activation. Down QMM may still be writing its values.
        if (
            type(router) is not AscendFusedTopKRouter
            or enable_force_load_balance
            or router.scoring_func not in ("sigmoid", "softmax")
            or router.bias_vl is not None
            or router.capture_fn is not None
            or router.custom_routing_function is not None
            or router._expert_pool_binding is not None
            or not router.is_fused_supported(hidden_states)
        ):
            weights, ids = self._select_experts(hidden_states, router_logits, enable_force_load_balance)
            return weights, ids, main.record_event()

        stream = _latent_moe_routing_stream()
        with npu_stream_switch(stream):
            stream.wait_event(topk_after)
            router_logits.record_stream(stream)
            weights, ids = self._select_experts(hidden_states, router_logits, enable_force_load_balance)
            topk_done = stream.record_event()
        main.wait_event(topk_done)
        weights.record_stream(main)
        ids.record_stream(main)
        return weights, ids, topk_done

    def _can_route_on_owner(self, moe_comm_method, enable_force_load_balance: bool) -> bool:
        return (
            self.quant_type == QuantType.W4A8
            and not enable_force_load_balance
            and not _EXTRA_CTX.is_draft_model
            and _EXTRA_CTX.max_tokens_across_dp > 0
            and isinstance(moe_comm_method, AllGatherCommImpl)
            and isinstance(moe_comm_method.prepare_finalize, PrepareAndFinalizeWithAllGather)
            and not self.moe_config.is_sequence_parallel
            and moe_comm_method.prepare_finalize.can_use_flat_ep()
            and type(self.router) is AscendFusedTopKRouter
            and self.router.eplb_state is None
            and self.router.capture_fn is None
            and self.router.custom_routing_function is None
            and self.router._expert_pool_binding is None
            and self.router.scoring_func == "sqrtsoftplus"
            and not self.apply_router_weight_on_input
            and not self.mix_placement
            and not get_ascend_config().enable_force_eplb
            and self.moe_config.num_experts < 2**24
        )

    def can_use_mega_gate(self, backend, gate, hidden_states, image_token_mask=None):
        return (
            not _EXTRA_CTX.in_profile_run
            and not self.mix_placement
            and isinstance(self.router, AscendFusedTopKRouter)
            and get_moe_comm_type_for_layer(_EXTRA_CTX, self.layer_name) is MoECommType.FUSED_MC2
            and backend.supports_mega_gate(self, gate, hidden_states, image_token_mask)
        )

    def pop_symm_shared_state(self):
        state = getattr(self, "_symm_shared_state", (False, None))
        self._symm_shared_state = (False, None)
        return state

    def forward_impl(
        self,
        *,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        topk_after: torch.npu.Event | None = None,
        mega_gate: torch.nn.Module | None = None,
        prequantized_mx: tuple[torch.Tensor, ...] | None = None,
        image_token_mask: torch.Tensor | None = None,
        precomputed_local_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        early_shared_cb=None,
        symm_shared_ready_flag: torch.Tensor | None = None,
    ):
        routes = getattr(_EXTRA_CTX, "draft_moe_comm_types", None)
        if routes and self.layer_name in routes:
            with bind_draft_moe_layer(self.layer_name):
                extra_kwargs = {}
                if precomputed_local_topk is not None:
                    extra_kwargs["precomputed_local_topk"] = precomputed_local_topk
                if early_shared_cb is not None:
                    extra_kwargs["early_shared_cb"] = early_shared_cb
                if symm_shared_ready_flag is not None:
                    extra_kwargs["symm_shared_ready_flag"] = symm_shared_ready_flag
                return self._forward_with_preselected_comm(
                    hidden_states,
                    router_logits,
                    input_ids,
                    topk_after,
                    mega_gate=mega_gate,
                    prequantized_mx=prequantized_mx,
                    image_token_mask=image_token_mask,
                    **extra_kwargs,
                )
        extra_kwargs = {}
        if precomputed_local_topk is not None:
            extra_kwargs["precomputed_local_topk"] = precomputed_local_topk
        if early_shared_cb is not None:
            extra_kwargs["early_shared_cb"] = early_shared_cb
        if symm_shared_ready_flag is not None:
            extra_kwargs["symm_shared_ready_flag"] = symm_shared_ready_flag
        return self._forward_with_preselected_comm(
            hidden_states,
            router_logits,
            input_ids,
            topk_after,
            mega_gate=mega_gate,
            prequantized_mx=prequantized_mx,
            image_token_mask=image_token_mask,
            **extra_kwargs,
        )

    def _forward_with_preselected_comm(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
        topk_after: torch.npu.Event | None,
        *,
        mega_gate: torch.nn.Module | None,
        prequantized_mx: tuple[torch.Tensor, ...] | None,
        image_token_mask: torch.Tensor | None = None,
        precomputed_local_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        early_shared_cb=None,
        symm_shared_ready_flag: torch.Tensor | None = None,
    ):
        forward_context = get_forward_context()
        # When static kernels are enabled, the forward pass runs twice
        # (compilation + capture), causing moe_layer_index to overflow.
        if self.enable_npugraph_ex_static_kernel and forward_context.all_moe_layers:
            moe_layer_index = forward_context.moe_layer_index % (len(forward_context.all_moe_layers))
            forward_context.moe_layer_index = moe_layer_index

        # Load balancing for token distribution among experts in dummy_run.
        enable_force_load_balance = _EXTRA_CTX.in_profile_run

        lora_context = getattr(self, "_ascend_moe_lora_context", None)
        moe_comm_method = get_moe_comm_method(_EXTRA_CTX.moe_comm_type, self.moe_config)
        _EXTRA_CTX.moe_comm_method = moe_comm_method
        assert moe_comm_method is not None
        if lora_context is not None:
            sync_lora_context(self.quant_method, lora_context)

        num_source_tokens = hidden_states.shape[0]
        source_hidden_dim = hidden_states.shape[-1]
        source_dtype = hidden_states.dtype
        prepare_quant_type = self.quant_type
        if (
            prepare_quant_type in (QuantType.W8A8, QuantType.W8A8MXFP)
            and isinstance(moe_comm_method, AllGatherCommImpl)
            and self.moe_config.pcp_size > 1
            and not self.moe_config.is_sequence_parallel
            and (
                self.apply_router_weight_on_input
                # Subclasses can override expert selection and read activation values.
                or type(self.router) not in (AscendFusedTopKRouter, AscendGroupedTopKRouter)
            )
        ):
            prepare_quant_type = QuantType.NONE
        if self.router is None:
            raise RuntimeError("AscendRoutedExperts requires a router for expert selection.")
        symm_ag_disp_cfg = None
        if (
            precomputed_local_topk is not None
            and mega_gate is None
            and topk_after is None
            and isinstance(moe_comm_method, AllGatherCommImpl)
        ):
            from vllm_ascend.ops.fused_moe.symm_comm import get_symm_comm_for_ag_dispatch

            local_topk_ids, local_topk_weights = precomputed_local_topk
            symm_ag_disp_ctx = get_symm_comm_for_ag_dispatch(
                self.moe_config,
                hidden_dim=source_hidden_dim,
                top_k=local_topk_ids.shape[1],
                num_experts=self.moe_config.num_local_experts,
                m_pad=_EXTRA_CTX.max_tokens_across_dp,
            )
            if symm_ag_disp_ctx is not None:
                symm_ag_disp_cfg = (
                    symm_ag_disp_ctx,
                    _EXTRA_CTX.max_tokens_across_dp,
                    prequantized_mx,
                )
        topk_done = None
        if symm_ag_disp_cfg is not None:
            assert precomputed_local_topk is not None
            local_topk_ids, local_topk_weights = precomputed_local_topk
            moe_comm_method.prepare_finalize.num_tokens = hidden_states.shape[0]
            if hasattr(moe_comm_method.prepare_finalize, "_uneven_dp_splits"):
                moe_comm_method.prepare_finalize._uneven_dp_splits = None
                moe_comm_method.prepare_finalize._uneven_dp_offset = 0
            mc2_mask = None
            padded_hidden_states_shape = None
            pertoken_scale = None
            topk_weights = local_topk_weights
            topk_ids = local_topk_ids
        elif (
            mega_gate is None
            and topk_after is None
            and self._can_route_on_owner(moe_comm_method, enable_force_load_balance)
        ):
            assert isinstance(self.router, AscendFusedTopKRouter)
            assert isinstance(moe_comm_method.prepare_finalize, PrepareAndFinalizeWithAllGather)
            padding = _EXTRA_CTX.max_tokens_across_dp - hidden_states.shape[0]
            local_logits = torch.nn.functional.pad(router_logits, (0, 0, 0, padding)) if padding else router_logits
            local_ids = (
                torch.nn.functional.pad(input_ids, (0, padding)) if padding and input_ids is not None else input_ids
            )
            weights, ids = self.router._compute_native_routing(
                hidden_states, local_logits, torch.int32, input_ids=local_ids, input_ids_are_local=True
            )
            hidden_states, topk_weights, topk_ids, pertoken_scale = (
                moe_comm_method.prepare_finalize.prepare_owner_routes(hidden_states, weights, ids)
            )
            # Ordinary hash layers in this segment still consume the shared IDs.
            if self.router.is_routing_input_ids_producer and self.router.routing_input_ids_buffer is not None:
                assert input_ids is not None
                self.router._prepare_routing_input_ids(input_ids, hidden_states.shape[0])
            mc2_mask = None
            padded_hidden_states_shape = None
        else:
            prepare_output = moe_comm_method.prepare(
                hidden_states=hidden_states,
                router_logits=router_logits,
                # The SP model wrapper already shards and gathers the MoE sequence.
                replace_allreduce=self.moe_config.is_sequence_parallel,
                quant_type=prepare_quant_type,
            )
            if prepare_output.hidden_states is not hidden_states:
                # A changed token order or padded shape needs its own quantization.
                prequantized_mx = None
                if mega_gate is not None and image_token_mask is not None:
                    deepgemm_comm = cast(DeepGemmFusedMC2CommImpl, moe_comm_method)
                    image_token_mask = deepgemm_comm.pad_and_split_input_ids(image_token_mask)
            hidden_states = prepare_output.hidden_states
            router_logits = prepare_output.router_logits
            mc2_mask = prepare_output.mc2_mask
            padded_hidden_states_shape = prepare_output.padded_hidden_states_shape
            pertoken_scale = prepare_output.pertoken_scale
            if mega_gate is not None:
                topk_weights = topk_ids = None
            elif topk_after is None:
                topk_weights, topk_ids = self._select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    enable_force_load_balance=enable_force_load_balance,
                    input_ids=input_ids,
                )
            else:
                assert input_ids is None
                topk_weights, topk_ids, topk_done = self._select_experts_with_overlap(
                    hidden_states, router_logits, enable_force_load_balance, topk_after
                )
        self.ascend_pertoken_scale = pertoken_scale
        self.ascend_mc2_mask = mc2_mask
        symm_rs_ctx = None
        if (
            mega_gate is None
            and isinstance(moe_comm_method, AllGatherCommImpl)
            and source_dtype == torch.bfloat16
            and not self.moe_config.is_sequence_parallel
            and self.moe_config.pcp_size == 1
        ):
            from vllm_ascend.ops.fused_moe.symm_comm import get_symm_comm_for_rs

            symm_rs_ctx = get_symm_comm_for_rs(
                self.moe_config,
                hidden_dim=source_hidden_dim,
                top_k=self.moe_config.experts_per_token,
                m_pad=_EXTRA_CTX.max_tokens_across_dp,
            )
        if symm_ag_disp_cfg is not None:
            moe_comm_method.token_dispatcher._symm_ag_dispatch_cfg = symm_ag_disp_cfg
        self._symm_shared_state = (False, None)
        async_shared_flag = None
        if symm_rs_ctx is not None:
            from vllm_ascend.ops.fused_moe.symm_comm import should_use_async_shared_add_in_symm_rs

            tp_fused_mlp_active = getattr(self, "_tp_fused_mlp_cfg", None) is not None
            if (
                num_source_tokens > 0
                and early_shared_cb is not None
                and symm_shared_ready_flag is not None
                and should_use_async_shared_add_in_symm_rs(tp_fused_mlp_active)
            ):
                async_shared_flag = symm_shared_ready_flag
            moe_comm_method.token_dispatcher._symm_unpermute_rs_cfg = (
                symm_rs_ctx,
                _EXTRA_CTX.max_tokens_across_dp,
                num_source_tokens,
                async_shared_flag,
            )
            moe_comm_method.token_dispatcher._symm_rs_completed = False
            moe_comm_method.token_dispatcher._symm_rs_fused_shared = False
            moe_comm_method.token_dispatcher._symm_early_shared_out = None
            moe_comm_method.token_dispatcher._symm_early_shared_cb = early_shared_cb
        symm_rs_done = False
        try:
            if mega_gate is None:
                fused_experts_results: FusedExpertsResult = self.quant_method.apply(
                    layer=self,
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=None,
                    shared_experts_input=None,
                )
            else:
                assert self.moe_config.deepgemm_mega_moe and _EXTRA_CTX.moe_comm_type is MoECommType.FUSED_MC2
                fused_experts_results = self._deepgemm_mega_moe.apply(
                    self,
                    hidden_states,
                    None,
                    None,
                    gate=mega_gate,
                    prequantized_mx=prequantized_mx,
                    image_token_mask=image_token_mask,
                )
        finally:
            self.ascend_pertoken_scale = None
            self.ascend_mc2_mask = None
            if symm_ag_disp_cfg is not None:
                moe_comm_method.token_dispatcher._symm_ag_dispatch_cfg = None
            if symm_rs_ctx is not None:
                symm_rs_done = bool(getattr(moe_comm_method.token_dispatcher, "_symm_rs_completed", False))
                symm_rs_fused_shared = bool(
                    getattr(moe_comm_method.token_dispatcher, "_symm_rs_fused_shared", False)
                )
                early_shared_result = getattr(moe_comm_method.token_dispatcher, "_symm_early_shared_out", None)
                if async_shared_flag is not None and not symm_rs_fused_shared and early_shared_result is not None:
                    _, fallback_evt = early_shared_result
                    if fallback_evt is not None:
                        torch.npu.current_stream().wait_event(fallback_evt)
                    async_shared_flag.zero_()
                self._symm_shared_state = (symm_rs_fused_shared, early_shared_result)
                moe_comm_method.token_dispatcher._symm_unpermute_rs_cfg = None
                moe_comm_method.token_dispatcher._symm_rs_completed = False
                moe_comm_method.token_dispatcher._symm_rs_fused_shared = False
                moe_comm_method.token_dispatcher._symm_early_shared_cb = None
                moe_comm_method.token_dispatcher._symm_early_shared_out = None

        eplb_state = self.router.eplb_state
        if eplb_state is not None:
            # eplb_state imports vllm_ascend.ops.fused_moe at module scope, so a
            # top-level import here would close an import cycle.
            from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState

            assert isinstance(eplb_state, AscendEplbLayerState)
            all_gather_mask = None
            if use_allgather_eplb():
                assert isinstance(moe_comm_method.prepare_finalize, PrepareAndFinalizeWithAllGather)
                all_gather_mask = moe_comm_method.prepare_finalize.all_gather_eplb_mask
            if mega_gate is not None:
                topk_ids = self._deepgemm_mega_moe.topk_ids[: hidden_states.shape[0]]
            assert topk_ids is not None
            eplb_state.record_load(
                fused_experts_results.expert_tokens,
                fused_experts_results.group_list_type,
                topk_ids=topk_ids,
                num_source_tokens=num_source_tokens,
                is_sequence_parallel=self.moe_config.is_sequence_parallel,
                all_gather_mask=all_gather_mask,
            )

        assert _EXTRA_CTX.moe_comm_method is not None
        if symm_rs_done:
            routed_out = fused_experts_results.routed_out
        else:
            routed_out = _EXTRA_CTX.moe_comm_method.finalize(
                hidden_states=fused_experts_results.routed_out,
                reduce_results=isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl),
                padded_hidden_states_shape=padded_hidden_states_shape,
            )

        # Clear per-forward LoRA state from long-lived singletons.
        if lora_context is not None:
            sync_lora_context(self.quant_method, None)

        if self.return_with_event:
            return routed_out, RoutedMoEMilestones(
                routed_dispatch_start=fused_experts_results.before_dispatch_evt,
                shared_activation_overlap_start=fused_experts_results.shared_activation_overlap_start_evt,
                routed_combine_start=fused_experts_results.before_combine_evt,
                topk_done=topk_done,
            )

        # The vLLM FusedMoE forward_impl does not return events.
        return routed_out
