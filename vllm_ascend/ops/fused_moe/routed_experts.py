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
from copy import copy
from types import SimpleNamespace

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.utils import is_weak_contiguous
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoERouter, RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, use_cann_megamoe
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.eplb.adaptor.vllm_adaptor import VllmEplbAdaptor
from vllm_ascend.eplb.core.eplb_utils import init_eplb_config
from vllm_ascend.lora.fused_moe import sync_lora_context
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.force_eplb import get_force_eplb_topk
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
from vllm_ascend.ops.fused_moe.moe_utils import get_moe_num_logical_experts
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, maybe_trans_nz


def _prepare_expert_offload_before_super(layer_name, moe_config, quant_config, expert_map_manager) -> int | None:
    """Apply pre-super offload capacity and return the allocated slot count."""
    cfg = get_ascend_config().expert_offload_config
    if (moe_config is None or expert_map_manager is None
            or not cfg.expert_offload or quant_config is None
            or "mtp" in layer_name.split(".")):
        return
    if moe_config.ep_size != 1:
        return
    try:
        from vllm_ascend.expert_offload.expert_offload_manager import (
            get_expert_offload_manager,
            has_expert_offload_manager,
        )

        if not has_expert_offload_manager():
            return
        manager = get_expert_offload_manager()
    except (ImportError, AssertionError):
        return
    layer_idx = len(manager.moe_layers)
    total = int(moe_config.num_logical_experts)
    slots = int(cfg.num_device_experts_for_layer(layer_idx))
    if not 0 < slots < total or int(moe_config.num_local_experts) != total:
        return
    expert_map = torch.full((total,), -1, dtype=torch.int32)
    expert_map[:slots] = torch.arange(slots, dtype=torch.int32)
    expert_map_manager._local_num_experts = slots
    expert_map_manager._expert_map = expert_map
    moe_config.num_local_experts = slots
    logger.info_once(
        "[EXPERT-OFFLOAD] pre-super allocation: layer=%s logical_experts=%d device_slots=%d",
        layer_name, total, slots,
    )
    return slots


class AscendUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Unquantized MoE method with Ascend-specific kernels.

    The MLP stage is orchestrated by ``MoeActionMethod`` through the same
    gmm1 / act_quant / gmm2 hooks as the quantized schemes. This class
    duck-types the hook interface instead of inheriting ``AscendMoEScheme``
    because it must extend the upstream ``UnquantizedFusedMoEMethod``.
    """

    quant_type = QuantType.NONE

    def __init__(self, moe: FusedMoEConfig = None, tid2eid=None):
        super().__init__(moe=moe)
        vllm_config = get_current_vllm_config()
        self.dynamic_eplb = False if vllm_config.use_v2_model_runner else get_ascend_config().eplb_config.dynamic_eplb
        self.tid2eid = tid2eid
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
        w13_data = self._maybe_pad_weight(layer.w13_weight.data).transpose(1, 2).contiguous()
        replace_parameter(layer, "w13_weight", w13_data)

        w2_data = self._maybe_pad_weight(layer.w2_weight.data).transpose(1, 2).contiguous()
        replace_parameter(layer, "w2_weight", w2_data)

        # TODO: Current dispatch_ffn_combine/mega_moe fusion operator ONLY supports NZ format.
        # Therefore, we must cast weights to NZ when fusion is enabled.
        # Once the underlying dispatch_ffn_combine/mega_moe operator is updated to support
        # ND format (or other formats), remove this specific 'if' check and the forced
        # npu_format_cast. At that point, the operator should be able to handle weights
        # in their native format without explicit casting here.
        enable_fused_mc2 = get_ascend_config().enable_fused_mc2
        if enable_fused_mc2:
            use_megamoe = use_cann_megamoe(get_current_vllm_config())
            if not use_megamoe:
                layer.w13_weight.data = torch_npu.npu_format_cast(layer.w13_weight.data, ACL_FORMAT_FRACTAL_NZ)
                layer.w2_weight.data = torch_npu.npu_format_cast(layer.w2_weight.data, ACL_FORMAT_FRACTAL_NZ)
            if use_megamoe or self.dynamic_eplb:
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
                dynamic_eplb=self.dynamic_eplb,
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
        has_split_weight_lists = isinstance(w13_weight_list, list) and isinstance(w2_weight_list, list)
        if _EXTRA_CTX.use_mega_moe:
            w1 = w13_weight_list if isinstance(w13_weight_list, list) else [layer.w13_weight]
            w2 = w2_weight_list if isinstance(w2_weight_list, list) else [layer.w2_weight]
            w1_scale = None
            w2_scale = None
            w1_scale_bias = None
            w2_scale_bias = None
        else:
            if self.dynamic_eplb and not has_split_weight_lists:
                logger.warning_once(
                    "FUSED_MC2 is enabled with dynamic EPLB, but unquantized MoE weights are not split into "
                    "tensor lists. This may cause accuracy issues or communication hangs."
                )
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


def use_multistage_eplb_load(dynamic_eplb: bool, policy_type: int, collection_interval: int) -> bool:
    """Whether EPLB should retain a separate expert-load vector per step."""
    return dynamic_eplb and policy_type == 3 and collection_interval > 1


def make_eplb_placement_config(eplb_config, num_redundant_experts: int) -> SimpleNamespace:
    """Build the minimal config view consumed by init_eplb_config."""
    return SimpleNamespace(
        expert_map_path=eplb_config.expert_map_path,
        dynamic_eplb=eplb_config.dynamic_eplb,
        num_redundant_experts=num_redundant_experts,
    )


def _record_v2_eplb_load(router: FusedMoERouter, result: FusedExpertsResult) -> None:
    """Record the local expert counts supplied by the MoE operator."""
    eplb_state = router.eplb_state
    if eplb_state is None:
        return
    expert_tokens = result.expert_tokens
    if expert_tokens is None:
        raise RuntimeError("MRV2 EPLB requires operator-provided expert counts")
    expert_load_view = eplb_state.expert_load_view
    record_enabled = eplb_state.should_record_tensor
    if expert_load_view is None or record_enabled is None:
        raise RuntimeError("MRV2 EPLB load-recording state is not initialized")
    if expert_tokens.numel() != eplb_state.local_expert_count:
        raise RuntimeError(
            "MoE expert count does not match local EPLB experts: "
            f"{expert_tokens.numel()} != {eplb_state.local_expert_count}"
        )
    torch.ops.vllm.ascend_eplb_record_expert_tokens(
        expert_tokens,
        expert_load_view,
        record_enabled,
        result.group_list_type,
        eplb_state.local_expert_start,
    )


class EplbExpertTensorList(list[torch.Tensor]):
    """Per-expert tensors exposed through the upstream EPLB weight contract."""

    @property
    def shape(self) -> torch.Size:
        return torch.Size((len(self), *self[0].shape))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.empty_like:
            source = args[0]
            return cls(torch.empty_like(tensor, **(kwargs or {})) for tensor in source)
        return NotImplemented


class AscendRoutedExperts(RoutedExperts):  # type: ignore[no-redef]
    """Ascend-owned routed expert container.

    This keeps Ascend quant-method selection with the expert weight owner,
    matching upstream vLLM's RoutedExperts responsibility split.
    """

    moe_counter = -1

    def __init__(
        self,
        *args,
        tid2eid=None,
        n_shared_experts: int = 0,
        **kwargs,
    ):
        object.__setattr__(self, "tid2eid", tid2eid)
        if len(args) >= 3:
            offload_capacity = _prepare_expert_offload_before_super(
                args[0], args[2], args[3] if len(args) > 3 else kwargs.get("quant_config"),
                args[4] if len(args) > 4 else kwargs.get("expert_map_manager"),
            )
        else:
            offload_capacity = _prepare_expert_offload_before_super(
                kwargs.get("layer_name", ""), kwargs.get("moe_config"),
                kwargs.get("quant_config"), kwargs.get("expert_map_manager"),
            )
        object.__setattr__(self, "_offload_preallocated_capacity", offload_capacity)
        super().__init__(*args, **kwargs)
        if self.quant_config is None:
            # Preserve the pre-refactor BF16 lifecycle: let upstream create
            # weights first, then install the Ascend execution method.
            self._replace_quant_method(
                AscendUnquantizedFusedMoEMethod(
                    self.moe_config,
                    tid2eid=self.tid2eid,
                )
            )
        self.router: FusedMoERouter | None = None
        ascend_config = get_ascend_config()
        vllm_config = get_current_vllm_config()
        self.n_shared_experts = n_shared_experts
        self.mix_placement = getattr(ascend_config, "mix_placement", False)
        self.enable_npugraph_ex_static_kernel = ascend_config.ascend_compilation_config.enable_static_kernel
        self._use_v2_model_runner = bool(vllm_config.use_v2_model_runner)
        self.dynamic_eplb = False
        self.multi_stage = False
        self.load_counter = None
        self.num_iter = None
        self.moe_load: torch.Tensor | None = None
        self.ascend_expert_map: torch.Tensor | None = None
        self.log2phy: torch.Tensor | None = None
        self.global_redundant_expert_num: int = 0
        self.ascend_pertoken_scale: torch.Tensor | None = None
        self.ascend_mc2_mask: torch.Tensor | None = None
        if not self._use_v2_model_runner:
            self.init_eplb(n_shared_experts)
        self.return_with_event = False
        self._init_expert_offload()

        runner_type = getattr(vllm_config.model_config, "runner_type", None)
        if runner_type is None:
            logger.warning_once("The runner_type is not set when initializing the model config in the prefill stage")
        else:
            if vllm_config.model_config.runner_type == "draft":
                draft_model_config = vllm_config.speculative_config.draft_model_config
                draft_model_config.draft_moe_quant_type = self.quant_type

    def _init_expert_offload(self):
        self.enable_expert_offload = False
        self.enable_multi_card = False
        cfg = get_ascend_config().expert_offload_config
        if not cfg.expert_offload:
            return
        from vllm_ascend.expert_offload import ExpertOffloadManager
        from vllm_ascend.expert_offload.utils import (
            init_expert_offload_config,
            init_log2phy_for_offload,
            init_log2phy_for_offload_multi_card,
        )

        cfg = get_ascend_config().expert_offload_config
        self.enable_expert_offload = False
        self.enable_multi_card = False
        if "mtp" in self.layer_name.split(".") or self.quant_type == QuantType.NONE:
            return
        if cfg.cpu_moe.enabled and (
            self.activation != MoEActivation.SILU
            or self.moe_config.swiglu_limit != 10.0
            or self.apply_router_weight_on_input
        ):
            raise ValueError(
                f"CPU MoE layer {self.layer_name!r} requires SwiGLU with clamp=10 "
                "and route weighting on the expert output"
            )
        mgr = ExpertOffloadManager.get_instance() if cfg.expert_offload else None
        layer_idx = len(mgr.moe_layers) if mgr is not None else 0
        self.enable_expert_offload, _, capacity = init_expert_offload_config(
            cfg, self.moe_config.num_logical_experts, layer_idx
        )
        self.enable_expert_offload = self.enable_expert_offload and self.quant_type != QuantType.NONE
        self.enable_multi_card = False
        if not self.enable_expert_offload:
            return
        if self._use_v2_model_runner or self.dynamic_eplb:
            raise ValueError("Expert offload requires the v1 model runner with dynamic EPLB disabled")
        mgr = ExpertOffloadManager.get_instance()
        self.offload_layer_idx = len(mgr.moe_layers)
        self.global_num_experts = self.moe_config.num_logical_experts
        self.enable_multi_card = cfg.enable_multi_card and self.moe_config.ep_size > 1
        slots = capacity
        if self.enable_multi_card:
            if slots % self.moe_config.ep_size:
                raise ValueError("num_device_experts must be divisible by the expert parallel size")
            slots //= self.moe_config.ep_size
            self.log2phy = init_log2phy_for_offload_multi_card(
                self.global_num_experts, slots, self.moe_config.ep_size, self.ep_rank
            )
            self.ascend_expert_map = torch.arange(capacity, dtype=torch.int32)
        else:
            self.log2phy = init_log2phy_for_offload(self.global_num_experts, slots)
            # IDs are physical slots by the time AllGather dispatch runs.
            # The no-map path uses this layer's resident capacity.
            self.ascend_expert_map = None
        self.moe_config.num_local_experts = slots
        self._wrap_weight_loader_for_offload()
        self.quant_method.create_weights(
            layer=self,
            num_experts=slots,
            hidden_size=self.moe_config.hidden_dim,
            intermediate_size_per_partition=self.moe_config.intermediate_size_per_partition,
            params_dtype=self.params_dtype,
            weight_loader=self.weight_loader,
            unpadded_hidden_size=self.moe_config.hidden_dim_unpadded,
            global_num_experts=self.moe_config.num_experts,
        )
        mgr.init_layer_cpu_buffers(self, self.offload_layer_idx)
        from vllm_ascend.expert_offload.cpu_backend.wiring import attach_or_defer_cpu_expert_backend

        attach_or_defer_cpu_expert_backend(
            mgr,
            routed_experts=self,
            layer_name=self.layer_name,
            moe_config=self.moe_config,
            cpu_moe_config=cfg.cpu_moe,
            enable_multi_card=self.enable_multi_card,
            tp_size=get_current_vllm_config().parallel_config.tensor_parallel_size,
        )

    def _wrap_weight_loader_for_offload(self):
        """Wrap weight_loader to intercept w13/w2 weights and store them on CPU.

        Also intercepts scale/offset parameters for quantized models (W8A8).
        Uses weight_name substring matching to distinguish param types:
        - "weight_scale" → scale params
        - "weight_offset" → offset params
        - otherwise → weight params
        """
        from vllm_ascend.expert_offload import ExpertOffloadManager

        mgr = ExpertOffloadManager.get_instance()
        layer_moe_idx = self.offload_layer_idx
        # v0.25.1: weight_loader lives on routed_experts (RoutedExperts), not the
        # runner. Wrap it there so checkpoint loading of expert params (which hold
        # a reference to routed_experts.weight_loader set at create_weights time)
        # goes through the offload interceptor. Re-create weights after this so
        # the new params capture the wrapped loader.
        orig_wl = self.weight_loader
        # ndev = per-rank device slot count (== device weight dim0). The loader
        # fills the device weight with experts [0, ndev); num_device_experts is
        # the TOTAL slot count, so divide by ep_size. ep_size=1 (single-card) is
        # a no-op. CPU buffer still gets ALL experts (loaded above this guard).
        ndev = mgr.offload_config.num_device_experts_for_rank(
            layer_moe_idx, mgr.ep_size if self.enable_multi_card else 1
        )

        def _offload_weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, **kwargs):
            # --- Handle scale/offset/scale_bias params (quantized models) ---
            if "weight_scale" in weight_name:
                mgr._load_scale_shard(
                    layer_moe_idx,
                    expert_id,
                    "w13_weight_scale" if shard_id in ("w1", "w3") else "w2_weight_scale",
                    shard_id,
                    loaded_weight,
                )
            elif "weight_offset" in weight_name:
                mgr._load_scale_shard(
                    layer_moe_idx,
                    expert_id,
                    "w13_weight_offset" if shard_id in ("w1", "w3") else "w2_weight_offset",
                    shard_id,
                    loaded_weight,
                )
            elif "scale_bias" in weight_name:
                mgr._load_scale_shard(
                    layer_moe_idx,
                    expert_id,
                    "w13_scale_bias" if shard_id in ("w1", "w3") else "w2_scale_bias",
                    shard_id,
                    loaded_weight,
                )
            else:
                # --- Handle weight params (existing logic) ---
                if shard_id in ("w1", "w3"):
                    mgr.load_w13(layer_moe_idx, expert_id, loaded_weight, shard_id)
                elif shard_id == "w2":
                    mgr.load_w2(layer_moe_idx, expert_id, loaded_weight)
                # Only load to device if expert_id < num_device_experts
            local_id = self._map_global_expert_id_to_local_expert_id(expert_id)
            if 0 <= local_id < ndev:
                orig_wl(param, loaded_weight, weight_name, shard_id, expert_id, **kwargs)
            return True if kwargs.get("return_success", False) else None

        self.weight_loader = _offload_weight_loader

    def get_expert_weights(self) -> Iterable[torch.Tensor]:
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
                flattened_weights.append(EplbExpertTensorList(weight))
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

    def init_eplb(self, n_shared_experts):
        # EPLB initialization (Ascend-specific; mirrors old AscendFusedMoE logic).
        AscendRoutedExperts.moe_counter += 1
        self.moe_instance_id = AscendRoutedExperts.moe_counter

        eplb_config = get_ascend_config().eplb_config
        offload_capacity = getattr(self, "_offload_preallocated_capacity", None)
        if offload_capacity is not None and (
            self.moe_config.ep_size != 1
            or eplb_config.dynamic_eplb
            or eplb_config.expert_map_path
            or self.mix_placement
            or eplb_config.num_redundant_experts
            or self.moe_config.num_experts != self.moe_config.num_logical_experts
        ):
            raise ValueError(
                "Preallocated expert offload requires single-card static placement "
                "without redundant experts, an EPLB expert map, or mixed shared experts."
            )

        # The upstream FusedMoEFactory factory has already included redundant expert
        # slots in moe_config and allocated RoutedExperts weights accordingly.
        # Ascend's placement builder operates on logical expert IDs, so give it
        # a shallow config view with the logical count.
        placement_moe_config = copy(self.moe_config)
        placement_moe_config.num_experts = self.moe_config.num_logical_experts + (
            n_shared_experts if self.mix_placement else 0
        )
        allocated_redundancy = self.moe_config.num_experts - self.moe_config.num_logical_experts
        if eplb_config.num_redundant_experts not in (0, allocated_redundancy):
            raise ValueError(
                "Conflicting EPLB redundant expert counts: "
                f"allocated={allocated_redundancy}, Ascend={eplb_config.num_redundant_experts}."
            )
        placement_eplb_config = make_eplb_placement_config(eplb_config, allocated_redundancy)
        vllm_config = get_current_vllm_config()
        (
            self.global_expert_map,
            self.ascend_expert_map,
            self.log2phy,
            self.global_redundant_expert_num,
        ) = init_eplb_config(
            placement_eplb_config,
            AscendRoutedExperts.moe_counter,
            placement_moe_config,
            self.mix_placement,
            n_shared_experts,
            tp_size=vllm_config.parallel_config.tensor_parallel_size,
        )

        self.moe_config.global_redundant_expert_num = self.global_redundant_expert_num
        local_num_experts = self.moe_config.num_local_experts
        expected_local_num_experts = (
            placement_moe_config.num_experts + self.global_redundant_expert_num
        ) // self.moe_config.ep_size
        if offload_capacity is not None:
            # Offload retains every logical expert on the host but allocates
            # only resident NPU slots. _init_expert_offload builds log2phy next.
            expected_local_num_experts = offload_capacity
        if local_num_experts != expected_local_num_experts:
            raise ValueError(
                "EPLB local expert capacity mismatch: "
                f"allocated={local_num_experts}, placement={expected_local_num_experts}. "
                "Ensure vLLM and Ascend use the same redundant expert count."
            )
        # Keep ExpertMapManager's physical-expert map until checkpoint loading
        # finishes. The upstream loader uses it to place both original and
        # redundant physical experts. Ascend execution uses ascend_expert_map,
        # which maps logical expert IDs to the local physical slots.

        self.dynamic_eplb = eplb_config.dynamic_eplb and (self.log2phy is not None)
        self.multi_stage = False
        self.load_counter = None
        self.num_iter = None
        self.moe_load = torch.zeros(local_num_experts, dtype=torch.int64).npu()
        # Only FlashLB consumes a time series of expert loads. Other EPLB
        # policies (including the default SwiftBalance policy) expect one load
        # vector per layer and rank. Using the collection interval alone here
        # adds an unexpected window dimension and produces
        # [layer, rank, interval, expert] after all-gather.
        if use_multistage_eplb_load(
            self.dynamic_eplb,
            eplb_config.eplb_policy_type,
            eplb_config.expert_heat_collection_interval,
        ):
            self.multi_stage = True
            self.load_counter = torch.tensor(0, dtype=torch.int32, device="npu")
            self.num_iter = eplb_config.expert_heat_collection_interval
            self.moe_load = torch.zeros((self.num_iter, local_num_experts), dtype=torch.int32, device="npu")

        # Level-2 sleep discards NPU tensors that are not parameters/buffers.
        # Register Ascend runtime EPLB NPU state as named buffers for wake restore.
        # ascend_expert_map stays a plain CPU attribute and does not need promotion.
        self._promote_attr_to_buffer("log2phy")
        if self.dynamic_eplb:
            self._promote_attr_to_buffer("moe_load")
            if self.multi_stage:
                self._promote_attr_to_buffer("load_counter")

        # Register this MoE layer with EPLB for PP compatibility.
        # PPMissingLayer (nn.Identity) never calls AscendFusedMoE.__init__,
        # so only real MoE layers on this rank are registered.
        VllmEplbAdaptor.register_layer(self)

    def _promote_attr_to_buffer(self, name: str) -> None:
        """Move an existing tensor attribute onto a Level-2 restorable named buffer."""
        tensor = getattr(self, name, None)
        if tensor is None:
            return
        delattr(self, name)
        self.register_buffer(name, tensor)

    def _get_quant_method(self, prefix, quant_config, moe_config):
        if quant_config is None:
            method = super()._get_quant_method(prefix, quant_config, moe_config)
        else:
            method = quant_config.get_quant_method(self, prefix, tid2eid=self.tid2eid)

        if "mtp" not in prefix.split(".") and get_ascend_config().expert_offload_config.cpu_moe.enabled:
            scheme = getattr(method, "quant_method", None)
            quant_type = getattr(scheme, "quant_type", QuantType.NONE)
            model_type = get_current_vllm_config().model_config.hf_text_config.model_type
            if model_type != "deepseek_v4" or quant_type != QuantType.W4A8MXFP:
                quant_name = getattr(quant_type, "name", quant_type)
                raise ValueError(
                    "CPU MoE requires DeepSeek V4 with W4A8 MXFP4 routed experts, "
                    f"but layer {prefix!r} uses model_type={model_type!r}, quant_type={quant_name}"
                )
        return method

    def get_eplb_parameter(self, name: str):
        """Return an expert parameter from the refactored weight owner."""
        return getattr(self, name)

    @property
    def ascend_expert_map(self) -> torch.Tensor | None:
        """Return the global-to-local map used by Ascend MoE execution."""
        if getattr(self, "_use_v2_model_runner", False):
            return self.expert_map
        return getattr(self, "_ascend_expert_map", None)

    @ascend_expert_map.setter
    def ascend_expert_map(self, expert_map: torch.Tensor | None) -> None:
        object.__setattr__(self, "_ascend_expert_map", expert_map)

    def update_expert_map(self, new_expert_map: torch.Tensor | None = None) -> None:
        """Update the upstream map or preserve the legacy Ascend update API."""
        if new_expert_map is None:
            super().update_expert_map()
            return
        self.ascend_expert_map = new_expert_map
        self.expert_map_manager._expert_map = new_expert_map

    def get_log2phy_map(self) -> torch.Tensor | None:
        return self.log2phy

    @property
    def ep_rank(self) -> int:
        return self.moe_config.ep_rank

    def clear_moe_load(self) -> None:
        assert self.moe_load is not None
        self.moe_load.zero_()
        if self.multi_stage:
            assert self.load_counter is not None
            self.load_counter.zero_()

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
        if self.log2phy is not None and not self.enable_expert_offload:
            topk_ids = self.log2phy[topk_ids]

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
        if get_ascend_config().enable_force_eplb:
            topk_ids = get_force_eplb_topk(topk_ids, num_logical_experts)
        elif enable_force_load_balance:
            random_matrix = torch.rand(
                topk_ids.size(0),
                num_logical_experts,
                device=topk_ids.device,
            )
            topk_ids = torch.argsort(random_matrix, dim=1)[:, : topk_ids.size(1)].to(topk_ids.dtype)

        return topk_weights, topk_ids

    def forward_impl(
        self,
        *,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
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
        if lora_context is not None:
            sync_lora_context(self.quant_method, lora_context)

        prepare_output = _EXTRA_CTX.moe_comm_method.prepare(
            hidden_states=hidden_states,
            router_logits=router_logits,
            # The SP model wrapper already shards and gathers the MoE sequence.
            replace_allreduce=self.moe_config.is_sequence_parallel,
            quant_type=self.quant_type,
        )
        hidden_states = prepare_output.hidden_states
        router_logits = prepare_output.router_logits
        mc2_mask = prepare_output.mc2_mask
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape
        pertoken_scale = prepare_output.pertoken_scale
        if self.router is None:
            raise RuntimeError("AscendRoutedExperts requires a router for expert selection.")
        topk_weights, topk_ids = self._select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            enable_force_load_balance=enable_force_load_balance,
            input_ids=input_ids,
        )
        self.ascend_pertoken_scale = pertoken_scale
        self.ascend_mc2_mask = mc2_mask
        try:
            if self.enable_expert_offload:
                from vllm_ascend.expert_offload.routed_experts import apply_offloaded_experts

                fused_experts_results = apply_offloaded_experts(
                    self, hidden_states, topk_weights, topk_ids, router_logits
                )
            else:
                fused_experts_results: FusedExpertsResult = self.quant_method.apply(
                    layer=self,
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=None,
                    shared_experts_input=None,
                )
        finally:
            self.ascend_pertoken_scale = None
            self.ascend_mc2_mask = None

        if self._use_v2_model_runner:
            _record_v2_eplb_load(self.router, fused_experts_results)

        if self.dynamic_eplb and _EXTRA_CTX.eplb_heat_collection_status:
            expert_tokens = fused_experts_results.expert_tokens
            group_list_type = fused_experts_results.group_list_type
            assert expert_tokens is not None and group_list_type is not None, (
                "expert_tokens and group_list_type should not be None when dynamic_eplb is enabled."
            )
            local_load = (
                expert_tokens
                if group_list_type == 1
                else torch.cat([expert_tokens[:1], expert_tokens[1:] - expert_tokens[:-1]])
            )
            assert self.moe_load is not None
            if self.multi_stage:
                assert self.load_counter is not None and self.num_iter is not None
                cur_iter = torch.remainder(self.load_counter, self.num_iter)
                self.moe_load.index_add_(
                    dim=0, index=cur_iter, source=local_load.to(torch.int32, non_blocking=True).view(1, -1)
                )
                self.load_counter.add_(1)
            else:
                self.moe_load.add_(local_load)

        routed_hidden_states = fused_experts_results.routed_out
        if fused_experts_results.cpu_expert_task is not None:
            from vllm_ascend.expert_offload.hybrid_executor import HybridExpertExecutor

            routed_hidden_states = HybridExpertExecutor.finish(
                routed_hidden_states, fused_experts_results.cpu_expert_task
            )
        routed_out = _EXTRA_CTX.moe_comm_method.finalize(
            hidden_states=routed_hidden_states,
            reduce_results=isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl),
            padded_hidden_states_shape=padded_hidden_states_shape,
        )

        # Clear per-forward LoRA state from long-lived singletons.
        if lora_context is not None:
            sync_lora_context(self.quant_method, None)

        if self.return_with_event:
            return routed_out, RoutedMoEMilestones(
                routed_dispatch_start=fused_experts_results.before_dispatch_evt,
                routed_gmm2_start=fused_experts_results.before_gmm2_evt,
                routed_combine_start=fused_experts_results.before_combine_evt,
            )

        # The vLLM FusedMoE forward_impl does not return events.
        return routed_out
