#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F
from vllm import envs
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoERouter
from vllm.model_executor.layers.fused_moe.layer import MoERunner
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter
from vllm.model_executor.layers.fused_moe.runner.moe_runner import _moe_forward_shared, _unpack, get_layer_from_name
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import (
    _EXTRA_CTX,
    MoECommType,
    get_moe_comm_type_for_layer,
    record_deepgemm_moe_layer,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.ffn_dual_overlap import (
    can_run_moe_microbatch_pipeline,
    run_moe_microbatch_pipeline,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method, setup_moe_comm_method
from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.ops.fused_moe.routed_experts_capture import collect_local_routing_rows
from vllm_ascend.ops.fused_moe.shared_experts import (
    AscendSharedExperts,
    PreparedSharedExpertExecution,
    SharedExpertParallelMode,
    SubmittedSharedExpertGateUp,
    shared_expert_gate_add_is_local,
)
from vllm_ascend.utils import super_kernel_scope


def _ascend_moe_forward_shared_sp_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    layer_name: object,
    hidden_dim_unpadded: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer the local SP outputs of the shared-expert custom op.

    The explicit shared input contains all gathered tokens, while the real
    shared output has already been reduce-scattered back to the routed input's
    local token count. The upstream fake uses the shared input's token count,
    which is only correct before the early all-gather optimization.
    """
    del router_logits, input_ids, layer_name
    if shared_experts_input is None:
        shared_experts_input = hidden_states
    shared_out = shared_experts_input.new_empty(
        (*hidden_states.shape[:-1], shared_experts_input.shape[-1]),
    )
    if hidden_dim_unpadded > 0:
        fused_out = hidden_states.new_empty(
            (*hidden_states.shape[:-1], hidden_dim_unpadded),
        )
    else:
        fused_out = torch.empty_like(hidden_states)
    return shared_out, fused_out


# Keep the gathered shared input as an explicit graph dependency, but expose
# the SP-local shared output shape to torch.compile/ACL graph tracing.
direct_register_custom_op(
    op_name="ascend_moe_forward_shared_sp",
    op_func=_moe_forward_shared,
    fake_impl=_ascend_moe_forward_shared_sp_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _explicit_muls_add_enabled() -> bool:
    if (
        not HAS_TRITON
        or envs.VLLM_BATCH_INVARIANT
        or not get_current_hardware_profile().supports(HardwareCapability.GRAPH_MULS_ADD_FUSION)
    ):
        return False

    try:
        compilation_config = get_ascend_config().ascend_compilation_config
    except RuntimeError:
        return False
    return compilation_config.fuse_muls_add


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    storage_a = a.untyped_storage()
    storage_b = b.untyped_storage()
    return storage_a.size() > 0 and storage_a.data_ptr() == storage_b.data_ptr()


def _ascend_moe_routed_input_transform_sp(
    hidden_states: torch.Tensor,
    layer_name: str,
    routed_out_dim: int,
    shared_gather_factor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SP shared-expert async gather overlapped with routed input transform."""
    del routed_out_dim, shared_gather_factor
    runner = get_forward_context().no_compile_layers[layer_name]
    routed_input, shared_input = runner._apply_routed_input_transform_sp_impl(hidden_states)
    if _shares_storage(routed_input, hidden_states):
        routed_input = routed_input.clone()
    if _shares_storage(shared_input, hidden_states) or _shares_storage(shared_input, routed_input):
        shared_input = shared_input.clone()
    return routed_input, shared_input


def _ascend_moe_routed_input_transform_sp_fake(
    hidden_states: torch.Tensor,
    layer_name: str,
    routed_out_dim: int,
    shared_gather_factor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del layer_name
    routed_out = hidden_states.new_empty((*hidden_states.shape[:-1], routed_out_dim))
    shared_out = hidden_states.new_empty((hidden_states.shape[0] * shared_gather_factor, *hidden_states.shape[1:]))
    return routed_out, shared_out


# Keep auxiliary-stream switches and events inside an opaque custom op so
# piecewise FX splitting (split_module -> free_symbols) never sees Stream
# objects crossing partition boundaries while preserving NPU multi-stream
# overlap during both eager execution and ACLGraph capture.
direct_register_custom_op(
    op_name="ascend_moe_routed_input_transform_sp",
    op_func=_ascend_moe_routed_input_transform_sp,
    fake_impl=_ascend_moe_routed_input_transform_sp_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _ascend_moe_routed_output_transform_sp(
    fused_output: torch.Tensor,
    layer_name: str,
    output_dim: int,
) -> torch.Tensor:
    """Run routed output transform and join the deferred SP shared-expert stream."""
    del output_dim
    runner = get_forward_context().no_compile_layers[layer_name]
    out = runner._apply_routed_output_transform_sp_impl(fused_output)
    if _shares_storage(out, fused_output):
        out = out.clone()
    return out


def _ascend_moe_routed_output_transform_sp_fake(
    fused_output: torch.Tensor,
    layer_name: str,
    output_dim: int,
) -> torch.Tensor:
    del layer_name
    return fused_output.new_empty((*fused_output.shape[:-1], output_dim))


direct_register_custom_op(
    op_name="ascend_moe_routed_output_transform_sp",
    op_func=_ascend_moe_routed_output_transform_sp,
    fake_impl=_ascend_moe_routed_output_transform_sp_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _plain_tail_add_enabled() -> bool:
    """Whether the MoE tail combine may use a plain tensor add.

    ``torch._foreach_add`` is required while the superkernel is in use: the
    superkernel generation path only accepts the combine through the
    multi-tensor op, and a plain ``aclnnAdd`` disconnects the graph. Static
    kernel does not impose that requirement. Outside the superkernel both forms
    are bit-identical elementwise adds, and the plain one avoids one op launch
    per MoE layer.
    """
    try:
        compilation_config = get_ascend_config().ascend_compilation_config
    except RuntimeError:
        # Runners built outside ``init_ascend_config`` (unit tests) keep the
        # graph-safe default.
        return False
    # TODO: revisit when the superkernel supports DSL and Triton operators. The
    # plain add is an aclnn op today, so it cannot be captured into the
    # superkernel graph; once it can, the guard can be dropped and both modes
    # take this path.
    return not compilation_config.enable_super_kernel


class AscendMoERunner(MoERunner):  # type: ignore[no-redef]
    # Keeps the graph-safe path for instances built without ``__init__`` (tests
    # construct runners via ``__new__`` to exercise single helpers); ``__init__``
    # overrides it with the mode resolved from the compilation config.
    _plain_tail_add: bool = False
    _explicit_muls_add: bool = False
    # The value the router's gating kernel was constructed with; ``None`` when
    # the router does not take a routed_scaling_factor at all.
    _router_routed_scaling_factor: float | None = None

    def __init__(
        self,
        layer_name,
        moe_config: FusedMoEConfig,
        router: FusedMoERouter,
        routed_experts: AscendRoutedExperts,
        enable_dbo=False,
        gate=None,
        shared_experts=None,
        shared_expert_gate=None,
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=1,
        divide_shared_output_in_fp16=False,
        routed_scale_mode=None,
    ):
        from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode

        if routed_scale_mode is None:
            routed_scale_mode = (
                RoutedScaleMode.OUTPUT_FP16_GUARD if divide_shared_output_in_fp16 else RoutedScaleMode.ROUTER
            )
        super().__init__(
            layer_name,
            moe_config,
            router,
            routed_experts,
            enable_dbo,
            gate,
            shared_experts,
            shared_expert_gate,
            routed_input_transform,
            routed_output_transform,
            routed_scaling_factor,
            routed_scale_mode=routed_scale_mode,
        )
        self._gate = gate
        self.hidden_size = moe_config.hidden_dim
        self._explicit_muls_add = (
            _explicit_muls_add_enabled() and self.routed_output_transform is None and self.routed_scaling_factor != 1.0
        )

        # Resolved once so the hot path never reads the config. See
        # ``_plain_tail_add_enabled`` for why the graph modes keep foreach.
        self._plain_tail_add = _plain_tail_add_enabled()

        self.quant_type = routed_experts.quant_type
        self.routed_experts.router = router
        if hasattr(router, "num_logical_experts"):
            router.num_logical_experts = moe_config.num_logical_experts
        if getattr(router, "eplb_state", None) is not None:
            from vllm_ascend.ops.triton.eplb import _EPLB_MAP_KERNEL

            # The model runner holds its JIT registry window during construction.
            _EPLB_MAP_KERNEL.register_warmup(moe_config.num_logical_experts, moe_config.experts_per_token)
        # Upstream FusedMoEFactory constructs plain FusedTopKRouter without
        # forwarding routed_scaling_factor even under RoutedScaleMode.ROUTER,
        # while RoutedExperts always receives the router-side factor. Sync it
        # onto the router once before snapshotting so both 910 and 310P kernels
        # apply the configured scale exactly once.
        router_scale = getattr(router, "routed_scaling_factor", None)
        routed_experts_scale = getattr(routed_experts, "routed_scaling_factor", 1.0)
        if (
            not routed_scale_mode.scales_output
            and router_scale == 1.0
            and routed_experts_scale is not None
            and routed_experts_scale != 1.0
        ):
            router.routed_scaling_factor = routed_experts_scale
        # The gating kernel takes routed_scaling_factor as an argument, so a
        # factor owned by the runner can be applied inside the kernel instead
        # of by a separate multiply on topk_weights (see forward). Snapshot
        # the construction-time value so the hand-off never accumulates.
        self._router_routed_scaling_factor = getattr(router, "routed_scaling_factor", None)

        self.moe_config.tp_group = get_tp_group()
        self.moe_config.dp_group = get_dp_group()
        if self.moe_config.ep_size > 1:
            self.moe_config.ep_group = get_ep_group()
            self.moe_config.mc2_group = get_mc2_group()

        scheme = getattr(getattr(routed_experts, "quant_method", None), "quant_method", None)
        setup_moe_comm_method(
            self.moe_config, self.quant_type, packed_weights=getattr(scheme, "deepgemm_packed_weights", None)
        )
        record_deepgemm_moe_layer(layer_name, self.moe_config.deepgemm_mega_moe)
        if self.moe_config.deepgemm_mega_moe and (
            shared_expert_gate is not None or routed_input_transform is not None or routed_output_transform is not None
        ):
            raise ValueError("DeepGEMM shared and routed experts must use the same input without a gate")
        self.ascend_shared_experts = None
        if shared_experts is not None:
            routed_experts.return_with_event = True
            self.ascend_shared_experts = AscendSharedExperts(
                shared_experts,
                self.moe_config,
                self.quant_type,
                self._quant_method,
            )
            if self.moe_config.deepgemm_mega_moe:
                routed_experts._deepgemm_mega_moe_shared_experts = weakref.ref(self.ascend_shared_experts)
            # Weight loading runs after construction, so the shared expert
            # hands out a live payload that it fills in once both shared
            # linears are rebuilt. Install it explicitly here: the routed
            # layer is the only module the quant methods
            # (``get_fused_mc2_weights``) and the MegaMoe communicator see.
            self.routed_experts.ascend_megamoe_shared_fusion = self.ascend_shared_experts.megamoe_shared_fusion()
            if (
                self._can_overlap_sp_shared_with(self.routed_input_transform)
                or self.ascend_shared_experts.parallel_mode() is SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL
            ):
                self._forward_entry = torch.ops.vllm.ascend_moe_forward_shared_sp

        # Communication objects are shared across MoE layers. Keep the bound
        # activation with its owning layer when a later layer replaces them.
        self.routed_experts.mega_moe_activation_kwargs = getattr(
            get_moe_comm_method(MoECommType.FUSED_MC2, self.moe_config), "mega_moe_activation_kwargs", None
        )
        alltoall_comm = get_moe_comm_method(MoECommType.ALLTOALL, self.moe_config)
        if alltoall_comm is not None:
            expert_ids_per_ep_rank = getattr(alltoall_comm.token_dispatcher, "expert_ids_per_ep_rank", None)
            if expert_ids_per_ep_rank is not None:
                self.routed_experts.register_buffer(
                    "expert_ids_per_ep_rank",
                    expert_ids_per_ep_rank,
                    persistent=False,
                )

    def restore_routed_experts_rows(self, topk_ids: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        return collect_local_routing_rows(
            topk_ids,
            ctx,
            dp_rank=self.moe_config.dp_group.rank_in_group,
            tp_size=self.moe_config.tp_group.world_size,
        )

    def mega_mhc_mx_output(self, x: torch.Tensor, image_token_mask: torch.Tensor | None = None):
        """Resolve the routed scratch only when MoE will consume the same rows."""
        backend = getattr(self.routed_experts, "_deepgemm_mega_moe", None)
        if (
            backend is None
            # DeepGEMM's all-to-all prepare preserves nonempty local rows at TP1,
            # even when the shared DP context advertises a larger padded count.
            or (self.moe_config.tp_group.world_size > 1 and (_EXTRA_CTX.padded_num_tokens or 0) > x.shape[0])
            or not self._megamoe_shared_expert_fused
            or not self.is_internal_router
            or not self.routed_experts.can_use_mega_gate(backend, self.gate, x, image_token_mask)
        ):
            return None
        return backend.mx_activation_output(x)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | None = None,
        *,
        prequantized_mx: tuple[torch.Tensor, ...] | None = None,
        image_token_mask: torch.Tensor | None = None,
        can_defer_add: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Mirror of upstream ``MoERunner.forward`` (this class is instantiated
        through the OOT PluggableLayer dispatch of ``MoERunner``).

        Upstream inlines the shared+routed output combine, which is not
        exposed as an overridable hook, so the combine is routed through
        ``_combine_shared_and_routed_output``. It uses a plain tensor add
        unless the superkernel / static-kernel graph requires the multi-tensor
        form; see that method for the details. Every other step, including the
        runtime-aware reduction hooks (#16550), is inherited unchanged.

        With ``can_defer_add``, a caller that can consume both outputs may
        receive ``(shared, routed)`` instead. The pair must be ready to add
        and match the original input's shape and dtype with contiguous layout.
        Callers must also handle the combined tensor when deferral is unsafe.
        """
        defer_add_input = hidden_states if can_defer_add else None
        # Apply transform for routed experts (e.g., latent projection for
        # latent MoE). When the caller pre-applies the routed input transform
        # outside the runner (e.g. to overlap it on a separate stream), it
        # passes the already-transformed routed input as ``hidden_states`` and
        # the original hidden states as ``shared_experts_input``; skip the
        # transform in that case so shared experts still see the original input.
        raw_latent_input = shared_experts_input is None and self._use_latent_moe_overlap()
        if shared_experts_input is None and not raw_latent_input:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)

        if raw_latent_input:
            # Keep the projection and its stream events inside the same opaque
            # graph operation. The fake returns a routed tensor of latent width.
            og_hidden_dim_pre_xform = None
            og_hidden_dim_post_xform = hidden_states.shape[-1]
            hidden_dim_unpadded = self.routed_input_transform.output_size
        else:
            hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = self._maybe_pad_hidden_states(
                shared_experts_input, hidden_states
            )
            hidden_dim_unpadded = self.moe_config.hidden_dim_unpadded if self._quant_method.has_unpadded_output else 0

        layer_name = self._encode_layer_name()
        if prequantized_mx is None:
            result = self._forward_entry(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                layer_name,
                hidden_dim_unpadded,
            )
        else:
            # The enclosing mHC+MoE custom op already owns these scratch
            # views. Keep them within that op instead of exposing them in FX.
            # Match the ordinary entry point's ordinal advance for mixed paths.
            if isinstance(layer_name, str) and layer_name == "from_forward_context":
                if get_layer_from_name(layer_name) is not self:
                    raise RuntimeError(f"Unexpected MoE layer order for {self.layer_name}")
            result = self._forward_impl(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                prequantized_mx=prequantized_mx,
                image_token_mask=image_token_mask,
            )

        #
        # Note: there are two all-reduce points below. They are mutually
        # exclusive, controlled by _fused_output_is_reduced
        #  - When True: the combine kernel already reduced fused_output,
        #    so we reduce shared_output here to match, then skip the
        #    all-reduce in _maybe_reduce_final_output.
        #  - When False: neither output is reduced yet, so we combine
        #    them first and all-reduce the sum in _maybe_reduce_final_output.

        # Extract outputs from result
        shared_output, fused_output = _unpack(result)

        if self._megamoe_shared_expert_fused or self._shared_gate_add_enabled:
            # The selected kernel already combined the shared contribution
            # into fused_output, and forward_impl returned shared_out=None.
            # Force None here too so Dynamo specializes the skip-branch:
            # the _forward_entry custom op's fake impl declares a tensor
            # output, so without this the compiled graph bakes in the
            # combine add, which then receives None at replay time and
            # fails the aten schema check (List[Tensor]).
            shared_output = None

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]

        # Sharded gate/add performs any missing routed TP reduction inside
        # the opaque forward entry, before mixing complete shared values.
        fused_output_is_reduced = self._fused_output_is_reduced or (
            self._shared_gate_add_enabled
            and self._get_shared_expert_parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
        )

        # Latent routed output has to be reduced before output transform,
        # because the transform may include non-linear normalization.
        fused_output, fused_output_is_reduced = self._maybe_reduce_routed_output_before_transform(
            fused_output,
            fused_output_is_reduced,
        )

        # If routed output is already reduced, reduce shared to match.
        # See note above re: the two all-reduce points.
        shared_output = self._maybe_reduce_shared_expert_output(shared_output, fused_output_is_reduced)

        # The caller may replace the tail add only when there is no work
        # that must consume the combined expert result here.
        if defer_add_input is not None and (
            not self._plain_tail_add
            or self._needs_final_output_reduction()
            or isinstance(self.router, ZeroExpertRouter)
            or (og_hidden_dim_post_xform is not None and 0 < og_hidden_dim_post_xform < defer_add_input.shape[-1])
        ):
            defer_add_input = None

        result = self._maybe_fused_muls_add(shared_output, fused_output, defer_add_input=defer_add_input)
        if isinstance(result, tuple):
            return result

        result = self._maybe_reduce_final_output(result, og_hidden_dim_post_xform, fused_output_is_reduced)

        return self._maybe_add_zero_expert_output(result)

    def _maybe_fused_muls_add(
        self,
        shared_output: torch.Tensor | None,
        fused_output: torch.Tensor,
        *,
        defer_add_input: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Combine expert outputs, using fused scale/add where supported."""
        # When MegaMoe fused the shared expert, the factor was already handed
        # to the gating kernel by ``_sync_router_routed_scaling_factor`` and
        # applied to the topk weights, so its output already is the final MoE
        # result; scaling here would wrongly scale the shared-expert
        # contribution too.
        if not self._megamoe_shared_expert_fused:
            # FP16 must use the existing overflow-safe scaling of the shared output.
            if (
                self._explicit_muls_add
                and shared_output is not None
                and fused_output.dtype in (torch.bfloat16, torch.float32)
            ):
                return torch.ops.vllm.muls_add(fused_output, shared_output, self.routed_scaling_factor)

            shared_output, fused_output = self._maybe_apply_routed_scale_to_output(shared_output, fused_output)

        # A native transform may accumulate the shared output in its epilogue.
        if shared_output is not None and getattr(self.routed_output_transform, "accumulates_residual", False):
            result = self.apply_routed_output_transform(fused_output, residual=shared_output)
        else:
            fused_output = self.apply_routed_output_transform(fused_output)
            if (
                defer_add_input is not None
                and shared_output is not None
                and shared_output.dtype == fused_output.dtype == defer_add_input.dtype
                and shared_output.shape == fused_output.shape == defer_add_input.shape
                and shared_output.is_contiguous()
                and fused_output.is_contiguous()
            ):
                return shared_output, fused_output
            result = (
                fused_output
                if shared_output is None
                else self._combine_shared_and_routed_output(shared_output, fused_output)
            )

        return result

    def _sync_router_routed_scaling_factor(self, megamoe_shared_fused: bool) -> None:
        """Point the router at the routed_scaling_factor this step must apply.

        The gating kernel accepts the factor as an argument, so a scale owned
        by the runner can be applied inside the kernel instead of by a
        standalone multiply on ``topk_weights``. That is what MegaMoe needs:
        it combines routed and shared inside the operator, so the factor has
        to be on the topk weights before the call and must not be applied to
        the operator output.

        Exactly one of the router and the runner holds the factor (the other
        is 1.0), so the product below keeps the total scale unchanged for
        every ``routed_scale_mode``. The value is recomputed from the
        construction-time snapshot on every step, so a runtime fallback out of
        shared fusion restores the router instead of double-scaling.
        """
        base = self._router_routed_scaling_factor
        if base is None:
            # The router has no gating-kernel scale; the comm-layer fold keeps
            # handling the factor (see ``ascend_megamoe_fold_scale``).
            if megamoe_shared_fused:
                self.routed_experts.ascend_megamoe_fold_scale = self.routed_scaling_factor
            return
        if megamoe_shared_fused:
            # The gating kernel now applies the factor, so there is nothing
            # left for the comm layer to fold into the topk weights.
            self.routed_experts.ascend_megamoe_fold_scale = 1.0
            effective = base * self.routed_scaling_factor
        else:
            effective = base
        if self.router.routed_scaling_factor != effective:
            self.router.routed_scaling_factor = effective

    def _combine_shared_and_routed_output(
        self,
        shared_output: torch.Tensor,
        fused_output: torch.Tensor,
    ) -> torch.Tensor:
        """Sum the shared and routed MoE outputs.

        Both branches are the same bf16 elementwise add and produce identical
        results; they only differ in the kernel that performs it. The plain
        add is used unless a graph mode requires the multi-tensor form, which
        is decided once in ``__init__``.
        """
        if self._plain_tail_add:
            return shared_output + fused_output
        return torch._foreach_add([shared_output], [fused_output])[0]

    @property
    def _shared_gate_add_enabled(self) -> bool:
        shared = getattr(self, "ascend_shared_experts", None)
        return (
            shared is not None
            and not self._megamoe_shared_expert_fused
            and self._plain_tail_add
            and (
                shared_expert_gate_add_is_local(
                    shared.parallel_mode(), getattr(getattr(self.moe_config, "tp_group", None), "world_size", 0)
                )
                or (
                    shared.parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
                    and get_ascend_device_type() is AscendDeviceType.A5
                )
            )
            and getattr(shared.layer, "expert_gate", None) is not None
            and self.routed_scaling_factor == 1
            and self.routed_output_transform is None
            and self.moe_config.hidden_dim_unpadded in (0, self.moe_config.hidden_dim)
        )

    @property
    def is_internal_router(self) -> bool:
        # main (cdc4824a21): vllm#51838 removed the gate branch in
        # DeepseekV2MoE.forward, always passing router_logits=hidden_states.
        # The runner must recompute router_logits via the gate.
        return self.gate is not None

    @property
    def use_dp_chunking(self) -> bool:
        """Ascend uses its own forward_impl path, not the FlashInfer Cutlass
        chunked path. Always return False to stay on forward_impl."""
        return False

    def _can_overlap_sp_shared_with(self, routed_transform: object | None) -> bool:
        """Limit SP shared-expert overlap changes to routed transforms.

        Kimi-K3 is currently the only Ascend model that supplies these latent
        transforms. Keep the guard capability-based so every model without
        them stays on the original single-stream synchronization path.
        """
        shared_experts = getattr(self, "ascend_shared_experts", None)
        return (
            routed_transform is not None
            and shared_experts is not None
            and shared_experts.multistream_overlap
            and shared_experts.parallel_mode()
            in (SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY, SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL)
        )

    def _can_defer_sp_shared_output_wait(self) -> bool:
        # A residual-accumulating projection consumes the shared output itself.
        # Join its stream inside the MoE op before exposing the tensor to FX.
        transform = self.routed_output_transform
        return self._can_overlap_sp_shared_with(transform) and not getattr(transform, "accumulates_residual", False)

    def _use_latent_moe_overlap(self) -> bool:
        projection = getattr(self, "routed_input_transform", None)
        if getattr(type(projection), "prepare_moe_overlap_input", None) is None:
            return False
        return (
            self._can_overlap_sp_shared_with(projection)
            and not self.routed_experts.enable_npugraph_ex_static_kernel
            and self.routed_output_transform is not None
            and not self.is_internal_router
        )

    @property
    def _shared_gate_add_returns_reduced_output(self) -> bool:
        """The opaque shard fusion already joined a complete routed result."""
        return (
            self._shared_gate_add_enabled
            and self._get_shared_expert_parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
        )

    @property
    def _fused_output_is_reduced(self) -> bool:
        # For MC2/ALLTOALL/FUSED_MC2 comm types, finalize() already includes
        # TP all-reduce for the routed output, and AscendSharedExperts.forward
        # handles it for the shared output. Signal this to the upstream
        # MoERunner.forward() so _maybe_reduce_final_output does not apply a
        # second TP all-reduce (which would double-count the contributions).
        moe_comm_type = get_moe_comm_type_for_layer(_EXTRA_CTX, getattr(self, "layer_name", None))
        return moe_comm_type in {
            MoECommType.ALLTOALL,
            MoECommType.MC2,
            MoECommType.FUSED_MC2,
        } or (moe_comm_type == MoECommType.ALLGATHER and self.moe_config.is_sequence_parallel)

    def _get_shared_expert_parallel_mode(self) -> SharedExpertParallelMode:
        shared_experts = getattr(self, "ascend_shared_experts", None)
        if shared_experts is None or not hasattr(shared_experts, "parallel_mode"):
            return SharedExpertParallelMode.TENSOR_PARALLEL
        return shared_experts.parallel_mode()

    @property
    def _megamoe_shared_expert_fused(self) -> bool:
        """True when this step's routed experts run the shared expert inside MegaMoe."""
        # Every sub-attribute is read via getattr with a default: an
        # AttributeError raised inside a property getter is swallowed by
        # CPython and falls back to nn.Module.__getattr__, which reports a
        # misleading "no attribute '_megamoe_shared_expert_fused'" error.
        shared_experts = getattr(self, "ascend_shared_experts", None)
        return (
            shared_experts is not None
            and getattr(shared_experts, "megamoe_shared_weights_ready", False)
            and not getattr(shared_experts, "_megamoe_shared_fusion_disabled", False)
            and get_moe_comm_type_for_layer(_EXTRA_CTX, self.layer_name) is MoECommType.FUSED_MC2
        )

    @property
    def local_num_experts(self) -> int:
        """Number of physical experts managed by this EPLB layer."""
        return self.moe_config.num_local_experts

    @property
    def ep_rank(self) -> int:
        return self.moe_config.ep_rank

    def _should_reduce_routed_before_combine(self) -> bool:
        """Static layer policy; communication-dependent decisions stay in the op."""
        # Shared DP already produces a complete output, so reduce routed first.
        if self._get_shared_expert_parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY:
            return True
        # A routed transform must receive the complete TP result.
        if self.routed_output_transform is None or self.moe_config.is_sequence_parallel:
            return False
        return self.moe_config.tp_size > 1 or self.moe_config.ep_size > 1

    # Shared-expert layout-specific communication is handled by
    # AscendSharedExperts, so only standard TP weights need a separate
    # all-reduce when routed output has already been reduced.
    # Expert parallelism makes the routed TP size 1 without shrinking the TP group.
    def _maybe_reduce_shared_expert_output(  # type: ignore[misc]
        self,
        shared_output: torch.Tensor | None,
        fused_output_is_reduced: bool | None = None,
    ) -> torch.Tensor | None:
        if (
            shared_output is None
            or self.moe_config.tp_group.world_size == 1
            or self._get_shared_expert_parallel_mode() is not SharedExpertParallelMode.TENSOR_PARALLEL
        ):
            return shared_output
        # The upstream boolean can be specialized during tracing. Only the
        # model-static early-reduction policy may be tested outside the op.
        if self._should_reduce_routed_before_combine():
            return tensor_model_parallel_all_reduce(shared_output)
        torch.ops.vllm.maybe_all_reduce_shared_expert(shared_output, self.layer_name)
        return shared_output

    def _maybe_reduce_routed_output_before_transform(
        self,
        fused_output: torch.Tensor,
        fused_output_is_reduced: bool,
    ) -> tuple[torch.Tensor, bool]:
        if self._should_reduce_routed_before_combine():
            if self.moe_config.tp_group.world_size > 1:
                torch.ops.vllm.maybe_all_reduce_tensor_model_parallel(fused_output, self.layer_name)
            return fused_output, True
        return fused_output, fused_output_is_reduced

    def _needs_final_output_reduction(self) -> bool:
        # Keep this policy static across graph capture and replay.
        return (
            not self.moe_config.is_sequence_parallel
            and not self._should_reduce_routed_before_combine()
            and self.moe_config.tp_group.world_size > 1
            and not self.moe_config.skip_final_all_reduce
        )

    def _maybe_reduce_final_output(  # type: ignore[misc]
        self,
        states: torch.Tensor,
        trunc_size: int | None,
        output_is_reduced: bool | None = None,
    ) -> torch.Tensor:
        if self._needs_final_output_reduction():
            torch.ops.vllm.maybe_all_reduce_tensor_model_parallel(states, self.layer_name)
        if trunc_size is not None and trunc_size > 0:
            return states[..., :trunc_size]
        return states

    def set_lora_context(self, lora_context):
        self.routed_experts._ascend_moe_lora_context = lora_context
        if self.ascend_shared_experts is not None:
            self.ascend_shared_experts.set_lora_context(lora_context)

    def _sp_shared_gather_factor(self) -> int:
        shared_experts = self.ascend_shared_experts
        assert shared_experts is not None
        finegrained_tp_group = getattr(shared_experts, "finegrained_tp_group", None)
        gather_group = finegrained_tp_group if finegrained_tp_group is not None else self.moe_config.tp_group
        return gather_group.world_size

    def _routed_input_transform_out_dim(self) -> int | None:
        transform = self.routed_input_transform
        if transform is None:
            return None
        for attr in ("output_size", "out_features"):
            out_dim = getattr(transform, attr, None)
            if isinstance(out_dim, int):
                return out_dim
        moe_config = getattr(self, "moe_config", None)
        if moe_config is not None:
            unpadded = getattr(moe_config, "hidden_dim_unpadded", None)
            if isinstance(unpadded, int) and unpadded > 0:
                return unpadded
            hidden_dim = getattr(moe_config, "hidden_dim", None)
            if isinstance(hidden_dim, int):
                return hidden_dim
        return None

    def _routed_output_transform_out_dim(self) -> int | None:
        transform = self.routed_output_transform
        if transform is None:
            return None
        shared_experts = getattr(self, "ascend_shared_experts", None)
        candidates = (
            transform,
            getattr(transform, "up_proj", None),
            getattr(getattr(shared_experts, "layer", None), "down_proj", None),
        )
        for mod in candidates:
            for attr in ("output_size", "out_features"):
                out_dim = getattr(mod, attr, None)
                if isinstance(out_dim, int):
                    return out_dim
        return None

    def _apply_routed_input_transform_sp_impl(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shared_experts = self.ascend_shared_experts
        assert shared_experts is not None
        prepared_input = shared_experts.prepare_input_async(hidden_states)
        routed_input, shared_input = super().apply_routed_input_transform(hidden_states)
        if prepared_input.ready_event is not None:
            torch.npu.current_stream().wait_event(prepared_input.ready_event)
        if prepared_input.is_gathered:
            shared_input = prepared_input.hidden_states
        assert shared_input is not None
        return routed_input, shared_input

    def apply_routed_input_transform(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Start the SP shared-input gather before the latent down projection."""
        if self._can_overlap_sp_shared_with(self.routed_input_transform):
            if torch.compiler.is_compiling():
                routed_out_dim = self._routed_input_transform_out_dim()
                assert routed_out_dim is not None
                return torch.ops.vllm.ascend_moe_routed_input_transform_sp(
                    hidden_states,
                    self.layer_name,
                    routed_out_dim,
                    self._sp_shared_gather_factor(),
                )
            return self._apply_routed_input_transform_sp_impl(hidden_states)
        return super().apply_routed_input_transform(hidden_states)

    def _apply_routed_output_transform_sp_impl(self, fused_output: torch.Tensor) -> torch.Tensor:
        fused_output = super().apply_routed_output_transform(fused_output)
        shared_experts = self.ascend_shared_experts
        assert shared_experts is not None
        shared_experts.wait_for_output()
        return fused_output

    def apply_routed_output_transform(
        self, fused_output: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Overlap only projections that do not consume the shared output."""
        if residual is not None and self.routed_output_transform is not None:
            # vLLM 0.34's runner does not accept residual. Pass it directly to
            # the projection and unwrap its optional bias as newer runners do.
            result = self.routed_output_transform(fused_output, residual=residual)
            return result[0] if isinstance(result, tuple) else result
        if self._can_defer_sp_shared_output_wait():
            if torch.compiler.is_compiling():
                output_dim = self._routed_output_transform_out_dim()
                assert output_dim is not None
                return torch.ops.vllm.ascend_moe_routed_output_transform_sp(
                    fused_output,
                    self.layer_name,
                    output_dim,
                )
            return self._apply_routed_output_transform_sp_impl(fused_output)
        return super().apply_routed_output_transform(fused_output)

    def _prepare_router_input(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Prepare only the input needed by a pre-cast FP32 router gate."""
        gate = self.gate
        assert gate is not None
        if not hasattr(gate, "weight_fp32"):
            return hidden_states
        return router_logits if router_logits.dtype == torch.float32 else hidden_states.float()

    def _apply_router_linear(self, router_input: torch.Tensor) -> torch.Tensor:
        """Apply the internal router gate to an already prepared input."""
        gate = self.gate
        assert gate is not None
        # Gates without pre-cast FP32 weights keep their registered forward
        # path and its dtype semantics.
        if hasattr(gate, "weight_fp32"):
            return F.linear(router_input, gate.weight_fp32)
        gate_out = gate(router_input)
        return gate_out[0] if isinstance(gate_out, tuple) else gate_out

    def _compute_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute router logits without extending a fresh FP32 cast's lifetime.

        The FP32 activation stays local to this helper and becomes releasable
        after the gate linear is enqueued. An existing FP32 ``router_logits``
        remains caller-owned. Gates without a pre-cast weight keep using their
        registered forward path and must not allocate an unused FP32 input.
        """
        gate = self.gate
        assert gate is not None
        if not hasattr(gate, "weight_fp32"):
            gate_out = gate(hidden_states)
            return gate_out[0] if isinstance(gate_out, tuple) else gate_out

        # AscendUnquantizedLinearMethod normally pre-casts the weight so the
        # hot path only needs to materialize the FP32 activation when required.
        router_input = router_logits if router_logits.dtype == torch.float32 else hidden_states.float()
        return F.linear(router_input, gate.weight_fp32)

    def _prepare_shared_for_router_overlap(
        self,
        prepared_shared_input: PreparedSharedExpertInput,
        shared_input_ready: torch.npu.Event,
    ) -> PreparedSharedExpertExecution | None:
        shared_experts = self.ascend_shared_experts
        assert shared_experts is not None
        if not getattr(shared_experts, "multistream_overlap", False):
            return None
        return shared_experts.prepare_for_router_overlap(
            prepared_shared_input,
            shared_input_ready,
        )

    def _prepare_router_and_milestones(
        self,
        prepared_shared_input: PreparedSharedExpertInput,
        shared_hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.npu.Event | None,
        torch.npu.Event | None,
        SubmittedSharedExpertGateUp | None,
    ]:
        # The milestones are consumed only by the shared-expert side stream,
        # which runs only when multistream overlap is enabled; skip the record
        # (notably slow host-side) when it is off.
        if self.is_internal_router:
            router_input = self._prepare_router_input(shared_hidden_states, router_logits)
            # Release shared Vector/AIV preparation only after the router input
            # Cast. It then overlaps the Cube-heavy gate matmul instead of
            # competing with another Vector/AIV operation.
            shared_input_ready = maybe_record_event()
            prepared_execution = self._prepare_shared_for_router_overlap(
                prepared_shared_input,
                shared_input_ready,
            )
            router_logits = self._apply_router_linear(router_input)
            router_output_ready = maybe_record_event()
        else:
            shared_input_ready = maybe_record_event()
            prepared_execution = self._prepare_shared_for_router_overlap(
                prepared_shared_input,
                shared_input_ready,
            )
            router_output_ready = shared_input_ready
        # Submit Gate-Up now, before routed_experts.forward_impl enqueues TopK
        # and dispatch. The auxiliary stream waits for router_output_ready, so
        # Gate-Up starts together with routed TopK and can cover dispatch.
        shared_experts = self.ascend_shared_experts
        assert shared_experts is not None
        submitted_gate_up = (
            shared_experts.enqueue_gate_up_after_router(
                prepared_execution,
                router_output_ready,
            )
            if prepared_execution is not None
            else None
        )
        return router_logits, shared_input_ready, router_output_ready, submitted_gate_up

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
        *,
        prequantized_mx: tuple[torch.Tensor, ...] | None = None,
        image_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        multistream_overlap = getattr(self.ascend_shared_experts, "multistream_overlap", False)
        # Runs inside the ``moe_forward`` / ``ascend_moe_forward_shared_sp``
        # custom op, i.e. at runtime outside the compiled graph. Hand the scale
        # to the router here instead of in ``forward``: a write in ``forward``
        # is a Dynamo side effect applied after the graph runs, while the
        # router reads the value inside the op, so the first call after a
        # state change would still route with the previous step's factor.
        self._sync_router_routed_scaling_factor(self._megamoe_shared_expert_fused)
        with self._sequence_parallel_context(), super_kernel_scope(None, enabled=multistream_overlap):
            latent_width = None
            if shared_experts_input is None and self._use_latent_moe_overlap():
                projection = self.routed_input_transform
                assert projection is not None
                latent_width = projection.output_size
                overlapped = self._try_forward_latent_moe_overlap(hidden_states, router_logits, input_ids)
                if overlapped is not None:
                    shared_out, routed_out = overlapped
                    return shared_out, routed_out[..., :latent_width]
                hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)
                hidden_states, _, _ = self._maybe_pad_hidden_states(shared_experts_input, hidden_states)

            backend = getattr(self.routed_experts, "_deepgemm_mega_moe", None)
            if (
                backend is not None
                and self._megamoe_shared_expert_fused
                and self.is_internal_router
                and self.routed_experts.can_use_mega_gate(backend, self.gate, hidden_states, image_token_mask)
            ):
                routed_out, _ = self.routed_experts.forward_impl(
                    hidden_states=hidden_states,
                    router_logits=hidden_states,
                    input_ids=input_ids,
                    mega_gate=self.gate,
                    prequantized_mx=prequantized_mx,
                    image_token_mask=image_token_mask,
                )
                return None, routed_out
            shared_hidden_states = shared_experts_input if shared_experts_input is not None else hidden_states
            if can_run_moe_microbatch_pipeline(self, hidden_states):
                return run_moe_microbatch_pipeline(self, hidden_states, router_logits, shared_hidden_states, input_ids)
            if self.ascend_shared_experts is None:
                if self.is_internal_router:
                    router_logits = self._compute_router_logits(hidden_states, router_logits)
                return self.routed_experts.forward_impl(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    input_ids=input_ids,
                )
            shared_input_is_gathered = self._can_overlap_sp_shared_with(self.routed_input_transform)
            defer_shared_output_wait = self._can_defer_sp_shared_output_wait()
            prepared_shared_input = (
                PreparedSharedExpertInput(shared_hidden_states, is_gathered=True)
                if shared_input_is_gathered
                else self.ascend_shared_experts.prepare_input_before_routed(shared_hidden_states)
            )
            router_logits, shared_input_ready, router_output_ready, submitted_gate_up = (
                self._prepare_router_and_milestones(
                    prepared_shared_input,
                    shared_hidden_states,
                    router_logits,
                )
            )
            routed_out, milestones = self.routed_experts.forward_impl(
                hidden_states=hidden_states,
                router_logits=router_logits,
                input_ids=input_ids,
            )
            assert isinstance(milestones, RoutedMoEMilestones)
            milestones.shared_input_ready = shared_input_ready
            milestones.router_output_ready = router_output_ready
            if prepared_shared_input.is_gathered:
                milestones.routed_finalize_done = torch.npu.current_stream().record_event()

            fuse_gate_add = self._shared_gate_add_enabled
            if (
                fuse_gate_add
                and self.ascend_shared_experts.parallel_mode()
                is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
                and not self._fused_output_is_reduced
            ):
                # forward_impl queued routed work on the current stream, so
                # keep its reduction on that producer stream as well. Shared
                # Gate-Up is already queued on its own stream; forward records
                # routed_ready after this reduction and only the gate/add tail
                # waits for it. Do not move the reduction to the shared stream.
                # ALLGATHER returns TP-partial routed values, which must be
                # reduced before adding complete replicated shared values.
                routed_out = tensor_model_parallel_all_reduce(routed_out)

            gate_add_kwargs = {}
            if fuse_gate_add:
                gate_add_kwargs["routed_output"] = routed_out
                if (
                    self.ascend_shared_experts.parallel_mode()
                    is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
                ):
                    gate_add_kwargs["routed_output_is_reduced"] = True

            if self._megamoe_shared_expert_fused:
                # The shared expert GMM1 + activation + GMM2 runs inside the
                # MegaMoe operator on the routed stream, so its contribution
                # is already contained in routed_out. Skip the standalone
                # forward to avoid computing it twice.
                shared_out = None
            elif submitted_gate_up is None:
                shared_out = self.ascend_shared_experts.forward(
                    prepared_shared_input,
                    milestones,
                    defer_output_wait=defer_shared_output_wait,
                    **gate_add_kwargs,
                )
            else:
                shared_out = self.ascend_shared_experts.forward(
                    prepared_shared_input,
                    milestones,
                    defer_output_wait=defer_shared_output_wait,
                    submitted_gate_up=submitted_gate_up,
                    **gate_add_kwargs,
                )
            if latent_width is not None:
                routed_out = routed_out[..., :latent_width]
            if fuse_gate_add:
                return None, shared_out
            return shared_out, routed_out

    def _try_forward_latent_moe_overlap(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor, input_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        projection = self.routed_input_transform
        shared_experts = self.ascend_shared_experts
        assert projection is not None and shared_experts is not None
        tp_group = self.moe_config.tp_group
        tp_size = tp_group.world_size
        moe_comm_type = get_moe_comm_type_for_layer(_EXTRA_CTX, getattr(self, "layer_name", None))
        # Early TopK requires MC2 prepare to preserve the router-logit rows.
        # SP inputs are already sharded. With shared-expert local TP, routed
        # inputs keep global TP=1 and do not use the local TP group for padding.
        if (
            moe_comm_type is not MoECommType.MC2
            or input_ids is not None
            or getattr(self.routed_experts, "_ascend_moe_lora_context", None) is not None
            or (tp_size > 1 and not self.moe_config.is_sequence_parallel)
            or hidden_states.ndim != 2
            or not hidden_states.shape[0]
            or router_logits.shape[0] != hidden_states.shape[0]
            or (_EXTRA_CTX.padded_num_tokens or 0) // tp_size != hidden_states.shape[0]
        ):
            return None

        main = torch.npu.current_stream()
        # The gather reads the original shard and can start before its
        # quantized representation is ready. Delay submission until the
        # projection accepts split input preparation to avoid a second gather
        # on the fallback path.
        input_ready = main.record_event()
        quantized = projection.prepare_moe_overlap_input(hidden_states)
        if quantized is None:
            return None
        down_quant_done = main.record_event()
        prepared_shared = shared_experts.prepare_input_async(hidden_states, input_ready=input_ready)
        assert prepared_shared.ready_event is not None
        routed = projection.apply_projection(projection, quantized)
        routed, _, _ = self._maybe_pad_hidden_states(prepared_shared.hidden_states, routed)
        # Preserve the existing TP gather ordering relative to MC2. TopK
        # waits on the earlier quantization event from a separate stream.
        main.wait_event(prepared_shared.ready_event)
        routed_out, milestones = self.routed_experts.forward_impl(
            hidden_states=routed, router_logits=router_logits, topk_after=down_quant_done
        )
        assert milestones.topk_done is not None and milestones.routed_dispatch_start is not None
        milestones.shared_input_ready = milestones.topk_done
        milestones.router_output_ready = milestones.routed_dispatch_start
        shared_tp_group = shared_experts.finegrained_tp_group or tp_group
        early_rs = shared_tp_group.device_group is not self.moe_config.mc2_group.device_group
        if not early_rs:
            milestones.routed_finalize_done = main.record_event()
        shared_out = shared_experts.forward(
            prepared_shared,
            milestones,
            defer_output_wait=self._can_defer_sp_shared_output_wait(),
            early_reduce_scatter=early_rs,
        )
        return shared_out, routed_out
