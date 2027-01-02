# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MegaMoE on Ascend 950.

Like the CUDA adapter, load checkpoint weights once into the kernel layout,
stage local tokens and global expert IDs into symmetric memory, then run the
fused dispatch/GEMM/SwiGLU/combine operation, including the shared FP8 experts.
Each EP rank owns a contiguous range of physical expert slots.
"""

from typing import Any, NamedTuple

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config, is_optimized_deepgemm_mega_moe_requested
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.eplb import map_to_physical_for_ascend
from vllm_ascend.ops.fused_moe.force_eplb import get_force_eplb_topk
from vllm_ascend.ops.fused_moe.mega_moe_backend import MegaMoEBackend
from vllm_ascend.quantization.quant_type import QuantType

DEEPGEMM_MEGA_MOE_OPT_BACKEND = "deep_gemm_mega_moe_opt"
# Launch-grid compatibility groups: 28-core uses native 28-core kernels, while
# 32-core and 36-core share the 32-block grid and may coexist in one EP group.
_DEEPGEMM_CUBE_GRID_FAMILY: dict[int, int] = {
    28: 28,
    32: 32,
    36: 32,
}
_SUPPORTED_DEEPGEMM_CUBE_COUNTS = tuple(_DEEPGEMM_CUBE_GRID_FAMILY)
_LOW_LATENCY_TOKEN_LIMIT = 4096
# deep_gemm_pod dispatches distinct A4W4 kernel variants by local token count:
# <= 32 (covered by the 0-row dry run), (32, 128), and >= 128.
_POD_A4W4_MID_BUCKET_MIN_TOKENS = 33
_POD_A4W4_MID_BUCKET_WARMUP_ROWS = 64
_POD_A4W4_LARGE_BUCKET_TOKENS = 128


def _is_same_view(candidate: torch.Tensor, target: torch.Tensor) -> bool:
    return (
        candidate.device == target.device
        and candidate.dtype == target.dtype
        and candidate.shape == target.shape
        and candidate.stride() == target.stride()
        and candidate.data_ptr() == target.data_ptr()
    )


def load_deepgemm():
    """Load the shared November package only when the MegaMoE backend is selected."""
    try:
        from vllm_ascend.third_party.deepgemm import load_deepgemm as load_deepgemm_runtime
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm_ascend.third_party", "vllm_ascend.third_party.deepgemm"):
            raise
        raise RuntimeError("Install the November DeepGEMM-Ascend build for Ascend 950 to use MegaMoE.") from exc
    runtime = load_deepgemm_runtime()
    for name in ("mega_mhc", "bf16_mega_gate", "fp8_fp4_mega_moe"):
        if not callable(getattr(runtime, name, None)):
            raise RuntimeError(f"DeepGEMM-Ascend must export {name} to use the MegaMoE backend.")
    return runtime


def deepgemm_device_supported(group):
    """Resolve the native collective once per EP group, before packing weights."""
    supported = getattr(group, "_deepgemm_supported", None)
    if supported is not None:
        return supported

    from vllm_ascend.third_party.deepgemm import get_npu_cube_core_num

    cores = get_npu_cube_core_num()
    # All peers must select the same collective, including peers whose driver
    # does not expose the Cube count. Query only the device bound to this worker.
    counts: list[int | None] = [None] * group.world_size
    torch.distributed.all_gather_object(counts, cores, group=group.cpu_group)
    known = [n for n in counts if n is not None and n > 0]
    unsupported = [n for n in known if n not in _DEEPGEMM_CUBE_GRID_FAMILY]
    grid_families = {_DEEPGEMM_CUBE_GRID_FAMILY[n] for n in known if n in _DEEPGEMM_CUBE_GRID_FAMILY}
    supported = not unsupported and len(grid_families) <= 1
    if not supported:
        if unsupported:
            logger.warning_once(
                "Disabling deepgemm_mega_moe: supported Cube counts are %s, EP ranks report %s. "
                "Using the standard enable_fused_mc2=3 selection.",
                _SUPPORTED_DEEPGEMM_CUBE_COUNTS,
                tuple(counts),
            )
        else:
            logger.warning_once(
                "Disabling deepgemm_mega_moe: 28-core ranks cannot be mixed with 32/36-core ranks "
                "in the same EP group, EP ranks report %s. Using the standard enable_fused_mc2=3 selection.",
                tuple(counts),
            )
    elif group.rank_in_group == 0 and any(n is None or n <= 0 for n in counts):
        logger.warning_once(
            "Could not verify the Cube core count on every EP rank. "
            "Continuing with DeepGEMM MegaMoE. Counts by EP rank: %s.",
            tuple(counts),
        )
    group._deepgemm_supported = supported
    return supported


class DeepGemmPackedWeights(NamedTuple):
    """Checkpoint MXFP4/MXFP8 bytes and UE8M0 scales grouped by 32 along K, before NZ packing."""

    num_shared_experts: int
    mma_type: str = "fp8xfp4"


class DeepGemmExperts(MegaMoEBackend):
    """One layer's weights over process-group-owned symmetric scratch."""

    @classmethod
    def is_supported(
        cls,
        moe_config: Any,
        quant_type: QuantType,
        packed_weights: Any,
        *,
        backend_name: str,
    ) -> bool:
        return bool(
            moe_config.ep_size > 1
            and quant_type in (QuantType.W4A8MXFP, QuantType.W8A8MXFP)
            and packed_weights is not None
            and not (backend_name == DEEPGEMM_MEGA_MOE_OPT_BACKEND and packed_weights.mma_type != "fp8xfp4")
            and get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MOE)
            and deepgemm_device_supported(moe_config.ep_group)
        )

    def __init__(self, layer):
        config = get_current_vllm_config()
        moe = layer.moe_config
        packed_weights = getattr(moe, "deepgemm_packed_weights", None)
        if packed_weights is None:
            raise ValueError("DeepGEMM MegaMoE requires a packed-weight declaration")
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("DeepGEMM MegaMoE requires TP1")
        group = get_ep_group()
        if getattr(config.parallel_config, "expert_placement_strategy", "linear") != "linear":
            raise ValueError("DeepGEMM requires linear expert placement")
        if config.parallel_config.use_ubatching:
            raise ValueError("DeepGEMM symmetric scratch does not support overlapping microbatches")
        if config.lora_config is not None:
            raise ValueError("DeepGEMM fused experts do not support MoE LoRA")
        rl_config = get_ascend_config().rl_config
        # Extra cleanup tears down HCCL, and MegaMoE wake-up does not rebuild the symmetric buffer.
        if rl_config.enabled and rl_config.sleep_mode_extra_cleanup:
            raise ValueError("DeepGEMM MegaMoE does not support RL sleep_mode_extra_cleanup. Disable extra cleanup.")
        if layer.apply_router_weight_on_input:
            raise ValueError("MegaMoE expects output routing weights")
        if getattr(moe.activation, "value", moe.activation) != "silu":
            raise ValueError("MegaMoE requires SwiGLU")

        eplb_enabled = layer.router is not None and layer.router.eplb_state is not None
        if moe.num_experts != moe.num_logical_experts and not eplb_enabled:
            raise ValueError("DeepGEMM MegaMoE expert replicas require an EPLB router")
        self.expert_tokens = (
            torch.empty(moe.num_local_experts, dtype=torch.int32, device=layer.w2_weight.device)
            if eplb_enabled
            else None
        )
        self.zero_expert_tokens = torch.zeros_like(self.expert_tokens) if self.expert_tokens is not None else None

        self.hidden = layer.w2_weight.shape[1]
        self.intermediate = layer.w13_weight.shape[1] // 2
        self.num_experts = moe.num_experts
        self.num_logical_experts = moe.num_logical_experts
        self.topk = moe.experts_per_token
        self.activation_clamp = moe.swiglu_limit
        self.max_tokens = config.scheduler_config.max_num_batched_tokens
        transfer = config.kv_transfer_config
        # Select one mode for the EP group from its configured role and capacity.
        decode_only = transfer is not None and transfer.kv_role == "kv_consumer"
        self._mode_kwargs = {"low_latency": True} if decode_only and self.max_tokens < _LOW_LATENCY_TOKEN_LIMIT else {}
        self.mma_type = packed_weights.mma_type
        if self.mma_type not in ("fp8xfp4", "fp8xfp8"):
            raise ValueError(f"Unsupported DeepGEMM MegaMoE mma_type: {self.mma_type}")
        self.use_activation_4bit = is_optimized_deepgemm_mega_moe_requested(config)
        if self.use_activation_4bit and self.mma_type != "fp8xfp4":
            raise ValueError(f"{DEEPGEMM_MEGA_MOE_OPT_BACKEND} only supports W4A8 MXFP4 routed weights")
        deep_gemm = load_deepgemm()
        moe_runtime = deep_gemm
        if self.use_activation_4bit:
            try:
                import deep_gemm_pod  # type: ignore[import-not-found]
            except ModuleNotFoundError as exc:
                if exc.name != "deep_gemm_pod":
                    raise
                raise RuntimeError(
                    f"{DEEPGEMM_MEGA_MOE_OPT_BACKEND} requires a compatible deep_gemm_pod wheel"
                ) from exc
            moe_runtime = deep_gemm_pod
        self.kernel = moe_runtime.fp8_fp4_mega_moe
        self.mega_gate = deep_gemm.bf16_mega_gate
        self.num_shared_experts = packed_weights.num_shared_experts
        if not self.use_activation_4bit:
            w13, w2, shared, shared_l1, shared_l2 = self._pack_weights(layer, deep_gemm.transform_weights_for_mega_moe)
        # The target loads before DSpark. Layers with the same shape and MMA type use
        # one view; draft layouts reuse the target allocation through the
        # dependency's public base= API, which checks group and capacity.
        key = (
            self.num_experts,
            self.topk,
            self.hidden,
            self.intermediate,
            self.max_tokens,
            self.num_shared_experts,
            self.mma_type,
        )
        cache_name = "_pod_a4w4_buffers" if self.use_activation_4bit else "_deepgemm_mega_moe_buffers"
        buffers = getattr(group, cache_name, None)
        if buffers is None:
            buffers = {}
            setattr(group, cache_name, buffers)
        new_buffer = key not in buffers
        if new_buffer:
            base = next(iter(buffers.values()), None)
            options: dict[str, object] = {}
            if self.use_activation_4bit and base is None:
                options["input_dtype"] = torch.int8
            if self.mma_type != "fp8xfp4":
                options["mma_type"] = self.mma_type
            try:
                buffer = moe_runtime.SymmBuffer(
                    group.device_group,
                    self.num_experts,
                    self.max_tokens,
                    self.topk,
                    self.hidden,
                    self.intermediate,
                    num_shared_experts=self.num_shared_experts,
                    base=base,
                    **options,
                )
            except AssertionError as exc:
                if self.mma_type == "fp8xfp8" and "fp8xfp4" in str(exc):
                    raise RuntimeError(
                        "W8A8 DeepGEMM MegaMoE requires a deep-gemm-ascend wheel with fp8xfp8 MegaMoE support."
                    ) from exc
                raise
        else:
            buffer = buffers[key]
        if self.use_activation_4bit:
            w13, w2, shared, shared_l1, shared_l2 = self._pack_weights(layer, buffer.transform_weights)
        if new_buffer:
            self._compile_kernel(w13, w2, moe_runtime, group, buffer, shared_l1, shared_l2)
            buffers[key] = buffer
            logger.info(
                "DeepGEMM MegaMoE: experts=%d topk=%d shared=%d H=%d I=%d capacity=%d bytes=%d shared_base=%s",
                self.num_experts,
                self.topk,
                self.num_shared_experts,
                self.hidden,
                self.intermediate,
                self.max_tokens,
                buffers[key].buffer.nbytes,
                base is not None,
            )
            if self.use_activation_4bit:
                logger.info("POD A4W4 URMA V0 buffer ready: experts=%d topk=%d", self.num_experts, self.topk)
        self.buffer = buffers[key]
        self.input_fp8 = self.buffer.x
        self.input_scale = self.buffer.x_sf
        self.topk_ids = self.buffer.topk_idx
        self.topk_weights = self.buffer.topk_weights
        # Publish only after the kernel and all packed weights are usable.
        layer.w13_weight.data, layer.w13_weight_scale.data = w13
        layer.w2_weight.data, layer.w2_weight_scale.data = w2
        self.shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None
        self.shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None
        if shared is not None:
            gate_up, down = shared.layer.gate_up_proj, shared.layer.down_proj
            gate_up.weight.data, gate_up.weight_scale.data = shared_l1
            down.weight.data, down.weight_scale.data = shared_l2
            self.shared_l1_weights = (gate_up.weight, gate_up.weight_scale)
            self.shared_l2_weights = (down.weight, down.weight_scale)
            shared.megamoe_shared_weights_ready = True

    def _pack_weights(self, layer, transform):
        shared, shared_l1, shared_l2 = self._prepare_shared_weights(layer, transform)
        # Byte-paired UE8M0 is packed along K, not the NZ-transposed layout
        # used by the existing CANN grouped matmul backend.
        routed_dtype = torch.float8_e4m3fn if self.mma_type == "fp8xfp8" else torch.int8
        w13, w2 = transform(
            (
                layer.w13_weight.data.contiguous().view(routed_dtype),
                layer.w13_weight_scale.data.contiguous().view(torch.uint8).view(torch.int16),
            ),
            (
                layer.w2_weight.data.contiguous().view(routed_dtype),
                layer.w2_weight_scale.data.contiguous().view(torch.uint8).view(torch.int16),
            ),
        )
        return w13, w2, shared, shared_l1, shared_l2

    def _compile_row_counts(self) -> list[int]:
        rows = [0]
        if not self.use_activation_4bit:
            return rows
        if self.max_tokens >= _POD_A4W4_MID_BUCKET_MIN_TOKENS:
            rows.append(min(_POD_A4W4_MID_BUCKET_WARMUP_ROWS, self.max_tokens))
        if self.max_tokens >= _POD_A4W4_LARGE_BUCKET_TOKENS:
            rows.append(_POD_A4W4_LARGE_BUCKET_TOKENS)
        return rows

    def _compile_kernel(self, w13, w2, deep_gemm, group, buffer, shared_l1, shared_l2):
        # Cold JIT completion can differ across ranks by more than the device
        # barrier watchdog. Compile each layout before publishing it, then join
        # on the CPU group before any rank launches the distributed kernel.
        dry_run = deep_gemm._C.get_dry_run()
        try:
            deep_gemm._C.set_dry_run(True)
            for rows in self._compile_row_counts():
                out = torch.empty((rows, self.hidden), dtype=torch.bfloat16, device=w2[0].device)
                self.kernel(
                    out,
                    w13,
                    w2,
                    buffer,
                    shared_l1_weights=shared_l1,
                    shared_l2_weights=shared_l2,
                    cumulative_local_expert_recv_stats=self.expert_tokens,
                    activation_clamp=self.activation_clamp,
                    **self._mode_kwargs,
                    **({"y_fp4": buffer.x_A4[:rows]} if self.use_activation_4bit else {}),
                )
        finally:
            deep_gemm._C.set_dry_run(dry_run)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)

    @staticmethod
    def _shared_weight_pair(linear):
        """Expand checkpoint block scales to per-output, per-32 UE8M0."""
        weight, scale = linear.weight.data, linear.weight_scale.data
        rows, columns = weight.shape
        scale_rows, scale_cols = scale.shape
        row_repeat, row_tail = divmod(rows, scale_rows)
        block_k, col_tail = divmod(columns, scale_cols)
        if row_tail or col_tail or not block_k or block_k % 32:
            raise ValueError("Shared checkpoint scales must tile the weight in groups of 32 columns")
        if scale.dtype == torch.float32:
            # Match the DS checkpoint conversion: FP32 powers of two to UE8M0.
            scale = ((scale.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        elif scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
            scale = scale.contiguous().view(torch.uint8)
        else:
            raise ValueError("Shared checkpoint scales must contain FP32 or UE8M0 bytes")
        scale = scale.repeat_interleave(row_repeat, dim=0).repeat_interleave(block_k // 32, dim=1)
        return weight.contiguous(), scale.contiguous().view(torch.int16)

    def _prepare_shared_weights(self, layer, transform):
        reference = getattr(layer, "_deepgemm_mega_moe_shared_experts", None)
        shared = reference() if reference is not None else None
        if shared is None:
            if self.num_shared_experts:
                raise RuntimeError(
                    "DeepGEMM shared experts are configured but their module reference is missing or expired"
                )
            return None, None, None
        gate_up, down = shared.layer.gate_up_proj, shared.layer.down_proj
        expected_gate_up = (2 * self.intermediate * self.num_shared_experts, self.hidden)
        expected_down = (self.hidden, self.intermediate * self.num_shared_experts)
        if (
            not self.num_shared_experts
            or gate_up.weight.shape != expected_gate_up
            or down.weight.shape != expected_down
        ):
            raise ValueError(
                f"DeepGEMM shared expert weight shapes {tuple(gate_up.weight.shape)} / {tuple(down.weight.shape)} "
                f"do not match num_shared_experts={self.num_shared_experts} "
                f"(expected {expected_gate_up} / {expected_down})"
            )
        packed_l1, packed_l2 = transform(self._shared_weight_pair(gate_up), self._shared_weight_pair(down))
        return shared, packed_l1, packed_l2

    def supports_mega_gate(self, layer, gate, hidden_states, image_token_mask=None):
        if gate is None or layer.router is None:
            return False
        router = layer.router
        weight = gate.weight
        bias = gate.e_score_correction_bias
        image_bias = router.bias_vl
        return (
            (self.num_logical_experts, self.topk) in ((384, 6), (128, 3))
            and self.hidden % 128 == 0
            and weight.dtype == torch.bfloat16
            and weight.shape == (self.num_logical_experts, self.hidden)
            and weight.device == hidden_states.device
            and weight.is_contiguous()
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hidden
            and 0 < hidden_states.shape[0] <= min(self.max_tokens, 1 << 20)
            and (
                bias is None
                or (
                    bias.dtype == torch.float32
                    and bias.is_contiguous()
                    and bias.device == hidden_states.device
                    and bias.shape == (self.num_logical_experts,)
                )
            )
            and router.scoring_func == "sqrtsoftplus"
            and router.renormalize
            and not router.use_grouped_topk
            and router.custom_routing_function is None
            and router.tid2eid is None
            and (
                image_bias is None
                or (
                    image_token_mask is not None
                    and image_token_mask.dtype == torch.bool
                    and image_token_mask.device == hidden_states.device
                    and image_token_mask.shape == hidden_states.shape[:1]
                    and image_token_mask.is_contiguous()
                    and image_bias.dtype == torch.float32
                    and image_bias.device == hidden_states.device
                    and image_bias.shape == (self.num_logical_experts,)
                    and image_bias.is_contiguous()
                )
            )
            and router.capture_fn is None
            and (
                router.eplb_state is None
                or getattr(router.eplb_state, "expert_replica_routing_table", None) is not None
            )
        )

    def mx_activation_output(self, x):
        """Borrow the native activation region for this dispatch only."""
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or not 0 < x.shape[0] <= self.max_tokens
            or x.shape[1] != self.hidden
        ):
            return None
        count = x.shape[0]
        activation = self.input_fp8[:count]
        scale = self.input_scale[:count]
        if (
            activation.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.int16
            or activation.device != x.device
            or scale.device != x.device
            or activation.shape != x.shape
            or scale.shape != (count, self.hidden // 64)
            or not activation.is_contiguous()
            or not scale.is_contiguous()
        ):
            return None
        if self.use_activation_4bit:
            quant = self.buffer.mhc_outputs(count, use_a4=True)
            return quant["y_fp8"], quant["y_fp8_routed_sf"], quant["y_fp4"], quant["y_routed_sf"]
        return activation, scale

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        activation = self.input_fp8[:count]
        scale = self.input_scale[:count]
        fp4_args = {}
        if self.use_activation_4bit:
            quant = self.buffer.mhc_outputs(count, use_a4=True)
            packed, packed_scale = quant["y_fp4"], quant["y_routed_sf"]
            fp4_args["y_fp4"] = packed
            if prequantized_mx is not None and (
                len(prequantized_mx) != 4
                or not _is_same_view(prequantized_mx[2], packed)
                or not _is_same_view(prequantized_mx[3], packed_scale)
            ):
                raise RuntimeError("POD MegaMoE received A4 activation outside its symmetric buffer")
            if count and prequantized_mx is None:
                # Hash/owner routing and other standalone MoE callers have no fused mHC producer.
                dst = torch_npu.float4_e2m1fn_x2
                a4, a4_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=dst)
                packed.view(torch.uint8).copy_(a4.view(torch.uint8).reshape(count, self.hidden // 2))
                packed_scale.view(torch.uint8).copy_(a4_scale.view(torch.uint8).reshape(count, self.hidden // 32))
        if count and (
            gate is None
            or prequantized_mx is None
            or not _is_same_view(prequantized_mx[0], activation)
            or not _is_same_view(prequantized_mx[1], scale)
        ):
            quantized, mx_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            # Copy FP8 values and packed E8M0 scales without converting their dtypes.
            activation.view(torch.uint8).copy_(quantized.view(torch.uint8))
            scale.view(torch.uint8).copy_(mx_scale.view(torch.uint8).reshape(count, self.hidden // 32))
        routed_ids = self.topk_ids[:count]
        routed_weights = self.topk_weights[:count]
        # Shared experts have their own kernel path and do not use this factor.
        routed_scale = getattr(layer, "ascend_megamoe_fold_scale", 1.0)
        out = torch.empty((count, self.hidden), dtype=torch.bfloat16, device=x.device)
        if gate is not None:
            # Quantize before routing so the gate and experts run back-to-back.
            image_bias = layer.router.bias_vl
            self.mega_gate(
                x,
                gate.weight,
                self.topk,
                False,
                0,
                layer.router.routed_scaling_factor * routed_scale,
                0,
                bias=gate.e_score_correction_bias,
                image_bias=image_bias,
                image_token_mask=image_token_mask if image_bias is not None else None,
                out=(routed_ids, routed_weights),
            )
            ascend_config = get_ascend_config()
            if ascend_config.enable_force_eplb:
                # Profiling only. Keep the real gate weights and replace expert IDs
                # in the symmetric input used by the immediately following dispatch.
                synthetic_ids = get_force_eplb_topk(
                    routed_ids, self.num_logical_experts, peak_to_mean=ascend_config.force_eplb_peak_to_mean
                )
                if synthetic_ids is None:
                    raise RuntimeError("Force EPLB requires the active MoE communication context")
                routed_ids.copy_(synthetic_ids)
            if layer.router.eplb_state is not None:
                # MRV2 updates this table in place after migration.
                table = layer.router.eplb_state.expert_replica_routing_table
                routed_ids.copy_(map_to_physical_for_ascend(routed_ids, table))
        else:
            routed_ids.copy_(topk_ids)
            if routed_scale == 1.0:
                routed_weights.copy_(topk_weights)
            else:
                torch.mul(topk_weights, routed_scale, out=routed_weights)
        if self.expert_tokens is not None:
            # The native counter accumulates. Clear it on the launch stream for each forward.
            self.expert_tokens.copy_(self.zero_expert_tokens, non_blocking=True)
        self.kernel(
            out,
            (layer.w13_weight, layer.w13_weight_scale),
            (layer.w2_weight, layer.w2_weight_scale),
            self.buffer,
            shared_l1_weights=self.shared_l1_weights,
            shared_l2_weights=self.shared_l2_weights,
            cumulative_local_expert_recv_stats=self.expert_tokens,
            activation_clamp=self.activation_clamp,
            **self._mode_kwargs,
            **fp4_args,
        )
        # Shared experts execute inside this kernel, so no side-stream
        # milestones are needed by the framework.
        return FusedExpertsResult(routed_out=out, expert_tokens=self.expert_tokens)
