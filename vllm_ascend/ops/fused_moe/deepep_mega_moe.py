# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepEP MegaMoE peer backend for Ascend 950 (28/32/36-core)."""

from functools import partial
from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_node_count, in_the_same_node_as
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config, is_optimized_deepep_mega_moe_requested
from vllm_ascend.device.device_config import get_npu_cube_core_num
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.eplb import map_to_physical_for_ascend
from vllm_ascend.ops.fused_moe.force_eplb import get_force_eplb_topk
from vllm_ascend.ops.fused_moe.mega_moe_backend import MegaMoEBackend
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.third_party.deepgemm import load_deepgemm_for_flashmla

_SUPPORTED_DEEPEP_CUBE_COUNTS = (28, 32, 36)


def _load_optional_mega_gate():
    try:
        mega_gate = getattr(load_deepgemm_for_flashmla(), "bf16_mega_gate", None)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_once(
            "DeepEP MegaMoE fused mega_gate unavailable (%s); falling back to standard router.",
            exc,
        )
        return None
    if not callable(mega_gate):
        logger.warning_once(
            "DeepEP MegaMoE fused mega_gate unavailable (bf16_mega_gate missing); falling back to standard router."
        )
        return None
    return mega_gate


def deepep_device_supported(group) -> bool:
    """Verify every EP rank reports the same supported Cube core count."""
    supported = getattr(group, "_deepep_supported", None)
    if supported is not None:
        return supported

    counts: list[int | None] = [None] * group.world_size
    torch.distributed.all_gather_object(counts, get_npu_cube_core_num(), group=group.cpu_group)
    unique_counts = set(counts)
    supported = len(unique_counts) == 1 and next(iter(unique_counts)) in _SUPPORTED_DEEPEP_CUBE_COUNTS
    if not supported:
        logger.warning_once(
            "Disabling DeepEP MegaMoE: requires homogeneous EP ranks with Cube counts in %s, got %s.",
            _SUPPORTED_DEEPEP_CUBE_COUNTS,
            tuple(counts),
        )
    group._deepep_supported = supported
    return supported


def _is_same_view(candidate: torch.Tensor, target: torch.Tensor) -> bool:
    return (
        candidate.device == target.device
        and candidate.dtype == target.dtype
        and candidate.shape == target.shape
        and candidate.stride() == target.stride()
        and candidate.data_ptr() == target.data_ptr()
    )


def _ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    if tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) != 2:
        return torch_npu.npu_format_cast(tensor, 2).contiguous()
    return tensor


def _nd_pair(pair, shared: bool, a4: bool):
    weight, scale = pair
    data = _ensure_nd(weight.detach().unsqueeze(0) if shared else weight.detach().contiguous().view(torch.uint8))
    n, rows, k = data.shape
    groups = k * (1 if shared else 2) // 32
    shape = (n, rows, groups) if a4 else (n, rows, groups // 2, 2)
    scales = _ensure_nd(scale.detach().contiguous().view(torch.uint8).reshape(shape))
    return data, scales.view(torch.float8_e8m0fnu)


def _resolve_ranks_per_node(group) -> int:
    if get_node_count() == 1:
        return group.world_size
    ranks_per_node = sum(in_the_same_node_as(group.cpu_group))
    return ranks_per_node if ranks_per_node > 0 and group.world_size % ranks_per_node == 0 else 0


class DeepEpMegaMoEExperts(MegaMoEBackend):
    """Standalone DeepEP MegaMoE experts backend over EP symmetric memory."""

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
            and quant_type == QuantType.W4A8MXFP
            and packed_weights is not None
            and packed_weights.mma_type == "fp8xfp4"
            and get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MOE)
            and deepep_device_supported(moe_config.ep_group)
        )

    def __init__(self, layer):
        config = get_current_vllm_config()
        moe = layer.moe_config
        self._group = get_ep_group()
        eplb_enabled = self._validate_layer(layer, config, moe)
        if not deepep_device_supported(self._group):
            raise RuntimeError("DeepEP MegaMoE requires homogeneous EP ranks with 28, 32, or 36 Cube cores.")

        packed_weights = moe.deepgemm_packed_weights
        self.num_shared_experts = packed_weights.num_shared_experts
        self.mma_type = packed_weights.mma_type
        if self.mma_type != "fp8xfp4":
            raise ValueError(f"DeepEP MegaMoE only supports fp8xfp4 routed weights, got {self.mma_type}")
        self.use_activation_4bit = is_optimized_deepep_mega_moe_requested(config)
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

        from deep_ep_experimental import megamoe as mm  # type: ignore[import-not-found]

        a4 = self.use_activation_4bit
        self.mega_gate = _load_optional_mega_gate()
        self.kernel = mm.fp4_fp4_mega_moe if a4 else mm.fp8_fp4_mega_moe

        # Target layers load before DSpark. Same-shape layers share one buffer;
        # draft layers reuse the target workspace via SymmBuffer(..., base=...).
        shape = self.num_experts, self.max_tokens, self.topk, self.hidden, self.intermediate
        key = (*shape, self.num_shared_experts, a4)
        buffers = getattr(self._group, "_deepep_mega_moe_buffers", None)
        if buffers is None:
            buffers = {}
            self._group._deepep_mega_moe_buffers = buffers
        new_buffer = key not in buffers
        base = next(iter(buffers.values()))[0] if new_buffer and buffers else None
        if new_buffer:
            buffers[key] = self._create_buffer(mm, shape, base=base)
        self.buffer, self._gate_ids_i64 = buffers[key]
        self.max_tokens = self.buffer.num_max_tokens_per_rank
        self.input_fp8 = self.buffer.x
        self.input_scale = self.buffer.x_sf.view(torch.uint8).view(torch.int16)
        self.topk_ids, self.topk_weights = self.buffer.topk_idx, self.buffer.topk_weights

        uses_ll = bool(getattr(self.buffer, "uses_ll", False))
        # Retain DeepEP's layout-tagged weight pair objects (_LLWeightPair / _TiledWeightPair)
        # while binding their underlying tensor storage onto the layer parameters for EPLB.
        self._w13, self._w2, shared, l1, l2 = self._pack_weights(mm, layer, uses_ll=uses_ll)
        self.shared_l1_weights, self.shared_l2_weights = l1, l2
        layer.w13_weight.data, layer.w13_weight_scale.data = self._w13[:2]
        layer.w2_weight.data, layer.w2_weight_scale.data = self._w2[:2]
        if shared is not None:
            gate_up, down = shared.layer.gate_up_proj, shared.layer.down_proj
            gate_up.weight.data, gate_up.weight_scale.data = l1[:2]
            down.weight.data, down.weight_scale.data = l2[:2]
            shared.megamoe_shared_weights_ready = True
        if new_buffer:
            logger.info(
                "DeepEP MegaMoE: experts=%d topk=%d shared=%d H=%d I=%d cap=%d mma=%s ll=%s base=%s",
                self.num_experts,
                self.topk,
                self.num_shared_experts,
                self.hidden,
                self.intermediate,
                self.max_tokens,
                self.buffer.mma_type,
                uses_ll,
                base is not None,
            )

    @staticmethod
    def _validate_layer(layer, config, moe) -> bool:
        if getattr(moe, "deepgemm_packed_weights", None) is None:
            raise ValueError("DeepEP MegaMoE requires a packed-weight declaration")
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("DeepEP MegaMoE requires TP1")
        if getattr(config.parallel_config, "expert_placement_strategy", "linear") != "linear":
            raise ValueError("DeepEP MegaMoE requires linear expert placement")
        if config.parallel_config.use_ubatching:
            raise ValueError("DeepEP MegaMoE symmetric scratch does not support overlapping microbatches")
        if config.lora_config is not None:
            raise ValueError("DeepEP MegaMoE fused experts do not support MoE LoRA")
        rl_config = get_ascend_config().rl_config
        if rl_config.enabled and rl_config.sleep_mode_extra_cleanup:
            raise ValueError("DeepEP MegaMoE does not support RL sleep_mode_extra_cleanup. Disable extra cleanup.")
        if layer.apply_router_weight_on_input:
            raise ValueError("MegaMoE expects output routing weights")
        if getattr(moe.activation, "value", moe.activation) != "silu":
            raise ValueError("MegaMoE requires SwiGLU")

        eplb_enabled = layer.router is not None and layer.router.eplb_state is not None
        if moe.num_experts != moe.num_logical_experts and not eplb_enabled:
            raise ValueError("DeepEP MegaMoE expert replicas require an EPLB router")
        return eplb_enabled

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
                    "DeepEP shared experts are configured but their module reference is missing or expired"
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
                f"DeepEP shared expert weight shapes {tuple(gate_up.weight.shape)} / {tuple(down.weight.shape)} "
                f"do not match num_shared_experts={self.num_shared_experts} "
                f"(expected {expected_gate_up} / {expected_down})"
            )
        packed_l1, packed_l2 = transform(self._shared_weight_pair(gate_up), self._shared_weight_pair(down))
        return shared, packed_l1, packed_l2

    def _pack_weights(self, mm, layer, *, uses_ll: bool):
        a4 = self.use_activation_4bit
        uses_urma = False
        if not a4 and not uses_ll:
            from deep_ep_experimental.megamoe.backend import select_call_backend  # type: ignore[import-not-found]

            uses_urma = select_call_backend(self.buffer, self.max_tokens) == "urma"

        def pack(first, second, *, shared: bool = False):
            # Materialize only the active layout to avoid retaining duplicate weight copies in HBM.
            options: dict[str, Any] = {}
            if uses_ll:
                layout = "ll" if shared else ("a4w4_ll" if a4 else "a8w4_ll")
            elif a4:
                layout = "a4w4_nd"
            elif shared:
                layout, options = "auto", {"keep_planar": False}
            elif uses_urma:
                layout, options = "legacy", {"keep_planar": False, "legacy_batch_size": 1}
            else:
                layout, options = "tiled", {"keep_planar": False}
            return mm.transform_weights_for_mega_moe(
                _nd_pair(first, shared, a4), _nd_pair(second, shared, a4), shared=shared, layout=layout, **options
            )

        w13, w2 = pack((layer.w13_weight, layer.w13_weight_scale), (layer.w2_weight, layer.w2_weight_scale))
        shared, l1, l2 = self._prepare_shared_weights(layer, partial(pack, shared=True))
        return w13, w2, shared, l1, l2

    @torch.no_grad()
    def _create_buffer(self, mm, shape, *, base=None):
        buffer = mm.SymmBuffer(
            self._group.device_group,
            *shape,
            num_shared_experts=self.num_shared_experts,
            mma_type="fp4xfp4" if self.use_activation_4bit else "fp8xfp4",
            ranks_per_node=_resolve_ranks_per_node(self._group),
            # Let DeepEP select its MMA- and capacity-aware default policy.
            route_weight_before_quant=None,
            variable_token_counts=True,
            base=base,
        )
        return buffer, torch.empty_like(buffer.topk_idx, dtype=torch.int64)

    def supports_mega_gate(self, layer, gate, hidden_states, image_token_mask=None):
        if self.mega_gate is None or gate is None or layer.router is None:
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

    def _stage_activations(self, x, count, prequantized_mx, gate=None):
        activation = self.input_fp8[:count]
        scale = self.input_scale[:count]
        if self.use_activation_4bit:
            quant = self.buffer.mhc_outputs(count, use_a4=True)
            packed, packed_scale = quant["y_fp4"], quant["y_routed_sf"]
            if prequantized_mx is not None and (
                len(prequantized_mx) != 4
                or not _is_same_view(prequantized_mx[2], packed)
                or not _is_same_view(prequantized_mx[3], packed_scale)
            ):
                raise RuntimeError("MegaMoE received A4 activation outside its symmetric buffer")
            if count and prequantized_mx is None:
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
            activation.view(torch.uint8).copy_(quantized.view(torch.uint8))
            scale.view(torch.uint8).copy_(mx_scale.view(torch.uint8).reshape(count, self.hidden // 32))

    def _stage_routing(self, layer, x: torch.Tensor, count: int, topk_weights, topk_ids, gate, image_token_mask):
        routed_ids = self.topk_ids[:count]
        routed_weights = self.topk_weights[:count]
        routed_scale = getattr(layer, "ascend_megamoe_fold_scale", 1.0)
        if gate is None:
            routed_ids.copy_(topk_ids)
            if routed_scale == 1.0:
                routed_weights.copy_(topk_weights)
            else:
                torch.mul(topk_weights, routed_scale, out=routed_weights)
            return

        if self.mega_gate is None:
            raise RuntimeError("DeepEP MegaMoE fused mega_gate is unavailable")
        image_bias = layer.router.bias_vl
        gate_ids = self._gate_ids_i64[:count]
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
            out=(gate_ids, routed_weights),
        )
        ascend_config = get_ascend_config()
        if ascend_config.enable_force_eplb:
            synthetic_ids = get_force_eplb_topk(
                gate_ids, self.num_logical_experts, peak_to_mean=ascend_config.force_eplb_peak_to_mean
            )
            if synthetic_ids is None:
                raise RuntimeError("Force EPLB requires the active MoE communication context")
            gate_ids.copy_(synthetic_ids)
        if layer.router.eplb_state is not None:
            table = layer.router.eplb_state.expert_replica_routing_table
            gate_ids = map_to_physical_for_ascend(gate_ids, table)
        routed_ids.copy_(gate_ids)

    def _stage_empty_batch(self) -> None:
        self.buffer.x[:1].zero_()
        self.buffer.x_sf[:1].view(torch.uint8).fill_(127)
        if self.use_activation_4bit:
            quant = self.buffer.mhc_outputs(1, use_a4=True)
            quant["y_fp4"].zero_()
            quant["y_routed_sf"].view(torch.uint8).fill_(127)
        self.buffer.topk_idx[:1].fill_(-1)
        self.buffer.topk_weights[:1].zero_()

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        out = torch.empty((count or 1, self.hidden), dtype=torch.bfloat16, device=x.device)
        if count:
            self._stage_activations(x, count, prequantized_mx, gate)
            self._stage_routing(layer, x, count, topk_weights, topk_ids, gate, image_token_mask)
        else:
            self._stage_empty_batch()
        if self.expert_tokens is not None:
            self.expert_tokens.copy_(self.zero_expert_tokens, non_blocking=True)
        self.kernel(
            out,
            self._w13,
            self._w2,
            self.buffer,
            shared_l1_weights=self.shared_l1_weights,
            shared_l2_weights=self.shared_l2_weights,
            cumulative_local_expert_recv_stats=self.expert_tokens,
            activation_clamp=self.activation_clamp,
        )
        return FusedExpertsResult(routed_out=out if count else out[:0], expert_tokens=self.expert_tokens)
