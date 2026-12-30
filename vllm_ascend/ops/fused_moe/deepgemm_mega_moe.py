# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MegaMoE on Ascend 950.

Like the CUDA adapter, load checkpoint weights once into the kernel layout,
stage local tokens and global expert IDs into symmetric memory, then run the
fused dispatch/GEMM/SwiGLU/combine operation, including the shared FP8 experts.
Each EP rank owns a contiguous range of physical expert slots.
"""

from typing import NamedTuple

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import logger

from vllm_ascend.ascend_config import DEEPGEMM_MEGA_MOE_OPT_BACKEND
from vllm_ascend.device.device_config import get_npu_cube_core_num
from vllm_ascend.ops.fused_moe.mega_moe_base import _BaseMegaMoEExperts

# The pinned kernel keeps its 32-block launch grid on both device variants.
_SUPPORTED_DEEPGEMM_CUBE_COUNTS = (32, 36)
_LOW_LATENCY_TOKEN_LIMIT = 4096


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

    # All peers must select the same collective, including peers whose driver
    # does not expose the Cube count. Query only the device bound to this worker.
    counts = [None] * group.world_size
    torch.distributed.all_gather_object(counts, get_npu_cube_core_num(), group=group.cpu_group)
    supported = not any(n and n > 0 and n not in _SUPPORTED_DEEPGEMM_CUBE_COUNTS for n in counts)
    if not supported:
        logger.warning_once(
            "Disabling native DeepGEMM MegaMoE: supported Cube counts are %s, EP ranks report %s. "
            'Use --kernel-config \'{"moe_backend": "deepep_mega_moe"}\' for DeepEP MegaMoE.',
            _SUPPORTED_DEEPGEMM_CUBE_COUNTS,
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


class DeepGemmExperts(_BaseMegaMoEExperts):
    """One layer's weights over process-group-owned symmetric scratch."""

    def __init__(self, layer):
        super().__init__(layer)
        self.zero_expert_tokens = torch.zeros_like(self.expert_tokens) if self.expert_tokens is not None else None
        config = get_current_vllm_config()
        group = self._group
        transfer = config.kv_transfer_config
        # Select one mode for the EP group from its configured role and capacity.
        decode_only = transfer is not None and transfer.kv_role == "kv_consumer"
        self._mode_kwargs = {"low_latency": True} if decode_only and self.max_tokens < _LOW_LATENCY_TOKEN_LIMIT else {}
        deep_gemm = load_deepgemm()
        moe_runtime = self._resolve_runtime(deep_gemm)
        self.kernel = moe_runtime.fp8_fp4_mega_moe
        self.mega_gate = deep_gemm.bf16_mega_gate
        if not self.use_activation_4bit:
            w13, w2, shared, shared_l1, shared_l2 = self._pack_weights(layer, deep_gemm.transform_weights_for_mega_moe)
        buffer, buffers, key, new_buffer, base = self._get_or_create_buffer(moe_runtime, group)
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
        self.shared_l1_weights, self.shared_l2_weights = self._bind_shared_experts(shared, shared_l1, shared_l2)

    def _resolve_runtime(self, deep_gemm):
        if not self.use_activation_4bit:
            return deep_gemm
        try:
            import deep_gemm_pod  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            if exc.name != "deep_gemm_pod":
                raise
            raise RuntimeError(f"{DEEPGEMM_MEGA_MOE_OPT_BACKEND} requires a compatible deep_gemm_pod wheel") from exc
        return deep_gemm_pod

    def _get_or_create_buffer(self, moe_runtime, group):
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
        base = None
        if new_buffer:
            base = next(iter(buffers.values()), None)
            if self.use_activation_4bit and base is None:
                # Match the existing 32-block DeepGEMM launch grid.
                moe_runtime.set_num_sms(32)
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
        return buffer, buffers, key, new_buffer, base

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

    def _compile_kernel(self, w13, w2, deep_gemm, group, buffer, shared_l1, shared_l2):
        # Cold JIT completion can differ across ranks by more than the device
        # barrier watchdog. Compile each layout before publishing it, then join
        # on the CPU group before any rank launches the distributed kernel.
        dry_run = deep_gemm._C.get_dry_run()
        try:
            deep_gemm._C.set_dry_run(True)
            out = torch.empty((0, self.hidden), dtype=torch.bfloat16, device=w2[0].device)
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
                **({"y_fp4": buffer.x_A4[:0]} if self.use_activation_4bit else {}),
            )
        finally:
            deep_gemm._C.set_dry_run(dry_run)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        fp4_args = self._stage_activations(x, count, prequantized_mx, gate)
        out = torch.empty((count, self.hidden), dtype=torch.bfloat16, device=x.device)
        self._stage_routing(layer, x, count, topk_weights, topk_ids, gate, image_token_mask)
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
