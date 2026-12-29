# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MegaMoE on Ascend 950.

Like the CUDA adapter, load checkpoint weights once into the kernel layout,
stage local tokens and global expert IDs into symmetric memory, then run the
fused dispatch/GEMM/SwiGLU/combine operation, including the shared FP8 experts.
Each EP rank owns a contiguous range of physical expert slots.
"""

import functools
import inspect
from typing import NamedTuple

import regex as re
import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import is_forward_context_available
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config, is_optimized_deepgemm_mega_moe_requested
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.eplb import map_to_physical_for_ascend
from vllm_ascend.ops.fused_moe.force_eplb import get_force_eplb_topk
from vllm_ascend.quantization.quant_type import DEEPGEMM_MEGA_MOE_SUPPORTED_MMA_TYPES
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg, get_dynamic_mx_quant_scale_alg

DEEPGEMM_MEGA_MOE_OPT_BACKEND = "deep_gemm_mega_moe_opt"
# The pinned kernel keeps its 32-block launch grid on both device variants.
_SUPPORTED_DEEPGEMM_CUBE_COUNTS = (32, 36)
_LOW_LATENCY_TOKEN_LIMIT = 4096
# Mixed prefill/decode instances pick the low-latency kernel up to this
# DP-wide token count, matching the decode-only threshold used in serving.
_PD_ALIGN_LL_MAX_TOKENS = 512
_MX_QUANT_ROUND_MODE = "rint"
_BF16_MX_QUANT_HIDDEN_ALIGNMENT = 512
# Native W4A4 MMA modes share the routed FP4 activation buffer layout.
_W4A4_MMA_TYPES = ("fp4xfp4", "fp4xfp4_full")


def _supports_kwarg(fn, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # pybind11 builtins expose their named arguments only in __doc__.
        doc = (getattr(fn, "__doc__", "") or "").lstrip()
        signature = doc.split("\n", 1)[0]
        return re.search(rf"(?:\(|,\s*){re.escape(kwarg)}\s*[:=]", signature) is not None
    return kwarg in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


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

    try:
        cores = getattr(torch.npu.get_device_properties(torch.npu.current_device()), "cube_core_num", None)
    except (AttributeError, RuntimeError):
        cores = None
    # All peers must select the same collective, including peers whose driver
    # does not expose the Cube count. Query only the device bound to this worker.
    counts = [None] * group.world_size
    torch.distributed.all_gather_object(counts, cores, group=group.cpu_group)
    supported = not any(n and n > 0 and n not in _SUPPORTED_DEEPGEMM_CUBE_COUNTS for n in counts)
    if not supported:
        logger.warning_once(
            "Disabling deepgemm_mega_moe: supported Cube counts are %s, EP ranks report %s. "
            "Using the standard enable_fused_mc2=3 selection.",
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


class DeepGemmExperts:
    """One layer's weights over process-group-owned symmetric scratch."""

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
        layer_quant_type = getattr(layer, "quant_type", None)
        if layer_quant_type is not None:
            if layer_quant_type not in DEEPGEMM_MEGA_MOE_SUPPORTED_MMA_TYPES:
                supported = ", ".join(sorted(quant_type.name for quant_type in DEEPGEMM_MEGA_MOE_SUPPORTED_MMA_TYPES))
                raise ValueError(
                    f"deepgemm_mega_moe requires routed experts quantized as one of {supported}, "
                    f"got {getattr(layer_quant_type, 'name', layer_quant_type)}"
                )
            allowed_mma_types = DEEPGEMM_MEGA_MOE_SUPPORTED_MMA_TYPES[layer_quant_type]
            if packed_weights.mma_type not in allowed_mma_types:
                raise ValueError(
                    f"DeepGEMM MegaMoE packed weights mma_type {packed_weights.mma_type!r} "
                    f"does not match layer quant_type {layer_quant_type.name} (expected one of {allowed_mma_types!r})"
                )
        self.mma_type = packed_weights.mma_type
        all_supported_mma_types = {
            mma_type for mma_types in DEEPGEMM_MEGA_MOE_SUPPORTED_MMA_TYPES.values() for mma_type in mma_types
        }
        if self.mma_type not in all_supported_mma_types:
            raise ValueError(f"Unsupported DeepGEMM MegaMoE mma_type: {self.mma_type!r}")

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
        self._decode_only_low_latency = decode_only and self.max_tokens < _LOW_LATENCY_TOKEN_LIMIT
        self._mode_kwargs = {"low_latency": True} if self._decode_only_low_latency else {}
        deep_gemm = load_deepgemm()
        # Optional single-pass quantization binding; older wheels keep the dynamic quant path.
        quant_into = getattr(deep_gemm, "bf16_mx_quant_into", None)
        self._bf16_mx_quant_into = quant_into if callable(quant_into) else None
        self.use_activation_4bit = is_optimized_deepgemm_mega_moe_requested(config)
        # Standard instances not pinned by a decode-only role follow the
        # step's DP-wide token count and precompile both specializations.
        self._pd_align_ll = not self.use_activation_4bit and not self._decode_only_low_latency
        # Native W4A4 mega_mhc can write FP4 routed + FP8 shared activations
        # directly into the symmetric buffer when the wheel supports both y_fp4
        # and fp8_scale_alg (to align shared FP8 scales with dynamic MX quant).
        self._shared_fp8_scale_alg = (
            int(get_dynamic_mx_quant_scale_alg(config, dst_type=torch.float8_e4m3fn))
            if getattr(config, "model_config", None) is not None
            else int(DynamicMXQuantScaleAlg.MAX_EXPONENT)
        )
        self._mhc_supports_fp4 = (
            not self.use_activation_4bit
            and _supports_kwarg(deep_gemm.mega_mhc, "y_fp4")
            and _supports_kwarg(deep_gemm.mega_mhc, "fp8_scale_alg")
        )
        if self.use_activation_4bit and self.mma_type != "fp8xfp4":
            raise ValueError(
                f"{DEEPGEMM_MEGA_MOE_OPT_BACKEND} only supports W4A8 checkpoints (mma_type='fp8xfp4'), "
                f"got {self.mma_type!r}. Use moe_backend='deep_gemm_mega_moe' instead."
            )
        self._is_w4a4 = not self.use_activation_4bit and self.mma_type in _W4A4_MMA_TYPES
        # Only native W4A4 passes mma_type to transform_weights_for_mega_moe / fp8_fp4_mega_moe;
        # W8A8 (fp8xfp8) relies on float8_e4m3fn weight dtype there and passes mma_type to SymmBuffer only.
        self._mma_kwargs = {"mma_type": self.mma_type} if self._is_w4a4 else {}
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
        elif self._mma_kwargs:
            for fn_name in ("transform_weights_for_mega_moe", "SymmBuffer", "fp8_fp4_mega_moe"):
                if not _supports_kwarg(getattr(deep_gemm, fn_name, None), "mma_type"):
                    raise RuntimeError(
                        "Native W4A4 DeepGEMM MegaMoE requires a compatible deep-gemm-ascend wheel "
                        f"supporting mma_type={self.mma_type!r} on {fn_name}."
                    )
            if self.mma_type == "fp4xfp4_full":
                self._check_full_fp4_wheel_support(deep_gemm)
        self.kernel = moe_runtime.fp8_fp4_mega_moe
        self.mega_gate = deep_gemm.bf16_mega_gate
        self.num_shared_experts = packed_weights.num_shared_experts
        if not self.use_activation_4bit:
            transform = (
                functools.partial(deep_gemm.transform_weights_for_mega_moe, **self._mma_kwargs)
                if self._mma_kwargs
                else deep_gemm.transform_weights_for_mega_moe
            )
            w13, w2, shared, shared_l1, shared_l2 = self._pack_weights(layer, transform)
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
            if self.use_activation_4bit and base is None:
                # Match the existing 32-block DeepGEMM launch grid.
                moe_runtime.set_num_sms(32)
            options: dict[str, object] = {}
            if self.use_activation_4bit and base is None:
                options["input_dtype"] = torch.int8
            elif self.mma_type != "fp8xfp4":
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
                "DeepGEMM MegaMoE: experts=%d topk=%d shared=%d H=%d I=%d mma_type=%s "
                "capacity=%d bytes=%d shared_base=%s pd_align_ll=%s(<=%d)",
                self.num_experts,
                self.topk,
                self.num_shared_experts,
                self.hidden,
                self.intermediate,
                self.mma_type,
                self.max_tokens,
                buffers[key].buffer.nbytes,
                base is not None,
                self._pd_align_ll,
                _PD_ALIGN_LL_MAX_TOKENS,
            )
            if self.use_activation_4bit:
                logger.info("POD A4W4 URMA V0 buffer ready: experts=%d topk=%d", self.num_experts, self.topk)
        self.buffer = buffers[key]
        # W4A8: MXFP8 rows [capacity, hidden]. Native W4A4: packed MXFP4 rows [capacity, hidden // 2].
        self.input_acts = self.buffer.x
        self.input_scale = self.buffer.x_sf
        # Under native W4A4, shared FP8 experts read their own FP8 copy of the tokens.
        self.shared_acts: torch.Tensor | None = None
        self.shared_scale: torch.Tensor | None = None
        if not self.use_activation_4bit and self.mma_type in _W4A4_MMA_TYPES and self.num_shared_experts:
            self.shared_acts = self.buffer.shared_l1_acts
            self.shared_scale = self.buffer.shared_l1_acts_sf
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

    @staticmethod
    def _check_full_fp4_wheel_support(deep_gemm) -> None:
        get_offsets = getattr(getattr(deep_gemm, "_C", None), "get_mega_moe_layout_offsets", None)
        if not callable(get_offsets):
            raise RuntimeError(
                "Full-FP4 DeepGEMM MegaMoE (mma_type='fp4xfp4_full') requires a deep-gemm-ascend wheel "
                "built with fp4xfp4_full support."
            )
        try:
            get_offsets(2, 2, 1, 1, 512, 512, "fp4xfp4_full", "swiglu", 0)
        except (AssertionError, RuntimeError, ValueError) as exc:
            raise RuntimeError(
                "Full-FP4 DeepGEMM MegaMoE (mma_type='fp4xfp4_full') requires a deep-gemm-ascend wheel "
                "built with fp4xfp4_full support."
            ) from exc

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
            compile_modes = (
                [{"low_latency": True}, {"low_latency": False}] if self._pd_align_ll else [self._mode_kwargs]
            )
            for mode_kwargs in compile_modes:
                self.kernel(
                    out,
                    w13,
                    w2,
                    buffer,
                    shared_l1_weights=shared_l1,
                    shared_l2_weights=shared_l2,
                    cumulative_local_expert_recv_stats=self.expert_tokens,
                    activation_clamp=self.activation_clamp,
                    **mode_kwargs,
                    **self._mma_kwargs,
                    **({"y_fp4": buffer.x_A4[:0]} if self.use_activation_4bit else {}),
                )
            self._compile_quant_kernel()
        finally:
            deep_gemm._C.set_dry_run(dry_run)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)

    def _compile_quant_kernel(self) -> None:
        if (
            self._bf16_mx_quant_into is None
            or self.use_activation_4bit
            or self.hidden % _BF16_MX_QUANT_HIDDEN_ALIGNMENT != 0
        ):
            return
        with torch.device("meta"):
            x = torch.empty((0, self.hidden), dtype=torch.bfloat16)
            if not self._is_w4a4:
                y_fp8 = torch.empty((0, self.hidden), dtype=torch.float8_e4m3fn)
                y_fp8_sf = torch.empty((0, self.hidden // 64), dtype=torch.int16)
                self._bf16_mx_quant_into(x, y_fp8=y_fp8, y_fp8_sf=y_fp8_sf, fp8_scale_alg=0)
                return
            y_fp4 = torch.empty((0, self.hidden // 2), dtype=torch.int8)
            y_fp4_sf = torch.empty((0, self.hidden // 64), dtype=torch.int16)
            if self.num_shared_experts:
                y_fp8 = torch.empty((0, self.hidden), dtype=torch.float8_e4m3fn)
                y_fp8_sf = torch.empty((0, self.hidden // 64), dtype=torch.int16)
                self._bf16_mx_quant_into(
                    x,
                    y_fp4=y_fp4,
                    y_fp4_sf=y_fp4_sf,
                    y_fp8=y_fp8,
                    y_fp8_sf=y_fp8_sf,
                    fp8_scale_alg=self._shared_fp8_scale_alg,
                )
            else:
                self._bf16_mx_quant_into(x, y_fp4=y_fp4, y_fp4_sf=y_fp4_sf, fp8_scale_alg=0)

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

    @property
    def mega_mhc_fp8_scale_alg(self) -> int | None:
        if not self.use_activation_4bit and self.mma_type in _W4A4_MMA_TYPES and self.num_shared_experts:
            return self._shared_fp8_scale_alg
        return None

    def mx_activation_output(self, x):
        """Borrow the native activation region for this dispatch only."""
        w4a4_native = self._is_w4a4
        if not self.use_activation_4bit and self.mma_type not in ("fp8xfp4", "fp8xfp8") and not w4a4_native:
            return None
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or not 0 < x.shape[0] <= self.max_tokens
            or x.shape[1] != self.hidden
        ):
            return None
        count = x.shape[0]
        if w4a4_native:
            if not self._mhc_supports_fp4:
                return None
            activation = self.input_acts[:count]
            scale = self.input_scale[:count]
            if (
                activation.dtype != torch.int8
                or scale.dtype != torch.int16
                or activation.device != x.device
                or scale.device != x.device
                or activation.shape != (count, self.hidden // 2)
                or scale.shape != (count, self.hidden // 64)
                or not activation.is_contiguous()
                or not scale.is_contiguous()
            ):
                return None
            if not self.num_shared_experts:
                return None, None, activation, scale
            if self.shared_acts is None or self.shared_scale is None:
                return None
            shared_acts = self.shared_acts[:count]
            shared_scale = self.shared_scale[:count]
            if (
                shared_acts.dtype != torch.float8_e4m3fn
                or shared_scale.dtype != torch.int16
                or shared_acts.device != x.device
                or shared_scale.device != x.device
                or shared_acts.shape != x.shape
                or shared_scale.shape != scale.shape
                or not shared_acts.is_contiguous()
                or not shared_scale.is_contiguous()
            ):
                return None
            return shared_acts, shared_scale, activation, scale
        activation = self.input_acts[:count]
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

    def _prequantized_mx_covers(self, prequantized_mx, activation, scale) -> bool:
        count = activation.shape[0]
        if not self._is_w4a4:
            return (
                prequantized_mx is not None
                and len(prequantized_mx) >= 2
                and _is_same_view(prequantized_mx[0], activation)
                and _is_same_view(prequantized_mx[1], scale)
            )
        if prequantized_mx is None or len(prequantized_mx) != 4:
            return False
        if not (_is_same_view(prequantized_mx[2], activation) and _is_same_view(prequantized_mx[3], scale)):
            return False
        if self.num_shared_experts:
            if self.shared_acts is None or self.shared_scale is None:
                return False
            return _is_same_view(prequantized_mx[0], self.shared_acts[:count]) and _is_same_view(
                prequantized_mx[1], self.shared_scale[:count]
            )
        return prequantized_mx[0] is None and prequantized_mx[1] is None

    def _quantize_activation(self, x: torch.Tensor, count: int) -> None:
        """Quantize this rank's rows into the symmetric input region."""
        if (
            self._bf16_mx_quant_into is not None
            and not self.use_activation_4bit
            and x.dim() == 2
            and x.shape == (count, self.hidden)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and self.hidden % _BF16_MX_QUANT_HIDDEN_ALIGNMENT == 0
        ):
            if not self._is_w4a4:
                self._bf16_mx_quant_into(
                    x,
                    y_fp8=self.input_acts[:count],
                    y_fp8_sf=self.input_scale[:count],
                    fp8_scale_alg=0,
                )
                return
            has_shared = self.shared_acts is not None and self.shared_scale is not None
            self._bf16_mx_quant_into(
                x,
                y_fp4=self.input_acts[:count],
                y_fp4_sf=self.input_scale[:count],
                y_fp8=self.shared_acts[:count] if has_shared else None,
                y_fp8_sf=self.shared_scale[:count] if has_shared else None,
                fp8_scale_alg=self._shared_fp8_scale_alg if has_shared else 0,
            )
            return
        if not self._is_w4a4:
            quantized, mx_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            # Copy FP8 values and packed E8M0 scales without converting their dtypes.
            self.input_acts[:count].view(torch.uint8).copy_(quantized.view(torch.uint8))
            self.input_scale[:count].view(torch.uint8).copy_(
                mx_scale.view(torch.uint8).reshape(count, self.hidden // 32)
            )
            return
        # W4A4 quantizes twice: MXFP4 for routed Linear1, and MXFP8 for shared FP8
        # experts (which cannot read packed FP4 rows).
        quantized, mx_scale = torch_npu.npu_dynamic_mx_quant(
            x, dst_type=torch_npu.float4_e2m1fn_x2, round_mode=_MX_QUANT_ROUND_MODE
        )
        self.input_acts[:count].view(torch.uint8).copy_(quantized.view(torch.uint8).reshape(count, self.hidden // 2))
        self.input_scale[:count].view(torch.uint8).copy_(mx_scale.view(torch.uint8).reshape(count, self.hidden // 32))
        if self.shared_acts is not None and self.shared_scale is not None:
            shared_q, shared_scale = torch_npu.npu_dynamic_mx_quant(
                x,
                dst_type=torch.float8_e4m3fn,
                round_mode=_MX_QUANT_ROUND_MODE,
                scale_alg=self._shared_fp8_scale_alg,
            )
            self.shared_acts[:count].view(torch.uint8).copy_(shared_q.view(torch.uint8))
            self.shared_scale[:count].view(torch.uint8).copy_(
                shared_scale.view(torch.uint8).reshape(count, self.hidden // 32)
            )

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        activation = self.input_acts[:count]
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
        prequantized = gate is not None and self._prequantized_mx_covers(prequantized_mx, activation, scale)
        if count and not prequantized:
            self._quantize_activation(x, count)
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
        if self._pd_align_ll:
            # The specialization must agree across all DP/EP ranks in a step;
            # use the DP-wide token count because local counts can differ.
            dp_tokens = _EXTRA_CTX.max_tokens_across_dp if is_forward_context_available() else None
            mode_tokens = max(int(dp_tokens), count) if dp_tokens is not None else count
            mode_kwargs = {"low_latency": mode_tokens <= _PD_ALIGN_LL_MAX_TOKENS}
        else:
            mode_kwargs = self._mode_kwargs
        self.kernel(
            out,
            (layer.w13_weight, layer.w13_weight_scale),
            (layer.w2_weight, layer.w2_weight_scale),
            self.buffer,
            shared_l1_weights=self.shared_l1_weights,
            shared_l2_weights=self.shared_l2_weights,
            cumulative_local_expert_recv_stats=self.expert_tokens,
            activation_clamp=self.activation_clamp,
            **mode_kwargs,
            **self._mma_kwargs,
            **fp4_args,
        )
        # Shared experts execute inside this kernel, so no side-stream
        # milestones are needed by the framework.
        return FusedExpertsResult(routed_out=out, expert_tokens=self.expert_tokens)
