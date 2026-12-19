# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel row linear with a single RS output contract."""

# TODO: The scenarios where this operator pays off are not fully determined
# yet, so this is a temporary standalone implementation. Once the benefits
# are confirmed, it will be moved into RowParallelLinear.
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ascend_config import get_ascend_config, is_mega_moe_supported
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm_ascend.ops.linear_op import CustomRowParallelOp
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND


class SequenceParallelMMReduceScatterOp(CustomRowParallelOp):
    """Unquantized BF16 projection owning the post-attention ReduceScatter.

    The model installs the op on the O-projection when sequence parallelism
    is active (without SP the projection keeps its plain GEMM forward). It
    replaces the whole forward: fused MMRS when possible, otherwise plain
    MM + ReduceScatter. Both paths return the SP token shard, so the caller
    never branches.

    Every gate is evaluated dynamically in _can_fuse, keeping the only
    fused/fallback branch in run(). Facts that cannot change after loading
    (config, hardware capability, layer layout) are cached once at
    construction; the weight layout is re-checked per forward (a cheap
    metadata read) and passed as a fresh transposed view. The backend
    targets BF16 MMRS with BF16 output and requires ND weights (the
    production BF16 configuration, weight_nz_mode=1); any other weight
    format stays on the fallback.
    """

    SUPPORTED_TP_SIZES: tuple[int, ...] = (2, 4, 8)
    # GEMM inner-dimension range supported by the fused kernel, same bounds
    # as the Kimi O-projection backend.
    MIN_K = 256
    MAX_K = 65535

    def __init__(self, layer, attention_layer_name: str, *, min_tokens: int = 1, max_tokens: int | None = None):
        super().__init__(layer)
        self.update_attrs()
        self.attention_layer_name = attention_layer_name
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        # A custom op already owning the layer's communication (e.g.
        # fine-grained OTP) keeps ownership; this op only delegates to it.
        self._previous_op = layer.custom_op
        self._static_reason = self._find_static_reason()
        if self._static_reason is None:
            logger.info_once("Layer MMRS enabled for %s", self.prefix)
        else:
            logger.info_once("Layer MMRS disabled for %s: %s", self.prefix, self._static_reason)

    def _find_static_reason(self) -> str | None:
        """Collect the facts fixed after loading; None leaves fusion possible."""
        layer = self.layer
        if self._previous_op is not None:
            return "an existing custom linear op owns the communication"
        if layer.reduce_results or not layer.input_is_parallel or layer.disable_tp:
            return "requires a TP-partitioned input and an external ReduceScatter"
        if layer.bias is not None:
            return "only bias-free projections are supported"
        if self.tp_size not in self.SUPPORTED_TP_SIZES:
            return f"requires TP size in {self.SUPPORTED_TP_SIZES}"
        if reason := self._find_backend_reason():
            return reason
        config = get_current_vllm_config()
        # Pure decode nodes (PD-disaggregated kv_consumer) never see a
        # prefill batch, so the fused path could never fire.
        transfer = config.kv_transfer_config
        if transfer is not None and transfer.is_kv_consumer and not transfer.is_kv_producer:
            return "a pure decode node never runs a prefill batch"
        if config.lora_config is not None:
            return "LoRA owns the projection weights"
        # Context-parallel weight/group adaptations have a separate
        # ownership contract. Only the original TP group is supported.
        if (
            config.parallel_config.prefill_context_parallel_size != 1
            or config.parallel_config.decode_context_parallel_size != 1
        ):
            return "context parallelism owns the TP group"
        return None

    def _find_backend_reason(self) -> str | None:
        layer = self.layer
        if not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None)):
            return "requires the torch_npu fused MM+ReduceScatter interface"
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            return "requires an unquantized linear method"
        weight = getattr(layer, "weight", None)
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            return "requires unquantized BF16 projection weights"
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_BF16):
            return "hardware does not support the BF16 MM ReduceScatter kernel"
        # Keep the KFC workaround (#25581) on the BF16 backend. A5 MXFP8
        # uses the channel-based MegaMoe implementation.
        if not get_ascend_config().enable_fused_mc2:
            return None
        # Plain fused MC2 also sets this flag but does not use MegaMoe.
        if is_mega_moe_supported():
            return "concurrent MMRS and MegaMoe communication is disabled"
        return None

    @property
    def hcom(self) -> str:
        """Current HCCL communicator name from the active TP device group."""
        backend = self.comm_group.device_group._get_backend(torch.device("npu"))
        hcom: str = backend.get_hccl_comm_name(self.tp_rank)
        return hcom

    @property
    def enabled(self) -> bool:
        """Whether static preconditions allow this op to own the SP ReduceScatter."""
        return self._static_reason is None

    def _can_direct_reduce_scatter(self, parallel_output: torch.Tensor, output: torch.Tensor) -> bool:
        if parallel_output.ndim != 2 or parallel_output.shape[0] == 0:
            return False
        if parallel_output.shape[0] % self.tp_size != 0:
            return False
        if not output.is_contiguous() or output.dtype != parallel_output.dtype:
            return False
        if output.shape != (parallel_output.shape[0] // self.tp_size, parallel_output.shape[1]):
            return False
        device_communicator = getattr(self.comm_group, "device_communicator", None)
        return getattr(device_communicator, "custom_reduce_scatter", None) is None

    def apply_impl(self, input_: torch.Tensor):
        if self._previous_op is not None:
            return self._previous_op.apply_impl(input_)
        return self.run(input_), self.bias if self.skip_bias_add else None

    def apply_into(self, input_: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Write the sharded projection directly into the caller-owned buffer.

        Uses the fused MM+ReduceScatter path for eligible pure-prefill batches,
        and writes ``dist.reduce_scatter_tensor`` straight into ``output`` for
        aligned decode/mixed batches when no custom reduce-scatter is installed
        to avoid an intermediate shard copy.
        """
        if self._previous_op is not None:
            result, _ = self._previous_op.apply_impl(input_)
            output.copy_(result)
            return output
        if self._can_fuse(input_):
            output.copy_(self._run_fused(input_))
            return output
        assert self.quant_method is not None
        input_parallel = self.get_input_parallel(input_)
        bias = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        parallel_output = self.quant_method.apply(self.layer, input_parallel, bias)
        if self._can_direct_reduce_scatter(parallel_output, output):
            dist.reduce_scatter_tensor(output, parallel_output.contiguous(), group=self.comm_group.device_group)
            return output
        output.copy_(sp_reduce_scatter(parallel_output))
        return output

    def run(self, input_: torch.Tensor) -> torch.Tensor:
        # The only fused/fallback branch; every gate lives in _can_fuse and
        # is evaluated per forward, before any collective.
        if not self._can_fuse(input_):
            return self._run_fallback(input_)
        return self._run_fused(input_)

    def _can_fuse(self, x: torch.Tensor) -> bool:
        if self._static_reason is not None:
            return False
        if not is_forward_context_available():
            return False
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            metadata = metadata.get(self.attention_layer_name)
        # Missing metadata includes dummy/profile runs. Decode and mixed
        # batches stay on the existing path, including FULL_DECODE_ONLY capture.
        if metadata is None or getattr(metadata, "num_prefills", 0) <= 0 or getattr(metadata, "num_decodes", None) != 0:
            return False
        if x.ndim != 2 or x.shape[0] < max(1, self.min_tokens):
            return False
        # BF16 has an exclusive upper bound. MXFP8 uses the tiler's byte limit.
        if self.max_tokens is not None:
            if x.shape[0] >= self.max_tokens:
                return False
        return self._supports_input(x)

    def _supports_input(self, x: torch.Tensor) -> bool:
        # Check the BF16 kernel's input constraints before querying the NPU weight format.
        if x.dtype != torch.bfloat16:
            return False
        if not self.MIN_K <= x.shape[1] < self.MAX_K:
            return False
        return self._weight_supported(x)

    def _weight_supported(self, x: torch.Tensor) -> bool:
        """Check the weight layout for the fused kernel, per forward.

        The loaded weight is [N, K]; the fused operator takes a fresh
        transposed [K, N] view of it (no copy, nothing cached), so a
        replaced or in-place-mutated weight is seen on the very next call.
        """
        weight = self.layer.weight
        basic = (
            weight.ndim == 2
            and weight.dtype == torch.bfloat16
            and weight.shape[0] == self.layer.output_size
            and weight.shape[1] == x.shape[1]
            and self.layer.output_size > 0
            and weight.is_contiguous()
        )
        return basic and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_ND

    def _run_fallback(self, input_: torch.Tensor) -> torch.Tensor:
        """Plain MM + ReduceScatter fallback returning the SP token shard."""
        assert self.quant_method is not None
        input_parallel = self.get_input_parallel(input_)
        # Only rank 0 adds the bias, so the ReduceScatter does not duplicate it.
        bias = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        output = self.quant_method.apply(self.layer, input_parallel, bias)
        # The caller dropped its external ReduceScatter; this op returns
        # the SP token shard on every path.
        return sp_reduce_scatter(output)

    def _run_fused(self, input_: torch.Tensor) -> torch.Tensor:
        """BF16 MM + ReduceScatter through the fused path.

        sp_reduce_scatter zero-pads the GEMM result to the TP multiple, so
        padding the bias-free input rows beforehand yields the same shard.
        _can_fuse has already validated the weight layout; the [K, N]
        transposed view is created here per call (no copy).
        """
        logger.info_once("Layer MMRS fused path active")
        padding = (-input_.shape[0]) % self.tp_size
        if padding:
            input_ = F.pad(input_, (0, 0, 0, padding))
        # comm_mode is left to the device adaptor's per-platform default
        # (AIV on A2/A3, AI CPU or CCU on A5).
        return DeviceOperator.npu_mm_reduce_scatter_base(
            input_.contiguous(),
            self.layer.weight.t(),
            self.hcom,
            self.tp_size,
            reduce_op="sum",
        )


class SequenceParallelMXFP8MMReduceScatterOp(SequenceParallelMMReduceScatterOp):
    """A5 W8A8 MXFP8 projection using MatmulReduceScatterV2 for pure prefill."""

    SUPPORTED_TP_SIZES = (2, 4, 8, 16, 32, 64)
    GROUP_SIZE = 32
    MAX_COMM_STEPS = 63
    COMM_BUFFER_BYTES = 256 * 1024 * 1024

    def __init__(self, layer, attention_layer_name: str):
        self.scheme = getattr(layer.quant_method, "quant_method", layer.quant_method)
        super().__init__(layer, attention_layer_name)
        if self.enabled:
            # The MXFP8 loader already produces [K, N]. Retain this layer's
            # ND buffer for both QMM and MMRS, without a second weight copy.
            layer.skip_weight_nz_conversion = True

    def _find_backend_reason(self) -> str | None:
        profile = get_current_hardware_profile()
        if not profile.supports_weight_format(WeightFormat.MXFP8) or not profile.supports(
            HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE
        ):
            return "hardware does not support MXFP8 MM ReduceScatter"
        if not callable(getattr(torch_npu, "npu_quant_mm_reduce_scatter", None)):
            return "requires the torch_npu quantized MM+ReduceScatter interface"
        if self.tp_size != self.layer.tp_size:
            return "requires the original TP group"
        if getattr(self.scheme, "group_size", None) != self.GROUP_SIZE:
            return "requires MXFP8 groups of 32"
        # The MX loader pads each local K partition to global group boundaries.
        # Check every partition here so all ranks agree even near a K limit.
        width = self.input_size_per_partition
        if width is None:
            return "requires a known TP input partition size"
        for rank in range(self.tp_size):
            left = rank * width % self.GROUP_SIZE
            k = left + width + (-(left + width) % self.GROUP_SIZE)
            if not self.MIN_K <= k < self.MAX_K:
                return "requires padded local K in [256, 65535) on all ranks"
        return None

    def _supports_input(self, x: torch.Tensor) -> bool:
        m, width = x.shape
        n = self.layer.output_size
        if m % self.tp_size or width != self.input_size_per_partition or n <= 0:
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        # Ascend 950 quantized tiler's CheckHCCLSize uses the unsharded M
        # and a maximum of 63 communication steps with a 256 MiB buffer.
        rows_per_step = (m + self.MAX_COMM_STEPS - 1) // self.MAX_COMM_STEPS
        if rows_per_step * n * x.element_size() > self.COMM_BUFFER_BYTES:
            return False
        left, right = getattr(self.layer, "mxfp8_tp_padding", (0, 0))
        k = width + left + right
        weight = getattr(self.layer, "weight", None)
        scale = getattr(self.layer, "weight_scale", None)
        if weight is None or scale is None:
            return False
        # MMRS consumes the loader's contiguous [K, N] FP8 weight with TP padding included in K.
        if not self.MIN_K <= k < self.MAX_K:
            return False
        if weight.shape != (k, n):
            return False
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return False
        if not weight.is_contiguous():
            return False

        # Each pair of E8M0 scale bytes covers two groups of 32 values along K.
        if scale.shape != ((k + 63) // 64, n, 2):
            return False
        if scale.dtype != torch.uint8:
            return False
        if not scale.is_contiguous():
            return False

        # Contiguous tensors can still use NZ storage. MMRS requires both tensors in ND.
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_ND:
            return False
        return torch_npu.get_npu_format(scale) == ACL_FORMAT_FRACTAL_ND

    def _run_fused(self, input_: torch.Tensor) -> torch.Tensor:
        # Reuse the QMM scheme's TP padding and DynamicMxQuant scale algorithm.
        prepared = self.scheme.prepare_input_for_overlap(self.layer, input_)
        # A selected MXFP8 projection must supply both tensors before launching the collective.
        if prepared is None:
            raise AssertionError("MXFP8 MMRS requires a prepared input")
        if prepared.scale is None:
            raise AssertionError("MXFP8 MMRS requires activation scales")
        output, _ = torch_npu.npu_quant_mm_reduce_scatter(
            prepared.quantized,
            self.layer.weight,
            self.hcom,
            self.tp_size,
            x1_scale=prepared.scale,
            x2_scale=self.layer.weight_scale,
            x1_scale_dtype=torch_npu.float8_e8m0fnu,
            x2_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, self.GROUP_SIZE],
            reduce_op="sum",
            y_dtype=prepared.output_dtype,
        )
        return output
