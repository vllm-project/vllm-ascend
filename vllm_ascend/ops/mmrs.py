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
        # The BF16 and MXFP8 kernels support different TP group sizes.
        if self.tp_size not in self.SUPPORTED_TP_SIZES:
            return f"requires TP size in {self.SUPPORTED_TP_SIZES}"
        # Check the selected backend before committing to its weight layout.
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
        # Some torch_npu builds lack the fused BF16 entry point.
        if not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None)):
            return "requires the torch_npu fused MM+ReduceScatter interface"
        # This backend passes weights directly to MMRS and cannot apply a quantization scheme.
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            return "requires an unquantized linear method"
        weight = getattr(layer, "weight", None)
        # The BF16 kernel takes a transposed view of the loaded [N, K] matrix.
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            return "requires unquantized BF16 projection weights"
        # The installed torch_npu package can expose MMRS on a device without the BF16 kernel.
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_BF16):
            return "hardware does not support the BF16 MM ReduceScatter kernel"
        # Only active fused MC2 can trigger the BF16 KFC conflict in #25581.
        if not get_ascend_config().enable_fused_mc2:
            return None
        # Plain MC2 shares the enable flag. Only MegaMoe needs the BF16 workaround.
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
        # Both kernels expect a nonempty [M, K] matrix. The model can also set a minimum batch size.
        if x.ndim != 2 or x.shape[0] < max(1, self.min_tokens):
            return False
        # MXFP8 uses a byte limit, so it can omit the BF16 token limit.
        if self.max_tokens is not None:
            # The upper bound is exclusive, so a batch at the limit already uses the fallback.
            if x.shape[0] >= self.max_tokens:
                return False
        return self._supports_input(x)

    def _supports_input(self, x: torch.Tensor) -> bool:
        # The unquantized kernel requires the activation dtype to match the BF16 weight.
        if x.dtype != torch.bfloat16:
            return False
        # Reject local K values outside the BF16 kernel's tiling range before inspecting weight storage.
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
        # Eligible layers share one ND weight between QMM and MMRS, avoiding a second copy.
        if self.enabled:
            layer.skip_weight_nz_conversion = True

    def _find_backend_reason(self) -> str | None:
        profile = get_current_hardware_profile()
        # A5 MegaMoe uses channels. The MXFP8 path needs MX weights and AI CPU communication for MMRS.
        if not profile.supports_weight_format(WeightFormat.MXFP8) or not profile.supports(
            HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE
        ):
            return "hardware does not support MXFP8 MM ReduceScatter"
        # The quantized V2 entry point can be absent even when torch_npu provides BF16 MMRS.
        if not callable(getattr(torch_npu, "npu_quant_mm_reduce_scatter", None)):
            return "requires the torch_npu quantized MM+ReduceScatter interface"
        # ReduceScatter must shard tokens across the same number of ranks that partitioned the projection.
        if self.tp_size != self.layer.tp_size:
            return "requires the original TP group"
        # The kernel reads one E8M0 scale per 32 consecutive K values.
        if getattr(self.scheme, "group_size", None) != self.GROUP_SIZE:
            return "requires MXFP8 groups of 32"
        width = self.input_size_per_partition
        # The partition width determines each rank's offset within the first quantization group.
        if width is None:
            return "requires a known TP input partition size"
        # The loader pads each local K slice to global quantization group boundaries.
        for rank in range(self.tp_size):
            left = rank * width % self.GROUP_SIZE
            k = left + width + (-(left + width) % self.GROUP_SIZE)
            # Every rank must choose the same collective, even if padding pushes only one rank past a K limit.
            if not self.MIN_K <= k < self.MAX_K:
                return "requires padded local K in [256, 65535) on all ranks"
        return None

    def _supports_input(self, x: torch.Tensor) -> bool:
        m, width = x.shape
        n = self.layer.output_size
        # Each rank must project its local K slice and receive an equally sized, nonempty [M / TP, N] shard.
        if m % self.tp_size or width != self.input_size_per_partition or n <= 0:
            return False
        # Input preparation preserves the activation dtype for the MMRS output and its byte count.
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        # CheckHCCLSize uses the full row count before ReduceScatter partitions the result.
        rows_per_step = (m + self.MAX_COMM_STEPS - 1) // self.MAX_COMM_STEPS
        # Even with all 63 steps, each step must fit the 256 MiB communication buffer.
        if rows_per_step * n * x.element_size() > self.COMM_BUFFER_BYTES:
            return False
        left, right = getattr(self.layer, "mxfp8_tp_padding", (0, 0))
        k = width + left + right
        weight = getattr(self.layer, "weight", None)
        scale = getattr(self.layer, "weight_scale", None)
        # The loader may install weights and scales separately. Recheck on the next forward if either is missing.
        if weight is None or scale is None:
            return False
        # Validate the actual padded K that DynamicMxQuant will pass to the kernel.
        if not self.MIN_K <= k < self.MAX_K:
            return False
        # The projection multiplies [M, K] by the loader's [K, N] weight without transposing it.
        if weight.shape != (k, n):
            return False
        # MMRS reads the weight directly as one of the two supported FP8 encodings.
        if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return False
        # The fused call passes the weight as-is, so its rows must already be contiguous.
        if not weight.is_contiguous():
            return False

        # The loader packs two 32-value K groups per scale pair for each output column.
        if scale.shape != ((k + 63) // 64, n, 2):
            return False
        # The loader stores each E8M0 exponent as a single byte that MMRS reinterprets at dispatch.
        if scale.dtype != torch.uint8:
            return False
        # The kernel reads packed scale pairs consecutively without copying a strided view.
        if not scale.is_contiguous():
            return False

        # Contiguity alone cannot rule out NZ storage. MMRS requires both the weight and scales in ND.
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_ND:
            return False
        return torch_npu.get_npu_format(scale) == ACL_FORMAT_FRACTAL_ND

    def _run_fused(self, input_: torch.Tensor) -> torch.Tensor:
        # Reuse the QMM scheme's TP padding and DynamicMxQuant scale algorithm.
        prepared = self.scheme.prepare_input_for_overlap(self.layer, input_)
        # The fused path requires a quantized matrix. Switching collectives on one rank would break TP ordering.
        if prepared is None:
            raise AssertionError("MXFP8 MMRS requires a prepared input")
        # The kernel needs activation scales to dequantize each MXFP8 group during the matmul.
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
