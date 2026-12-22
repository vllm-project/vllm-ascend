# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused row projection and token reduce-scatter over TP or PCP."""

# TODO: The scenarios where this operator pays off are not fully determined
# yet, so this is a temporary standalone implementation. Once the benefits
# are confirmed, it will be moved into RowParallelLinear.
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ascend_config import get_ascend_config, is_mega_moe_supported
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm_ascend.ops.linear_op import CustomRowParallelOp
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND


class SequenceParallelMMReduceScatterOp(CustomRowParallelOp):
    """Unquantized BF16 projection owning the post-attention ReduceScatter.

    The model installs the op on the O-projection when sequence parallelism
    is active (without SP the projection keeps its plain GEMM forward). It
    replaces the whole forward: fused MMRS when possible, otherwise plain
    MM + ReduceScatter. Both paths return the SP token shard, so the caller
    receives the same output layout from either path.

    A PCP projection can opt in by passing its PCP group. In that mode the
    input must contain this rank's local feature shard and the result is
    the PCP token shard. The caller can supply rank-ordered row
    indices, or omit them if the input is already in scatter order. Any
    independent TP reduction belongs to the caller. Pass no attention
    layer name to use the unfused projection and ReduceScatter only.

    Every gate is evaluated dynamically in _can_fuse, keeping the only
    fused/fallback branch in run(). Facts that cannot change after loading
    (config, hardware capability, layer layout) are cached once at
    construction; the weight layout is re-checked per forward (a cheap
    metadata read) and passed as a fresh transposed view. The backend
    targets BF16 MMRS with BF16 output and requires ND weights (the
    production BF16 configuration, weight_nz_mode=1); any other weight
    format stays on the fallback.
    """

    SUPPORTED_GROUP_SIZES = (2, 4, 8)
    # GEMM inner-dimension range supported by the fused kernel, same bounds
    # as the Kimi O-projection backend.
    MIN_K = 256
    MAX_K = 65535

    def __init__(
        self,
        layer,
        attention_layer_name: str | None,
        *,
        min_tokens: int,
        max_tokens: int,
        pcp_group: GroupCoordinator | None = None,
    ):
        super().__init__(layer)
        self.update_attrs()
        self.attention_layer_name = attention_layer_name
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self._pcp_group = pcp_group
        # A custom op already owning the layer's communication (e.g.
        # fine-grained OTP) keeps ownership; this op only delegates to it.
        self._previous_op = getattr(layer, "custom_op", None)
        self._static_reason = self._find_static_reason()
        if self._static_reason is None:
            logger.info_once("Layer MMRS enabled for %s", self.prefix)
        else:
            logger.info_once("Layer MMRS disabled for %s: %s", self.prefix, self._static_reason)

    def _find_static_reason(self) -> str | None:
        """Collect the facts fixed after loading; None leaves fusion possible."""
        layer = self.layer
        if self.attention_layer_name is None:
            return "no attention layer configured for fusion"
        if self._previous_op is not None:
            return "an existing custom linear op owns the communication"
        if self._pcp_group is None:
            if layer.reduce_results or not layer.input_is_parallel or layer.disable_tp:
                return "requires a TP-partitioned input and an external ReduceScatter"
        elif not layer.input_is_parallel:
            return "requires a pre-partitioned PCP projection input"
        if layer.bias is not None:
            return "only bias-free projections are supported"
        if self._scatter_size not in self.SUPPORTED_GROUP_SIZES:
            return "requires a reduce-scatter group of size 2, 4 or 8"
        if not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None)):
            return "requires the torch_npu fused MM+ReduceScatter interface"
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            return "requires an unquantized linear method"
        weight = getattr(layer, "weight", None)
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            return "requires unquantized BF16 projection weights"
        config = get_current_vllm_config()
        # MegaMoe holds the device AI CPU (KFC) comm resources; a second MC2
        # operator in this process fails HcclAllocComResourceByTiling (507018).
        if get_ascend_config().enable_fused_mc2 and is_mega_moe_supported():
            return "the fused MC2 MoE operator owns the AI CPU communication resources"
        # Pure decode nodes (PD-disaggregated kv_consumer) never see a
        # prefill batch, so the fused path could never fire.
        transfer = config.kv_transfer_config
        if transfer is not None and transfer.is_kv_consumer and not transfer.is_kv_producer:
            return "a pure decode node never runs a prefill batch"
        if config.lora_config is not None:
            return "LoRA owns the projection weights"
        # Keep the TP sequence-parallel policy for existing callers. PCP
        # callers explicitly provide the group that owns the scatter.
        if self._pcp_group is None and (
            config.parallel_config.prefill_context_parallel_size != 1
            or config.parallel_config.decode_context_parallel_size != 1
        ):
            return "context parallelism owns the TP group"
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_BF16):
            return "hardware does not support the BF16 MM ReduceScatter kernel"
        return None

    @property
    def _scatter_size(self) -> int:
        return self.tp_size if self._pcp_group is None else self._pcp_group.world_size

    @property
    def hcom(self) -> str:
        """Current HCCL communicator name for the selected token group."""
        group = self.comm_group if self._pcp_group is None else self._pcp_group
        rank = self.tp_rank if self._pcp_group is None else self._pcp_group.rank_in_group
        backend = group.device_group._get_backend(torch.device("npu"))
        hcom: str = backend.get_hccl_comm_name(rank)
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

    def apply_into(
        self,
        input_: torch.Tensor,
        output: torch.Tensor,
        *,
        token_indices: torch.Tensor | slice | None = None,
    ) -> torch.Tensor:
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
        if self._pcp_group is not None:
            output.copy_(self.run(input_, token_indices=token_indices))
            return output
        if token_indices is not None:
            raise ValueError("MMRS token indices require a PCP group")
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

    def run(
        self, input_: torch.Tensor, *, token_indices: torch.Tensor | slice | None = None
    ) -> torch.Tensor:
        """Project and return this rank's shard of the selected token rows."""
        if self._pcp_group is not None:
            output = self.try_run_pcp(input_, token_indices=token_indices)
            if output is not None:
                return output
            layer = self.layer
            assert layer.quant_method is not None
            bias = None if layer.tp_rank > 0 or layer.skip_bias_add else layer.bias
            output = layer.quant_method.apply(layer, input_, bias)
            if token_indices is not None:
                output = output[token_indices]
            return self._pcp_group.reduce_scatter(output, dim=0)
        if token_indices is not None:
            raise ValueError("MMRS token indices require a PCP group")
        # The only fused/fallback branch; every gate lives in _can_fuse and
        # is evaluated per forward, before any collective.
        if not self._can_fuse(input_):
            return self._run_fallback(input_)
        return self._run_fused(input_)

    def try_run_pcp(
        self, x: torch.Tensor, *, token_indices: torch.Tensor | slice | None = None
    ) -> torch.Tensor | None:
        """Fuse a PCP projection when eligible, letting the caller own fallback."""
        if self._pcp_group is None or x.device.type != "npu" or torch.is_grad_enabled():
            return None
        weight = getattr(self.layer, "weight", None)
        if weight is None or weight.device != x.device:
            return None
        metadata = self._get_attention_metadata()
        if metadata is None or getattr(metadata, "num_spec_decodes", 0) != 0:
            return None
        batch = getattr(getattr(metadata, "pcp_context", None), "global_batch", None)
        if batch is not None and (batch.is_dummy or not batch.is_prefilling_np.all()):
            return None
        if not self._can_fuse(x, metadata=metadata) or torch_npu.get_npu_format(x) != ACL_FORMAT_FRACTAL_ND:
            return None
        if isinstance(token_indices, torch.Tensor):
            if token_indices.ndim != 1 or token_indices.dtype not in (torch.int32, torch.int64):
                return None
            num_rows = token_indices.numel()
        elif isinstance(token_indices, slice):
            num_rows = len(range(*token_indices.indices(x.shape[0])))
        else:
            num_rows = x.shape[0]
        if not max(1, self.min_tokens) <= num_rows < self.max_tokens or num_rows % self._scatter_size:
            return None
        return self._run_fused(x if token_indices is None else x[token_indices])

    def _get_attention_metadata(self):
        if self.attention_layer_name is None or not is_forward_context_available():
            return None
        metadata = get_forward_context().attn_metadata
        return metadata.get(self.attention_layer_name) if isinstance(metadata, dict) else metadata

    def _can_fuse(self, x: torch.Tensor, *, metadata=None) -> bool:
        if self._static_reason is not None:
            return False
        if metadata is None:
            metadata = self._get_attention_metadata()
        # Missing metadata includes dummy/profile runs. Decode and mixed
        # batches stay on the existing path, including FULL_DECODE_ONLY capture.
        if metadata is None or getattr(metadata, "num_prefills", 0) <= 0 or getattr(metadata, "num_decodes", None) != 0:
            return False
        if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[0] == 0:
            return False
        if not self.MIN_K <= x.shape[1] < self.MAX_K:
            return False
        # The model gates the token count to the range where fusion pays
        # off; TP ranks see the same count after the SP all-gather.
        if self._pcp_group is None and not self.min_tokens <= x.shape[0] < self.max_tokens:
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
        padding = (-input_.shape[0]) % self._scatter_size
        if padding:
            input_ = F.pad(input_, (0, 0, 0, padding))
        # comm_mode is left to the device adaptor's per-platform default
        # (AIV on A2/A3, AI CPU or CCU on A5).
        return DeviceOperator.npu_mm_reduce_scatter_base(
            input_.contiguous(),
            self.layer.weight.t(),
            self.hcom,
            self._scatter_size,
            reduce_op="sum",
        )
