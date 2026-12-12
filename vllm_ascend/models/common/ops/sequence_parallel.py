# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.linear_op import CustomColumnParallelOp, CustomRowParallelOp
from vllm_ascend.utils import is_internal_npu_format


def _custom_collective(name: str, x: torch.Tensor) -> torch.Tensor | None:
    device_communicator = get_tp_group().device_communicator
    if device_communicator is None:
        return None
    collective = getattr(device_communicator, name, None)
    return None if collective is None else collective(x)


def sp_all_gather(x: torch.Tensor) -> torch.Tensor:
    output = _custom_collective("custom_all_gather", x)
    if output is not None:
        return output
    return tensor_model_parallel_all_gather(x, 0)


def get_hcom() -> str:
    """Resolve the HCCL communicator handle at runtime (not at trace time)."""
    tp_group = get_tp_group()
    backend = tp_group.device_group._get_backend(torch.device("npu"))
    return backend.get_hccl_comm_name(tp_group.rank_in_group)


# torch_npu's fused matmul-collective kernels are restricted to these TP
# sizes (npu_mm_reduce_scatter_base rejects larger ones on the installed
# torch_npu builds; see the tp_size >= 16 TODO in ascend_forward_context.py).
DENSE_SP_FUSED_TP_SIZES = (2, 4, 8)
_DENSE_SP_FUSED_DTYPES = (torch.bfloat16, torch.float16)
# Minimum total token count for fusion: prefill and mixed batches have large
# token counts; pure decode batches (concurrency ~8, 1 token/seq) stay below
# this threshold and fall back to the unfused GEMM + collective path.
# A3 bf16 TP2 measurement (Qwen3.8-27B, 3-round paired medians) shows the
# fused kernels are net-positive from 16k tokens (+2.6%~+3.4% TTFT) and
# slightly negative at 2k (-4.5%), where the per-call scheduling and
# data-staging overhead of the fused op outweighs the communication saved.
# 8192 keeps every measured-positive batch fused while leaving small
# prefills and all decode batches on the unfused path.
_DENSE_SP_FUSED_MIN_TOKENS = 8192


def _dense_sp_can_fuse(
    x: torch.Tensor,
    weight: torch.Tensor,
    world_size: int,
    *,
    is_shard: bool = False,
) -> bool:
    """Whether the inputs are eligible for the fused matmul-collective kernel.

    The decision is purely structural (shapes / dtypes / TP size / token
    count / weight layout) so the same path is taken during compile tracing,
    warmup, ACL graph capture and replay.  The threshold is applied to the
    **total** token count: for column-parallel layers ``x`` is the
    sequence-parallel shard (``is_shard=True``), so ``x.shape[0] *
    world_size`` recovers the full token count; for row-parallel layers
    ``x`` is already the full sequence.  This keeps the threshold consistent
    across projections at every TP size.

    NZ-layout weights are rejected: the fused kernels run with
    ``comm_mode="ai_cpu"`` (column side) / no explicit mode (row side), and
    TorchNPU documents NZ ``x2`` support only with ``aiv``.
    """
    num_tokens = x.shape[0] * world_size if is_shard else x.shape[0]
    return (
        world_size in DENSE_SP_FUSED_TP_SIZES
        and x.ndim == 2
        and weight.ndim == 2
        and x.dtype in _DENSE_SP_FUSED_DTYPES
        and weight.dtype == x.dtype
        and not is_internal_npu_format(weight)
        and num_tokens >= _DENSE_SP_FUSED_MIN_TOKENS
        and x.shape[1] == weight.shape[1]
    )


# ---------------------------------------------------------------------------
# Column-parallel: AllGather + Matmul
# ---------------------------------------------------------------------------


def _dense_sp_all_gather_mm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    world_size: int,
) -> torch.Tensor:
    if _dense_sp_can_fuse(x, weight, world_size, is_shard=True):
        # comm_mode is explicit because the default routing of
        # npu_all_gather_base_mm in a vLLM context selects the
        # AllGatherMatmulV2 kernel, which faults with EZ9999 (MTE out of
        # range) on A3; "ai_cpu" was verified stable across all benchmark
        # rounds on A3 (Qwen3.8-27B bf16 TP2, zero EZ9999 over the full
        # SLO / prefill-ladder sweeps).
        return DeviceOperator.npu_all_gather_base_mm(
            x.contiguous(),
            weight.t(),
            get_hcom(),
            world_size,
            bias=bias,
            comm_mode="ai_cpu",
        )
    input_parallel = sp_all_gather(x)
    return F.linear(input_parallel, weight, bias)


def _dense_sp_all_gather_mm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    world_size: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0] * world_size, weight.shape[0]))


direct_register_custom_op(
    op_name="dense_sp_all_gather_mm",
    op_func=_dense_sp_all_gather_mm_impl,
    fake_impl=_dense_sp_all_gather_mm_fake,
    mutates_args=[],
)
# The impl is device-agnostic (fused kernel or plain GEMM + collective);
# the CPU registration lets the CPU-only unit tests dispatch the op.
torch.library.impl("vllm::dense_sp_all_gather_mm", "CPU", _dense_sp_all_gather_mm_impl)


# ---------------------------------------------------------------------------
# Row-parallel: Matmul + ReduceScatter
# ---------------------------------------------------------------------------


def _dense_sp_mm_reduce_scatter_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    skip_bias_add: bool,
    world_size: int,
) -> torch.Tensor:
    if _dense_sp_can_fuse(x, weight, world_size):
        sp_pad = (-x.shape[0]) % world_size
        if sp_pad:
            x = F.pad(x, (0, 0, 0, sp_pad))
        output = DeviceOperator.npu_mm_reduce_scatter_base(
            x,
            weight.t(),
            get_hcom(),
            world_size,
            reduce_op="sum",
        )
        if bias is not None and not skip_bias_add:
            output = output + bias
        return output
    tp_rank = get_tp_group().rank_in_group
    bias_ = None if (tp_rank > 0 or skip_bias_add) else bias
    output_parallel = F.linear(x, weight, bias_)
    return sp_reduce_scatter(output_parallel)


def _dense_sp_mm_reduce_scatter_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    skip_bias_add: bool,
    world_size: int,
) -> torch.Tensor:
    return x.new_empty((cdiv(x.shape[0], world_size), weight.shape[0]))


direct_register_custom_op(
    op_name="dense_sp_mm_reduce_scatter",
    op_func=_dense_sp_mm_reduce_scatter_impl,
    fake_impl=_dense_sp_mm_reduce_scatter_fake,
    mutates_args=[],
)
torch.library.impl("vllm::dense_sp_mm_reduce_scatter", "CPU", _dense_sp_mm_reduce_scatter_impl)


def _ascend_sp_shard_impl(x: torch.Tensor) -> torch.Tensor:
    """Pad the token axis (dim 0) to the TP multiple, then take this rank's chunk."""
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    sp_pad = (-x.shape[0]) % tp_size
    # Upstream counterpart: vllm/models/common/ops/sequence_parallel.py
    # sp_shard L45-48 (introduced in 38a466e7b6, #46789).
    if sp_pad > 0:
        x = F.pad(x, (0, 0) * (x.ndim - 1) + (0, sp_pad))
    chunk = x.shape[0] // tp_size
    out = x[tp_rank * chunk : (tp_rank + 1) * chunk]
    return out.clone() if sp_pad == 0 else out


def _ascend_sp_shard_fake(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    shape = list(x.shape)
    shape[0] = cdiv(x.shape[0], tp_size)
    return torch.empty(shape, dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="ascend_sp_shard_impl",
    op_func=_ascend_sp_shard_impl,
    mutates_args=[],
    fake_impl=_ascend_sp_shard_fake,
    dispatch_key="PrivateUse1",
)


def sp_shard(x: torch.Tensor) -> torch.Tensor:
    """Shard the token axis across TP ranks for sequence parallelism."""
    return torch.ops.vllm.ascend_sp_shard_impl(x)


def _ascend_sp_reduce_scatter_impl(x: torch.Tensor) -> torch.Tensor:
    """Pad rows to the TP multiple, then reduce-scatter across TP ranks."""
    tp_size = get_tensor_model_parallel_world_size()
    input_tensor = x
    sp_pad = (-x.shape[0]) % tp_size
    # Avoid copying the full input when its token count is already aligned.
    if sp_pad > 0:
        pad_shape = [sp_pad, x.shape[1]]
        x = torch.cat([x, x.new_zeros(pad_shape)], dim=0)
    output = _custom_collective("custom_reduce_scatter", x)
    if output is None:
        output = tensor_model_parallel_reduce_scatter(x, 0)
    # A single-rank collective can return its input. This custom op must return independent storage.
    return input_tensor.clone(memory_format=torch.contiguous_format) if output is input_tensor else output


def _ascend_sp_reduce_scatter_fake(x: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    return torch.empty(
        [cdiv(x.shape[0], tp_size), x.shape[1]],
        dtype=x.dtype,
        device=x.device,
    )


direct_register_custom_op(
    op_name="ascend_sp_reduce_scatter_impl",
    op_func=_ascend_sp_reduce_scatter_impl,
    mutates_args=[],
    fake_impl=_ascend_sp_reduce_scatter_fake,
    dispatch_key="PrivateUse1",
)


def sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2
    if get_tensor_model_parallel_world_size() == 1:
        return x
    return torch.ops.vllm.ascend_sp_reduce_scatter_impl(x)


def _ascend_sp_padding_mask_impl(is_padding: torch.Tensor) -> torch.Tensor:
    """Pad with True rows up to the TP multiple, then take this rank's chunk.

    The output row layout matches ``sp_shard`` so the mask stays aligned with
    the sharded hidden states. Same ``if sp_pad > 0`` pad guard as the
    upstream ``sp_padding_mask``. A custom op keeps the modulo padding
    invisible to dynamo (same shape-baking hazard as ``sp_shard``), so like
    ``sp_shard`` the no-pad slice is cloned to avoid returning a view of an
    input from a functional custom op.
    """
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    sp_pad = (-is_padding.shape[0]) % tp_size
    # Upstream counterpart: vllm/models/common/ops/sequence_parallel.py
    # sp_padding_mask L63-65.
    if sp_pad > 0:
        is_padding = F.pad(is_padding, (0, sp_pad), value=True)
    chunk = is_padding.shape[0] // tp_size
    out = is_padding[tp_rank * chunk : (tp_rank + 1) * chunk]
    return out.clone() if sp_pad == 0 else out


def _ascend_sp_padding_mask_fake(is_padding: torch.Tensor) -> torch.Tensor:
    tp_size = get_tensor_model_parallel_world_size()
    return torch.empty(
        [cdiv(is_padding.shape[0], tp_size)],
        dtype=is_padding.dtype,
        device=is_padding.device,
    )


direct_register_custom_op(
    op_name="ascend_sp_padding_mask_impl",
    op_func=_ascend_sp_padding_mask_impl,
    fake_impl=_ascend_sp_padding_mask_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def sp_padding_mask(
    is_padding: torch.Tensor | None,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    if is_padding is None:
        is_padding = hidden_states.new_zeros(num_tokens, dtype=torch.bool)
    assert is_padding.shape[0] == num_tokens

    return torch.ops.vllm.ascend_sp_padding_mask_impl(is_padding)


# ---------------------------------------------------------------------------
# Fused matmul-collective custom-op wrappers
#
# ``DenseSpAllGatherMmOp`` / ``DenseSpMmReduceScatterOp`` wrap the registered
# ``dense_sp_*`` custom ops above in the CustomColumn/RowParallelOp protocol
# (vllm_ascend.ops.linear_op). Model patches pick which projections carry
# them via ``install_dense_sp_fused_op``; the op classes themselves are model
# agnostic and live here next to the kernels they dispatch to.
# ---------------------------------------------------------------------------


def _get_hcom_and_tp_size() -> tuple[str, int]:
    tp_group = get_tp_group()
    backend = tp_group.device_group._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(tp_group.rank_in_group)
    return hcom, tp_group.world_size


class DenseSpAllGatherMmOp(CustomColumnParallelOp):
    """Fused AllGather + Matmul for a dense-SP column projection.

    The branch decision lives inside the registered custom op's runtime
    implementation so torch.compile only sees the fake (shape) impl during
    tracing.  The structural guard (token-count threshold) directs prefill
    and mixed batches to the fused kernel and pure decode to the unfused
    path, captured and replayed in FULL_DECODE_ONLY.
    """

    def __init__(self, layer):
        super().__init__(layer)
        self.update_attrs()
        self.hcom, self.fused_tp_size = _get_hcom_and_tp_size()

    def apply_impl(self, input_):
        bias = self.bias if not self.skip_bias_add else None
        output = torch.ops.vllm.dense_sp_all_gather_mm(
            input_,
            self.layer.weight,
            bias,
            self.fused_tp_size,
        )
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class DenseSpMmReduceScatterOp(CustomRowParallelOp):
    """Fused Matmul + ReduceScatter for a dense-SP row projection.

    Same custom-op dispatch pattern as the column projection: the branch
    decision lives in the runtime implementation, not in ``apply_impl``.
    The token-count threshold keeps prefill/mixed on the fused path and
    pure decode on the unfused path.
    """

    def __init__(self, layer):
        super().__init__(layer)
        self.update_attrs()
        self.hcom, self.fused_tp_size = _get_hcom_and_tp_size()

    def apply_impl(self, input_):
        input_parallel = self.get_input_parallel(input_)
        bias = self.bias
        output = torch.ops.vllm.dense_sp_mm_reduce_scatter(
            input_parallel,
            self.layer.weight,
            bias,
            self.skip_bias_add,
            self.fused_tp_size,
        )
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


def owns_sequence_collective(proj, op_cls) -> bool:
    """Whether ``proj`` carries the fused custom op that owns its boundary collective."""
    return isinstance(getattr(proj, "custom_op", None), op_cls)


def install_dense_sp_fused_op(proj, op_cls) -> bool:
    """Attach a fused matmul-collective custom op to ``proj`` when eligible.

    Construction-time guards cover the configuration that cannot change
    after the layer is built (an already-installed custom op, TP size,
    quantization, weight layout); the per-forward dtype / shape guards
    live in the custom op's runtime implementation and are purely
    structural so the same fused path runs in every phase.
    """
    if getattr(proj, "custom_op", None) is not None:
        return False
    if not isinstance(getattr(proj, "quant_method", None), UnquantizedLinearMethod):
        return False
    if get_tp_group().world_size not in DENSE_SP_FUSED_TP_SIZES:
        return False
    if op_cls is DenseSpAllGatherMmOp and getattr(proj, "gather_output", False):
        # The fused path has no separate output to gather.
        return False
    weight = getattr(proj, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype not in _DENSE_SP_FUSED_DTYPES:
        return False
    if is_internal_npu_format(weight):
        # NZ weights need comm_mode="aiv" fusion support, which the fused
        # matmul-collective kernels do not provide here; stay unfused.
        return False
    proj.custom_op = op_cls(proj)
    return True
