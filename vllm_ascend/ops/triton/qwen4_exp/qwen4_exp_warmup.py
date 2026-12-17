# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT warmup registrations for the Qwen4Exp Triton kernels.

The Qwen4Exp HyperConnection kernels are launched with a configuration that
only the model definition decides: the hidden width, the stream count, the
low-rank width and the norm epsilon. The registrations below rebuild that
configuration through the same ``*_config`` helpers the production launchers
use, so every compiled variant is the variant the runtime launch asks for.

Only the kernels whose launch configuration is fixed by the model are
registered here. The QSA compression, PLE lookup and GBSA preparation kernels
depend on the allocated cache and host-table geometry, so they are registered
by their owners once those buffers exist.

The row strides below mirror the HC data flow. The merged down+inject
projection is padded to a multiple of 16 columns, so the low-rank and
injection column slices of that output carry a 16-divisible row stride, while
the injection of the fused TextGatedResidual path is a contiguous
[tokens, hc_count] tensor.

The row count is a launch argument of the final combine kernels, so it
specializes their compile key. Every value class Triton distinguishes (exact
one, divisible by 16, and the generic class) is registered separately.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _HC_COMBINE_BLOCK_SIZE,
    _HC_COMBINE_FINAL_BLOCK_SIZE,
    _grouped_gemma_rmsnorm_kernel,
    _hc_combine_final_kernel,
    _hc_combine_final_norm_segmented_kernel,
    _hc_combine_final_rowpair_kernel,
    _hc_combine_kernel,
    _hc_combine_norm_kernel,
    _hc_down_silu_inject_kernel,
    _hc_gate_mix_kernel,
    _hc_gate_mix_row_block_kernel,
    _hc_silu_kernel,
    grouped_gemma_rmsnorm_config,
    hc_combine_config,
    hc_combine_final_norm_segmented_config,
    hc_combine_final_rowpair_config,
    hc_combine_norm_config,
    hc_down_silu_inject_config,
    hc_gate_mix_config,
    hc_gate_mix_row_block_config,
    hc_silu_config,
)
from vllm_ascend.ops.triton.qwen4_exp.qwen4_exp_jit import Qwen4ExpJitKernel

# The row count only selects the launch grid, except for the row-blocked gate
# mix, where the kernel takes it as a do_not_specialize capacity argument.
_WARMUP_ROWS = 1
_WARMUP_CAPACITY = 2

# The row count of the final combine kernels is a launch argument, so it
# specializes their compile key. Triton distinguishes three value classes for
# an ordinary integer argument, and every one of them occurs at runtime.
_ROW_COUNT_CLASSES = (1, 16, 2)

_GROUPED_GEMMA_RMSNORM_KERNEL = Qwen4ExpJitKernel(_grouped_gemma_rmsnorm_kernel)
_HC_SILU_KERNEL = Qwen4ExpJitKernel(_hc_silu_kernel)
_HC_DOWN_SILU_INJECT_KERNEL = Qwen4ExpJitKernel(_hc_down_silu_inject_kernel)
_HC_GATE_MIX_KERNEL = Qwen4ExpJitKernel(_hc_gate_mix_kernel)
_HC_GATE_MIX_ROW_BLOCK_KERNEL = Qwen4ExpJitKernel(
    _hc_gate_mix_row_block_kernel,
    dynamic_scalars=("rows",),
)
_HC_COMBINE_KERNEL = Qwen4ExpJitKernel(_hc_combine_kernel)
_HC_COMBINE_FINAL_KERNEL = Qwen4ExpJitKernel(_hc_combine_final_kernel)
_HC_COMBINE_FINAL_ROWPAIR_KERNEL = Qwen4ExpJitKernel(_hc_combine_final_rowpair_kernel)
_HC_COMBINE_NORM_KERNEL = Qwen4ExpJitKernel(_hc_combine_norm_kernel)
_HC_COMBINE_FINAL_NORM_SEGMENTED_KERNEL = Qwen4ExpJitKernel(_hc_combine_final_norm_segmented_kernel)


@dataclass(frozen=True)
class Qwen4ExpWarmupConfig:
    """Model-level configuration of the Qwen4Exp kernel variants.

    ``hc_count`` and ``hc_lowrank`` come from the HyperConnection section of
    the model config, ``hidden_size`` from the text config and
    ``rms_norm_eps`` from the norm configuration.
    """

    hc_count: int
    hc_lowrank: int
    hidden_size: int
    rms_norm_eps: float
    dtype: torch.dtype = torch.bfloat16

    @property
    def combine_dim(self) -> int:
        """Width of the residual tensors the HyperConnection kernels read."""
        return self.hc_count * self.hidden_size

    @property
    def group_dim(self) -> int:
        """Width of one HyperConnection stream."""
        return self.hidden_size

    @property
    def merged_width(self) -> int:
        """Width of the merged down+inject projection output.

        The projection is physically padded to a multiple of 16 columns, so
        the low-rank and injection column slices of that output carry a
        16-divisible row stride.
        """
        return ((self.hc_lowrank + self.hc_count + 15) // 16) * 16


def _tensor(dtype: torch.dtype, shape: tuple[int, ...]) -> TritonWarmupTensor:
    return TritonWarmupTensor(dtype, shape=shape)


def _grouped_gemma_rmsnorm_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    """Both norm-weight layouts reach the same kernel with one flag apart."""
    dim = config.combine_dim
    cases = []
    for weight_shared in (True, False):
        weight_width = config.group_dim if weight_shared else dim
        cases.append(
            dict(
                x_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                weight_ptr=_tensor(config.dtype, (weight_width,)),
                output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                stride_x_row=dim,
                stride_output_row=dim,
                **grouped_gemma_rmsnorm_config(
                    dim,
                    config.hc_count,
                    weight_shared,
                    config.rms_norm_eps,
                ),
            )
        )
    return cases


def _hc_silu_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    """The low-rank input is a column slice of the merged down+inject
    projection, except for the final mixer, which reads a contiguous down
    projection."""
    width = config.hc_lowrank
    cases = []
    for stride_x_row in dict.fromkeys((config.merged_width, width)):
        cases.append(
            dict(
                x_ptr=_tensor(config.dtype, (_WARMUP_ROWS, width)),
                output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, width)),
                stride_x_row=stride_x_row,
                stride_output_row=width,
                **hc_silu_config(width, config.hc_count),
            )
        )
    return cases


def _hc_down_silu_inject_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    """The merged down+inject projection is read with its physical row stride
    and its unit column stride."""
    return [
        dict(
            down=_tensor(config.dtype, (_WARMUP_ROWS, config.merged_width)),
            activated=_tensor(config.dtype, (_WARMUP_ROWS, config.hc_lowrank)),
            injection=_tensor(config.dtype, (_WARMUP_ROWS, config.hc_count)),
            row_stride=config.merged_width,
            column_stride=1,
            **hc_down_silu_inject_config(config.hc_lowrank, config.hc_count),
        )
    ]


def _hc_gate_mix_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    dim = config.combine_dim
    return [
        dict(
            x_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
            gate_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
            output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
            stride_x_row=dim,
            stride_gate_row=dim,
            stride_output_row=config.group_dim,
            **hc_gate_mix_config(dim, config.hc_count),
        )
    ]


def _hc_gate_mix_row_block_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    dim = config.combine_dim
    # The wide-offset variant needs row offsets beyond int32, which no
    # supported batch reaches; it keeps compiling lazily if it ever does.
    return [
        dict(
            x_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
            gate_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
            output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
            rows=_WARMUP_CAPACITY,
            stride_x_row=dim,
            stride_gate_row=dim,
            stride_output_row=config.group_dim,
            **hc_gate_mix_row_block_config(dim, config.hc_count, False),
        )
    ]


def _hc_combine_cases(
    config: Qwen4ExpWarmupConfig,
    block_size: int,
    injection_stride: int,
) -> list[dict[str, Any]]:
    """Combine variants; ``injection_stride`` is the row stride of the
    injection the runtime launch passes."""
    dim = config.combine_dim
    cases = []
    for has_injection in (True, False):
        injection = (
            _tensor(config.dtype, (_WARMUP_ROWS, config.hc_count))
            if has_injection
            else _tensor(config.dtype, (_WARMUP_ROWS, dim))
        )
        cases.append(
            dict(
                residual_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                block_output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
                injection_ptr=injection,
                output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                stride_residual_row=dim,
                stride_block_row=config.group_dim,
                stride_injection_row=injection_stride if has_injection else 0,
                stride_output_row=dim,
                **hc_combine_config(dim, config.hc_count, has_injection, block_size),
            )
        )
    return cases


def _hc_combine_final_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    """The final combine consumes the injection of the fused
    TextGatedResidual path, which is a contiguous [tokens, hc_count] tensor
    instead of a column slice of the merged projection, and it takes the
    number of block rows as a launch argument."""
    dim = config.combine_dim
    cases = []
    for has_injection in (True, False):
        injection = (
            _tensor(config.dtype, (_WARMUP_ROWS, config.hc_count))
            if has_injection
            else _tensor(config.dtype, (_WARMUP_ROWS, dim))
        )
        for block_rows in _ROW_COUNT_CLASSES:
            cases.append(
                dict(
                    residual_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    block_output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
                    injection_ptr=injection,
                    output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    stride_residual_row=dim,
                    stride_block_row=config.group_dim,
                    stride_injection_row=config.hc_count if has_injection else 0,
                    stride_output_row=dim,
                    block_rows=block_rows,
                    **hc_combine_config(
                        dim,
                        config.hc_count,
                        has_injection,
                        _HC_COMBINE_FINAL_BLOCK_SIZE,
                    ),
                )
            )
    return cases


def _hc_combine_final_rowpair_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    """The row-pair path of the final combine takes the row count as a launch
    argument as well."""
    dim = config.combine_dim
    cases = []
    for has_injection in (True, False):
        injection = (
            _tensor(config.dtype, (_WARMUP_ROWS, config.hc_count))
            if has_injection
            else _tensor(config.dtype, (_WARMUP_ROWS, dim))
        )
        for rows in _ROW_COUNT_CLASSES:
            cases.append(
                dict(
                    residual_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    block_output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
                    injection_ptr=injection,
                    output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    rows=rows,
                    stride_residual_row=dim,
                    stride_block_row=config.group_dim,
                    stride_injection_row=config.hc_count if has_injection else 0,
                    stride_output_row=dim,
                    **hc_combine_final_rowpair_config(
                        dim,
                        config.hc_count,
                        has_injection,
                    ),
                )
            )
    return cases


def _hc_combine_norm_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    dim = config.combine_dim
    cases = []
    for has_injection in (True, False):
        injection = (
            _tensor(config.dtype, (_WARMUP_ROWS, config.hc_count))
            if has_injection
            else _tensor(config.dtype, (_WARMUP_ROWS, dim))
        )
        # A shared norm weight always uses one stream per program. A full
        # weight uses one stream per program for small batches and all streams
        # per program once the row-wise path takes over. The fused final norm
        # is a separate kernel variant.
        for weight_shared, streams_per_program in (
            (True, 1),
            (False, 1),
            (False, config.hc_count),
        ):
            weight_width = config.group_dim if weight_shared else dim
            for final_injection in (True, False):
                # The fused final norm reads the contiguous injection of the
                # TextGatedResidual path; the plain norm reads the column
                # slice of the merged down+inject projection.
                injection_stride = config.hc_count if final_injection else config.merged_width
                cases.append(
                    dict(
                        residual_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                        block_output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
                        injection_ptr=injection,
                        weight_ptr=_tensor(config.dtype, (weight_width,)),
                        combined_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                        normalized_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                        stride_residual_row=dim,
                        stride_block_row=config.group_dim,
                        stride_injection_row=injection_stride if has_injection else 0,
                        stride_combined_row=dim,
                        stride_normalized_row=dim,
                        **hc_combine_norm_config(
                            dim,
                            config.hc_count,
                            has_injection,
                            weight_shared,
                            config.rms_norm_eps,
                            streams_per_program,
                            False,
                            final_injection,
                        ),
                    )
                )
    return cases


def _hc_combine_final_norm_segmented_cases(config: Qwen4ExpWarmupConfig) -> list[dict[str, Any]]:
    """The segmented final combine+norm splits the streams over the programs.

    The model calls it with the default two streams per program, so the four
    stream variant is not reachable from the Qwen4Exp model.
    """
    dim = config.combine_dim
    cases = []
    for has_injection in (True, False):
        injection = (
            _tensor(config.dtype, (_WARMUP_ROWS, config.hc_count))
            if has_injection
            else _tensor(config.dtype, (_WARMUP_ROWS, dim))
        )
        for weight_shared in (True, False):
            weight_width = config.group_dim if weight_shared else dim
            cases.append(
                dict(
                    residual_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    block_output_ptr=_tensor(config.dtype, (_WARMUP_ROWS, config.group_dim)),
                    injection_ptr=injection,
                    weight_ptr=_tensor(config.dtype, (weight_width,)),
                    combined_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    normalized_ptr=_tensor(config.dtype, (_WARMUP_ROWS, dim)),
                    stride_residual_row=dim,
                    stride_block_row=config.group_dim,
                    stride_injection_row=config.hc_count if has_injection else 0,
                    stride_combined_row=dim,
                    stride_normalized_row=dim,
                    **hc_combine_final_norm_segmented_config(
                        dim,
                        config.hc_count,
                        has_injection,
                        weight_shared,
                        config.rms_norm_eps,
                        2,
                        False,
                    ),
                )
            )
    return cases


def qwen4exp_warmup_variants(config: Qwen4ExpWarmupConfig) -> list[tuple[Qwen4ExpJitKernel, list[dict[str, Any]]]]:
    """Every reachable launch configuration of the Qwen4Exp kernels."""
    return [
        (_GROUPED_GEMMA_RMSNORM_KERNEL, _grouped_gemma_rmsnorm_cases(config)),
        (_HC_SILU_KERNEL, _hc_silu_cases(config)),
        (_HC_DOWN_SILU_INJECT_KERNEL, _hc_down_silu_inject_cases(config)),
        (_HC_GATE_MIX_KERNEL, _hc_gate_mix_cases(config)),
        (_HC_GATE_MIX_ROW_BLOCK_KERNEL, _hc_gate_mix_row_block_cases(config)),
        (
            _HC_COMBINE_KERNEL,
            _hc_combine_cases(config, _HC_COMBINE_BLOCK_SIZE, config.merged_width),
        ),
        (_HC_COMBINE_FINAL_KERNEL, _hc_combine_final_cases(config)),
        (_HC_COMBINE_FINAL_ROWPAIR_KERNEL, _hc_combine_final_rowpair_cases(config)),
        (_HC_COMBINE_NORM_KERNEL, _hc_combine_norm_cases(config)),
        (_HC_COMBINE_FINAL_NORM_SEGMENTED_KERNEL, _hc_combine_final_norm_segmented_cases(config)),
    ]


def register_qwen4exp_warmup(config: Qwen4ExpWarmupConfig) -> int:
    """Register the Qwen4Exp kernel variants of one deployment.

    No-op outside a ``JitWarmupRegistry.activate()`` window. Returns the
    number of registered variants.
    """
    grouped: dict[Qwen4ExpJitKernel, list[Any]] = defaultdict(list)
    for kernel, cases in qwen4exp_warmup_variants(config):
        for case in cases:
            grouped[kernel].append(kernel.key_from_launch(**case))
    registered = 0
    for kernel, keys in grouped.items():
        # Two launches of the same specialization class share one compiled
        # variant, so count the distinct keys.
        unique_keys = tuple(dict.fromkeys(keys))
        kernel.register_warmup(unique_keys)
        registered += len(unique_keys)
    return registered
