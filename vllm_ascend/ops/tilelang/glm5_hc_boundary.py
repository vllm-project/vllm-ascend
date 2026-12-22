# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from typing import NamedTuple

import torch
import torch_npu
from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

_STREAMS = 4
_HIDDEN = 4096
_COEFFICIENTS = _STREAMS * (2 + _STREAMS)
_SINKHORN_ITERATIONS = 20
_PADDED_COEFFICIENTS = 32


class _Tiling(NamedTuple):
    max_rows: int
    parts: int
    group: int
    square_chunk: int


# arch35 HCPre reduces half an L1 K tile at a time. Specialize the square
# reduction with the projection so the inner vector loop has fixed bounds.
_TILINGS = (
    _Tiling(32, 32, 1, 512),
    _Tiling(48, 32, 1, 320),
    _Tiling(64, 32, 1, 256),
    _Tiling(80, 32, 2, 192),
    _Tiling(128, 32, 2, 128),
    _Tiling(256, 32, 4, 64),
    _Tiling(384, 16, 3, 64),
    _Tiling(512, 16, 4, 64),
)
# The external norm-quant path loses its speedup on very small batches and
# the last 16-row tile before the projection switches to four-row groups.
_SEPARATE_NORM_RANGES = ((6, 112), (129, _TILINGS[-1].max_rows))


def can_use_tilelang_hc(config: VllmConfig, streams: int, hidden: int, iterations: int) -> bool:
    if (
        streams != _STREAMS
        or hidden != _HIDDEN
        or iterations != _SINKHORN_ITERATIONS
        or config.model_config.dtype != torch.bfloat16
        or envs.VLLM_BATCH_INVARIANT
        or not config.kernel_config.enable_jit_warmup
    ):
        return False
    transfer = config.kv_transfer_config
    if config.parallel_config.prefill_context_parallel_size > 1 and transfer is not None and transfer.is_kv_producer:
        return False
    return is_ascend_tilelang_available()


class _BoundaryKernel(AscendTileLangJitKernel[tuple]):
    def get_warmup_keys(self, key):
        return [key]

    def warmup_inputs(self, compile_key):
        # The factories specialize on scalars only.
        return {"key": compile_key}

    @staticmethod
    def kernel(key):
        from vllm_ascend.ops.tilelang.glm5_hc_boundary_kernel import (
            mix_norm_kernel,
            post_projection_kernel,
        )

        return post_projection_kernel if key[0] == "project" else mix_norm_kernel

    @kernel_launcher
    def __call__(self, key):
        return (key,), key[1:]

    def executable(self, key):
        # Lazy TileLang factories return an executor. Reuse it across layers and requests.
        executor = self._compiled_cache.get(key)
        if executor is None:
            executor = self(key)
            self._compiled_cache[key] = executor
        else:
            self._check_device()
        return executor


@cache
def _device_kernel(device: torch.device):
    return _BoundaryKernel()


def _keys(tiling: _Tiling, iterations, rms_eps, hc_eps, norm_eps, apply_norm=True):
    return (
        ("project", _HIDDEN, tiling.parts, _PADDED_COEFFICIENTS, tiling.square_chunk),
        (
            "finish",
            _HIDDEN,
            tiling.parts,
            _PADDED_COEFFICIENTS,
            iterations,
            rms_eps,
            hc_eps,
            norm_eps,
            tiling.group,
            apply_norm,
        ),
    )


def register_boundary_warmup(
    iterations: int, rms_eps: float, hc_eps: float, norm_eps: float, keep_norm_for_quant: bool = False
):
    kernel = _device_kernel(torch.device("npu", torch.npu.current_device()))
    for tiling in _TILINGS:
        project, finish = _keys(tiling, iterations, rms_eps, hc_eps, norm_eps)
        kernel.register_warmup(project)
        kernel.register_warmup(finish)
        if keep_norm_for_quant:
            _, finish = _keys(tiling, iterations, rms_eps, hc_eps, norm_eps, apply_norm=False)
            kernel.register_warmup(finish)


def prefers_tilelang_boundary(rows: int, keep_norm_for_quant: bool) -> bool:
    # Larger batches use a different native HCPre reduction order.
    if keep_norm_for_quant:
        return any(start <= rows <= end for start, end in _SEPARATE_NORM_RANGES)
    return 0 < rows <= _TILINGS[-1].max_rows


def supports_boundary(x, residual, post, comb, weight, scale, base, gamma) -> bool:
    if x.ndim != 2 or x.shape[1] != _HIDDEN or gamma is None:
        return False
    rows = x.shape[0]
    expected = (
        (x, (rows, _HIDDEN), torch.bfloat16),
        (residual, (rows, _STREAMS, _HIDDEN), torch.bfloat16),
        (post, (rows, _STREAMS, 1), torch.float32),
        (comb, (rows, _STREAMS, _STREAMS), torch.float32),
        (weight, (_COEFFICIENTS, _STREAMS * _HIDDEN), torch.float32),
        (scale, (3,), torch.float32),
        (base, (_COEFFICIENTS,), torch.float32),
        (gamma, (_HIDDEN,), torch.bfloat16),
    )
    return x.device.type == "npu" and all(
        tensor.shape == shape and tensor.dtype == dtype and tensor.device == x.device and tensor.is_contiguous()
        for tensor, shape, dtype in expected
    )


def _fake(x, residual, post, comb, weight, scale, base, gamma, iterations, rms_eps, hc_eps, norm_eps, apply_norm=True):
    return torch.empty_like(residual), torch.empty_like(post), torch.empty_like(comb), torch.empty_like(x)


def _hc_boundary(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    iterations: int,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    apply_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    if rows == 0:
        return _fake(
            x, residual, post, comb, weight, scale, base, gamma, iterations, rms_eps, hc_eps, norm_eps, apply_norm
        )

    # Keep row-dependent dispatch inside the op so a dynamic graph can cross native tiling boundaries.
    if (
        not prefers_tilelang_boundary(rows, not apply_norm)
        or iterations != _SINKHORN_ITERATIONS
        or not supports_boundary(x, residual, post, comb, weight, scale, base, gamma)
    ):
        updated = torch.ops._C_ascend.npu_hc_post(
            x.unsqueeze(0), residual.unsqueeze(0), post.squeeze(-1).unsqueeze(0), comb.unsqueeze(0)
        ).squeeze(0)
        y, new_post, new_comb = torch.ops._C_ascend.npu_hc_pre_v2(
            updated, weight, scale, base, residual.shape[1], iterations, rms_eps, hc_eps
        )
        if apply_norm:
            y = torch_npu.npu_rms_norm(y, gamma, epsilon=norm_eps)[0]
        return updated, new_post.unsqueeze(-1), new_comb, y

    if x.device.index != torch.npu.current_device():
        raise RuntimeError("GLM mHC TileLang inputs must be on the current NPU device.")
    # Inspect storage only inside the custom op. Dynamo cannot trace storage_offset on a dynamic input.
    x, residual, post, comb, weight, scale, base, gamma = (
        tensor.clone() if tensor.storage_offset() % (32 // tensor.element_size()) else tensor
        for tensor in (x, residual, post, comb, weight, scale, base, gamma)
    )
    updated, new_post, new_comb, y = _fake(
        x, residual, post, comb, weight, scale, base, gamma, iterations, rms_eps, hc_eps, norm_eps
    )
    kernels = _device_kernel(x.device)
    tiling = next(t for t in _TILINGS if rows <= t.max_rows)
    project, finish = _keys(tiling, iterations, rms_eps, hc_eps, norm_eps, apply_norm)
    partial = x.new_empty((rows, tiling.parts, _PADDED_COEFFICIENTS), dtype=torch.float32)
    project_kernel = kernels.executable(project)
    finish_kernel = kernels.executable(finish)
    project_kernel(x, residual, post.squeeze(-1), comb, weight, updated, partial)
    finish_kernel(updated, partial, scale, base, gamma, new_post.squeeze(-1), new_comb, y)
    return updated, new_post, new_comb, y


direct_register_custom_op(
    op_name="glm5_tilelang_hc_boundary",
    op_func=_hc_boundary,
    fake_impl=_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
