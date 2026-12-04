# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-owned scratch and worker-owned compilation for A5 KDA Verify."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

VERIFY_DIM = 128
VERIFY_ROWS = 16
VERIFY_SLOTS = 2
VERIFY_SUBCORES = 2
VERIFY_QKV_PROJECTIONS = 3
VERIFY_WINDOWS = (4, 8)
MAX_INDEX = torch.iinfo(torch.int32).max


@dataclass(frozen=True)
class VerifyLayout:
    device: torch.device
    heads: int
    window: int
    pages: int
    state_row_stride: int
    cube_cores: int


@dataclass(frozen=True)
class VerifyCompileKey:
    batch: int
    packed: bool
    index_stride: int
    gate_stride: int
    bounded: bool
    store_raw_gate: bool


class VerifyKernel(AscendTileLangJitKernel[VerifyCompileKey]):
    """Immutable compiled executors shared only within one NPU worker/layout."""

    def __init__(self, layout: VerifyLayout):
        super().__init__()
        self.layout = layout

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        # PrimFunc compilation needs descriptors only, with no device allocation.
        return {}

    def compile(self, key: VerifyCompileKey) -> None:
        if key in self._compiled_cache:
            return
        import tilelang

        from vllm_ascend.ops.tilelang._kda_recoverssm_kernel import make_kda_verify_kernel

        layout = self.layout
        with torch.npu.device(layout.device):
            self._check_device()
            primitive = make_kda_verify_kernel(
                key.batch,
                layout.window,
                0,  # The GM token extent is symbolic and never a specialization.
                layout.heads,
                VERIFY_DIM,
                layout.pages,
                layout.state_row_stride,
                key.bounded,
                True,
                True,
                key.store_raw_gate,
                layout.cube_cores,
                key.packed,
                key.index_stride,
                key.gate_stride,
            )
            self._compiled_cache[key] = tilelang.compile(
                primitive,
                target="ascend",
                execution_backend="tvm_ffi",
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
            )

    def executor(self, key: VerifyCompileKey):
        # A missing specialization must never compile while ACL is capturing.
        if key not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return None
        return self._get_or_compile(key)


class KDAParallelVerify:
    """Scratch has the same serialized stream lifetime as the layer's records.

    Neither device tensors nor compiled executors are stored in module globals.
    The record buffers already require ordered calls for one layer. Separate
    layers/worker devices have disjoint producer/consumer scratch.
    """

    def __init__(self, capacity: int, heads: int, window: int, device: torch.device):
        init_device_properties_triton()
        self.capacity, self.heads, self.window = capacity, heads, window
        self.device = torch.device(device)
        if self.device.index is None and self.device.type == "npu":
            self.device = torch.device("npu", torch.npu.current_device())
        self.cube_cores = get_aicore_num()
        self.kernel: VerifyKernel | None = None
        cores = min(self.cube_cores, (capacity * heads + 1) // VERIFY_SUBCORES)
        self.probes = torch.empty(
            (cores * VERIFY_SUBCORES, VERIFY_SLOTS, VERIFY_ROWS, VERIFY_DIM),
            dtype=torch.float32,
            device=device,
        )
        self.projected = torch.empty_like(self.probes)

    def layout(self, state: torch.Tensor) -> VerifyLayout | None:
        if (
            state.device != self.device
            or state.dtype != torch.float32
            or state.ndim != 4
            or state.shape[0] == 0
            or state.shape[1:] != (self.heads, VERIFY_DIM, VERIFY_DIM)
            or state.stride()[1:] != (VERIFY_DIM * VERIFY_DIM, VERIFY_DIM, 1)
            or state.stride(0) < self.heads * VERIFY_DIM * VERIFY_DIM
            or state.stride(0) % VERIFY_DIM
        ):
            return None
        rows = (state.shape[0] - 1) * state.stride(0) // VERIFY_DIM + self.heads * VERIFY_DIM
        # The reference's scalar row arithmetic uses signed 32-bit indices.
        if rows > MAX_INDEX:
            return None
        return VerifyLayout(
            self.device, self.heads, self.window, state.shape[0], state.stride(0) // VERIFY_DIM, self.cube_cores
        )

    def bind(self, state: torch.Tensor, kernels: dict[VerifyLayout, VerifyKernel]) -> None:
        layout = self.layout(state)
        if layout is None:
            return
        if layout not in kernels:
            kernels[layout] = VerifyKernel(layout)
        self.kernel = kernels[layout]

    def register_warmup(self, bounded: bool) -> None:
        if self.kernel is None:
            return
        # Kimi conv1d produces packed QKV; staged state rows have one column.
        # The window-strided view also covers eager/spec metadata variants.
        self.kernel.register_warmup(
            tuple(
                VerifyCompileKey(batch, True, stride, self.heads * VERIFY_DIM, bounded, False)
                for batch in range(1, self.capacity + 1)
                for stride in dict.fromkeys((1, self.window))
            )
        )

    def __call__(
        self,
        q,
        k,
        v,
        raw_g,
        beta,
        a_log,
        bias,
        lower_bound,
        state,
        correction,
        kg,
        starts,
        indices,
        out,
        decay,
        normalized_key,
        store_raw_gate,
    ):
        layout = self.layout(state)
        if layout is None or not self._eligible(
            q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
        ):
            return None
        if self.kernel is None or self.kernel.layout != layout:
            if torch.npu.is_current_stream_capturing():
                return None
            self.bind(state, {})
        batch, tokens = indices.shape[0], q.shape[1]
        packed = q.stride(1) == VERIFY_QKV_PROJECTIONS * self.heads * VERIFY_DIM
        key = VerifyCompileKey(
            batch, packed, indices.stride(0), raw_g.stride(1), lower_bound is not None, store_raw_gate
        )
        assert self.kernel is not None
        executor = self.kernel.executor(key)
        if executor is None:
            return None
        if packed:
            q = q.as_strided(
                (1, tokens, VERIFY_QKV_PROJECTIONS * self.heads, VERIFY_DIM),
                (
                    tokens * VERIFY_QKV_PROJECTIONS * self.heads * VERIFY_DIM,
                    VERIFY_QKV_PROJECTIONS * self.heads * VERIFY_DIM,
                    VERIFY_DIM,
                    1,
                ),
            )
            k = v = q
        total_rows = (state.shape[0] - 1) * layout.state_row_stride + self.heads * VERIFY_DIM
        state_flat = state.as_strided((total_rows, VERIFY_DIM), (VERIFY_DIM, 1))
        cores = min(self.cube_cores, (batch * self.heads + 1) // VERIFY_SUBCORES)
        executor(
            q,
            k,
            v,
            raw_g,
            beta,
            a_log,
            bias.view(self.heads, VERIFY_DIM),
            state_flat,
            correction[:batch],
            kg[:batch],
            out,
            decay[:batch],
            normalized_key[:batch],
            starts,
            indices,
            self.probes[: cores * VERIFY_SUBCORES],
            self.projected[: cores * VERIFY_SUBCORES],
            lower_bound or 0.0,
            NULL_BLOCK_ID,
        )
        return out

    def _eligible(self, q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key):
        batch, heads, window = indices.shape[0], self.heads, self.window
        if (
            not 0 < batch <= self.capacity
            or heads != q.shape[2]
            or q.shape[-1] != VERIFY_DIM
            or v.shape[-1] != VERIFY_DIM
        ):
            return False
        tensors = (q, k, v, raw_g, beta, kg, out, decay, normalized_key)
        if any(t is None or t.device != self.device or t.dtype != torch.bfloat16 for t in tensors):
            return False
        if any(t.device != self.device or t.dtype != torch.float32 for t in (a_log, bias, correction)):
            return False
        if starts.dtype != torch.int32 or starts.stride(0) != 1 or indices.dtype != torch.int32:
            return False
        if not all(t.is_contiguous() for t in (beta, correction, kg, out, decay, normalized_key)):
            return False
        if decay.shape != correction.shape or normalized_key.shape != correction.shape or correction.shape[2] != window:
            return False
        token_stride = heads * VERIFY_DIM
        if q.stride(1) == token_stride:
            return k.stride(1) == v.stride(1) == token_stride
        if (
            q.stride(1) != VERIFY_QKV_PROJECTIONS * token_stride
            or k.stride(1) != q.stride(1)
            or v.stride(1) != q.stride(1)
        ):
            return False
        storage = q.untyped_storage().data_ptr()
        return (
            k.untyped_storage().data_ptr() == storage == v.untyped_storage().data_ptr()
            and k.data_ptr() - q.data_ptr() == token_stride * q.element_size()
            and v.data_ptr() - q.data_ptr() == 2 * token_stride * q.element_size()
        )


def register_kda_verify_warmup(worker: Any) -> None:
    compilation = getattr(worker.vllm_config, "compilation_config", None)
    context = getattr(compilation, "static_forward_context", {})
    layers = [
        layer
        for layer in context.values()
        if getattr(getattr(layer, "recoverssm_records", None), "parallel_verify", None) is not None
    ]
    if not layers:
        return
    kernels: dict[VerifyLayout, VerifyKernel] = {}
    owners = 0
    with worker.model_runner.jit_warmup_registry.activate():
        for layer in layers:
            records = getattr(layer, "recoverssm_records", None)
            owner = getattr(records, "parallel_verify", None)
            cache = getattr(layer, "kv_cache", None)
            if owner is not None and isinstance(cache, (tuple, list)) and len(cache) == 2:
                owner.bind(cache[1], kernels)
                owner.register_warmup(layer.gate_lower_bound is not None)
                owners += int(owner.kernel is not None)
    if owners:
        logger.info("A5 KDA Verify warmup: %d kernel layout(s), %d layer workspaces.", len(kernels), owners)
