# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM KDA Verify with optional convolution and gated RMSNorm."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.tilelang.kda import HEAD_DIM, SUPPORTED_VERIFY_WINDOWS, supports_kda
from vllm_ascend.ops.tilelang.kda.verify_kernel import (
    BETA_ALIGNMENT,
    GLM_CONV_WIDTH,
    VERIFY_QKV_PROJECTIONS,
    _make_kda_verify_kernel,
)

if TYPE_CHECKING:
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

# Two FP32 scale vectors and BF16/FP32/FP32 beta tiles share this UB budget.
SCALAR_STAGE_BYTES = 12 * 1024
MAX_INDEX = torch.iinfo(torch.int32).max


@dataclass(frozen=True)
class VerifyLayout:
    """Code-generation layout; checkpoint capacity is a runtime extent."""

    device: torch.device
    heads: int
    window: int
    state_row_stride: int
    cube_cores: int


@dataclass(frozen=True)
class VerifyCompileKey:
    """Modes that change the Verify program for a bound layout."""

    norm_eps: float | None = None


class VerifyKernel(AscendTileLangJitKernel[VerifyCompileKey]):
    """Immutable compiled executors shared only within one NPU worker/layout."""

    def __init__(self, layout: VerifyLayout):
        super().__init__()
        self._jit_impl = None
        self.layout = layout
        self._device_index = layout.device.index

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        return {"key": compile_key}

    def _make_kernel(self):
        import tilelang

        layout = self.layout

        @tilelang.jit(
            target="ascend",
            execution_backend="tvm_ffi",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
        )
        def verify(norm_eps):
            return _make_kda_verify_kernel(
                window_size=layout.window,
                num_heads=layout.heads,
                state_row_stride=layout.state_row_stride,
                num_cube_cores=layout.cube_cores,
                norm_eps=norm_eps,
            )

        return verify

    def kernel(self):
        if self._jit_impl is None:
            self._jit_impl = self._make_kernel()
        return self._jit_impl

    @staticmethod
    def _args(key: VerifyCompileKey):
        return (key.norm_eps,)

    @kernel_launcher
    def __call__(self, key: VerifyCompileKey):
        return (), self._args(key)

    def executor(self, key: VerifyCompileKey):
        self._check_device()
        if self._jit_impl is None or not self.is_jit_cached(self._jit_impl, self._args(key)):
            return None
        return self(key)


@dataclass(frozen=True)
class GlmFusion:
    conv_weight: torch.Tensor
    norm_weight: torch.Tensor


class GlmVerify:
    """Bind a layer's resources once. Only activations and request metadata change per call."""

    @classmethod
    def prepare(cls, records: "AscendKDARecords", state_dtype: torch.dtype) -> "GlmVerify | None":
        capacity, heads, window, dim = records.correction.shape
        pitch = (heads + BETA_ALIGNMENT - 1) // BETA_ALIGNMENT * BETA_ALIGNMENT
        if (
            dim != HEAD_DIM
            or heads < 1
            or window not in SUPPORTED_VERIFY_WINDOWS
            or pitch * (8 + 10 * window) > SCALAR_STAGE_BYTES
            or not supports_kda(records.correction.device, state_dtype)
        ):
            return None
        return cls(capacity, heads, window, records.correction.device)

    def __init__(self, capacity: int, heads: int, window: int, device: torch.device):
        self.capacity, self.heads, self.window = capacity, heads, window
        self.device = device
        self.cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
        self.unbind()
        self._kernels: dict[VerifyLayout, VerifyKernel] = current_workspace_manager().get_persistent_resource(
            (VerifyKernel, device), dict
        )
        self._output_buffer()

    def _output_buffer(self) -> torch.Tensor:
        return current_workspace_manager().get_persistent_resource(
            (GlmVerify, self.device, self.capacity, self.heads, self.window),
            lambda: torch.empty(
                (1, self.capacity * self.window, self.heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            ),
        )

    def unbind(self):
        self.kernel: VerifyKernel | None = None
        self.fusion: GlmFusion | None = None
        self.records = None
        self.a_log = self.bias = None

    @property
    def is_bound(self) -> bool:
        return self.kernel is not None

    def bind(
        self,
        state,
        history,
        records,
        a_log,
        bias,
        lower_bound,
        *,
        conv_weight=None,
        norm_weight=None,
        norm_eps=None,
        norm_activation=None,
        norm_bias=None,
        warmup=True,
    ):
        self.unbind()
        layout = self.layout(state)
        if layout is None:
            logger.warning_once("TileLang KDA Verify checkpoint layout is unsupported; using the existing verifier.")
            return
        shape = (self.capacity, self.heads, self.window, HEAD_DIM)
        floats = (records.correction, records.decay_cache, records.normalized_key_cache)
        kg = records.key_gate
        if (
            any(t is None or t.shape != shape for t in floats)
            or kg.shape != (*shape[:-1], 2 * HEAD_DIM)
            or kg.dtype != torch.bfloat16
            or not kg.is_contiguous()
            or kg.device != self.device
            or a_log.numel() != self.heads
            or bias.numel() != self.heads * HEAD_DIM
            or any(
                t.device != self.device or t.dtype != torch.float32 or not t.is_contiguous()
                for t in (*floats, a_log, bias)
            )
        ):
            return
        if layout not in self._kernels:
            self._kernels[layout] = VerifyKernel(layout)
        self.kernel = self._kernels[layout]
        self.records = records
        self.a_log, self.bias = a_log.view(-1), bias.view(self.heads, HEAD_DIM)
        self.lower_bound = lower_bound
        # KV teardown clears layer.kv_cache directly. Retain geometry, never the page views.
        self.state_rows = (state.shape[0] - 1) * layout.state_row_stride + self.heads * HEAD_DIM
        self.verify_key = VerifyCompileKey()
        keys = [self.verify_key]
        if (
            conv_weight is not None
            and norm_activation == "sigmoid"
            and norm_bias is None
            and norm_eps is not None
            and norm_weight is not None
            and self.supports_history(history, state)
            and self._supports_weights(conv_weight, norm_weight)
        ):
            self.fusion = GlmFusion(conv_weight, norm_weight)
            self.fused_key = VerifyCompileKey(norm_eps)
            keys.append(self.fused_key)
        if warmup:
            self.kernel.register_warmup(tuple(keys))

    def _supports_weights(self, conv_weight, norm_weight):
        return (
            conv_weight.shape == (GLM_CONV_WIDTH, VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM)
            and norm_weight.shape == (HEAD_DIM,)
            and all(
                t.device == self.device and t.dtype == torch.bfloat16 and t.is_contiguous()
                for t in (conv_weight, norm_weight)
            )
        )

    def layout(self, state: torch.Tensor) -> VerifyLayout | None:
        if (
            state.device != self.device
            or state.dtype != torch.float32
            or state.ndim != 4
            or state.shape[0] == 0
            or state.shape[1:] != (self.heads, HEAD_DIM, HEAD_DIM)
            or state.stride()[1:] != (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
            or state.stride(0) < self.heads * HEAD_DIM * HEAD_DIM
            or state.stride(0) % HEAD_DIM
        ):
            return None
        rows = (state.shape[0] - 1) * state.stride(0) // HEAD_DIM + self.heads * HEAD_DIM
        # Checkpoint row arithmetic uses signed 32-bit indices.
        if rows > MAX_INDEX:
            return None
        return VerifyLayout(
            self.device,
            self.heads,
            self.window,
            state.stride(0) // HEAD_DIM,
            self.cube_cores,
        )

    def supports_history(self, history: torch.Tensor, state: torch.Tensor) -> bool:
        channels = VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM
        rows = self.window + GLM_CONV_WIDTH - 2
        return (
            history.shape == (state.shape[0], rows, channels)
            and history.device == self.device
            and history.dtype == torch.bfloat16
            and history.stride()[1:] == (channels, 1)
            and rows * channels <= history.stride(0) <= MAX_INDEX
        )

    def try_fused(self, qkv, raw_g, beta, gate, history, state, records, starts, indices, out) -> bool:
        fusion = self.fusion
        if fusion is None or records is not self.records:
            return False
        tokens, channels = qkv.shape[0], VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM
        if (
            qkv.shape != (tokens, channels)
            or qkv.stride(1) != 1
            or not channels <= qkv.stride(0) <= MAX_INDEX
            or gate.shape != (tokens, self.heads, HEAD_DIM)
            or not gate.is_contiguous()
            or any(t.device != self.device or t.dtype != torch.bfloat16 for t in (qkv, gate))
        ):
            return False
        return self._launch(
            (qkv, fusion.conv_weight, history),
            state,
            raw_g,
            beta,
            starts,
            indices,
            out,
            self.fused_key,
            (gate, fusion.norm_weight),
        )

    def try_verify(self, q, k, v, raw_g, beta, state, records, starts, indices, out) -> torch.Tensor | None:
        if (
            self.kernel is None
            or records is not self.records
            or q.ndim != 4
            or any(
                t.shape != raw_g.shape
                or t.dtype != torch.bfloat16
                or t.device != self.device
                or t.stride()[2:] != (HEAD_DIM, 1)
                or t.stride(1) != q.stride(1)
                for t in (q, k, v)
            )
            or not self.heads * HEAD_DIM <= q.stride(1) <= MAX_INDEX
        ):
            return None
        if out is None:
            # Mixed batches scatter this workspace before the next layer uses the same execution slot.
            out = self._output_buffer()[:, : q.shape[1]]
        if self._launch((q, k, v), state, raw_g, beta, starts, indices, out, self.verify_key, ()):
            return out
        return None

    def _launch(self, inputs, state, raw_g, beta, starts, indices, out, key, norm_args) -> bool:
        batch, tokens = indices.numel(), inputs[0].shape[0 if norm_args else 1]
        if (
            not 0 < batch <= self.capacity
            or not 0 < tokens <= batch * self.window
            or indices.ndim != 1
            or not 0 < indices.stride(0) <= MAX_INDEX
            or starts.shape != (batch + 1,)
            or starts.stride(0) != 1
            or any(t.device != self.device or t.dtype != torch.int32 for t in (starts, indices))
            or raw_g.shape != (1, tokens, self.heads, HEAD_DIM)
            or raw_g.stride()[2:] != (HEAD_DIM, 1)
            or not self.heads * HEAD_DIM <= raw_g.stride(1) <= MAX_INDEX
            or beta.shape != (1, tokens, self.heads)
            or beta.stride(2) != 1
            or not self.heads <= beta.stride(1) <= MAX_INDEX
            or (tokens - 1) * beta.stride(1) + self.heads > MAX_INDEX
            or out.shape != raw_g.shape
            or not out.is_contiguous()
            or any(t.device != self.device or t.dtype != torch.bfloat16 for t in (raw_g, beta, out))
        ):
            return False
        assert self.kernel is not None and self.records is not None
        executor = self.kernel.executor(key)
        if executor is None:
            return False
        records = self.records
        executor(
            *inputs,
            raw_g,
            beta,
            self.a_log,
            self.bias,
            state.as_strided((self.state_rows, HEAD_DIM), (HEAD_DIM, 1)),
            records.correction[:batch],
            records.key_gate[:batch],
            out,
            records.decay_cache[:batch],
            records.normalized_key_cache[:batch],
            starts,
            indices,
            *norm_args,
            self.lower_bound,
            NULL_BLOCK_ID,
        )
        return True
