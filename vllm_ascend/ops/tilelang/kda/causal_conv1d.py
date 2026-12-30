# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# TileLang uses tensor constructors as PrimFunc parameter annotations.
# mypy: disable-error-code=valid-type
"""Four-tap SiLU convolution over a strided projection with three equal-width QKV groups."""

from functools import cache
from typing import NamedTuple

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

_TAPS = 4
_HISTORY = _TAPS - 1
_GROUPS = 3
_CHANNELS = 256
_TOKEN_TILE = 64
_ROWS_PER_STEP = 4
_STAGES = 2
_VECTOR = 64
_BF16_ALIGNMENT = 16


@cache
def _causal_conv1d_jit():
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True},
    )
    def _causal_conv1d(WIDTH: int, CORES: int):
        tokens = T.dynamic("tokens")
        stride = T.dynamic("stride")
        pages = T.dynamic("pages")
        state_len = T.dynamic("state_len")
        page_stride = T.dynamic("page_stride")
        seqs = T.dynamic("seqs")
        channels = _GROUPS * WIDTH
        rows, cols = _TOKEN_TILE, _CHANNELS

        @T.prim_func
        def kda_strided_qkv_conv1d(
            X: T.StridedTensor((tokens, channels), (stride, 1), "bfloat16"),
            Weight: T.Tensor((_TAPS, channels), "bfloat16"),
            State: T.StridedTensor((pages, state_len, channels), (page_stride, channels, 1), "bfloat16"),
            HasState: T.Tensor((seqs,), "bool"),
            Offsets: T.Tensor((seqs + 1,), "int32"),
            Slots: T.Tensor((seqs,), "int32"),
            Out: T.Tensor((_GROUPS, tokens, WIDTH), "bfloat16"),
        ):
            T.assume(state_len >= _HISTORY)
            with T.Kernel(CORES) as core:
                x = T.alloc_shared((rows + _HISTORY, cols), "bfloat16")
                weights = T.alloc_shared((_TAPS, cols), "bfloat16")
                y = T.alloc_shared((rows, cols), "bfloat16")
                tail = T.alloc_shared((_HISTORY, cols), "bfloat16")
                T.annotate_buffer_versions({x: _STAGES, weights: _STAGES, y: _STAGES, tail: _STAGES})
                for seq in T.Serial(seqs):
                    start = Offsets[seq]
                    end = Offsets[seq + 1]
                    page = Slots[seq]
                    length = end - start
                    if page > 0 and page < pages and length > 0:
                        for block, tile in T.Persistent(
                            [T.ceildiv(length, rows), channels // cols], CORES, core, group_size=1, num_stages=_STAGES
                        ):
                            row = start + block * rows
                            live = T.min(rows, end - row)
                            col = tile * cols
                            T.copy(Weight[:, col : col + cols], weights)
                            # Only the first tile reads and updates history. Later tiles read their halo from X.
                            if block == 0:
                                if HasState[seq]:
                                    T.copy(State[page, :_HISTORY, col : col + cols], x[:_HISTORY, :])
                                else:
                                    with T.SimdVF():
                                        zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16", sat=False)
                                        for u in T.Serial(_HISTORY * cols // _VECTOR):
                                            T.simd.vsts(
                                                x[u * _VECTOR // cols, u * _VECTOR % cols],
                                                zero,
                                                dist="PK_B32",
                                                extent=_VECTOR,
                                            )
                                T.copy(X[start : start + live, col : col + cols], x[_HISTORY : _HISTORY + live, :])
                                if length >= _HISTORY:
                                    T.copy(X[end - _HISTORY : end, col : col + cols], tail)
                                    T.copy(tail, State[page, :_HISTORY, col : col + cols])
                                else:
                                    T.copy(x[live : live + _HISTORY, :], State[page, :_HISTORY, col : col + cols])
                            else:
                                T.copy(X[row - _HISTORY : row + live, col : col + cols], x[: live + _HISTORY, :])
                            with T.SimdVF():
                                one = T.simd.vdup(T.float32(1), "float32")
                                for j in T.Serial(cols // _VECTOR):
                                    w0 = T.simd.vcvt(T.simd.vld(weights[0, j * _VECTOR], dist="UNPK_B16"), "float32")
                                    w1 = T.simd.vcvt(T.simd.vld(weights[1, j * _VECTOR], dist="UNPK_B16"), "float32")
                                    w2 = T.simd.vcvt(T.simd.vld(weights[2, j * _VECTOR], dist="UNPK_B16"), "float32")
                                    w3 = T.simd.vcvt(T.simd.vld(weights[3, j * _VECTOR], dist="UNPK_B16"), "float32")
                                    # Round up inside the 64-row tile. Only live rows are copied back to GM.
                                    for group in T.Serial(T.ceildiv(live, _ROWS_PER_STEP)):
                                        for lane in T.Unroll(_ROWS_PER_STEP):
                                            i = group * _ROWS_PER_STEP + lane
                                            x0 = T.simd.vcvt(T.simd.vld(x[i, j * _VECTOR], dist="UNPK_B16"), "float32")
                                            x1 = T.simd.vcvt(
                                                T.simd.vld(x[i + 1, j * _VECTOR], dist="UNPK_B16"), "float32"
                                            )
                                            x2 = T.simd.vcvt(
                                                T.simd.vld(x[i + 2, j * _VECTOR], dist="UNPK_B16"), "float32"
                                            )
                                            x3 = T.simd.vcvt(
                                                T.simd.vld(x[i + 3, j * _VECTOR], dist="UNPK_B16"), "float32"
                                            )
                                            pair = T.simd.vadd(T.simd.vmul(x0, w0), T.simd.vmul(x1, w1))
                                            triple = T.simd.vadd(pair, T.simd.vmul(x2, w2))
                                            z = T.simd.vadd(triple, T.simd.vmul(x3, w3))
                                            denom = T.simd.vadd(one, T.simd.vexp(T.simd.vneg(z), precision="ftz_true"))
                                            silu = T.simd.vdiv(z, denom, precision="ftz_true")
                                            T.simd.vsts(
                                                y[i, j * _VECTOR],
                                                T.simd.vcvt(silu, "bfloat16", sat=False),
                                                dist="PK_B32",
                                                extent=_VECTOR,
                                            )
                            T.copy(y[:live, :], Out[col // WIDTH, row : row + live, col % WIDTH : col % WIDTH + cols])

                    elif length > 0:
                        # Graph capture can assign several nonempty requests to the null page.
                        with T.SimdVF():
                            zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16", sat=False)
                            for i in T.Serial(rows * cols // _VECTOR):
                                T.simd.vsts(
                                    y[i * _VECTOR // cols, i * _VECTOR % cols], zero, dist="PK_B32", extent=_VECTOR
                                )
                        for i in T.Serial(T.ceildiv(channels // cols, CORES)):
                            tile = core + i * CORES
                            if tile < channels // cols:
                                col = tile * cols
                                for block in T.Serial(T.ceildiv(length, rows)):
                                    row = start + block * rows
                                    live = T.min(rows, end - row)
                                    T.copy(
                                        y[:live, :],
                                        Out[col // WIDTH, row : row + live, col % WIDTH : col % WIDTH + cols],
                                    )

        return kda_strided_qkv_conv1d

    return _causal_conv1d


class _ConvKey(NamedTuple):
    width: int
    cores: int


class KdaCausalConv1d(AscendTileLangJitKernel[_ConvKey]):
    """One compilation per local QKV width and vector core count."""

    CompileKey = _ConvKey

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self._device_index = device.index
        self.cores = torch.npu.get_device_properties(device).vector_core_num

    def dispatch(self, *, width: int, cores: int) -> _ConvKey:
        return self.CompileKey(width=width, cores=cores)

    def get_warmup_keys(self, *, width: int) -> list[_ConvKey]:
        return self._trace_dispatch(self.dispatch)(width=width, cores=self.cores)

    def warmup_inputs(self, compile_key: _ConvKey) -> dict[str, _ConvKey]:
        return {"key": compile_key}

    def kernel(self):
        return _causal_conv1d_jit()

    @kernel_launcher
    def __call__(self, key: _ConvKey):
        return (), key

    def convolve(self, x, weight, state, flags, offsets, slots):
        tokens, channels = x.shape
        width = channels // _GROUPS
        count = slots.numel()
        if (
            width <= 0
            or tokens <= 0
            or count == 0
            or x.device != self.device
            or any(t.device != self.device for t in (weight, state, flags, offsets, slots))
            or x.dtype != torch.bfloat16
            or state.dtype != x.dtype
            or weight.dtype != x.dtype
            or channels != _GROUPS * width
            or width % _CHANNELS
            or x.stride(1) != 1
            or x.stride(0) < channels
            or weight.shape != (_TAPS, channels)
            or not weight.is_contiguous()
            or state.ndim != 3
            or state.shape[1] < _HISTORY
            or state.shape[2] != channels
            or state.stride()[1:] != (channels, 1)
            or state.stride(0) < state.shape[1] * channels
            or state.stride(0) % _BF16_ALIGNMENT
            or slots.dtype != torch.int32
            or flags.dtype != torch.bool
            or offsets.dtype != torch.int32
            or slots.shape != (count,)
            or flags.shape != (count,)
            or offsets.shape != (count + 1,)
            or not all(t.is_contiguous() for t in (flags, offsets, slots))
        ):
            return None
        key = self.dispatch(width=width, cores=self.cores)
        if not self.is_jit_cached(self.kernel(), key):
            return None
        output = x.new_empty((_GROUPS, tokens, width))
        self(key)(x, weight, state, flags, offsets, slots, output)
        return output


@cache
def _conv_for_device(device: torch.device) -> KdaCausalConv1d:
    return KdaCausalConv1d(device)


def register_kda_conv_warmup(device, width, kernel_size):
    """Specialize on channels per group, independent of the attention head layout."""
    if kernel_size != _TAPS or width <= 0 or width % _CHANNELS:
        return None
    conv = _conv_for_device(device)
    conv.register_warmup(width=width)
    return conv.convolve
