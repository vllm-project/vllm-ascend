# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for eager AscendC HyperConnection prefill dispatch and lazy NZ guards."""

import math
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend import utils as ascend_utils
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.ops.triton.qwen4_exp import hc, hc_prefill
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


class _FakeNPUTensor:
    """Minimal NPU tensor stub with controllable physical ACL format."""

    def __init__(self, shape: tuple[int, ...], fmt: int = 2, dtype: torch.dtype = torch.bfloat16):
        self.shape = shape
        self.fmt = fmt
        self.dtype = dtype
        self.ndim = len(shape)
        self.device = SimpleNamespace(type="npu")

    def storage_offset(self) -> int:
        return 0

    def is_contiguous(self) -> bool:
        return True

    def numel(self) -> int:
        return math.prod(self.shape)

    def new_empty(self, shape: tuple[int, ...]) -> "_FakeNPUTensor":
        return _FakeNPUTensor(shape, fmt=2, dtype=self.dtype)

    def detach(self) -> "_FakeNPUTensor":
        return self

    def contiguous(self) -> "_FakeNPUTensor":
        return self


class _DispatchSignal(Exception):
    pass


def _make_inputs(
    rows: int, hidden: int, rank: int, streams: int, res_fmt: int = 2, gamma_fmt: int = 2, gate_cols: int = 16
):
    width = streams * hidden
    return (
        _FakeNPUTensor((rows, width), fmt=res_fmt, dtype=torch.bfloat16),
        _FakeNPUTensor((rows, hidden), fmt=2, dtype=torch.bfloat16),
        _FakeNPUTensor((rows, streams), fmt=2, dtype=torch.bfloat16),
        _FakeNPUTensor((width,), fmt=gamma_fmt, dtype=torch.float32),
        _FakeNPUTensor((rank + gate_cols, width), fmt=2, dtype=torch.bfloat16),
        _FakeNPUTensor((width, rank), fmt=2, dtype=torch.bfloat16),
    )


def _run_dispatch(
    rows: int,
    hidden: int,
    rank: int,
    streams: int,
    res_fmt: int = 2,
    gamma_fmt: int = 2,
    *,
    recompute_norm: bool = False,
    has_ascendc: bool = True,
    gate_cols: int = 16,
) -> str:
    inputs = _make_inputs(rows, hidden, rank, streams, res_fmt=res_fmt, gamma_fmt=gamma_fmt, gate_cols=gate_cols)
    fake_torch_npu = SimpleNamespace(
        get_npu_format=lambda t: t.fmt, npu=SimpleNamespace(is_current_stream_capturing=lambda: False)
    )

    def _fake_ascendc(r, b, i, g, eps):
        if g.fmt != 2:
            raise _DispatchSignal("C++_REJECT_GAMMA_FMT")
        raise _DispatchSignal("ASCENDC")

    def _fake_triton(*args, **kwargs):
        raise _DispatchSignal(f"TRITON_{args[1]}")

    tuning = SimpleNamespace(mix_min_rows=2816, recompute_norm=recompute_norm)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {"torch_npu": fake_torch_npu}))
        if hasattr(ascend_utils, "torch_npu"):
            stack.enter_context(patch.object(ascend_utils, "torch_npu", fake_torch_npu))
        stack.enter_context(patch.object(hc, "HAS_TRITON", True))
        stack.enter_context(patch.object(hc, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)))
        stack.enter_context(patch.object(hc_prefill, "TUNING", tuning))
        stack.enter_context(patch.object(hc_prefill, "_has_ascendc_combine_norm", return_value=has_ascendc))
        stack.enter_context(patch.object(hc_prefill, "_launch_mix_kernel", side_effect=_fake_triton))
        stack.enter_context(
            patch.object(
                torch, "ops", SimpleNamespace(_C_ascend=SimpleNamespace(hc_prefill_combine_norm_bf16=_fake_ascendc))
            )
        )
        stack.enter_context(
            patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True)
        )
        try:
            res = hc.try_hc_combine_mix(*inputs, 1e-6, use_combine=bool(gate_cols))
            assert res is None
            return "FALLBACK_NONE"
        except _DispatchSignal as sig:
            return str(sig)


def test_non_pow2_format0_falls_back_cleanly():
    # Qwen3.8 non-pow2 (H=2560, rank=320, S=4): format-0 residual or gamma must return None
    # rather than entering legacy Triton or failing C++ ND check.
    assert _run_dispatch(3072, 2560, 320, 4, res_fmt=2, gamma_fmt=2) == "ASCENDC"
    assert _run_dispatch(3072, 2560, 320, 4, res_fmt=0, gamma_fmt=2) == "FALLBACK_NONE"
    assert _run_dispatch(3072, 2560, 320, 4, res_fmt=2, gamma_fmt=0) == "FALLBACK_NONE"
    assert _run_dispatch(3072, 2560, 320, 4, res_fmt=2, gamma_fmt=2, gate_cols=0) == "ASCENDC"


def test_pow2_qwen4_dispatch_and_triton_fallback():
    # Qwen4 pow2 (H=2048, rank=256, S=4): ND enters AscendC; format-0 residual retains legal Triton fallback.
    assert _run_dispatch(3072, 2048, 256, 4, res_fmt=2, gamma_fmt=2) == "ASCENDC"
    assert _run_dispatch(3072, 2048, 256, 4, res_fmt=0, gamma_fmt=2) == "TRITON_combine"
    assert _run_dispatch(3072, 2048, 256, 4, res_fmt=2, gamma_fmt=2, recompute_norm=True) == "TRITON_combine"
    assert _run_dispatch(2815, 2048, 256, 4, res_fmt=2, gamma_fmt=2) == "FALLBACK_NONE"
    assert _run_dispatch(2816, 2048, 256, 4, res_fmt=2, gamma_fmt=2) == "ASCENDC"
    assert _run_dispatch(2817, 2048, 256, 4, res_fmt=2, gamma_fmt=2) == "ASCENDC"


def test_non_pow2_streams_rejected():
    # Non-power-of-two streams (e.g. S=3) must not enter AscendC because activation kernel requires pow2 STREAMS.
    assert _run_dispatch(3072, 2560, 320, 3, res_fmt=2, gamma_fmt=2) == "FALLBACK_NONE"
    assert _run_dispatch(3072, 2048, 256, 3, res_fmt=2, gamma_fmt=2) == "TRITON_combine"


def test_lazy_prefill_nz_weights_guarded():
    casts: list[tuple[int, ...]] = []

    def _fake_cast(t, fmt):
        casts.append(t.shape)
        return _FakeNPUTensor(t.shape, fmt=fmt, dtype=t.dtype)

    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(is_current_stream_capturing=lambda: False),
        npu_format_cast=_fake_cast,
        get_npu_format=lambda t: t.fmt,
    )
    stub = SimpleNamespace(
        config=SimpleNamespace(hc_lowrank=256),
        hc_count=4,
        _merged_textgr_down=lambda: _FakeNPUTensor((272, 8192)),
        input_mix_weight_up=SimpleNamespace(weight=_FakeNPUTensor((8192, 256))),
        _textgr_nz_down=None,
        _textgr_nz_up=None,
        _prefill_nz_down=None,
        _prefill_nz_up=None,
    )
    fn = AscendTextGatedResidual._get_or_prepare_prefill_nz_weights

    # 1. A5-like recompute_norm=True -> ZERO format casts
    with (
        patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
        patch.object(hc, "HAS_TRITON", True),
        patch.object(hc, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)),
        patch.object(hc_prefill, "TUNING", SimpleNamespace(mix_min_rows=2816, recompute_norm=True)),
        patch.object(hc_prefill, "_has_ascendc_combine_norm", return_value=True),
    ):
        assert fn(stub, 3072) == (None, None)
        assert casts == []

    # 2. Extension absent -> ZERO format casts
    with (
        patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
        patch.object(hc, "HAS_TRITON", True),
        patch.object(hc, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)),
        patch.object(hc_prefill, "TUNING", SimpleNamespace(mix_min_rows=2816, recompute_norm=False)),
        patch.object(hc_prefill, "_has_ascendc_combine_norm", return_value=False),
    ):
        assert fn(stub, 3072) == (None, None)
        assert casts == []

    # 3. VLLM_BATCH_INVARIANT=True -> ZERO format casts
    with (
        patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
        patch.object(hc, "HAS_TRITON", True),
        patch.object(hc, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=True)),
        patch.object(hc_prefill, "TUNING", SimpleNamespace(mix_min_rows=2816, recompute_norm=False)),
        patch.object(hc_prefill, "_has_ascendc_combine_norm", return_value=True),
    ):
        assert fn(stub, 3072) == (None, None)
        assert casts == []

    # 4. Eligible A3 eager path -> casts down weight once and caches
    with (
        patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
        patch.object(hc, "HAS_TRITON", True),
        patch.object(hc, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)),
        patch.object(hc_prefill, "TUNING", SimpleNamespace(mix_min_rows=2816, recompute_norm=False)),
        patch.object(hc_prefill, "_has_ascendc_combine_norm", return_value=True),
    ):
        nz_down, nz_up = fn(stub, 3072)
        assert nz_down is not None and nz_down.fmt == ACL_FORMAT_FRACTAL_NZ
        assert nz_up is None
        assert casts == [(272, 8192)]
