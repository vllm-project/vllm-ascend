# SPDX-License-Identifier: Apache-2.0
# Kernel source: vllm_ascend/ops/triton/metrics/num_nans.py
# Coverage: _num_nans_kernel
"""
Extended precision test for the Ascend-specific _num_nans_kernel.

Companion to test_num_nans_kernel.py (same kernel, same import path, same
production-aligned architecture). The base file sweeps num_reqs x vocab_size
x frac_nan for FLOAT32 inputs with NaNs injected as a contiguous per-row
prefix. This file adds the dimensions that sweep does not cover:

1. dtype dimension (fp32 / bf16 / fp16): the kernel upcasts every loaded
   block via ``.to(tl.float32)`` before ``libdevice.isnan``. Production
   logits are frequently bf16/fp16, so NaN bit patterns must survive the
   low-precision -> fp32 conversion (no NaN flushing, no misclassification,
   no Inf created by overflow rounding being misread as NaN).
2. Scattered NaN layout: NaNs are placed at pseudo-random positions per row
   (a different position set per row) instead of a contiguous prefix, so a
   positional bias in the kernel or in the masked tail load cannot mask a
   misclassification.
3. Special-value interference: +Inf / -Inf / +0.0 / -0.0 / max-finite /
   min-normal / subnormal values tiled across the row must NOT be counted,
   guarding against a CANN ``isnan`` that degenerates into an infinity or
   exponent-class check.

Kernel signature:
    _num_nans_kernel(
        logits_ptr,               # logits [num_rows, vocab_size]
        logits_stride,            # stride(0) of logits
        cu_num_logits_ptr,        # int32 prefix sums of rows per request [num_reqs + 1]
        num_nans_ptr,             # int32 output [num_reqs]
        vocab_size,               # vocab size
        BLOCK_SIZE: tl.constexpr, # block size for iteration
    )

All assertions remain bitwise (rtol=0, atol=0): the kernel returns exact
integer counts with no floating-point accumulation error.
"""

import math
import os

import pytest
import torch
import vllm

# Importing ``vllm_ascend.ops`` may run ``vllm_version_is`` at import time.
# When ``vllm`` is resolved as a PEP 420 namespace package (no top-level
# ``__init__.py``), ``vllm.__version__`` is unavailable and that call raises
# AttributeError. Setting VLLM_VERSION makes ``vllm_version_is`` use it instead
# of ``vllm.__version__``. This must happen before the first ``vllm_ascend``
# import below, and it must not override an explicitly exported value.
if not hasattr(vllm, "__version__"):
    os.environ.setdefault("VLLM_VERSION", "0.36.0")

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.metrics.num_nans import _num_nans_kernel  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

BLOCK_SIZE = 8192
SEED = 42
# (num_reqs, vocab_size, layout, frac_nan) fixed coverage scenes.
SHAPE_CASES = [
    (1, 128, "prefix", 0.0),
    (1, 128, "prefix", 1.0),
    (2, 5000, "scatter", 0.1),
    (4, 8192, "prefix", 0.5),
    (8, 10000, "scatter", 0.5),
    (8, 10000, "prefix", 1.0),
    (2, 16384, "prefix", 0.5),
]
DTYPES = [torch.float32, torch.bfloat16, torch.float16]
LAYOUT_PREFIX = "prefix"
LAYOUT_SCATTER = "scatter"


def _num_nans_ref(logits: torch.Tensor) -> torch.Tensor:
    """CPU reference: count NaNs row-wise."""
    return torch.isnan(logits).sum(dim=-1).to(torch.int32)


def _inject_nans(logits: torch.Tensor, num_nan: int, layout: str, gen: torch.Generator) -> None:
    """Inject ``num_nan`` NaNs into every row of a CPU tensor, in place.

    ``prefix`` writes a contiguous block at the head of each row;
    ``scatter`` draws a different pseudo-random position set per row.
    """
    if num_nan <= 0:
        return
    vocab_size = logits.shape[-1]
    if layout == LAYOUT_PREFIX:
        logits[:, :num_nan] = float("nan")
    else:
        for row in range(logits.shape[0]):
            idx = torch.randperm(vocab_size, generator=gen)[:num_nan]
            logits[row, idx] = float("nan")


def _run_kernel(logits: torch.Tensor, cu_num_logits: torch.Tensor | None = None) -> torch.Tensor:
    """Launch _num_nans_kernel on the NPU tensor and return the CPU counts."""
    num_reqs, vocab_size = logits.shape
    if cu_num_logits is None:
        cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32, device=logits.device)
    num_nans = torch.empty(cu_num_logits.shape[0] - 1, dtype=torch.int32, device=logits.device)
    _num_nans_kernel[(num_nans.shape[0],)](
        logits,
        logits.stride(0),
        cu_num_logits,
        num_nans,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    torch.npu.synchronize()
    return num_nans.cpu()


class TestNumNansKernelPrecision:
    @pytest.fixture(autouse=True)
    def setup(self):
        init_device_properties_triton()
        torch.manual_seed(SEED)
        self.device = "npu"
        # Dedicated generator: scatter positions are deterministic and, being
        # independent of the randn draws, identical across dtype variants of
        # the same shape, isolating the dtype effect.
        self.gen = torch.Generator().manual_seed(SEED)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    @pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16", "fp16"])
    @pytest.mark.parametrize("num_reqs,vocab_size,layout,frac_nan", SHAPE_CASES)
    def test_num_nans_dtype_and_layout(self, num_reqs, vocab_size, layout, dtype, frac_nan):
        """Compare kernel NaN count with the CPU reference per dtype/layout.

        Data is built in fp32 on CPU, NaNs are injected, then the tensor is
        converted to the target dtype and moved to NPU. The reference is
        computed on the post-conversion tensor, i.e. exactly the values the
        kernel sees, so any NaN loss/creation in the dtype cast would be
        caught instead of silently cancelling out.
        """
        logits = torch.randn(num_reqs, vocab_size, dtype=torch.float32)
        num_nan = int(vocab_size * frac_nan)
        _inject_nans(logits, num_nan, layout, self.gen)
        logits_npu = logits.to(dtype=dtype, device=self.device)

        num_nans = _run_kernel(logits_npu)

        expected = _num_nans_ref(logits_npu.cpu())
        torch.testing.assert_close(num_nans, expected, rtol=0, atol=0)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    @pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16", "fp16"])
    def test_num_nans_special_values_not_counted(self, dtype):
        """Inf / -0.0 / subnormal / max-finite must not be counted as NaN.

        Row 0 tiles only non-NaN special values (expect 0). Row 1 has a
        scattered set of NaNs overwritten on top of the same specials
        (expect exactly that count), proving NaN detection still works when
        the row is dense with other special bit patterns.
        """
        num_reqs, vocab_size = 2, 1024
        num_injected = 37
        finfo = torch.finfo(dtype)
        specials = torch.tensor(
            [
                float("inf"),
                float("-inf"),
                0.0,
                -0.0,
                finfo.max,
                -finfo.max,
                finfo.tiny,
                finfo.tiny / 2,  # subnormal
            ],
            dtype=dtype,
        )
        row = specials.repeat(math.ceil(vocab_size / specials.numel()))[:vocab_size]
        logits = row.unsqueeze(0).repeat(num_reqs, 1)

        idx = torch.randperm(vocab_size, generator=self.gen)[:num_injected]
        logits[1, idx] = float("nan")

        # Sanity: the tiled specials themselves must contain no NaN.
        expected = _num_nans_ref(logits)
        assert expected.tolist() == [0, num_injected]

        logits_npu = logits.to(device=self.device)
        num_nans = _run_kernel(logits_npu)
        torch.testing.assert_close(num_nans, expected, rtol=0, atol=0)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    @pytest.mark.parametrize(
        "cu_num_logits",
        [
            [0, 2, 5, 5, 6],  # multi-row request followed by an empty request
            [0, 0, 3, 3, 5, 5],  # leading, interior, and trailing empty requests
            [0, 1, 1, 1, 4],  # consecutive empty requests
        ],
        ids=["multi_row_and_empty", "empty_requests", "consecutive_empty"],
    )
    def test_num_nans_per_request_rows(self, cu_num_logits):
        """Per-request row ranges aggregate NaN counts, including empty requests."""
        num_rows, vocab_size = cu_num_logits[-1], 512
        logits = torch.randn(num_rows, vocab_size, dtype=torch.float32)
        for row in range(num_rows):
            num_nan = (row * 17 + 3) % (vocab_size // 4)
            logits[row, torch.randperm(vocab_size, generator=self.gen)[:num_nan]] = float("nan")

        expected = torch.tensor(
            [
                int(_num_nans_ref(logits[cu_num_logits[i] : cu_num_logits[i + 1]]).sum())
                for i in range(len(cu_num_logits) - 1)
            ],
            dtype=torch.int32,
        )
        logits_npu = logits.to(device=self.device)
        cu_num_logits_npu = torch.tensor(cu_num_logits, dtype=torch.int32, device=self.device)
        num_nans = _run_kernel(logits_npu, cu_num_logits_npu)
        torch.testing.assert_close(num_nans, expected, rtol=0, atol=0)
