# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops.triton.qwen4_exp import hc


class _KernelRecorder:
    def __init__(self) -> None:
        self.launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []
        self._grid: tuple[int, ...] = ()

    def __getitem__(self, grid: tuple[int, ...]) -> "_KernelRecorder":
        self._grid = grid
        return self

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.launches.append((self._grid, args, kwargs))


@pytest.mark.parametrize(
    ("rows", "row_block_supported", "min_rows", "expected_kernel"),
    (
        (2047, True, 2048, "legacy"),
        (2048, True, 2048, "row_block"),
        (1024, True, 1024, "row_block"),
        (1024, False, 1024, "legacy"),
    ),
)
def test_hc_gate_mix_row_block_dispatch_is_scoped_by_capability(
    rows: int,
    row_block_supported: bool,
    min_rows: int,
    expected_kernel: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = _KernelRecorder()
    row_block = _KernelRecorder()
    requested_capabilities: list[HardwareCapability] = []

    def supports(capability: HardwareCapability) -> bool:
        requested_capabilities.append(capability)
        return row_block_supported

    profile = SimpleNamespace(
        supports=supports,
        qwen4exp_hc_gate_mix_row_block_min_rows=min_rows,
    )
    monkeypatch.setattr(hc, "_hc_gate_mix_kernel", legacy)
    monkeypatch.setattr(hc, "_hc_gate_mix_row_block_kernel", row_block)
    monkeypatch.setattr(hc, "get_current_hardware_profile", lambda: profile)

    x = torch.empty((rows, 40), dtype=torch.bfloat16)
    gate = torch.empty_like(x)
    output = hc._hc_gate_mix(x, gate, 4)

    assert output.shape == (rows, 10)
    if rows < min_rows:
        assert requested_capabilities == []
    else:
        assert requested_capabilities == [HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK]

    expected_recorder, other_recorder = (row_block, legacy) if expected_kernel == "row_block" else (legacy, row_block)
    assert len(expected_recorder.launches) == 1
    assert other_recorder.launches == []
    grid, _, kwargs = expected_recorder.launches[0]
    if expected_kernel == "row_block":
        assert grid == ((rows + hc._HC_GATE_MIX_ROWS_PER_BLOCK - 1) // hc._HC_GATE_MIX_ROWS_PER_BLOCK, 1)
        assert kwargs["WIDE_OFFSETS"] is False
    else:
        assert grid == (rows, 1)


@pytest.mark.parametrize(
    ("rows", "stride", "expected"),
    (
        (209_715, 10_240, False),
        (209_716, 10_240, True),
    ),
)
def test_hc_gate_mix_int32_offset_boundary(rows: int, stride: int, expected: bool) -> None:
    assert hc._row_major_offset_exceeds_int32(rows, 10_240, stride) is expected


@pytest.mark.parametrize(
    ("stride_x_row", "stride_gate_row", "stride_output_row", "expected"),
    (
        (10_240, 10_240, 2_560, False),
        (hc._INT32_MAX, 10_240, 2_560, True),
        (10_240, hc._INT32_MAX, 2_560, True),
        (10_240, 10_240, hc._INT32_MAX, True),
    ),
)
def test_hc_gate_mix_detects_wide_offsets_for_all_tensors(
    stride_x_row: int,
    stride_gate_row: int,
    stride_output_row: int,
    expected: bool,
) -> None:
    assert (
        hc._hc_gate_mix_needs_wide_offsets(
            2,
            10_240,
            2_560,
            stride_x_row,
            stride_gate_row,
            stride_output_row,
        )
        is expected
    )


def test_hc_gate_mix_passes_wide_offset_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    row_block = _KernelRecorder()
    profile = SimpleNamespace(
        supports=lambda _: True,
        qwen4exp_hc_gate_mix_row_block_min_rows=2048,
    )
    monkeypatch.setattr(hc, "_hc_gate_mix_row_block_kernel", row_block)
    monkeypatch.setattr(hc, "_hc_gate_mix_needs_wide_offsets", lambda *_: True)
    monkeypatch.setattr(hc, "get_current_hardware_profile", lambda: profile)

    x = torch.empty((2048, 40), dtype=torch.bfloat16)
    hc._hc_gate_mix(x, torch.empty_like(x), 4)

    _, _, kwargs = row_block.launches[0]
    assert kwargs["WIDE_OFFSETS"] is True


@pytest.mark.parametrize(
    ("rows", "weight_shared", "expected_streams_per_program"),
    (
        (511, False, 1),
        (512, False, 4),
        (4096, True, 1),
    ),
)
def test_hc_combine_norm_streams_per_program_dispatch(
    rows: int,
    weight_shared: bool,
    expected_streams_per_program: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_norm_kernel", kernel)

    residual = torch.empty((rows, 40), dtype=torch.bfloat16)
    block_output = torch.empty((rows, 10), dtype=torch.bfloat16)
    injection = torch.empty((rows, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty(10 if weight_shared else 40, dtype=torch.bfloat16)
    combined, normalized = hc._hc_combine_norm(residual, block_output, injection, norm_weight, 1e-6, 4)

    assert combined.shape == residual.shape
    assert normalized.shape == residual.shape
    assert len(kernel.launches) == 1
    grid, args, kwargs = kernel.launches[0]
    expected_stream_groups = 4 // expected_streams_per_program
    assert grid == (rows * expected_stream_groups,)
    assert args[2] is injection
    assert kwargs["HAS_INJECTION"] is True
    assert kwargs["WEIGHT_SHARED"] is weight_shared
    assert kwargs["STREAMS_PER_PROGRAM"] == expected_streams_per_program
    assert kwargs["WIDE_OFFSETS"] is False


@pytest.mark.parametrize("wide_tensor", ("residual", "block", "injection", "combined", "normalized"))
def test_hc_combine_norm_detects_wide_offsets_for_all_tensors(wide_tensor: str) -> None:
    strides = {
        "residual": 40,
        "block": 10,
        "injection": 4,
        "combined": 40,
        "normalized": 40,
    }
    strides[wide_tensor] = hc._INT32_MAX

    assert hc._hc_combine_norm_needs_wide_offsets(
        2,
        40,
        10,
        4,
        strides["residual"],
        strides["block"],
        strides["injection"],
        strides["combined"],
        strides["normalized"],
        True,
    )


def test_hc_combine_norm_passes_wide_offset_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_norm_kernel", kernel)
    monkeypatch.setattr(hc, "_hc_combine_norm_needs_wide_offsets", lambda *_: True)

    residual = torch.empty((512, 40), dtype=torch.bfloat16)
    block_output = torch.empty((512, 10), dtype=torch.bfloat16)
    injection = torch.empty((512, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty(40, dtype=torch.bfloat16)
    hc._hc_combine_norm(residual, block_output, injection, norm_weight, 1e-6, 4)

    _, _, kwargs = kernel.launches[0]
    assert kwargs["STREAMS_PER_PROGRAM"] == 4
    assert kwargs["WIDE_OFFSETS"] is True


def test_segmented_final_norm_passes_wide_offset_flag(monkeypatch):
    kernel = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_final_norm_segmented_kernel", kernel)
    monkeypatch.setattr(hc, "_hc_combine_norm_needs_wide_offsets", lambda *_: True)
    residual = torch.empty((2, 40), dtype=torch.bfloat16)
    block = torch.empty((2, 10), dtype=torch.bfloat16)
    injection = torch.empty((2, 4), dtype=torch.bfloat16)
    hc._hc_combine_final_norm_segmented(residual, block, injection, torch.ones(40), 1e-6, 4)
    assert len(kernel.launches) == 1
    assert kernel.launches[0][2]["WIDE_OFFSETS"] is True


@pytest.mark.parametrize(
    "rows,block_rows,enabled,strided,expect_pair",
    [
        (15, 15, True, False, False),
        (16, 15, True, False, False),
        (16, 16, True, False, True),
        (17, 17, True, False, True),
        (16, 16, True, True, True),
        (16, 16, False, False, False),
    ],
)
def test_final_combine_dispatch(monkeypatch, rows, block_rows, enabled, strided, expect_pair):
    masked, pair = _KernelRecorder(), _KernelRecorder()
    monkeypatch.setattr(hc, "_textgr_decomposed_nz_supported", lambda: enabled)
    monkeypatch.setattr(hc, "_hc_combine_final_kernel", masked)
    monkeypatch.setattr(hc, "_hc_combine_final_rowpair_kernel", pair)
    residual = torch.empty(rows, 10256 if strided else 10240, dtype=torch.bfloat16)[:, :10240]
    block = torch.empty(block_rows, 2560, dtype=residual.dtype)
    injection = torch.empty(rows, 4, dtype=residual.dtype)
    assert hc._hc_combine_final(residual, block, injection, 4).shape == residual.shape
    assert len(pair.launches) == int(expect_pair)
    assert len(masked.launches) == int(not expect_pair)


@pytest.mark.parametrize(
    "rows,hidden,channels,case,expected",
    [
        (1024, 2048, 4, "default", "pair"),
        (2046, 2048, 4, "default", "pair"),
        (2047, 2048, 4, "default", "pair"),
        (2048, 2048, 4, "default", "dense"),
        (2049, 2048, 4, "default", "dense"),
        (2050, 2048, 4, "no_injection", "dense"),
        (4094, 2048, 4, "default", "dense"),
        (4096, 2048, 4, "default", "dense"),
        (4097, 2048, 4, "default", "dense"),
        (4098, 2048, 4, "no_injection", "dense"),
        (7555, 2048, 4, "default", "dense"),
        (8192, 2048, 4, "default", "dense"),
        (4096, 2048, 4, "short_block", "masked"),
        (4096, 2048, 4, "other_device", "pair"),
        (4096, 2048, 4, "strided", "pair"),
        (4096, 2048, 4, "fp16", "pair"),
        (4096, 2048, 4, "fp32_weights", "pair"),
        (4096, 2048, 4, "fp16_block", "pair"),
        (4096, 1024, 4, "default", "pair"),
        (4096, 2048, 2, "default", "pair"),
    ],
)
def test_final_combine_dense_dispatch(monkeypatch, rows, hidden, channels, case, expected):
    def supports(capability):
        assert capability == HardwareCapability.QWEN4EXP_HC_COMBINE_DENSE
        return case != "other_device"

    monkeypatch.setattr(hc, "get_current_hardware_profile", lambda: SimpleNamespace(supports=supports))
    monkeypatch.setattr(hc, "_textgr_decomposed_nz_supported", lambda: True)
    kernels = {key: _KernelRecorder() for key in ("masked", "pair")}
    monkeypatch.setattr(hc, "_hc_combine_final_kernel", kernels["masked"])
    monkeypatch.setattr(hc, "_hc_combine_final_rowpair_kernel", kernels["pair"])
    width = channels * hidden
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    residual = torch.empty(rows, width + int(case == "strided"), dtype=dtype, device="meta")[:, :width]
    block = torch.empty(
        rows - int(case == "short_block"), hidden, dtype=torch.float16 if case == "fp16_block" else dtype, device="meta"
    )
    injection = None
    if case != "no_injection":
        injection = torch.empty(rows, channels, dtype=torch.float32 if case == "fp32_weights" else dtype, device="meta")
    output = hc._hc_combine_final(residual, block, injection, channels)
    assert output.shape == residual.shape and output.dtype == dtype
    assert sum(len(k.launches) for k in kernels.values()) == 1
    ((grid, args, kwargs),) = kernels["masked" if expected == "masked" else "pair"].launches
    if expected != "masked":
        assert kwargs["DENSE_TILE"] is (expected == "dense")
    if expected == "dense":
        assert grid == ((rows + 1) // 2,)
        assert args[2] is (residual if injection is None else injection)
        assert kwargs["HAS_INJECTION"] == (injection is not None)
        assert kwargs["enable_fp_fusion"] is False


def test_empty_final_combine_skips_launch(monkeypatch):
    kernel = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_final_kernel", kernel)
    monkeypatch.setattr(hc, "_hc_combine_final_rowpair_kernel", kernel)
    residual = torch.empty(0, 32)
    assert hc._hc_combine_final(residual, torch.empty(0, 8), None, 4).shape == residual.shape
    assert not kernel.launches


@pytest.mark.parametrize("wrapper", [hc._hc_combine_final_norm, hc._hc_combine_final_norm_segmented])
@pytest.mark.parametrize("rows,block_rows", [(0, 0), (4, 4), (4, 2)])
def test_final_norm_validates_block_rows_before_launch(monkeypatch, wrapper, rows, block_rows):
    kernel = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_norm_kernel", kernel)
    monkeypatch.setattr(hc, "_hc_combine_final_norm_segmented_kernel", kernel)
    residual = torch.empty(rows, 32)
    block = torch.empty(block_rows, 8)
    if block_rows < rows:
        with pytest.raises(ValueError, match="one block-output row per residual row"):
            wrapper(residual, block, None, torch.ones(8), 1e-6, 4)
        assert not kernel.launches
        return
    combined, normalized = wrapper(residual, block, None, torch.ones(8), 1e-6, 4)
    assert combined.shape == normalized.shape == residual.shape
    assert len(kernel.launches) == int(rows > 0)
