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


def test_hc_combine_final_dispatches_4x_1d_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_4x = _KernelRecorder()
    fused_1d = _KernelRecorder()
    legacy = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_final_fused_4x_kernel", fast_4x)
    monkeypatch.setattr(hc, "_hc_combine_final_fused_1d_kernel", fused_1d)
    monkeypatch.setattr(hc, "_hc_combine_final_kernel", legacy)
    monkeypatch.setattr(hc, "_get_num_vector_cores", lambda: 48)
    monkeypatch.setattr(hc, "_textgr_decomposed_nz_supported", lambda: False)

    # 1) Fast 4x-DMA persistent path: hc_count=4, D=2048, bf16, contiguous
    res_4x = torch.empty((128, 8192), dtype=torch.bfloat16)
    blk_4x = torch.empty((128, 2048), dtype=torch.bfloat16)
    inj_4x = torch.empty((128, 4), dtype=torch.bfloat16)
    out_4x = hc._hc_combine_final(res_4x, blk_4x, inj_4x, 4)
    assert out_4x.shape == res_4x.shape
    assert len(fast_4x.launches) == 1
    assert fast_4x.launches[0][0] == (48,)
    assert fused_1d.launches == []
    assert legacy.launches == []

    # 2) Small M (< num_vector_cores) clamps persistent grid to M
    out_small = hc._hc_combine_final(res_4x[:8], blk_4x[:8], inj_4x[:8], 4)
    assert out_small.shape == (8, 8192)
    assert fast_4x.launches[1][0] == (8,)

    # 3) General 1D stream-fused path: hc_count<=8, group_dim<=4096 (non-4x2048)
    res_1d = torch.empty((4, 256), dtype=torch.bfloat16)
    blk_1d = torch.empty((4, 64), dtype=torch.bfloat16)
    inj_1d = torch.empty((4, 4), dtype=torch.bfloat16)
    hc._hc_combine_final(res_1d, blk_1d, inj_1d, 4)
    assert len(fused_1d.launches) == 1
    assert legacy.launches == []

    # 4) Legacy fallback when group_dim > 4096
    res_lg = torch.empty((2, 16384), dtype=torch.bfloat16)
    blk_lg = torch.empty((2, 8192), dtype=torch.bfloat16)
    inj_lg = torch.empty((2, 2), dtype=torch.bfloat16)
    hc._hc_combine_final(res_lg, blk_lg, inj_lg, 2)
    assert len(legacy.launches) == 1

    # 5) Empty rows is a no-op
    out_empty = hc._hc_combine_final(res_4x[:0], blk_4x[:0], inj_4x[:0], 4)
    assert out_empty.shape == (0, 8192)
    assert len(fast_4x.launches) == 2


def test_hc_combine_final_shared_1d_cpu_fallback_matches_reference() -> None:
    torch.manual_seed(0)
    res = torch.randn((4, 32), dtype=torch.bfloat16)
    routed = torch.randn((4, 8), dtype=torch.bfloat16)
    shared = torch.randn((4, 8), dtype=torch.bfloat16)
    gate_sig = torch.sigmoid(torch.randn((4, 1), dtype=torch.bfloat16))
    inj = torch.randn((4, 4), dtype=torch.bfloat16)

    got = hc.combine_final_shared_1d(res, routed, shared, gate_sig, inj, 4)
    expected = hc.combine_final(res, routed + gate_sig * shared, inj, 4)
    torch.testing.assert_close(got, expected)


def test_ascend_text_gated_residual_handles_deferred_shared_output(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
    from vllm_ascend.ops.fused_moe.fused_moe import DeferredSharedMoEOutput

    gr = object.__new__(AscendTextGatedResidual)
    gr._textgr_enabled = True
    gr.hc_count = 4

    calls = []

    def _fake_combine(h, r, s, g, inj, hc_c):
        calls.append((h.shape, r.shape, s.shape, g.shape, hc_c))
        return h

    monkeypatch.setattr("vllm_ascend.models.qwen4_exp.hc_fused.combine_final_shared_1d", _fake_combine)
    h = torch.zeros((4, 8192), dtype=torch.bfloat16)
    deferred = DeferredSharedMoEOutput(
        routed_output=torch.ones((4, 2048), dtype=torch.bfloat16),
        shared_output=torch.ones((4, 2048), dtype=torch.bfloat16),
        gate_sigmoid=torch.ones((4, 1), dtype=torch.bfloat16),
    )
    inj = torch.ones((4, 4), dtype=torch.bfloat16)
    out = gr.combine(h, deferred, inj)
    assert out is h
    assert calls == [((4, 8192), (4, 2048), (4, 2048), (4, 1), 4)]
