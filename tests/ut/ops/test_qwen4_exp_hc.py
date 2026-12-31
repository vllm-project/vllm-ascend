# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops.triton.qwen4_exp import hc, hc_decode, hc_prefill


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


@pytest.fixture
def prefill(monkeypatch):
    monkeypatch.setattr(hc, "HAS_TRITON", True)
    monkeypatch.setattr(hc.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(hc_prefill, "TUNING", hc_prefill._tuning_for(AscendDeviceType.A3))
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda _: False)
    launch = Mock()
    monkeypatch.setattr(hc_prefill, "_launch_mix", launch)
    return launch


def _mix_inputs(rows, *, hidden=2048, rank=256):
    # Metadata only, including the residual view on a nonzero SP rank.
    def tensor(*shape, dtype=torch.bfloat16):
        return SimpleNamespace(
            shape=shape,
            ndim=len(shape),
            dtype=dtype,
            device=SimpleNamespace(type="npu"),
            stride=lambda dim: 1,
            is_contiguous=lambda: True,
            storage_offset=lambda: 0,
        )

    width = 4 * hidden
    return (
        tensor(rows, width),
        tensor(rows, hidden),
        tensor(rows, 4),
        tensor(width, dtype=torch.float32),
        tensor(rank + 16, width),
        tensor(width, rank),
    )


@pytest.mark.parametrize(
    "device,minimum,recompute", [(AscendDeviceType.A3, 2816, False), (AscendDeviceType.A5, 3072, True)]
)
def test_hc_prefill_supported(monkeypatch, prefill, device, minimum, recompute):
    tuning = hc_prefill._tuning_for(device)
    monkeypatch.setattr(hc_prefill, "TUNING", tuning)
    assert tuning is not None and tuning.recompute_norm is recompute
    # Missing device information must not change the legacy large-batch route.
    monkeypatch.setattr(hc_decode, "_cube_count", lambda _: 0)
    assert hc.try_hc_combine_mix(*_mix_inputs(minimum - 1)) is None
    assert hc.try_hc_combine_mix(*_mix_inputs(minimum)) is prefill.return_value
    # Padded activation offsets must fit even if the rank exceeds the input width.
    assert hc.try_hc_combine_mix(*_mix_inputs((1 << 31) // 512 + 1, hidden=64, rank=512)) is None


def test_hc_mid_prefill(monkeypatch, prefill):
    monkeypatch.setattr(hc_decode, "_cube_count", lambda _: 28)
    assert hc.try_hc_combine_mix(*_mix_inputs(512)) is None  # A3
    monkeypatch.setattr(hc_prefill, "TUNING", hc_prefill._tuning_for(AscendDeviceType.A5))
    assert hc.try_hc_combine_mix(*_mix_inputs(255)) is None
    assert hc.try_hc_combine_mix(*_mix_inputs(256)) is prefill.return_value
    inputs = _mix_inputs(257)
    assert hc.try_hc_combine_mix(*inputs) is prefill.return_value
    inputs[1].shape = (256, 2048)
    assert hc.try_hc_combine_mix(*inputs) is None  # partial block
    assert hc.try_hc_combine_mix(*_mix_inputs(512, hidden=1024)) is None
    # With more Cubes than four complete M tiles can fill, wait for the fifth.
    monkeypatch.setattr(hc_decode, "_cube_count", lambda _: 72)
    assert hc.try_hc_combine_mix(*_mix_inputs(319)) is None
    assert hc.try_hc_combine_mix(*_mix_inputs(320)) is prefill.return_value


@pytest.mark.parametrize("device,invariant", [(AscendDeviceType.A2, False), (AscendDeviceType.A5, True)])
def test_hc_prefill_fallback(monkeypatch, prefill, device, invariant):
    monkeypatch.setattr(hc_prefill, "TUNING", hc_prefill._tuning_for(device))
    monkeypatch.setattr(hc.envs, "VLLM_BATCH_INVARIANT", invariant)
    monkeypatch.setattr(hc, "_textgr_decomposed_nz_supported", lambda: True)
    pair = Mock()
    monkeypatch.setattr(hc, "_hc_combine_final_rowpair", pair)
    inputs = _mix_inputs(4096)
    assert hc.try_hc_combine_mix(*inputs) is None
    assert hc._hc_combine_final(*inputs[:3], 4) is pair.return_value
    prefill.assert_not_called()


def test_hc_mix_prefill_layout(monkeypatch, prefill):
    inputs = _mix_inputs(4096)
    x, block, injection, gamma, down, up = inputs
    x.storage_offset = lambda: x.shape[1]
    assert hc.try_hc_combine_mix(*inputs) is prefill.return_value
    x.storage_offset = lambda: x.shape[1] + 1
    assert hc.try_hc_combine_mix(*inputs) is None
    x.storage_offset = lambda: 0
    cast = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda t: t is block)
    hc.try_hc_combine_mix(*inputs)
    prefill.assert_called_with(x, cast.return_value, injection, gamma, down, up, 1e-6)
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda t: t is down)
    assert hc.try_hc_combine_mix(*inputs) is None
    cast.assert_called_once_with(block, hc.ACL_FORMAT_FRACTAL_ND)


def test_hc_mix_trace(monkeypatch, prefill):
    # Short batches can share a graph with prefill. Only inspect static metadata here.
    inputs = _mix_inputs(512)
    op = Mock()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(hc, "is_internal_npu_format", Mock(side_effect=AssertionError("physical query in trace")))
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_ascend_hc_combine_mix", op, raising=False)
    assert hc.try_hc_combine_mix(*inputs) is op.return_value
    wide = _mix_inputs(512, hidden=2560, rank=320)
    monkeypatch.setattr(hc_decode, "_SINGLE_TILE_UP", False)
    assert hc.try_hc_combine_mix(*wide) is op.return_value
    monkeypatch.setattr(hc_decode, "_SINGLE_TILE_UP", True)
    assert hc.try_hc_combine_mix(*wide) is None
    inputs[4].shape = (260, 8192)  # Unpadded gate rows.
    assert hc.try_hc_combine_mix(*inputs) is op.return_value
    inputs[4].shape = (257, 8192)  # Missing three live gate rows.
    assert hc.try_hc_combine_mix(*inputs) is None
    assert hc.try_hc_combine_mix(*_mix_inputs(512, hidden=2049)) is None
    assert op.call_count == 3


def test_hc_combine_mix_dynamic_dispatch(monkeypatch, prefill):
    """Use the production row guards and fake shapes with CPU stand-ins for device kernels."""
    assert hc_prefill.TUNING is not None
    minimum = hc_prefill.TUNING.mix_min_rows
    streams, hidden, rank = 4, 32, 16
    width = streams * hidden
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(hc, "_hc_combine_final", lambda x, *_: x.clone())

    def launch(x, block, injection, gamma, down, up, eps):
        cols = streams if down.shape[0] > rank else 0
        return x.clone(), block.clone(), injection[:, :cols].clone()

    def textgr(x, *args, w_gate, **kwargs):
        mixed = x[..., :hidden].clone()
        return (mixed,) if w_gate is None else (mixed, x[..., :streams].clone())

    prefill.side_effect = launch
    fallback = Mock(side_effect=textgr)
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "text_gated_residual", fallback, raising=False)
    op = torch.library.custom_op(
        "hc_compile_test::combine_mix", hc._hc_combine_mix, mutates_args=(), device_types="cpu"
    )
    op.register_fake(hc._hc_combine_mix_fake)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def run(*inputs):
        result = op(*inputs, 1e-6)
        return result, tuple(t.shape for t in result)

    gamma = torch.empty(width, dtype=torch.float32)
    down = torch.empty(rank + 16, width, dtype=torch.bfloat16)
    up = down.new_empty((width, rank))
    cases = [(minimum - 1, minimum - 1, False), (minimum + 1, minimum + 1, True), (minimum + 1, minimum, False)]
    for final in (False, True):
        for rows, live, expect_prefill in cases:
            prefill.reset_mock()
            fallback.reset_mock()
            residual = down.new_empty((rows, width))
            block = down.new_empty((live, hidden))
            injection = down.new_empty((rows, streams))
            outputs, shapes = run(residual, block, injection, gamma, down[:rank] if final else down, up)
            assert prefill.called is expect_prefill
            assert fallback.called is not expect_prefill
            expected = (residual.shape, (rows, hidden), (rows, 0 if final else streams))
            assert shapes == tuple(t.shape for t in outputs) == expected


def test_hc_prefill_launcher_reuse(monkeypatch):
    # Model one projection signature, including a runtime row count and a constexpr tile.
    target = object()
    kernel = MagicMock(arg_names=["x", "rows", "tile"])
    native = kernel.__getitem__.return_value
    compiled = native.return_value
    compiled.metadata.target = target
    compiled.metadata.enable_fp_fusion = False
    compiled.src.signature = {"x": "*bf16", "rows": "i32", "tile": "constexpr"}
    compiled.src.constants = {(2,): 64}
    runner = compiled.__getitem__.return_value
    monkeypatch.setattr(hc_prefill, "_supported_compiled", lambda c: c is compiled)
    entries: dict[str, tuple[object, object]] = {}
    launchers = (entries, target, lambda t, align: "D")

    def launch(x, rows):
        hc_prefill._launch_mix_kernel(launchers, "down", kernel, (1,), (x,), (rows, 64), False)

    x = torch.empty(64, dtype=torch.bfloat16)
    launch(x, 33)
    replacement = torch.empty_like(x)
    launch(replacement, 33)
    assert runner.call_args.args[0] is replacement
    # A different tail shares the grid. Reject a bad ABI without launching twice.
    compiled.src.signature["rows"] = "constexpr"
    launch(x, 34)
    launch(x, 34)
    assert native.call_count == 3 and runner.call_count == 1
    runner.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        launch(x, 33)
    assert native.call_count == 3


def test_hc_prefill_launcher_context(monkeypatch):
    target = object()
    monkeypatch.setattr(hc_prefill, "_mix_state", SimpleNamespace())
    monkeypatch.setattr(hc_prefill, "_launcher_context", lambda device: (device, target, id))
    entries = hc_prefill._mix_launchers("first", capturing=False)[0]
    assert hc_prefill._mix_launchers("first", capturing=True) is None
    assert hc_prefill._mix_launchers("first", capturing=False)[0] is entries
    assert hc_prefill._mix_launchers("second", capturing=False)[0] is not entries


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


@pytest.mark.parametrize(
    "width, cols, cubes, expected",
    [
        (8192, 260, 0, 1),
        (8192, 260, 9, 1),
        (8192, 260, 10, 2),
        (8192, 260, 32, 4),
        (8192, 256, 32, 8),
        (10240, 324, 24, 4),
        (1536, 64, 32, 4),
        (8191, 260, 32, 1),
    ],
)
def test_decode_split_k(width, cols, cubes, expected):
    splits = hc_decode._split_count(width, cols, cubes)
    assert splits == expected
    if splits > 1:
        assert width % (splits * hc_decode._BLOCK_K) == 0


def test_decode_layout_allows_whole_row_sp_offset(monkeypatch):
    monkeypatch.setattr(hc_decode, "is_internal_npu_format", lambda _: False)
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda _: False)

    def view(offset):
        return SimpleNamespace(
            device=SimpleNamespace(type="npu"),
            shape=(16, 8192),
            is_contiguous=lambda: True,
            storage_offset=lambda: offset,
        )

    other = view(0)
    assert hc_decode._dense_nd(view(8192), other, other, other)
    assert not hc_decode._dense_nd(view(8193), other, other, other)
    assert not hc_decode._dense_nd(view(0), view(8192), other, other)


def test_compiled_decode_mix_dispatch(monkeypatch, prefill):
    """Dynamic graphs for mix and combine_and_mix should cross prefill, CANN, and Split-K decode boundaries."""
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(hc_decode, "HAS_TRITON", True)
    monkeypatch.setattr(hc_decode.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(hc_decode, "_dense_nd", lambda x, *others: hc._has_prefill_layout(x, *others))
    monkeypatch.setattr(hc_decode, "_cube_count", lambda _: 32)
    monkeypatch.setattr(hc_prefill, "TUNING", hc_prefill._tuning_for(AscendDeviceType.A5))
    monkeypatch.setattr(hc_decode, "_warm", SimpleNamespace())
    monkeypatch.setattr(hc, "_hc_combine_final", lambda x, *_: x + 1)
    monkeypatch.setattr(hc, "_hc_combine_final_norm", lambda x, *_: (x + 2, x + 2))
    capturing: bool | None = False
    monkeypatch.setattr(hc_decode, "_capture_status", lambda: capturing)

    def decode(x, gamma, down, up, streams, rank, eps, cols, splits, *, normalized=None):
        bonus = 100 if normalized is not None else 0
        return x[:, :2048].clone() + splits + bonus, x[:, : cols - rank].clone()

    def cann(x, w_down, up, *, w_gate, **kwargs):
        assert w_down.shape == (256, 8192)
        if w_gate is not None:
            assert w_gate.shape == (4, 8192)
            return x[..., :2048].clone(), x[..., :4].clone()
        return (x[..., :2048].clone(),)

    def launch_prefill(x, block, injection, gamma, down, up, eps):
        cols = 4 if down.shape[0] > 256 else 0
        return x + 10, block + 20, injection[:, :cols].clone()

    prefill.side_effect = launch_prefill
    monkeypatch.setattr(hc_decode, "_run_decode", decode)
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "text_gated_residual", cann, raising=False)
    mix_op = torch.library.custom_op("hc_decode_test::mix", hc_decode._decode_mix, mutates_args=(), device_types="cpu")
    mix_op.register_fake(hc_decode._decode_mix_fake)
    combine_op = torch.library.custom_op(
        "hc_decode_test::combine_mix",
        hc._hc_combine_mix,
        mutates_args=(),
        device_types="cpu",
    )
    combine_op.register_fake(hc._hc_combine_mix_fake)

    graphs = []

    def track_graph(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    @torch.compile(backend=track_graph, fullgraph=True, dynamic=True)
    def run_mix(x, gamma, down, up, inject):
        pair = mix_op(x, gamma, down, up, 4, 256, 1e-6, inject)
        return pair, tuple(t.shape for t in pair)

    @torch.compile(backend=track_graph, fullgraph=True, dynamic=True)
    def run_combine(x, block, injection, gamma, down, up):
        triple = combine_op(x, block, injection, gamma, down, up, 1e-6)
        return triple, tuple(t.shape for t in triple)

    gamma = torch.zeros(8192)
    down = torch.empty(272, 8192, dtype=torch.bfloat16)
    up = down.new_empty((8192, 256))
    for inject in (True, False):
        weight = down if inject else down[:256]
        graphs.clear()
        for rows, capturing, fast in (
            (512, False, False),
            (32, True, False),
            (32, False, True),
            (32, True, True),
            (28, True, False),
            (16, None, False),
            (4, False, True),
            (33, False, False),
            (1, False, True),
            (0, False, False),
        ):
            # Exercise a whole-row SP view offset on the 4-row decode bucket.
            x = down.new_zeros((8, 8192))[4:] if rows == 4 else down.new_zeros((rows, 8192))
            (mixed, gate), shapes = run_mix(x, gamma, weight, up, inject)
            assert shapes == (mixed.shape, gate.shape) == ((rows, 2048), (rows, 4 if inject else 0))
            expected = (4 if inject else 8) if fast else 0
            assert torch.equal(mixed, torch.full_like(mixed, expected))
            if rows == 32:
                assert len(graphs) == 1

        # Verify three-tier runtime routing inside qwen4_exp_ascend_hc_combine_mix.
        assert hc_prefill.TUNING is not None
        monkeypatch.setattr(hc_decode, "_warm", SimpleNamespace())
        graphs.clear()
        minimum = hc_prefill.TUNING.mix_min_rows
        split_val = 4 if inject else 8
        for rows, live, capturing, expected_mix in (
            (minimum, minimum, False, 20),  # prefill Triton kernel
            (512, 512, False, 20 if inject else 1),  # only intermediate mixers expand
            (512, 509, False, 1),  # masked Combine then CANN
            (128, 128, False, 1),
            (32, 32, True, 1),  # cold capture -> _hc_combine_final (+1) -> CANN
            (32, 32, False, 2 + 100 + split_val),  # warm fused _hc_combine_final_norm (+2) + decode (+100 + splits)
            (32, 32, True, 2 + 100 + split_val),  # warm capture -> fused combine_norm + decode
            (32, 28, False, 1 + split_val),  # partial block -> _hc_combine_final (+1) + standalone decode (+splits)
        ):
            x = down.new_zeros((rows, 8192))
            block = down.new_zeros((live, 2048))
            # Live block rows vary independently of padded residual rows.
            torch._dynamo.mark_dynamic(block, 0)
            inj = down.new_zeros((rows, 4))
            (combined, mixed, gate), c_shapes = run_combine(x, block, inj, gamma, weight, up)
            assert c_shapes == (combined.shape, mixed.shape, gate.shape)
            assert c_shapes == ((rows, 8192), (rows, 2048), (rows, 4 if inject else 0))
            assert torch.equal(mixed, torch.full_like(mixed, expected_mix))
            if inject and rows == minimum:
                # Decode accepts unpadded gates, but prefill needs an aligned gate tile.
                prefill.reset_mock()
                _, fallback_mix, _ = hc._hc_combine_mix(x, block, inj, gamma, down[:260], up, 1e-6)
                prefill.assert_not_called()
                assert torch.equal(fallback_mix, torch.ones_like(fallback_mix))
        assert len(graphs) == 1

    capturing = False
    monkeypatch.setattr(hc_decode.envs, "VLLM_BATCH_INVARIANT", True)
    x = down.new_zeros((32, 8192))
    assert not run_mix(x, gamma, down, up, True)[0][0].any()
