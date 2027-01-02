# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.ops.triton.qwen4_exp import hc, hc_prefill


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


def _mix_inputs(rows):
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

    return (
        tensor(rows, 8192),
        tensor(rows, 2048),
        tensor(rows, 4),
        tensor(8192, dtype=torch.float32),
        tensor(272, 8192),
        tensor(8192, 256),
    )


@pytest.mark.parametrize(
    "device,minimum,recompute", [(AscendDeviceType.A3, 2816, False), (AscendDeviceType.A5, 3072, True)]
)
def test_hc_prefill_supported(monkeypatch, prefill, device, minimum, recompute):
    tuning = hc_prefill._tuning_for(device)
    monkeypatch.setattr(hc_prefill, "TUNING", tuning)
    assert tuning is not None and tuning.recompute_norm is recompute
    assert hc.try_hc_combine_mix(*_mix_inputs(minimum - 1)) is None
    assert hc.try_hc_combine_mix(*_mix_inputs(minimum)) is prefill.return_value
    # Padded activation offsets must fit even if the rank exceeds the input width.
    assert not hc_prefill.supports_mix_rows((1 << 31) // 512 + 1, 256, 512)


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

    def fake_combine_mix(residual, block_output, injection, gamma, down, up, eps):
        del gamma, eps
        rows = residual.shape[0]
        return (
            residual.new_empty(residual.shape),
            residual.new_empty((rows, block_output.shape[1])),
            residual.new_empty((rows, injection.shape[1] if down.shape[0] > up.shape[1] else 0)),
        )

    op.register_fake(fake_combine_mix)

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


@pytest.mark.parametrize("is_npu", [True, False], ids=["npu", "cpu"])
@pytest.mark.parametrize(
    ("wrapper_name", "npu_target", "args_factory"),
    [
        ("grouped_gemma_rmsnorm", "_grouped_gemma_rmsnorm", lambda t: (t, t, 1e-6, 4)),
        ("hc_silu", "_hc_silu", lambda t: (t, 4)),
        ("hc_gate_mix", "_hc_gate_mix", lambda t: (t, t, 4)),
        ("hc_combine", "_hc_combine", lambda t: (t, t, None, 4)),
        ("hc_combine_norm", "_hc_combine_norm", lambda t: (t, t, None, t, 1e-6, 4)),
        ("combine_final", "_hc_combine_final", lambda t: (t, t, None, 4)),
    ],
)
def test_hc_public_wrappers_dispatch_by_device(monkeypatch, wrapper_name, npu_target, args_factory, is_npu):
    sentinel_npu = torch.ones(1)
    sentinel_cpu = -torch.ones(1)
    npu_impl = Mock(return_value=sentinel_npu)
    monkeypatch.setattr(hc, npu_target, npu_impl)
    for name in (
        "_fallback_grouped_gemma_rmsnorm",
        "_fallback_hc_gate_mix",
        "_fallback_hc_combine",
        "_fallback_hc_combine_final",
    ):
        monkeypatch.setattr(hc, name, Mock(return_value=sentinel_cpu))

    x = SimpleNamespace(device=SimpleNamespace(type="npu")) if is_npu else torch.ones(8)
    result = getattr(hc, wrapper_name)(*args_factory(x))
    if is_npu:
        assert result is sentinel_npu
        npu_impl.assert_called_once()
        return

    npu_impl.assert_not_called()
    if wrapper_name == "hc_silu":
        torch.testing.assert_close(result, torch.nn.functional.silu(x / 4))
    elif wrapper_name == "hc_combine_norm":
        assert result[0] is sentinel_cpu and result[1] is sentinel_cpu
    else:
        assert result is sentinel_cpu
