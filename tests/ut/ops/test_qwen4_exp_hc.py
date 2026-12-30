# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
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


@pytest.mark.parametrize(
    "rows,variant,expected",
    [
        (2047, "dense", "pair"),
        (2048, "dense", "prefill"),
        (2049, "dense", "prefill"),
        (2048, "sharded", "prefill"),
        (2048, "partial_row_offset", "pair"),
        (4096, "dense", "prefill"),
        (6144, "dense", "prefill"),
        (300_000, "dense", "pair"),
        (4096, "non_pow2_hidden", "pair"),
        (4096, "partial", "masked"),
        (4096, "offset", "pair"),
        (4096, "strided", "pair"),
        (4096, "no_weights", "pair"),
        (4096, "fp16", "pair"),
        (4096, "internal", "prefill"),
        (4096, "unsupported", "pair"),
        (4096, "no_rowpair", "prefill"),
    ],
)
def test_final_combine_prefill_dispatch(monkeypatch, rows, variant, expected):
    profile = get_hardware_profile(AscendDeviceType.A2)
    monkeypatch.setattr(hc, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(hc_prefill, "get_current_hardware_profile", lambda: profile)
    # Only dispatch is under test. Meta tensors preserve the actual prefill sizes and strides.
    kernels = {key: _KernelRecorder() for key in ("masked", "pair")}
    monkeypatch.setattr(hc, "_textgr_decomposed_nz_supported", lambda: variant != "no_rowpair")
    monkeypatch.setattr(hc, "_hc_combine_final_kernel", kernels["masked"])
    monkeypatch.setattr(hc, "_hc_combine_final_rowpair_kernel", kernels["pair"])
    monkeypatch.setattr(hc, "_hc_prefill_supported", lambda: variant != "unsupported")
    kw = dict(device="meta", dtype=torch.bfloat16)
    hidden = 2560 if variant == "non_pow2_hidden" else 2048
    residual = torch.empty((rows, 4 * hidden), **kw)
    if variant == "sharded":
        residual = torch.empty((2 * rows, 4 * hidden), **kw)[rows:]
    if variant == "partial_row_offset":
        residual = torch.empty(rows * 4 * hidden + 1, **kw)[1:].view_as(residual)
    block = torch.empty((rows - int(variant == "partial"), hidden + int(variant == "strided")), **kw)[:, :hidden]
    weights = torch.empty((rows + 1, 4), **kw)[1:] if variant == "offset" else torch.empty((rows, 4), **kw)
    if variant == "fp16":
        weights = weights.half()
    if variant == "no_weights":
        weights = None
    dense = block.clone() if variant == "internal" else block
    cast = Mock(return_value=dense)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda t: variant == "internal" and t is block)
    launch = Mock(return_value=torch.empty_like(residual))
    monkeypatch.setattr(hc_prefill, "_launch_combine", launch)
    out = hc._hc_combine_final(residual, block, weights, 4)
    assert out.shape == residual.shape and out.dtype == residual.dtype
    if variant == "internal":
        cast.assert_called_once_with(block, hc.ACL_FORMAT_FRACTAL_ND)
    else:
        cast.assert_not_called()
    if expected == "prefill":
        launch.assert_called_once_with(residual, dense, weights)
        assert out is launch.return_value
        assert not any(kernel.launches for kernel in kernels.values())
    else:
        launch.assert_not_called()
        assert [k for k, recorder in kernels.items() if recorder.launches] == [expected]


@pytest.mark.parametrize(
    "streams,hidden_size,rank,down_cols,expected",
    [
        (4, 2048, 256, 272, True),
        (2, 4096, 256, 272, True),
        (4, 1024, 128, 144, True),
        (4, 2560, 256, 272, False),
        (4, 2048, 320, 336, False),
        (4, 2048, 256, 260, False),
        (9, 512, 256, 272, False),
    ],
)
def test_hc_mix_column_invariants(monkeypatch, streams, hidden_size, rank, down_cols, expected):
    monkeypatch.setattr(hc_prefill, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    width = streams * hidden_size
    assert (
        hc_prefill.supports_mix_columns(width, hidden_size, streams, width, (down_cols, width), (width, rank))
        is expected
    )


@pytest.mark.parametrize("case", ["supported", "capability", "triton", "batch_invariant"])
def test_hc_prefill_supported(monkeypatch, case):
    profile = SimpleNamespace(
        supports=lambda cap: case != "capability" and cap == HardwareCapability.QWEN4EXP_HC_PREFILL
    )
    monkeypatch.setattr(hc, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(hc, "HAS_TRITON", case != "triton")
    monkeypatch.setattr(hc.envs, "VLLM_BATCH_INVARIANT", case == "batch_invariant")
    assert hc._hc_prefill_supported() is (case == "supported")


# Use one valid decoder layout and vary one condition per dispatch case.
_ROWS, _HIDDEN, _STREAMS, _RANK, _GATE_COLS = 4096, 2048, 4, 256, 16
_WIDTH = _STREAMS * _HIDDEN


def _mix_tensor(*shape, dtype=torch.bfloat16, index=0, offset=0, contiguous=True):
    # Only dispatch metadata is needed, even for shapes that overflow int32.
    return SimpleNamespace(
        shape=shape,
        ndim=len(shape),
        dtype=dtype,
        device=SimpleNamespace(type="npu", index=index),
        is_contiguous=lambda: contiguous,
        storage_offset=lambda: offset,
    )


def _mix_inputs(
    monkeypatch, rows=_ROWS, hidden=_HIDDEN, family=AscendDeviceType.A2, supported=True, rank=_RANK, **overrides
):
    profile = get_hardware_profile(family)
    monkeypatch.setattr(hc, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(hc_prefill, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(hc, "_hc_prefill_supported", lambda: supported)
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda _: False)
    monkeypatch.setattr(hc_prefill, "_launch_mix", lambda *args: args)
    width = _STREAMS * hidden
    cast = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=cast))
    inputs = dict(
        residual=_mix_tensor(rows, width),
        block_output=_mix_tensor(rows, hidden),
        injection=_mix_tensor(rows, _STREAMS),
        gamma=_mix_tensor(width, dtype=torch.float32),
        down=_mix_tensor(rank + _GATE_COLS, width),
        up=_mix_tensor(width, rank),
    )
    return inputs | overrides, cast


def _mix_row_boundaries():
    for family in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        minimum = get_hardware_profile(family).qwen4exp_hc_prefill_mix_min_rows
        yield pytest.param(dict(family=family, rows=minimum - 1), False, id=f"{family.name}-short")
        yield pytest.param(dict(family=family, rows=minimum), True, id=f"{family.name}-minimum")


@pytest.mark.parametrize(
    "options,expected",
    [
        pytest.param({}, True, id="dense"),
        pytest.param(dict(supported=False), False, id="unsupported"),
        pytest.param(dict(rows=32), False, id="decode"),
        pytest.param(dict(rows=3076), True, id="mixed"),
        pytest.param(dict(rows=6144), True, id="long"),
        pytest.param(dict(rows=300_000), False, id="overflow"),
        pytest.param(dict(rows=(1 << 31) // 512 + 1, hidden=64, rank=512), False, id="rank_overflow"),
        pytest.param(dict(residual=_mix_tensor(_ROWS, _WIDTH // 2)), False, id="width"),
        pytest.param(dict(injection=_mix_tensor(_ROWS, _STREAMS // 2)), False, id="streams"),
        pytest.param(dict(up=_mix_tensor(_WIDTH, _RANK // 2)), False, id="rank"),
        pytest.param(dict(block_output=_mix_tensor(_ROWS - 1, _HIDDEN)), False, id="partial"),
        pytest.param(dict(injection=None), False, id="no_weight"),
        pytest.param(dict(down=_mix_tensor(_RANK, _WIDTH)), False, id="missing_gate"),
        pytest.param(dict(down=_mix_tensor(_RANK, _WIDTH), use_combine=False), True, id="final_mixer"),
        pytest.param(dict(use_combine=False), False, id="unexpected_gate"),
        pytest.param(dict(down=_mix_tensor(_RANK + _STREAMS, _WIDTH)), False, id="unpacked"),
        pytest.param(dict(gamma=_mix_tensor(_WIDTH)), False, id="gamma"),
        pytest.param(dict(up=_mix_tensor(_WIDTH, _RANK, dtype=torch.float16)), False, id="fp16"),
        pytest.param(dict(up=_mix_tensor(_WIDTH, _RANK, index=1)), False, id="device"),
        pytest.param(dict(block_output=_mix_tensor(_ROWS, _HIDDEN, contiguous=False)), False, id="strided"),
        pytest.param(dict(down=_mix_tensor(_RANK + _GATE_COLS, _WIDTH, offset=16)), False, id="offset"),
        pytest.param(dict(residual=_mix_tensor(_ROWS, _WIDTH, offset=_ROWS * _WIDTH)), True, id="sharded_residual"),
        pytest.param(
            dict(residual=_mix_tensor(_ROWS, _WIDTH, offset=_ROWS * _WIDTH + 1)), False, id="unaligned_residual"
        ),
        *_mix_row_boundaries(),
    ],
)
def test_hc_mix_prefill_dispatch(monkeypatch, options, expected):
    inputs, cast = _mix_inputs(monkeypatch, **options)
    use_combine = inputs.pop("use_combine", True)
    out = hc.try_hc_combine_mix(**inputs, eps=1e-6, use_combine=use_combine)
    cast.assert_not_called()
    result = (*inputs.values(), 1e-6) if use_combine else (inputs["residual"], inputs["block_output"], None)
    assert out == (result if expected else None)


@pytest.mark.parametrize("blocked", ["block_output", "residual", "injection", "down"])
def test_hc_mix_nz_dispatch(monkeypatch, blocked):
    inputs, cast = _mix_inputs(monkeypatch)
    x = inputs[blocked]
    monkeypatch.setattr(hc, "is_internal_npu_format", lambda t: t is x)
    out = hc.try_hc_combine_mix(**inputs)
    if blocked == "down":
        cast.assert_not_called()
        assert out is None
    else:
        cast.assert_called_once_with(x, hc.ACL_FORMAT_FRACTAL_ND)
        inputs[blocked] = cast.return_value
        assert out == (*inputs.values(), 1e-6)


@pytest.mark.parametrize("hidden", [_HIDDEN, 2560])
def test_hc_mix_trace(monkeypatch, hidden):
    inputs, cast = _mix_inputs(monkeypatch, rows=512, hidden=hidden)
    op = Mock()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(hc, "is_internal_npu_format", Mock(side_effect=AssertionError("physical query in trace")))
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_ascend_hc_combine_mix", op, raising=False)
    out = hc.try_hc_combine_mix(**inputs, eps=1e-5)
    cast.assert_not_called()
    if hidden == _HIDDEN:
        assert out is op.return_value
        op.assert_called_once_with(*inputs.values(), 1e-5)
    else:
        assert out is None
        op.assert_not_called()


@pytest.fixture
def mix_launchers(monkeypatch):
    profile = SimpleNamespace(qwen4exp_hc_prefill_tile=(32, 16, 16), qwen4exp_hc_recompute_norm=False)
    monkeypatch.setattr(hc_prefill, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    target = object()

    def specialize(tensor, *, align):
        assert align
        return "D" if tensor.data_ptr() % 16 == 0 else ""

    monkeypatch.setattr(hc_prefill, "_launcher_context", lambda device: (device, target, specialize))
    monkeypatch.setattr(hc_prefill, "_supported_compiled", lambda compiled: compiled is not None)

    def install(name, count):
        names = [f"arg{i}" for i in range(count)]
        kernel = MagicMock(arg_names=names, pre_run_hooks=[])
        native = kernel.__getitem__.return_value
        compiled = native.return_value
        compiled.metadata.target = target

        def launch(*args, enable_fp_fusion, **kwargs):
            # Optional pointers are constexpr None. Only the projections take a runtime row count.
            signature = {}
            constants = {}
            for i, arg in enumerate((*args, *kwargs.values())):
                if isinstance(arg, torch.Tensor):
                    signature[names[i]] = "*bf16" if arg.dtype == torch.bfloat16 else "*fp32"
                elif i == 6 and name != "_hc_prefill_combine_kernel":
                    signature[names[i]] = "i32"
                else:
                    signature[names[i]] = "constexpr"
                    constants[i,] = arg
            compiled.src.signature = signature
            compiled.src.constants = constants
            compiled.metadata.enable_fp_fusion = enable_fp_fusion
            return compiled

        native.side_effect = launch
        monkeypatch.setattr(hc_prefill, name, kernel)
        return SimpleNamespace(
            jit=kernel, native=native, bind=compiled.__getitem__, run=compiled.__getitem__.return_value
        )

    return (
        install("_hc_prefill_combine_kernel", 9),
        install("_hc_down_project_kernel", 14),
        install("_hc_up_mix_kernel", 12),
    )


def _launch_test_mix(rows=33, *, final=False, eps=1e-6, offset=0):
    def tensor(*shape):
        return torch.empty(shape, dtype=torch.bfloat16)

    residual = tensor(rows * 128 + offset)[offset:].view(rows, 128)
    down = tensor(16 if final else 32, 128)
    inputs = (residual, tensor(rows, 32), tensor(rows, 4), torch.empty(128), down, tensor(128, 16))
    return inputs, hc_prefill._launch_mix(*inputs, eps)


def test_hc_prefill_rebinds_current_tensors(mix_launchers):
    _, old = _launch_test_mix()
    inputs, outputs = _launch_test_mix()
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(old, outputs))
    for kernel in mix_launchers:
        assert kernel.native.call_count == kernel.run.call_count == 1
    assert [k.bind.call_args.args[0] for k in mix_launchers] == [(33, 1, 1), (2, 1, 1), (2, 2, 1)]
    ca, da, ua = (k.run.call_args.args for k in mix_launchers)
    assert ca[0] is inputs[0] and ca[3] is outputs[0]
    assert da[0] is ca[5] and da[3] is inputs[4] and da[5] is outputs[2]
    assert ua[0] is da[4] and ua[1] is inputs[5] and ua[5] is outputs[1]
    assert da[6] == ua[6] == 33


def test_hc_standalone_combine_keeps_native_dispatch(mix_launchers):
    inputs, _ = _launch_test_mix()
    for _ in range(2):
        hc_prefill._launch_combine(*inputs[:3])
    _launch_test_mix()
    combine = mix_launchers[0]
    assert combine.native.call_count == 3
    assert combine.bind.call_count == combine.run.call_count == 1


def test_hc_prefill_keeps_last_signature_per_launcher(mix_launchers):
    for final in (False, True, False, True):
        _, outputs = _launch_test_mix(final=final)
        assert outputs[2].shape == (33, 0 if final else 4)
    assert [k.native.call_count for k in mix_launchers] == [1, 2, 1]
    # The two row counts share a projection grid. A previous tail must not be reused.
    _launch_test_mix(rows=34)
    _launch_test_mix(rows=33)
    assert [k.native.call_count for k in mix_launchers] == [3, 4, 3]
    _launch_test_mix(eps=1e-5)
    _launch_test_mix(eps=1e-5, offset=1)
    assert [k.native.call_count for k in mix_launchers] == [5, 4, 3]


@pytest.mark.parametrize("failure", ["native", "run"])
def test_hc_prefill_launch_failure_does_not_retry(mix_launchers, failure):
    warm = int(failure == "run")
    if warm:
        _launch_test_mix()
    getattr(mix_launchers[1], failure).side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        _launch_test_mix()
    assert [k.native.call_count + k.run.call_count for k in mix_launchers] == [warm + 1, warm + 1, warm]


@pytest.mark.parametrize("failure", ["missing", "reordered", "target", "row_type", "constant", "binding"])
def test_hc_prefill_unusable_launcher_falls_back_once(mix_launchers, failure):
    down = mix_launchers[1]
    launch = down.native.side_effect

    def incompatible(*args, **kwargs):
        compiled = launch(*args, **kwargs)
        if failure == "missing":
            return None
        if failure == "reordered":
            compiled.src.signature = dict(reversed(compiled.src.signature.items()))
        elif failure == "target":
            compiled.metadata.target = object()
        elif failure == "row_type":
            compiled.src.signature["arg6"] = "constexpr"
        elif failure == "constant":
            compiled.src.constants[7,] += 1
        else:
            down.bind.side_effect = TypeError("incompatible grid ABI")
        return compiled

    down.native.side_effect = incompatible
    _launch_test_mix()
    _launch_test_mix()
    assert down.native.call_count == 2 and not down.run.called
    assert down.bind.called == (failure == "binding")


def test_hc_prefill_missing_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "acl", None)
    assert hc_prefill._launcher_context(SimpleNamespace(type="npu", index=0)) is None


@pytest.mark.parametrize("bypass", ["compile", "capture", "no_capture_api", "hook", "unsupported"])
def test_hc_prefill_bypass_preserves_cached_launchers(monkeypatch, mix_launchers, bypass):
    _launch_test_mix()
    with monkeypatch.context() as m:
        if bypass == "compile":
            m.setattr(torch.compiler, "is_compiling", lambda: True)
            m.setattr(torch.npu, "is_current_stream_capturing", Mock(side_effect=AssertionError("device query")))
        elif bypass == "capture":
            m.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
        elif bypass == "no_capture_api":
            m.delattr(torch.npu, "is_current_stream_capturing")
        elif bypass == "hook":
            m.setattr(mix_launchers[1].jit, "pre_run_hooks", [Mock()])
        else:
            m.setattr(hc_prefill, "_launcher_context", lambda device: None)
        _launch_test_mix()
        _launch_test_mix(rows=34)
    _launch_test_mix()
    for kernel in mix_launchers:
        assert kernel.native.call_count == 3
        assert kernel.bind.call_count == kernel.run.call_count == 1


def test_hc_prefill_launchers_isolated_by_thread_and_context(monkeypatch, mix_launchers):
    _launch_test_mix()
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(_launch_test_mix).result()
        worker.submit(_launch_test_mix).result()
    _launch_test_mix()
    for kernel in mix_launchers:
        assert kernel.native.call_count == kernel.run.call_count == 2
    with monkeypatch.context() as m:
        context = hc_prefill._launcher_context
        m.setattr(hc_prefill, "_launcher_context", lambda device: context(torch.device("cpu:1")))
        _launch_test_mix()
    _launch_test_mix()
    assert all(k.native.call_count == 4 for k in mix_launchers)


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
