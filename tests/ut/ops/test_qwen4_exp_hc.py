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


@pytest.mark.parametrize(
    ("rows", "group_dim", "expected_kernel", "expected_block_r"),
    (
        (256, 2048, "1d", None),
        (257, 2048, "2d", 4),
        (257, 2560, "2d", 2),
        (257, 4097, "1d", None),
    ),
)
def test_grouped_gemma_rmsnorm_2d_dispatch_boundaries(
    rows: int,
    group_dim: int,
    expected_kernel: str,
    expected_block_r: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel_1d = _KernelRecorder()
    kernel_2d = _KernelRecorder()
    monkeypatch.setattr(hc, "_grouped_gemma_rmsnorm_kernel", kernel_1d)
    monkeypatch.setattr(hc, "_grouped_gemma_rmsnorm_2d_kernel", kernel_2d)

    num_groups = 4
    x = torch.empty((rows, group_dim * num_groups), dtype=torch.bfloat16)
    weight = torch.empty(group_dim * num_groups, dtype=torch.float32)
    out = hc._grouped_gemma_rmsnorm(x, weight, 1e-6, num_groups)

    assert out.shape == x.shape
    if expected_kernel == "2d":
        assert len(kernel_2d.launches) == 1
        assert kernel_1d.launches == []
        grid, _, kwargs = kernel_2d.launches[0]
        assert expected_block_r is not None
        assert grid == ((rows + expected_block_r - 1) // expected_block_r, num_groups)
        assert kwargs["BLOCK_R"] == expected_block_r
        assert kwargs["GROUP_DIM"] == group_dim
    else:
        assert len(kernel_1d.launches) == 1
        assert kernel_2d.launches == []
        grid, _, _ = kernel_1d.launches[0]
        assert grid == (rows * num_groups,)


def test_grouped_gemma_rmsnorm_empty_skips_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel_1d = _KernelRecorder()
    kernel_2d = _KernelRecorder()
    monkeypatch.setattr(hc, "_grouped_gemma_rmsnorm_kernel", kernel_1d)
    monkeypatch.setattr(hc, "_grouped_gemma_rmsnorm_2d_kernel", kernel_2d)

    x = torch.empty((0, 8192), dtype=torch.bfloat16)
    out = hc._grouped_gemma_rmsnorm(x, torch.empty(2048, dtype=torch.float32), 1e-6, 4)
    assert out.shape == (0, 8192)
    assert kernel_1d.launches == [] and kernel_2d.launches == []


def test_hc_down_silu_inject_cpu_reference_and_validation() -> None:
    torch.manual_seed(7)
    down = torch.randn((5, 20), dtype=torch.bfloat16)
    activated, injection = hc.hc_down_silu_inject(down, lowrank=12, hc_count=4)
    scaled = down.float() / 4
    expected_act = torch.nn.functional.silu(scaled[:, :12]).to(down.dtype)
    expected_inj = (2.0 * torch.sigmoid(scaled[:, 12:16])).to(down.dtype)
    torch.testing.assert_close(activated, expected_act, atol=0, rtol=0)
    torch.testing.assert_close(injection, expected_inj, atol=0, rtol=0)

    empty_act, empty_inj = hc.hc_down_silu_inject(torch.empty((0, 20), dtype=torch.bfloat16), 12, 4)
    assert empty_act.shape == (0, 12) and empty_inj.shape == (0, 4)

    with pytest.raises(ValueError, match="2D tensor"):
        hc.hc_down_silu_inject(torch.empty((2, 3, 20)), 12, 4)
    with pytest.raises(ValueError, match="positive"):
        hc.hc_down_silu_inject(down, 0, 4)
    with pytest.raises(ValueError, match="smaller"):
        hc.hc_down_silu_inject(down[:, :15], 12, 4)


@pytest.mark.parametrize(
    ("rows", "lowrank", "hc_count", "stride_inner", "expected_kernel"),
    (
        (256, 320, 4, 1, "1d"),
        (257, 320, 4, 1, "2d"),
        (257, 320, 4, 2, "1d"),
        (257, 512, 4, 1, "1d"),
    ),
)
def test_hc_down_silu_inject_dispatch(
    rows: int,
    lowrank: int,
    hc_count: int,
    stride_inner: int,
    expected_kernel: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel_1d = _KernelRecorder()
    kernel_2d = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_down_silu_inject_kernel", kernel_1d)
    monkeypatch.setattr(hc, "_hc_down_silu_inject_2d_kernel", kernel_2d)

    width = lowrank + hc_count + 12
    buf = torch.empty((rows, width * stride_inner), dtype=torch.bfloat16)
    down = buf[:, ::stride_inner]
    activated, injection = hc._hc_down_silu_inject(down, lowrank, hc_count)
    assert activated.shape == (rows, lowrank)
    assert injection.shape == (rows, hc_count)
    if expected_kernel == "2d":
        assert len(kernel_2d.launches) == 1 and kernel_1d.launches == []
        grid, _, kwargs = kernel_2d.launches[0]
        assert grid == ((rows + 31) // 32,)
        assert kwargs["BLOCK_R"] == 32
        assert kwargs["LOWRANK"] == lowrank
        assert kwargs["HC_COUNT"] == hc_count
    else:
        assert len(kernel_1d.launches) == 1 and kernel_2d.launches == []
        grid, _, _ = kernel_1d.launches[0]
        assert grid == (rows,)


@pytest.mark.parametrize("with_injection", [False, True])
@pytest.mark.parametrize("weight_shared", [False, True])
@pytest.mark.parametrize("inplace_residual", [False, True])
def test_combine_final_norm_cpu_reference(
    with_injection: bool,
    weight_shared: bool,
    inplace_residual: bool,
) -> None:
    torch.manual_seed(11)
    residual = torch.randn((5, 32), dtype=torch.bfloat16)
    residual_orig = residual.clone()
    block = torch.randn((5, 8), dtype=torch.bfloat16)
    injection = torch.rand((5, 4), dtype=torch.bfloat16) * 2.0 if with_injection else None
    norm_weight = torch.randn(8 if weight_shared else 32, dtype=torch.float32) * 0.1

    combined, normalized = hc.combine_final_norm(
        residual,
        block,
        injection,
        norm_weight,
        1e-6,
        4,
        inplace_residual=inplace_residual,
    )
    expected_combined = hc.combine_final(residual_orig, block, injection, 4)
    expected_norm = hc.grouped_gemma_rmsnorm(expected_combined, norm_weight, 1e-6, 4)

    torch.testing.assert_close(combined, expected_combined, atol=0, rtol=0)
    torch.testing.assert_close(normalized, expected_norm, atol=0, rtol=0)
    if inplace_residual:
        assert combined is residual
    else:
        assert combined is not residual
        torch.testing.assert_close(residual, residual_orig, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("rows", "group_dim", "contiguous", "inplace_residual", "expected_2d", "expected_block_r"),
    (
        (256, 2048, True, False, False, None),
        (257, 2048, True, False, True, 4),
        (257, 2560, True, True, True, 2),
        (257, 2048, False, False, False, None),
    ),
)
def test_hc_combine_final_norm_dispatch(
    rows: int,
    group_dim: int,
    contiguous: bool,
    inplace_residual: bool,
    expected_2d: bool,
    expected_block_r: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel_2d = _KernelRecorder()
    combine_1d = _KernelRecorder()
    norm_1d = _KernelRecorder()
    norm_2d = _KernelRecorder()
    monkeypatch.setattr(hc, "_hc_combine_final_norm_2d_kernel", kernel_2d)
    monkeypatch.setattr(hc, "_hc_combine_final_kernel", combine_1d)
    monkeypatch.setattr(hc, "_grouped_gemma_rmsnorm_kernel", norm_1d)
    monkeypatch.setattr(hc, "_grouped_gemma_rmsnorm_2d_kernel", norm_2d)

    hc_count = 4
    dim = group_dim * hc_count
    if contiguous:
        residual = torch.empty((rows, dim), dtype=torch.bfloat16)
    else:
        residual = torch.empty((rows, dim + 16), dtype=torch.bfloat16)[:, :dim]
    block = torch.empty((rows, group_dim), dtype=torch.bfloat16)
    injection = torch.empty((rows, hc_count), dtype=torch.bfloat16)
    norm_weight = torch.empty(dim, dtype=torch.float32)

    combined, normalized = hc._hc_combine_final_norm(
        residual,
        block,
        injection,
        norm_weight,
        1e-6,
        hc_count,
        inplace_residual=inplace_residual,
    )
    assert combined.shape == residual.shape and normalized.shape == residual.shape
    if expected_2d:
        assert len(kernel_2d.launches) == 1
        assert combine_1d.launches == [] and norm_1d.launches == [] and norm_2d.launches == []
        grid, _, kwargs = kernel_2d.launches[0]
        assert expected_block_r is not None
        assert grid == ((rows + expected_block_r - 1) // expected_block_r, hc_count)
        assert kwargs["BLOCK_R"] == expected_block_r
        assert kwargs["GROUP_DIM"] == group_dim
        assert kwargs["enable_fp_fusion"] is False
        assert (combined is residual) is inplace_residual
    else:
        assert kernel_2d.launches == []
        assert len(combine_1d.launches) == 1
        assert len(norm_1d.launches) + len(norm_2d.launches) == 1


def test_ascend_textgr_eager_prefill_dispatch_and_nz_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend.models.qwen4_exp import hc_fused
    from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual

    def _make_module(use_combine: bool) -> AscendTextGatedResidual:
        mod = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
        torch.nn.Module.__init__(mod)
        mod.config = SimpleNamespace(hc_lowrank=16, rms_norm_eps=1e-6, hc_per_branch_norm=True)
        mod.hc_count = 4
        mod.hidden_size = 16
        mod.use_combine = use_combine
        mod._textgr_enabled = True
        mod._textgr_gamma = torch.zeros(64, dtype=torch.float32)
        mod._textgr_nz_down = None
        mod._textgr_nz_down_key = None
        down = torch.nn.Linear(64, 20 if use_combine else 16, bias=False, dtype=torch.bfloat16)
        if use_combine:
            mod.input_mix_weight_down_block_inject = down
        else:
            mod.input_mix_weight_down = down
        mod.input_mix_weight_up = torch.nn.Linear(16, 64, bias=False, dtype=torch.bfloat16)
        return mod

    class _FakeNpuDevice:
        type = "npu"

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeNpuDevice)

    fake_dev = _FakeNpuDevice()

    # Patch device checks so CPU tensors exercise the eager NPU dispatch cleanly.
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)

    mod = _make_module(use_combine=True)
    x_small = torch.randn((256, 64), dtype=torch.bfloat16)
    x_large = torch.randn((257, 64), dtype=torch.bfloat16)
    block_large = torch.randn((257, 16), dtype=torch.bfloat16)
    inj_large = torch.rand((257, 4), dtype=torch.bfloat16)

    # On CPU tensors, eager NPU decomposed path stays disabled.
    assert mod._can_use_eager_decomposed_textgr(x_large) is False

    # Simulate NPU eager prefill by allowing _can_use_eager_decomposed_textgr for rows > 256.
    textgr_calls: list[int] = []

    def fake_textgr(hidden, *_args, **_kwargs):
        textgr_calls.append(hidden.shape[1])
        return (
            torch.zeros((1, hidden.shape[1], 16), dtype=hidden.dtype),
            torch.zeros((1, hidden.shape[1], 4), dtype=hidden.dtype),
        )

    monkeypatch.setattr(
        torch.ops,
        "cann_ops_transformer",
        SimpleNamespace(text_gated_residual=fake_textgr),
        raising=False,
    )
    monkeypatch.setattr(
        hc_fused,
        "_grouped_gemma_rmsnorm",
        lambda x, w, eps, g: hc._fallback_grouped_gemma_rmsnorm(x, w, eps, g),
    )
    monkeypatch.setattr(
        hc_fused,
        "_hc_combine_final_norm",
        lambda r, b, inj, w, eps, g: hc.combine_final_norm(r, b, inj, w, eps, g),
    )
    monkeypatch.setattr(
        hc_fused,
        "_hc_down_silu_inject",
        lambda d, lr, g: hc._fallback_hc_down_silu_inject(d, lr, g),
    )
    monkeypatch.setattr(
        hc_fused,
        "_hc_gate_mix",
        lambda x, gate, g: hc._fallback_hc_gate_mix(x, gate, g),
    )
    monkeypatch.setattr(
        hc_fused,
        "_hc_silu",
        lambda x, g: torch.nn.functional.silu(x.float() / g).to(x.dtype),
    )

    orig_can = AscendTextGatedResidual._can_use_eager_decomposed_textgr

    def can_on_fake_npu(self, hidden_states, prev_block_output=None, prev_injection=None):
        if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
            return False
        return hidden_states.shape[0] > hc_fused._HC_DECOMPOSED_EAGER_MIN_ROWS

    monkeypatch.setattr(AscendTextGatedResidual, "_can_use_eager_decomposed_textgr", can_on_fake_npu)

    # rows=256 stays on text_gated_residual; rows=257 uses decomposed path without calling text_gated_residual.
    mod.mix(x_small)
    assert textgr_calls == [256]

    res, mixed, inj = mod.mix(x_large)
    assert textgr_calls == [256]
    assert res is x_large and mixed.shape == (257, 16) and inj is not None and inj.shape == (257, 4)

    x_large_before = x_large.clone()
    comb, mixed2, inj2 = mod.combine_and_mix(x_large, block_large, inj_large)
    assert textgr_calls == [256]
    assert comb is not x_large
    torch.testing.assert_close(x_large, x_large_before, atol=0, rtol=0)
    assert mixed2.shape == (257, 16) and inj2 is not None and inj2.shape == (257, 4)

    # Stream capture forces fallback to text_gated_residual even for rows=257.
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True, raising=False)
    mod.mix(x_large)
    assert textgr_calls == [256, 257]
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)

    # use_combine=False decomposed path produces injection=None.
    mod_no_combine = _make_module(use_combine=False)
    _, mixed_nc, inj_nc = mod_no_combine.mix(x_large)
    assert mixed_nc.shape == (257, 16) and inj_nc is None

    # Restore original predicate and test NZ padding & in-place reload invalidation.
    monkeypatch.setattr(AscendTextGatedResidual, "_can_use_eager_decomposed_textgr", orig_can)
    cast_calls: list[tuple[int, int]] = []

    class _NpuTensorProxy:
        """Minimal wrapper reporting device.type == 'npu' for NZ cache unit testing."""

        def __init__(self, tensor: torch.Tensor) -> None:
            self._t = tensor
            self.device = fake_dev

        @property
        def dtype(self) -> torch.dtype:
            return self._t.dtype

        @property
        def ndim(self) -> int:
            return self._t.ndim

        @property
        def shape(self) -> torch.Size:
            return self._t.shape

        @property
        def _version(self) -> int:
            return self._t._version

        def data_ptr(self) -> int:
            return self._t.data_ptr()

        def detach(self) -> torch.Tensor:
            return self._t.detach()

    import sys
    from types import ModuleType

    fake_torch_npu = ModuleType("torch_npu")

    def fake_format_cast(w: torch.Tensor, fmt: int) -> torch.Tensor:
        cast_calls.append((w.shape[0], fmt))
        return w.clone()

    fake_torch_npu.npu_format_cast = fake_format_cast  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    raw_weight = torch.randn((20, 64), dtype=torch.bfloat16)
    proxy_weight = _NpuTensorProxy(raw_weight)
    nz1 = mod._get_aligned_nz_down_weight(proxy_weight)  # type: ignore[arg-type]
    nz2 = mod._get_aligned_nz_down_weight(proxy_weight)  # type: ignore[arg-type]
    assert nz1 is nz2
    assert nz1.shape == (32, 64)
    assert cast_calls == [(32, hc_fused.ACL_FORMAT_FRACTAL_NZ)]

    # In-place weight mutation bumps _version and invalidates the NZ cache.
    with torch.no_grad():
        raw_weight.fill_(1.0)
    nz3 = mod._get_aligned_nz_down_weight(proxy_weight)  # type: ignore[arg-type]
    assert nz3 is not nz1
    assert len(cast_calls) == 2
