# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the unified DSpark SWA Triton wrapper and helpers."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton import dspark_swa_indices as ds


def _npu_meta(t: torch.Tensor, idx: int = 0) -> Any:
    kw = dict(device=torch.device("npu", idx), dtype=t.dtype, ndim=t.ndim, shape=t.shape)
    ns = SimpleNamespace(**kw, stride=t.stride, is_contiguous=t.is_contiguous)
    ns.contiguous = lambda: ns
    return ns


def test_normalize_output_mode_and_availability():
    assert ds.normalize_dspark_swa_output_mode() == ds.OUTPUT_MODE_PHYSICAL
    assert ds.normalize_dspark_swa_output_mode(use_logical_indices=True) == ds.OUTPUT_MODE_LOGICAL
    assert ds.normalize_dspark_swa_output_mode("logical", use_logical_indices=True) == ds.OUTPUT_MODE_LOGICAL
    for kw, msg in (
        ({"output_mode": "bad"}, "Unsupported DSpark SWA output_mode"),
        ({"output_mode": "physical", "use_logical_indices": True}, "Conflicting DSpark SWA mode arguments"),
    ):
        with pytest.raises(ValueError, match=msg):
            ds.normalize_dspark_swa_output_mode(**kw)
    with patch.object(ds, "HAS_TRITON", False):
        assert ds.dspark_swa_indices_supported(128, 16) is False
    if HAS_TRITON:
        assert ds.dspark_swa_indices_supported(96, 16384, output_mode=ds.OUTPUT_MODE_PHYSICAL) is True
        assert ds.dspark_swa_indices_supported(0, 16, output_mode=ds.OUTPUT_MODE_PHYSICAL) is False
        assert ds.dspark_swa_indices_supported(0, 0, output_mode=ds.OUTPUT_MODE_LOGICAL) is True


@pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")
@pytest.mark.parametrize("bw,bs", [(8, 1), (8, 96), (1024, 12), (1024, 128), (1024, 2048)])
def test_bt_win_pow2_bounds_any_window_and_table_width(bw, bs):
    bt_win = ds._compute_bt_win_pow2(bw, bs, False)
    assert bt_win >= 2 and (bt_win & (bt_win - 1)) == 0
    for pos in (0, bs - 1, bs, 15000 * bs - 1):
        assert 0 <= min((pos + bw - 1) // bs, 19_999) - min(pos // bs, 19_999) < bt_win


def test_triton_wrapper_validation():
    qsl, seq_lens = torch.tensor([0, 4], dtype=torch.int32), torch.tensor([8], dtype=torch.int32)
    bt = torch.ones((1, 4), dtype=torch.int32)
    with patch.object(ds, "HAS_TRITON", False), pytest.raises(RuntimeError, match="Triton is required"):
        ds.build_dspark_swa_indices_triton(bt, 3, 16, 128, qsl, seq_lens)
    with patch.object(ds, "HAS_TRITON", True):
        with pytest.raises(ValueError, match="requires an accelerator device"):
            ds.build_dspark_swa_indices_triton(bt, 3, 16, 96, qsl, seq_lens)
        with pytest.raises(ValueError, match="same device"):
            ds.build_dspark_swa_indices_triton(_npu_meta(bt, 1), 3, 16, 96, _npu_meta(qsl), _npu_meta(seq_lens), 4)
        for field, mode, bad_dtype in (
            ("query_start_loc", "physical", torch.float32),
            ("seq_lens", "logical", torch.bool),
            ("block_table", "physical", torch.float32),
        ):
            q = _npu_meta(torch.tensor([0, 4], dtype=bad_dtype if field == "query_start_loc" else torch.int32))
            s = _npu_meta(torch.tensor([8], dtype=bad_dtype if field == "seq_lens" else torch.int32))
            b_t = torch.ones((1, 4), dtype=bad_dtype if field == "block_table" else torch.int32)
            b = None if mode == "logical" else _npu_meta(b_t)
            bs = 1 if mode == "logical" else 96
            with pytest.raises(ValueError, match="int32 or int64"):
                ds.build_dspark_swa_indices_triton(b, 3, 16, bs, q, s, num_decode_tokens=4, output_mode=mode)
        base: dict[str, Any] = {"block_table": _npu_meta(bt), "num_speculative_tokens": 3, "window_size": 16}
        base |= {"block_size": 96, "query_start_loc": _npu_meta(qsl), "seq_lens": _npu_meta(seq_lens)}
        bad: list[tuple[str, int]] = [("num_speculative_tokens", -1), ("window_size", -1), ("block_w", 0)]
        bad += [
            ("max_num_reqs", -1),
            ("index_width", 0),
            ("index_width", 19),
            ("num_decode_tokens", -1),
            ("num_query_per_req", 0),
        ]
        for key, val in bad:
            with pytest.raises(ValueError, match=key):
                ds.build_dspark_swa_indices_triton(**(base | {"num_decode_tokens": 4, key: val}))


def test_resolve_launch_dims():
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    assert ds._resolve_launch_dims(
        window_size=512,
        num_speculative_tokens=3,
        index_width=None,
        num_decode_tokens=None,
        num_query_per_req=None,
        query_start_loc=qsl,
        num_reqs=2,
    ) == (640, 8, 4)
    assert ds._resolve_launch_dims(
        window_size=124,
        num_speculative_tokens=4,
        index_width=None,
        num_decode_tokens=4,
        num_query_per_req=4,
        query_start_loc=qsl,
        num_reqs=2,
    ) == (128, 4, 4)
    assert ds._resolve_launch_dims(
        window_size=124,
        num_speculative_tokens=4,
        index_width=None,
        num_decode_tokens=5,
        num_query_per_req=None,
        query_start_loc=qsl,
        num_reqs=2,
    ) == (256, 5, 5)
    assert ds._resolve_launch_dims(
        window_size=252,
        num_speculative_tokens=4,
        index_width=None,
        num_decode_tokens=5,
        num_query_per_req=None,
        query_start_loc=qsl,
        num_reqs=2,
    ) == (384, 5, 5)
    assert ds._resolve_launch_dims(
        window_size=8192,
        num_speculative_tokens=3,
        index_width=None,
        num_decode_tokens=6,
        num_query_per_req=3,
        query_start_loc=qsl,
        num_reqs=2,
    ) == (8320, 6, 3)
    assert ds._resolve_launch_dims(
        window_size=124,
        num_speculative_tokens=3,
        index_width=256,
        num_decode_tokens=0,
        num_query_per_req=4,
        query_start_loc=qsl,
        num_reqs=2,
    ) == (256, 0, 4)
    base: dict[str, Any] = dict(
        window_size=512,
        num_speculative_tokens=3,
        index_width=None,
        num_decode_tokens=4,
        num_query_per_req=None,
        query_start_loc=qsl,
        num_reqs=2,
    )
    for key, val in (("index_width", 0), ("index_width", 256), ("num_decode_tokens", -1), ("num_query_per_req", 0)):
        with pytest.raises(ValueError, match=key):
            ds._resolve_launch_dims(**(base | {key: val}))


def _triton_math_ctx():
    if HAS_TRITON:
        return nullcontext()
    math_stub = SimpleNamespace(
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length(),
    )
    return patch.object(ds, "triton", math_stub)


def test_prepare_outputs_and_capacity_clamping():
    base: dict[str, Any] = dict(
        device=torch.device("cpu"),
        use_logical=False,
        num_reqs=2,
        num_rows=8,
        index_width=640,
        num_query_per_req=4,
        max_num_reqs=4,
        indices_output=None,
        lens_output=None,
    )
    with _triton_math_ctx():
        out_slots, out_lens, padded, num_slots = ds._prepare_outputs(**base)
        assert out_slots.shape == (8, 1, 640) and out_slots.dtype == torch.int32
        assert out_lens.shape == (8,) and out_lens.dtype == torch.int64 and (padded, num_slots) == (8, 4)

        full_slots = torch.empty((16, 1, 640), dtype=torch.int32)
        out_slots, out_lens, padded, num_slots = ds._prepare_outputs(
            **(base | {"use_logical": True, "indices_output": full_slots})
        )
        assert out_slots is full_slots and out_lens.shape == (16, 1) and out_lens.dtype == torch.int32
        assert (padded, num_slots) == (16, 4)

        active_slots = torch.empty((8, 1, 640), dtype=torch.int32)
        with pytest.warns(UserWarning, match="pad-row cleanup is disabled"):
            _, _, padded, num_slots = ds._prepare_outputs(**(base | {"indices_output": active_slots}))
        assert (padded, num_slots) == (8, 4)

        short_lens = torch.empty((12,), dtype=torch.int64)
        _, out_lens, padded, num_slots = ds._prepare_outputs(
            **(base | {"indices_output": full_slots, "lens_output": short_lens})
        )
        assert out_lens is short_lens and (padded, num_slots) == (12, 4)

        _, _, padded, num_slots = ds._prepare_outputs(
            **(
                base
                | {
                    "num_rows": 20,
                    "max_num_reqs": 2,
                    "indices_output": torch.empty((20, 1, 640), dtype=torch.int32),
                    "lens_output": torch.empty((20,), dtype=torch.int64),
                }
            )
        )
        assert (padded, num_slots) == (20, 5)

        for bad in (
            torch.empty((8, 1, 640), dtype=torch.int64),
            torch.empty((8, 2, 640), dtype=torch.int32),
            torch.empty((16, 1, 640), dtype=torch.int32)[::2],
            torch.empty((4, 1, 640), dtype=torch.int32),
        ):
            with pytest.raises(ValueError, match="indices_output"):
                ds._prepare_outputs(**(base | {"max_num_reqs": None, "indices_output": bad}))
        for bad in (
            torch.empty((8,), dtype=torch.float32),
            torch.empty((8, 2), dtype=torch.int64),
            torch.empty((16,), dtype=torch.int64)[::2],
            torch.empty((4,), dtype=torch.int64),
        ):
            with pytest.raises(ValueError, match="lens_output"):
                ds._prepare_outputs(
                    **(base | {"max_num_reqs": None, "indices_output": active_slots, "lens_output": bad})
                )


def test_kernel_get_warmup_keys_modes_and_clamping():
    kernel = ds.DsparkSwaIndicesKernel()
    with _triton_math_ctx():
        for bt_width, expected_stride in ((1, 1), (10, 2), (16, 16), (1024, 16)):
            (key,) = kernel.get_warmup_keys(
                window_size=512,
                block_size=96,
                index_width=640,
                block_table_width=bt_width,
                num_speculative_tokens=3,
                output_mode=ds.OUTPUT_MODE_PHYSICAL,
            )
            assert key.bt_stride == expected_stride
            assert (key.block_size, key.index_w, key.block_w, key.q_pow2) == (96, 640, 1024, 4)
            assert key.use_logical_indices is False and key.lens_dtype == torch.int64
            if bt_width == 1024:
                phys_inputs = kernel.warmup_inputs(key)
                assert phys_inputs["out_lens"].shape == (1,) and phys_inputs["out_lens"].dtype == torch.int64
                assert phys_inputs["out_slots"].shape == (1, 1, 640)
                assert phys_inputs["out_slots"].strides == (640, 640, 1)
                assert phys_inputs["block_table"].strides == (expected_stride, 1)
                assert phys_inputs["USE_LOGICAL_INDICES"] is False
                assert phys_inputs["BT_WIN_POW2"] == key.bt_win_pow2 == 16
                assert (phys_inputs["INDEX_W"], phys_inputs["BLOCK_W"], phys_inputs["BLOCK_SIZE"]) == (640, 1024, 96)

        (log_key,) = kernel.get_warmup_keys(
            window_size=8192,
            block_size=96,
            index_width=8320,
            block_table_width=1024,
            num_speculative_tokens=31,
            output_mode=ds.OUTPUT_MODE_LOGICAL,
        )
        assert (log_key.block_size, log_key.bt_win_pow2, log_key.bt_stride) == (1, 1, 1)
        assert (log_key.index_w, log_key.block_w, log_key.q_pow2) == (8320, 1024, ds._MAX_Q_TILE)
        assert log_key.use_logical_indices is True and log_key.lens_dtype == torch.int32
        log_inputs = kernel.warmup_inputs(log_key)
        assert log_inputs["out_lens"].shape == (1, 1) and log_inputs["out_lens"].dtype == torch.int32
        assert log_inputs["out_slots"].shape == (1, 1, 8320)
        assert log_inputs["out_slots"].strides == (8320, 8320, 1)
        assert log_inputs["block_table"].strides == (1, 1)
        assert log_inputs["USE_LOGICAL_INDICES"] is True
        assert log_inputs["BT_WIN_POW2"] == 1
        assert (log_inputs["INDEX_W"], log_inputs["BLOCK_W"], log_inputs["BLOCK_SIZE"]) == (8320, 1024, 1)

        (small_key,) = kernel.get_warmup_keys(
            window_size=128,
            block_size=128,
            index_width=256,
            block_table_width=16,
            num_speculative_tokens=3,
            output_mode=ds.OUTPUT_MODE_PHYSICAL,
            lens_dtype=torch.int32,
        )
        assert (small_key.block_w, small_key.lens_dtype) == (256, torch.int32)

        (non_pow2_key,) = kernel.get_warmup_keys(
            window_size=252,
            block_size=16,
            index_width=384,
            block_table_width=32,
            num_speculative_tokens=4,
            output_mode=ds.OUTPUT_MODE_PHYSICAL,
        )
        assert (non_pow2_key.index_w, non_pow2_key.block_w) == (384, 512)


def test_large_q_len_exceeding_nqp_launch_and_width_contract():
    class _NpuBuf:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._tensor = tensor
            self.device = torch.device("npu", 0)
            self.dtype = tensor.dtype
            self.ndim = tensor.ndim
            self.shape = tensor.shape

        def stride(self, *args: int) -> Any:
            return self._tensor.stride(*args)

        def is_contiguous(self) -> bool:
            return self._tensor.is_contiguous()

        def contiguous(self) -> Any:
            return self

        def __getitem__(self, item: Any) -> torch.Tensor:
            return self._tensor[item]

    def _npu_buf(tensor: torch.Tensor) -> Any:
        return _NpuBuf(tensor)

    qsl = torch.tensor([0, 20], dtype=torch.int32)
    seq_lens = torch.tensor([220], dtype=torch.int32)
    slots_backing = torch.empty((20, 1, 128), dtype=torch.int32)
    lens_backing = torch.empty((20, 1), dtype=torch.int32)
    recorded: dict[str, Any] = {}

    def _capture_launch(**kwargs: Any) -> None:
        recorded.update(kwargs)

    with (
        _triton_math_ctx(),
        patch.object(ds, "HAS_TRITON", True),
        patch.object(ds, "init_device_properties_triton"),
        patch.object(ds, "get_vectorcore_num", return_value=40),
        patch.object(ds, "_DSPARK_SWA_INDICES_KERNEL", side_effect=_capture_launch),
    ):
        out_slots, out_lens = ds.build_dspark_swa_indices_triton(
            None,
            num_speculative_tokens=3,
            window_size=124,
            block_size=1,
            query_start_loc=_npu_buf(qsl),
            seq_lens=_npu_buf(seq_lens),
            num_decode_tokens=20,
            indices_output=_npu_buf(slots_backing),
            lens_output=_npu_buf(lens_backing),
            output_mode=ds.OUTPUT_MODE_LOGICAL,
        )

    assert out_slots.shape == (20, 1, 128)
    assert out_lens.shape == (20, 1)
    assert recorded["INDEX_W"] == 128
    assert recorded["WINDOW_SIZE"] == 124
    assert recorded["num_query_per_req"] == 4
    assert recorded["num_rows"] == 20
    assert recorded["num_rows_padded"] == 20
    assert recorded["num_slots"] == 5

    # When num_decode_tokens < qsl[num_reqs], num_rows bounds kernel active writes.
    recorded.clear()
    trunc_slots = torch.empty((12, 1, 128), dtype=torch.int32)
    trunc_lens = torch.empty((12, 1), dtype=torch.int32)
    with (
        _triton_math_ctx(),
        patch.object(ds, "HAS_TRITON", True),
        patch.object(ds, "init_device_properties_triton"),
        patch.object(ds, "get_vectorcore_num", return_value=40),
        patch.object(ds, "_DSPARK_SWA_INDICES_KERNEL", side_effect=_capture_launch),
    ):
        out_slots, out_lens = ds.build_dspark_swa_indices_triton(
            None,
            num_speculative_tokens=3,
            window_size=124,
            block_size=1,
            query_start_loc=_npu_buf(qsl),
            seq_lens=_npu_buf(seq_lens),
            num_decode_tokens=12,
            indices_output=_npu_buf(trunc_slots),
            lens_output=_npu_buf(trunc_lens),
            output_mode=ds.OUTPUT_MODE_LOGICAL,
        )
    assert out_slots.shape == (12, 1, 128)
    assert out_lens.shape == (12, 1)
    assert recorded["num_rows"] == 12
    assert recorded["num_rows_padded"] == 12


@pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")
@pytest.mark.parametrize("use_logical", [True, False], ids=["logical", "physical"])
def test_kernel_tail_window_and_num_rows_oob_guard(use_logical: bool):
    """Execute the real Triton kernel via Triton interpreter to verify tail windowing and num_rows OOB masking."""
    interpreter = pytest.importorskip("triton.runtime.interpreter")
    kernel_fn = getattr(ds._dspark_swa_indices_kernel, "fn", None)
    if kernel_fn is None:
        pytest.skip("Triton kernel does not expose .fn for interpreter execution")
    interp = interpreter.InterpretedFunction(kernel_fn)

    qsl = torch.tensor([0, 20, 24], dtype=torch.int32)
    seq_lens = torch.tensor([220, 50], dtype=torch.int32)
    bt = torch.arange(64, dtype=torch.int32).view(2, 32)
    index_w, block_size = 128, 1 if use_logical else 16
    block_w = ds._compute_eff_block_w(index_w)
    bt_win = ds._compute_bt_win_pow2(block_w, block_size, use_logical)
    q_pow2 = ds._compute_q_pow2(3)
    bt_arg = qsl if use_logical else bt
    num_blocks = 1 if use_logical else int(bt.shape[1])

    # 1. Tail-anchored window: window_size=124, q_len=20, seq_len=220, INDEX_W=128
    #    must preserve all 20 current-chunk queries [200, 220) -> visible range [92, 220).
    out_slots = torch.full((24, 1, index_w), -99, dtype=torch.int32)
    out_lens = torch.full((24,), -99, dtype=torch.int32)
    interp[(4,)](
        bt_arg,
        bt_arg.stride(0),
        qsl,
        seq_lens,
        out_slots,
        out_lens,
        num_blocks,
        2,
        24,
        24,
        4,
        6,
        WINDOW_SIZE=124,
        BLOCK_SIZE=block_size,
        INDEX_W=index_w,
        BLOCK_W=block_w,
        BT_WIN_POW2=bt_win,
        Q_POW2=q_pow2,
        USE_LOGICAL_INDICES=use_logical,
    )
    assert torch.all(out_lens[:20] == 128)
    assert torch.all(out_lens[20:] == 50)
    tail_pos = torch.arange(92, 220, dtype=torch.int32)
    expected_req0 = tail_pos if use_logical else bt[0, tail_pos // 16] * 16 + (tail_pos % 16)
    assert torch.equal(out_slots[0, 0], expected_req0)
    assert torch.equal(out_slots[19, 0], expected_req0)
    assert torch.all(out_slots[20, 0, 50:] == -1)

    # 2. OOB guard + pad cleanup when qsl[num_reqs]=24 > num_rows=12 and num_rows_padded=16.
    sentinel = 1234567
    slots_backing = torch.full((20 * index_w,), sentinel, dtype=torch.int32)
    lens_backing = torch.full((20,), sentinel, dtype=torch.int32)
    slots_view = slots_backing[: 16 * index_w].view(16, 1, index_w)
    lens_view = lens_backing[:16]
    interp[(4,)](
        bt_arg,
        bt_arg.stride(0),
        qsl,
        seq_lens,
        slots_view,
        lens_view,
        num_blocks,
        2,
        12,
        16,
        4,
        4,
        WINDOW_SIZE=124,
        BLOCK_SIZE=block_size,
        INDEX_W=index_w,
        BLOCK_W=block_w,
        BT_WIN_POW2=bt_win,
        Q_POW2=q_pow2,
        USE_LOGICAL_INDICES=use_logical,
    )
    assert torch.equal(slots_view[:12], out_slots[:12])
    assert torch.equal(lens_view[:12], out_lens[:12])
    assert torch.all(slots_view[12:16] == -1)
    assert torch.all(lens_view[12:16] == 0)
    assert torch.all(slots_backing[16 * index_w :] == sentinel)
    assert torch.all(lens_backing[16:] == sentinel)
