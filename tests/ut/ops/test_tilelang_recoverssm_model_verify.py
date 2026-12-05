# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

if "tilelang" not in sys.modules:
    _tl = ModuleType("tilelang")
    _tl_lang = ModuleType("tilelang.language")
    _tl.language = _tl_lang
    sys.modules["tilelang"] = _tl
    sys.modules["tilelang.language"] = _tl_lang

from vllm_ascend.ops.tilelang.qwen.gdn_recoverssm import _launch as launch_mod
from vllm_ascend.ops.tilelang.qwen.gdn_recoverssm import _verify_bf16_model as model_verify


def _load_model_verify_kernel(monkeypatch, module_name="_kernel_test"):
    package = model_verify.__package__
    triton = ModuleType("triton")
    triton.jit = lambda function: function
    language = ModuleType("triton.language")
    language.constexpr = object()
    triton.language = language
    triton_utils = ModuleType("vllm.triton_utils")
    triton_utils.triton = triton
    triton_utils.tl = language
    cube = ModuleType(f"{package}._verify_bf16_cube")
    cube.build_pipeline = Mock(side_effect=lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw))
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    monkeypatch.setitem(sys.modules, cube.__name__, cube)
    path = Path(model_verify.__file__).with_name("_verify_bf16_pack.py")
    spec = importlib.util.spec_from_file_location(f"{package}.{module_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, cube


def test_workspace_isolated_by_stream_and_capture_with_dense_qk(monkeypatch):
    module, _ = _load_model_verify_kernel(monkeypatch, "_workspace_test")

    device = torch.device("cpu")
    with module._workspace(device, 7, 2, False) as eager:
        assert eager[0].shape == (16, 8, 128)
        assert eager[4].shape == (12,)
    with module._workspace(device, 7, 1, False) as reused:
        assert reused is eager
    with module._workspace(device, 9, 2, False) as other_stream:
        assert other_stream[0].data_ptr() != eager[0].data_ptr()
    with module._workspace(device, 7, 4, False) as grown:
        assert grown[0].shape == (32, 8, 128)
        assert grown[4].shape == (20,)
    with (
        module._workspace(device, 7, 4, True) as first_capture,
        module._workspace(device, 7, 4, True) as second_capture,
    ):
        assert len({buffers[0].data_ptr() for buffers in (grown, first_capture, second_capture)}) == 3


def _inputs(rows, tokens):
    mixed = torch.empty((1, tokens, 40, 128), dtype=torch.bfloat16, device="meta")
    gates = torch.empty((tokens, 48), dtype=torch.bfloat16, device="meta")
    checkpoint = torch.empty((73, 28, 128, 128), dtype=torch.bfloat16, device="meta")[:, :24]
    q, k, v = mixed.split((8, 8, 24), dim=2)
    a, b = gates.split(24, dim=1)
    return dict(
        A_log=torch.empty((24,), dtype=torch.float32, device="meta"),
        a=a,
        b=b,
        dt_bias=torch.empty((24,), dtype=torch.bfloat16, device="meta"),
        q=q,
        k=k,
        v=v,
        checkpoint_state=checkpoint,
        replay_cache=torch.empty((73, 24, 4, 257), dtype=torch.float32, device="meta"),
        query_start_loc=torch.empty((rows + 1,), dtype=torch.int32, device="meta"),
        state_indices=torch.empty((rows, 4), dtype=torch.int32, device="meta")[:, 0],
        spec_query_len=4,
        out=torch.empty(v.shape, dtype=v.dtype, device="meta"),
    )


@pytest.fixture
def model_launcher(monkeypatch):
    launch = Mock(side_effect=lambda **kwargs: kwargs["out"])
    monkeypatch.setattr(model_verify, "is_npu_device", lambda device: True)
    monkeypatch.setattr(model_verify, "_run_model_verify", launch)
    return launch


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 20, 23, 31, 32, 33, 63, 64, 65, 127, 129])
def test_model_verify_preserves_unpadded_shape(model_launcher, rows):
    inputs = _inputs(rows, 4 * rows - 1)
    z = inputs["v"]
    weight = torch.empty((128,), dtype=torch.bfloat16, device="meta")
    out = model_verify.verify_model(**inputs, z=z, norm_weight=weight, norm_eps=1e-6)
    assert out is inputs["out"]
    model_launcher.assert_called_once()
    args = model_launcher.call_args.kwargs
    assert args["state_indices"] is inputs["state_indices"]
    assert args["query_start_loc"] is inputs["query_start_loc"]
    assert args["q"] is inputs["q"]
    assert not z.is_contiguous()
    assert args["z"].shape == z.shape
    assert args["z"].is_contiguous()
    assert args["norm_weight"] is weight
    assert args["norm_eps"] == 1e-6


@pytest.mark.parametrize("rows", [0, 1, 33])
def test_empty_verify_skips_kernel(model_launcher, rows):
    inputs = _inputs(rows, 0)
    assert model_verify.verify_model(**inputs) is inputs["out"]
    model_launcher.assert_not_called()


def test_model_verify_without_norm(model_launcher):
    inputs = _inputs(17, 67)
    assert model_verify.verify_model(**inputs) is inputs["out"]
    assert model_launcher.call_args.kwargs["norm_weight"] is None
    assert model_launcher.call_args.kwargs["norm_eps"] is None


def test_unsupported_model_layout_and_norm_raise_before_launch(model_launcher):
    inputs = _inputs(33, 131)
    with pytest.raises(ValueError, match="Verify layout"):
        model_verify.verify_model(**(inputs | {"spec_query_len": 5}))
    with pytest.raises(ValueError, match="Verify layout"):
        model_verify.verify_model(**(inputs | {"use_qk_l2norm_in_kernel": False}))
    with pytest.raises(ValueError, match="Fused gated RMSNorm"):
        model_verify.verify_model(**inputs, z=inputs["v"], norm_eps=1e-6)
    # Reject broadcast / overlapping v token stride that would underflow uint32 G2U stride.
    bad_v = torch.empty((1, 1, 24, 128), dtype=torch.bfloat16, device="meta").expand(1, 131, 24, 128)
    with pytest.raises(ValueError, match="Verify layout"):
        model_verify.verify_model(**(inputs | {"v": bad_v}))
    model_launcher.assert_not_called()


def test_model_verify_supports_silu_and_fp32_norm_weight(model_launcher):
    inputs = _inputs(16, 64)
    z = inputs["v"].contiguous()
    weight_fp32 = torch.empty((128,), dtype=torch.float32, device="meta")
    out = model_verify.verify_model(**inputs, z=z, norm_weight=weight_fp32, norm_eps=1e-6, norm_activation="silu")
    assert out is inputs["out"]
    assert model_launcher.call_args.kwargs["norm_activation"] == "silu"
    assert model_launcher.call_args.kwargs["z"] is z
    assert model_launcher.call_args.kwargs["norm_weight"] is weight_fp32


def test_model_verify_accepts_prepared_inputs_and_step_meta(model_launcher):
    inputs = _inputs(17, 67)
    exp = torch.empty_like(inputs["A_log"])
    pages = torch.empty((17, 2), device="meta", dtype=torch.int32)
    step_meta = torch.empty((35, 4), device="meta", dtype=torch.int32)
    model_verify.verify_model(**inputs, exp_a_log=exp, page_table=pages, step_meta=step_meta)
    assert model_launcher.call_args.kwargs["exp_a_log"] is exp
    assert model_launcher.call_args.kwargs["page_table"] is pages
    assert model_launcher.call_args.kwargs["step_meta"] is step_meta


def test_model_verify_checks_prepared_page_table_and_step_meta(model_launcher):
    inputs = _inputs(17, 67)
    table = torch.empty((16, 2), device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="page table"):
        model_verify.verify_model(**inputs, page_table=table)
    bad_meta = torch.empty((34, 4), device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="step_meta"):
        model_verify.verify_model(**inputs, step_meta=bad_meta)
    model_launcher.assert_not_called()


def test_verify_bf16_routes_l2norm_calls_directly(model_launcher):
    inputs = _inputs(20, 72)
    out = model_verify.verify_model(
        inputs["A_log"],
        inputs["a"],
        inputs["b"],
        inputs["dt_bias"],
        inputs["q"],
        inputs["k"],
        inputs["v"],
        checkpoint_state=inputs["checkpoint_state"],
        replay_cache=inputs["replay_cache"],
        query_start_loc=inputs["query_start_loc"],
        state_indices=inputs["state_indices"],
        spec_query_len=4,
        out=inputs["out"],
    )
    assert out is inputs["out"]
    model_launcher.assert_called_once()


def test_get_kernel_reuses_cache_across_dynamic_rows_and_tokens(monkeypatch):
    module, cube = _load_model_verify_kernel(monkeypatch, "_cache_test")
    state_stride = 28 * 128 * 128
    replay_stride = 24 * 4 * 257
    value_stride = 40 * 128

    # Different (rows, tokens) in the same prefetch_state bucket share one compiled kernel.
    k_small_1 = module._get_kernel(73, state_stride, replay_stride, value_stride, 1e-6, 1 > 8, "sigmoid", False)
    k_small_8 = module._get_kernel(73, state_stride, replay_stride, value_stride, 1e-6, 8 > 8, "sigmoid", False)
    assert k_small_1 is k_small_8
    assert cube.build_pipeline.call_count == 1

    k_large_9 = module._get_kernel(73, state_stride, replay_stride, value_stride, 1e-6, 9 > 8, "sigmoid", False)
    k_large_64 = module._get_kernel(73, state_stride, replay_stride, value_stride, 1e-6, 64 > 8, "sigmoid", False)
    assert k_large_9 is k_large_64
    assert k_large_9 is not k_small_1
    assert cube.build_pipeline.call_count == 2
    assert cube.build_pipeline.call_args.kwargs["prefetch_state"] is True


def test_prepare_verify_step_meta_boundary_checks(monkeypatch):
    module, _ = _load_model_verify_kernel(monkeypatch, "_meta_test")
    monkeypatch.setattr(model_verify, "is_npu_device", lambda device: True)
    monkeypatch.setitem(sys.modules, f"{model_verify.__package__}._model_verify_kernel", module)
    state_stride = 24 * 128 * 128

    # rows=0, tokens=0 returns a zeroed [1, 4] metadata tensor without launching Triton.
    empty_meta = model_verify.prepare_verify_step_meta(
        torch.zeros((1,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.int32),
        pages=16,
        state_stride=state_stride,
        tokens=0,
    )
    assert empty_meta.shape == (1, 4)
    assert int(empty_meta[0, 0]) == 0

    # rows>0, tokens=0 zeroes active count and marks all row mappings as -1.
    zero_tok_meta = model_verify.prepare_verify_step_meta(
        torch.zeros((5,), dtype=torch.int32),
        torch.zeros((4,), dtype=torch.int32),
        pages=16,
        state_stride=state_stride,
        tokens=0,
    )
    assert zero_tok_meta.shape == (9, 4)
    assert int(zero_tok_meta[0, 0]) == 0
    assert torch.equal(zero_tok_meta[5:, 0], torch.full((4,), -1, dtype=torch.int32))

    # rows=0 with tokens>0 is rejected.
    with pytest.raises(ValueError, match="step metadata"):
        model_verify.prepare_verify_step_meta(
            torch.zeros((1,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            pages=16,
            state_stride=state_stride,
            tokens=1,
        )

    # pages * (state_stride // 128) >= 2**31 is rejected to prevent int32 row-offset overflow.
    overflow_pages = (2**31 // (state_stride // 128)) + 1
    with pytest.raises(ValueError, match="step metadata"):
        model_verify.prepare_verify_step_meta(
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            pages=overflow_pages,
            state_stride=state_stride,
            tokens=4,
        )


def test_run_model_verify_launches_pure_tilelang_and_drains_task_queue(monkeypatch):
    """Pure TileLang Verify launches step_meta, pack, and cube via launch_prebuilt with TaskQueue drain."""
    module, _ = _load_model_verify_kernel(monkeypatch, "_stream_order_test")
    events: list[str] = []

    def _make_kernel(tag: str):
        class _FakeAdapter:
            def _forward_from_prebuild_lib(self, *args, stream=None):
                events.append(f"{tag}:{stream}")

        return SimpleNamespace(adapter=_FakeAdapter())

    stream_calls = iter([101, 202, 203, 204])
    fake_npu = SimpleNamespace(
        current_stream=lambda device=None: SimpleNamespace(npu_stream=next(stream_calls)),
        is_current_stream_capturing=lambda: True,
        current_device=lambda: 0,
    )
    monkeypatch.setattr(
        module, "_get_step_meta_kernel", lambda has_pt, platform="A3": _make_kernel(f"step_meta_pt{int(has_pt)}")
    )
    monkeypatch.setattr(
        module,
        "_get_pack_kernel",
        lambda exp, a_bf16=False, b_bf16=False, platform="A3": _make_kernel(
            f"pack_exp{int(exp)}_a{int(a_bf16)}_b{int(b_bf16)}"
        ),
    )
    monkeypatch.setattr(module, "_get_kernel", lambda *args, **kwargs: _make_kernel("cube"))
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    fake_torch_npu = SimpleNamespace(
        _C=SimpleNamespace(
            _npu_getCurrentRawStream=lambda dev: (events.append(f"drain:{dev}"), 303)[1]
        )
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(module, "launch_prebuilt", launch_mod.launch_prebuilt)

    rows, tokens, pages = 2, 8, 8
    out = torch.empty((1, tokens, 24, 128), dtype=torch.bfloat16)
    module.run_model_verify(
        torch.zeros((24,), dtype=torch.float32),
        torch.zeros((1, tokens, 24), dtype=torch.bfloat16),
        torch.zeros((1, tokens, 24), dtype=torch.bfloat16),
        torch.zeros((24,), dtype=torch.bfloat16),
        torch.zeros((1, tokens, 8, 128), dtype=torch.bfloat16),
        torch.zeros((1, tokens, 8, 128), dtype=torch.bfloat16),
        torch.zeros((1, tokens, 24, 128), dtype=torch.bfloat16),
        checkpoint_state=torch.zeros((pages, 24, 128, 128), dtype=torch.bfloat16),
        replay_cache=torch.zeros((pages, 24, 4, 257), dtype=torch.float32),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        state_indices=torch.tensor([1, 2], dtype=torch.int32),
        out=out,
        z=None,
        norm_weight=None,
        norm_eps=None,
        exp_a_log=None,
        page_table=None,
        step_meta=None,
    )
    assert events == [
        "drain:0",
        "step_meta_pt0:303",
        "drain:0",
        "pack_exp0_a0_b1:303",
        "drain:0",
        "cube:303",
    ]
