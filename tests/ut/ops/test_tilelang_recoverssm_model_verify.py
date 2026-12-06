# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang_recoverssm import dispatch, model_verify


def test_workspace_isolated_by_stream_and_capture_with_dense_qk(monkeypatch):
    package = model_verify.__package__
    triton = ModuleType("triton")
    triton.jit = lambda function: function
    language = ModuleType("triton.language")
    language.constexpr = object()
    triton.language = language
    triton_utils = ModuleType("vllm.triton_utils")
    triton_utils.triton = triton
    triton_utils.tl = language
    cube = ModuleType(f"{package}._model_cube")
    cube.build_pipeline = Mock()
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    monkeypatch.setitem(sys.modules, cube.__name__, cube)
    path = Path(model_verify.__file__).with_name("_model_verify_kernel.py")
    spec = importlib.util.spec_from_file_location(f"{package}._workspace_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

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
    monkeypatch.setattr(model_verify, "_is_a3", lambda device: True)
    monkeypatch.setattr(dispatch, "_is_a3", lambda device: True)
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


def test_wrap_verify_routes_model_l2norm_calls_to_verify_model(model_launcher):
    inputs = _inputs(20, 72)
    fallback = Mock()
    wrapped = dispatch.wrap_verify(fallback)
    out = wrapped(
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
    fallback.assert_not_called()
