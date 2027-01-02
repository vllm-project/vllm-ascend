# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""apply_top_k_top_p behavior through the triton override table entry.

Moved from tests/ut/test_triton_kernel_overrides.py: these cases target
``vllm_ascend.worker.v2.sample.apply_top_k_top_p``, not the override table
itself (covered there by signature/registration contract tests).
"""

from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

import vllm_ascend.worker.v2.sample.apply_top_k_top_p as topk_topp_impl_module
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.tilelang import top_k_top_p_sampler as sampler
from vllm_ascend.triton_kernel_overrides import _TOP_K_TOP_P_TARGET, TRITON_KERNEL_OVERRIDES


def _disable_npu_top_k_top_p(monkeypatch):
    """Route the default branch to the reference implementation on CPU."""
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", False)


@pytest.mark.parametrize("mask_value", [float("-inf"), -100.0])
def test_topk_topp_empty_batch_skips_backends(monkeypatch, mask_value):
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TILELANG", True)
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    unexpected = Mock(side_effect=AssertionError("empty batch reached a sampling backend"))
    monkeypatch.setattr(sampler, "try_apply_top_k_top_p", unexpected)
    monkeypatch.setattr(topk_topp_impl_module, "_apply_top_k_top_p_npu", unexpected)
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_pytorch", unexpected)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    logits = torch.empty(0, 64)
    k = torch.empty(0, dtype=torch.int32)
    p = torch.empty(0)
    assert impl(logits, k, p, mask_value=mask_value) is logits


def test_topk_topp_custom_mask_value_no_topk_no_topp_returns_logits(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, float("-inf"), 2.0]])
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits.clone(), None, None, mask_value=-100.0)
    # No top-k/top-p means no masked positions; legitimate -inf entries
    # must survive the fill-value rewrite.
    assert out.tolist() == [[4.0, 1.0, float("-inf"), 2.0]]


@pytest.mark.parametrize("style", ["positional", "keyword"])
def test_topk_topp_custom_mask_value_fills_masked_positions(style, monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, 3.0, 2.0]])
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    if style == "positional":
        out = impl(logits.clone(), k, None, -100.0)
    else:
        out = impl(logits.clone(), k, None, mask_value=-100.0)
    # Top-2 keeps 4.0 and 3.0; the masked positions carry the fill value.
    assert out.tolist() == [[4.0, -100.0, 3.0, -100.0]]


def test_topk_topp_custom_mask_value_kept_vs_masked_input_neginf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    # Row 0: k covers the whole row, so the input -inf survives top-k
    # and must stay -inf -- the fill value is only for positions the
    # filter masks. Row 1: no input -inf; the masked positions take the
    # fill value. Row 2: k=3 keeps 4.0, 3.0, and 1.0, so the filter
    # masks the input -inf -- it takes the fill value like upstream's
    # Triton kernel, which never checks what a masked position held.
    logits = torch.tensor(
        [
            [4.0, 1.0, float("-inf"), 3.0],
            [4.0, 1.0, 3.0, 2.0],
            [4.0, 1.0, float("-inf"), 3.0],
        ]
    )
    k = torch.tensor([4, 2, 3], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits.clone(), k, None, mask_value=-100.0)
    assert out.tolist() == [
        [4.0, 1.0, float("-inf"), 3.0],
        [4.0, -100.0, 3.0, -100.0],
        [4.0, 1.0, -100.0, 3.0],
    ]


def test_topk_topp_custom_mask_value_top_p_masks_input_neginf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    # A masked -inf takes the fill value on a valid row. A row with
    # no valid token must never gain a finite logit.
    neginf = float("-inf")
    logits = torch.tensor([[4.0, 1.0, neginf, 3.0], [neginf] * 4, [4.0, 1.0, 2.0, 3.0]])
    original = logits.clone()
    p = torch.full((3,), 0.5)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits, None, p, mask_value=-100.0)
    filtered = [4.0, -100.0, -100.0, -100.0]
    assert out.tolist() == [filtered, [neginf] * 4, filtered]
    assert torch.equal(logits, original)


def test_topk_topp_registered_entry_returns_tilelang_result(monkeypatch):
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TILELANG", True)
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    logits = torch.arange(64, dtype=torch.float32).unsqueeze(0)
    p = torch.tensor([0.95])
    tilelang = Mock(return_value=logits.masked_fill(logits < 61, float("-inf")))
    npu = Mock()
    monkeypatch.setattr(sampler, "try_apply_top_k_top_p", tilelang)
    monkeypatch.setattr(topk_topp_impl_module, "_apply_top_k_top_p_npu", npu)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    assert impl(logits, None, p) is tilelang.return_value
    tilelang.assert_called_once_with(logits, None, p)
    npu.assert_not_called()


@pytest.mark.parametrize("wide_k", [True, False], ids=["int64-k", "fp16-logits-fp32-p"])
def test_topk_topp_incompatible_npu_dtypes_preserve_inputs(monkeypatch, wide_k):
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TILELANG", True)
    kernel = Mock(vocab_size=4)
    monkeypatch.setattr(sampler.TopKTopPKernel, "_by_device", {torch.device("cpu"): kernel})
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    native = Mock(side_effect=AssertionError("incompatible dtypes reached CANN"))
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", native)
    neginf = float("-inf")
    if wide_k:
        # Narrowing the last k to INT32 would wrap it to 1 and drop valid tokens.
        logits = torch.tensor([[4.0, 1.0, 3.0, 2.0]]).repeat(3, 1)
        k, p = torch.tensor([2, 0, 2**32 + 1], dtype=torch.int64), None
        expected = [[4.0, neginf, 3.0, neginf], [4.0, 1.0, 3.0, 2.0], [4.0, 1.0, 3.0, 2.0]]
    else:
        # Rounding p to FP16 gives 0.5, which would discard one of the two tied maxima.
        logits = torch.tensor([[0.0, -20.0, 0.0, -20.0]], dtype=torch.float16)
        k, p = None, torch.tensor([0.5001], dtype=torch.float32)
        expected = [[0.0, neginf, 0.0, neginf]]
    original = logits.clone()
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits, k, p)
    kernel.run.assert_not_called()
    assert out.dtype == logits.dtype
    assert out.tolist() == expected
    assert torch.equal(logits, original)


def test_topk_topp_default_mask_value_forwards_to_npu_operator(monkeypatch):
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    fake_op = MagicMock(return_value=torch.zeros(1, 4))
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_op)
    logits = torch.zeros(1, 4)
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits, k, None, has_topp_only_rows=False)
    fake_op.assert_called_once_with(logits, k=k, p=None)
    assert out is fake_op.return_value
    # The pre-existing no-masking early exit still bypasses the operator.
    same = impl(logits, None, None)
    fake_op.assert_called_once()
    assert same is logits


def test_topk_topp_default_mask_value_masks_with_neg_inf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    # The sampler's own calling style: keyword ``has_topp_only_rows`` only.
    logits = torch.tensor([[4.0, 1.0, 3.0, 2.0]])
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits.clone(), k, None, has_topp_only_rows=False)
    assert out.tolist() == [[4.0, float("-inf"), 3.0, float("-inf")]]


@pytest.mark.parametrize(
    "device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P, None]
)
def test_top_k_top_p_capability_dispatch(device_type, monkeypatch):
    """Only A5 can register a TileLang kernel. Without one, preserve the native fallback.

    Loaded through an isolated module copy so the implementation already
    imported by other tests in this process is not changed.
    """
    import importlib
    import importlib.util
    from types import SimpleNamespace

    from vllm_ascend.device.hardware_profile import get_hardware_profile

    shared = importlib.import_module("vllm_ascend.worker.v2.sample.apply_top_k_top_p")
    spec = importlib.util.spec_from_file_location("_top_k_top_p_dispatch_test", shared.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    profile = (
        get_hardware_profile(device_type) if device_type is not None else SimpleNamespace(supports=lambda _: False)
    )
    with (
        patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile", return_value=profile),
        patch("vllm_ascend.ops.tilelang.HAS_TILELANG", True),
    ):
        spec.loader.exec_module(module)

    monkeypatch.setattr(sampler, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(sampler, "HAS_TILELANG", True)
    monkeypatch.setattr(sampler, "HAS_TRITON", True)
    monkeypatch.setattr(sampler, "find_spec", lambda _: object())
    monkeypatch.setattr(sampler.TopKTopPKernel, "_by_device", {})
    with patch("vllm_ascend.triton_kernel_overrides.kernels_registered", return_value=True):
        assert sampler._sampling_enabled() is (device_type == AscendDeviceType.A5)
    fake_npu = Mock()
    fake_pytorch = Mock()
    monkeypatch.setattr(module, "_apply_top_k_top_p_npu", fake_npu)
    monkeypatch.setattr(module, "_apply_top_k_top_p_pytorch", fake_pytorch)

    module.apply_top_k_top_p(torch.zeros(2, 8), torch.tensor([4, 4]), None)

    if device_type is None:
        fake_pytorch.assert_called_once()
        fake_npu.assert_not_called()
    else:
        fake_npu.assert_called_once()
        fake_pytorch.assert_not_called()
