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
from vllm_ascend.triton_kernel_overrides import _TOP_K_TOP_P_TARGET, TRITON_KERNEL_OVERRIDES


def _disable_npu_top_k_top_p(monkeypatch):
    """Route the default branch to the reference implementation on CPU."""
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", False)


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
    # Top-p alone: the sentinel standing in for the input -inf carries
    # zero probability, so the filter masks it like any other tail
    # token and it takes the fill value; only the top logit survives.
    logits = torch.tensor([[4.0, 1.0, float("-inf"), 3.0]])
    p = torch.tensor([0.5], dtype=torch.float32)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    out = impl(logits.clone(), None, p, mask_value=-100.0)
    assert out.tolist() == [[4.0, -100.0, -100.0, -100.0]]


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


def test_topk_topp_pure_p_tilelang_path_only_owns_top_p_only_calls(monkeypatch):
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TILELANG", True)
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", False)
    from vllm_ascend.ops.tilelang import top_p_only_sampler

    sentinel = object()
    calls = []

    def fake_top_p_only(logits, top_p):
        calls.append(top_p)
        return sentinel

    monkeypatch.setattr(top_p_only_sampler, "try_apply_top_p_only", fake_top_p_only)
    logits = torch.zeros((2, 8))
    top_p = torch.ones(2)
    impl = TRITON_KERNEL_OVERRIDES[_TOP_K_TOP_P_TARGET]
    assert impl(logits, None, top_p) is sentinel
    assert len(calls) == 1
    # A top-k call must stay on the existing path and never enter the new
    # top-p-only operator.
    impl(logits, torch.tensor([2, 2]), top_p)
    assert len(calls) == 1


def test_top_p_only_cache_key_includes_vocab_size(monkeypatch):
    from vllm_ascend.ops.tilelang import top_p_only_sampler as sampler

    class FakeDevice:
        type = "npu"
        index = 0

    device = FakeDevice()

    class FakeTensor:
        def __init__(self, shape):
            self.shape = torch.Size(shape)
            self.ndim = len(shape)
            self.dtype = torch.float32
            self.device = device

        def stride(self, dim=None):
            strides = (self.shape[1], 1) if len(self.shape) == 2 else (1,)
            return strides if dim is None else strides[dim]

    class FakeKernel:
        _by_device = {}

        def __init__(self, device, vocab_size):
            self.vocab_size = vocab_size

        def run(self, logits, top_p):
            return self.vocab_size

    monkeypatch.setattr(sampler, "TopPOnlyKernel", FakeKernel)
    monkeypatch.setattr(sampler, "_sampling_enabled", lambda: True)
    p = FakeTensor((2,))
    assert sampler.try_apply_top_p_only(FakeTensor((2, 64)), p) == 64
    assert sampler.try_apply_top_p_only(FakeTensor((2, 320)), p) == 320
    assert set(FakeKernel._by_device) == {(device, 64), (device, 320)}


@pytest.mark.parametrize(
    "device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P, None]
)
def test_top_k_top_p_capability_dispatch(device_type, monkeypatch):
    """Import-time selection picks the NPU backend for every real profile.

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
    with patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile", return_value=profile):
        spec.loader.exec_module(module)

    # The public entry wraps the two backends to honor the upstream ``mask_value``
    # contract, so it is never identical to either backend object. Verify the
    # routing instead: swap both backends for recording doubles and observe
    # which one a plain, default-mask_value call reaches, matching how
    # production samplers invoke the entry positionally.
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
