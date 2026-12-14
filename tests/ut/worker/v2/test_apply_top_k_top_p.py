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
from vllm_ascend.triton_kernel_overrides import TRITON_KERNEL_OVERRIDES

# The sampler never passes ``mask_value``, but the registered name sits
# on upstream's defining module, so any caller following upstream's
# documented signature reaches this impl. The tests below follow the
# wrapper's control flow top to bottom, one test per branch.
_TOPK_TOPP_KEY = "vllm.v1.sample.ops.topk_topp_triton.apply_top_k_top_p_triton"


def _disable_npu_top_k_top_p(monkeypatch):
    """Route the default branch to the reference implementation on CPU."""
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", False)


def test_topk_topp_custom_mask_value_no_topk_no_topp_returns_logits(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, float("-inf"), 2.0]])
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits.clone(), None, None, mask_value=-100.0)
    # No top-k/top-p means no masked positions; legitimate -inf entries
    # must survive the fill-value rewrite.
    assert out.tolist() == [[4.0, 1.0, float("-inf"), 2.0]]


@pytest.mark.parametrize("style", ["positional", "keyword"])
def test_topk_topp_custom_mask_value_fills_masked_positions(style, monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, 3.0, 2.0]])
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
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
            # The smallest finite logit outranks -inf even at the top-k boundary.
            [4.0, torch.finfo(torch.float32).min, float("-inf"), 3.0],
        ]
    )
    k = torch.tensor([4, 2, 3, 3], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    original = logits.clone()
    out = impl(logits, k, None, mask_value=-100.0)
    assert torch.equal(logits, original)
    assert out.tolist() == [
        [4.0, 1.0, float("-inf"), 3.0],
        [4.0, -100.0, 3.0, -100.0],
        [4.0, 1.0, -100.0, 3.0],
        [4.0, torch.finfo(torch.float32).min, -100.0, 3.0],
    ]


def test_topk_topp_custom_mask_value_top_p_masks_input_neginf(monkeypatch):
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor([[4.0, 1.0, float("-inf"), 3.0], [float("-inf")] * 4])
    p = torch.tensor([0.5, 0.5], dtype=torch.float32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits, None, p, mask_value=-100.0)
    assert out[0].tolist() == [4.0, -100.0, -100.0, -100.0]
    # All inputs tie in the second row. Retain half without assuming a tie order.
    assert sorted(out[1].tolist()) == [float("-inf"), float("-inf"), -100.0, -100.0]


def test_topk_topp_default_mask_value_forwards_to_npu_operator(monkeypatch):
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    fake_op = MagicMock(return_value=torch.zeros(1, 4))
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_op)
    logits = torch.zeros(1, 4)
    k = torch.tensor([2], dtype=torch.int32)
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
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
    impl = TRITON_KERNEL_OVERRIDES[_TOPK_TOPP_KEY]
    out = impl(logits.clone(), k, None, has_topp_only_rows=False)
    assert out.tolist() == [[4.0, float("-inf"), 3.0, float("-inf")]]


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
