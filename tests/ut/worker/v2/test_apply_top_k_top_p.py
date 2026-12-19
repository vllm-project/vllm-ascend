# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""apply_top_k_top_p behavior through the triton override table entry and pyramid routing.

Moved from tests/ut/test_triton_kernel_overrides.py: these cases target
``vllm_ascend.worker.v2.sample.apply_top_k_top_p``, not the override table
itself (covered there by signature/registration contract tests).
"""

from __future__ import annotations

from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

import vllm_ascend.worker.v2.sample.apply_top_k_top_p as topk_topp_impl_module
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.topk_topp_pyramid import can_use_topk_topp_pyramid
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


def test_can_use_topk_topp_pyramid_rejects_cpu_small_vocab_and_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not can_use_topk_topp_pyramid(torch.zeros((2, 248320), dtype=torch.float32))
    assert not can_use_topk_topp_pyramid(torch.zeros((2, 16), dtype=torch.float32))

    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    monkeypatch.setattr(pyramid_mod.envs, "VLLM_BATCH_INVARIANT", True)
    fake_npu = MagicMock(device=MagicMock(type="npu"), ndim=2, dtype=torch.float32, shape=(2, 248320))
    fake_npu.stride.return_value = 1
    assert not can_use_topk_topp_pyramid(fake_npu)


@pytest.mark.parametrize(
    ("shape", "row_stride", "expected"),
    [
        ((2, 248320), 248320, True),
        ((2, 248320), 248384, True),
        ((1, 248320), 0, True),
        ((2, 248320), 0, False),
        ((2, 248320), 248319, False),
        ((2, 248320), -248320, False),
    ],
)
def test_can_use_topk_topp_pyramid_rejects_overlapping_row_views(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int],
    row_stride: int,
    expected: bool,
) -> None:
    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    monkeypatch.setattr(pyramid_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        pyramid_mod,
        "get_current_hardware_profile",
        lambda: MagicMock(supports=lambda _cap: True),
    )
    fake_npu = MagicMock(device=MagicMock(type="npu"), ndim=2, dtype=torch.float32, shape=shape)
    fake_npu.stride.side_effect = lambda dim: row_stride if dim == 0 else 1
    assert can_use_topk_topp_pyramid(fake_npu) is expected


@pytest.mark.parametrize("mask_value", [float("-inf"), -100.0])
def test_apply_top_k_top_p_routes_eligible_npu_logits_to_triton_pyramid(
    monkeypatch: pytest.MonkeyPatch,
    mask_value: float,
) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TRITON", True)
    monkeypatch.setattr(topk_topp_impl_module, "can_use_topk_topp_pyramid", lambda x, k=None, p=None: True)
    sentinel_out = torch.zeros((2, 8))
    fake_triton = MagicMock(return_value=sentinel_out)
    fake_aclnn = MagicMock()
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_triton_ascend", fake_triton)
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_aclnn)

    logits = torch.zeros((2, 8), dtype=torch.float32)
    k = torch.tensor([2, 4], dtype=torch.int32)
    p = torch.tensor([0.9, 0.95], dtype=torch.float32)

    out = topk_topp_impl_module.apply_top_k_top_p(logits, k, p, mask_value=mask_value)
    assert out is sentinel_out
    fake_triton.assert_called_once()
    called_logits = fake_triton.call_args.args[0]
    if mask_value == float("-inf"):
        assert called_logits is logits
        assert fake_triton.call_args.kwargs == {"k": k, "p": p}
    else:
        assert called_logits is not logits
        torch.testing.assert_close(called_logits, logits)
        assert fake_triton.call_args.kwargs == {"k": k, "p": p, "mask_value": mask_value}
    fake_aclnn.assert_not_called()


def test_apply_top_k_top_p_falls_back_to_aclnn_and_casts_int64_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TRITON", True)
    monkeypatch.setattr(topk_topp_impl_module, "can_use_topk_topp_pyramid", lambda x, k=None, p=None: False)
    fake_aclnn = MagicMock(side_effect=lambda x, k=None, p=None: x)
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_aclnn)

    logits = torch.zeros((2, 8), dtype=torch.float32)
    k64 = torch.tensor([2, 4], dtype=torch.int64)
    topk_topp_impl_module.apply_top_k_top_p(logits, k64, None)

    fake_aclnn.assert_called_once()
    called_k = fake_aclnn.call_args.kwargs["k"]
    assert called_k.dtype == torch.int32
    assert called_k.tolist() == [2, 4]


def test_apply_top_k_top_p_noop_when_k_and_p_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    fake_triton = MagicMock()
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_triton_ascend", fake_triton)
    logits = torch.tensor([[1.0, float("-inf"), 2.0]])
    assert topk_topp_impl_module.apply_top_k_top_p(logits, None, None, mask_value=-100.0) is logits
    fake_triton.assert_not_called()


def test_topk_topp_pyramid_fallback_tie_quota_and_inclusive_topk_cpu() -> None:
    """Execute the production pyramid Triton kernels on CPU via TRITON_INTERPRET=1.

    Runs in an isolated child process because ``tests/ut/conftest.py`` replaces
    ``triton.runtime`` with a MagicMock on CPU hosts. Verifies that both fast
    and radix fallback paths break top-p ties deterministically by highest token
    ID (matching stable ascending sort + left-mask in apply_top_k_top_p_pytorch),
    while preserving the inclusive tie rule for top-k-only rows.
    """
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")

    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    repo_root = str(Path(pyramid_mod.__file__).resolve().parents[4])
    script = """
import importlib.util
import sys
import types
import torch
from unittest.mock import MagicMock, patch
try:
    import torch_npu  # noqa: F401
except Exception:
    mock_npu = types.ModuleType("torch_npu")
    mock_npu.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
    mock_npu.__path__ = []
    mock_npu.npu = MagicMock()
    mock_npu.npu.is_available.return_value = False
    mock_npu.float4_e2m1fn_x2 = 296
    mock_npu.hifloat8 = 290
    mock_npu.float8_e8m0fnu = 293
    mock_npu.__getattr__ = lambda _name: MagicMock()
    sys.modules["torch_npu"] = mock_npu
    torch.npu = mock_npu.npu
from vllm.triton_utils import HAS_TRITON
if not HAS_TRITON:
    raise SystemExit(77)
# Triton 3.6's CPU interpreter wraps scalar handles in 1-element 1D ndarrays
# and binds tensor.__index__ to int(self.handle.data), which NumPy 2.x rejects
# when dynamic scalar bounds (tl.minimum / tl.where) are passed to range().
_triton_interp = importlib.import_module("triton.runtime.interpreter")
_orig_patch_lang_tensor = getattr(_triton_interp, "_patch_lang_tensor", None)
if _orig_patch_lang_tensor is not None:

    def _numpy2_patch_lang_tensor(tensor, scope):
        _orig_patch_lang_tensor(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()))

    _triton_interp._patch_lang_tensor = _numpy2_patch_lang_tensor
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
import vllm_ascend.ops.triton.sample.topk_topp_pyramid as mod

def _ref_stable(logits, k, p):
    out = logits.clone()
    s, idx = out.sort(dim=-1, descending=False, stable=True)
    if k is not None:
        pos = s.size(1) - k.to(torch.long).clamp(1, s.size(1))
        s.masked_fill_(s < s.gather(1, pos.unsqueeze(1)), float("-inf"))
    if p is not None:
        probs = s.float().softmax(dim=-1)
        mask = torch.cumsum(probs, dim=-1) <= (1.0 - p.float().unsqueeze(1))
        mask[:, -1] = False
        s.masked_fill_(mask, float("-inf"))
    return out.scatter_(dim=-1, index=idx, src=s)

with patch.object(mod, "init_device_properties_triton"), patch.object(mod, "get_vectorcore_num", return_value=4):
    # 1. Exact top-p-only equal-logit fallback: 4,096 equal logits, k=None, p=0.5 -> highest 2,048 IDs kept.
    equal_logits = torch.full((1, 4096), 1.5, dtype=torch.float32)
    p_half = torch.tensor([0.5], dtype=torch.float32)
    got_equal = mod.apply_top_k_top_p_triton_ascend(equal_logits.clone(), k=None, p=p_half)
    ref_equal = _ref_stable(equal_logits, k=None, p=p_half)
    assert int(torch.isfinite(got_equal).sum().item()) == int(torch.isfinite(ref_equal).sum().item()) == 2048
    assert torch.isneginf(got_equal[0, :2048]).all()
    assert torch.isfinite(got_equal[0, 2048:]).all()
    assert torch.equal(got_equal, ref_equal)

    # 2. Mixed fallback batch (descending-ID tie breaking matches stable PyTorch reference):
    #    Row 0: top-k-only (p=1.0) preserves inclusive tie rule -> all 4,096 kept.
    #    Row 1: 1,000 tokens at 1.0 + 3,096 tokens at 0.0, p=0.5 -> all 1,000 + highest 189 IDs [3907:4096] kept.
    #    Row 2: combined k=200, p=0.5 on 4,096 equal logits -> highest 2,048 IDs [2048:4096] kept.
    mixed = torch.full((3, 4096), 0.0, dtype=torch.float32)
    mixed[0, :] = 2.0
    mixed[1, :1000] = 1.0
    mixed[2, :] = 1.0
    k_mixed = torch.tensor([200, 4096, 200], dtype=torch.int32)
    p_mixed = torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32)
    got_mixed = mod.apply_top_k_top_p_triton_ascend(mixed.clone(), k=k_mixed, p=p_mixed)
    ref_mixed = _ref_stable(mixed, k=k_mixed, p=p_mixed)

    assert torch.equal(got_mixed, ref_mixed)
    assert torch.isfinite(got_mixed[0]).all()
    assert torch.isfinite(got_mixed[1, :1000]).all() and torch.isneginf(got_mixed[1, 1000:3907]).all()
    assert torch.isfinite(got_mixed[1, 3907:]).all()
    assert torch.isneginf(got_mixed[2, :2048]).all() and torch.isfinite(got_mixed[2, 2048:]).all()

    # 3. Deterministic no-RNG fast-path tie regression (straddling k=20 and strictly inside k=20):
    #    Row 0 straddles k=20 (19 at 1.0 + 2 tied at 0.9 -> P=1 keeps 21, P=0.95 keeps highest tied ID 3800).
    #    Row 1 fits inside k=20 (18 at 1.0 + 2 tied at 0.9 -> P=1 keeps 20, P=0.95 keeps highest tied ID 3900).
    det = torch.full((2, 4096), -100.0, dtype=torch.float32)
    det[:, :18] = 1.0
    det[:, 20:22] = 0.8
    det[0, 18] = 1.0
    det[0, [1500, 3800]] = 0.9
    det[1, [2100, 3900]] = 0.9
    k20 = torch.tensor([20, 20], dtype=torch.int32)
    p95 = torch.tensor([0.95, 0.95], dtype=torch.float32)
    got_det = mod.apply_top_k_top_p_triton_ascend(det.clone(), k=k20, p=p95)
    ref_det = _ref_stable(det, k=k20, p=p95)
    assert torch.equal(got_det, ref_det)
    assert torch.isfinite(got_det[0, 3800]) and torch.isneginf(got_det[0, 1500])
    assert torch.isfinite(got_det[1, 3900]) and torch.isneginf(got_det[1, 2100])

    # 4. Broadcast view (stride(0) == 0, stride(1) == 1) must materialize independent rows
    #    rather than aliasing storage when k differs across rows.
    base = torch.arange(4096, dtype=torch.float32).unsqueeze(0)
    expanded = base.expand(2, -1)
    k_expand = torch.tensor([1, 2], dtype=torch.int32)
    got_expand = mod.apply_top_k_top_p_triton_ascend(expanded, k=k_expand, p=None)
    ref_expand = apply_top_k_top_p_pytorch(expanded.contiguous(), k=k_expand, p=None)
    assert torch.equal(got_expand, ref_expand)
    assert int(torch.isfinite(got_expand[0]).sum().item()) == 1
    assert int(torch.isfinite(got_expand[1]).sum().item()) == 2

    # 5. FP32 top-p tie boundary parity for BOTH k-active and top-p-only (k=None):
    #    - 3-tie around FP32 1/3 -> [2] below 1/3, [1, 2] at and above 1/3.
    #    - 6-tie around FP32 1/6 -> [5] below 1/6, [4, 5] at and above 1/6.
    #    - 2-tie at p=0.5 -> [1]; 4-tie at p=0.5 -> [2, 3].
    for n_ties, p_base_scalar, below_ids, at_ids in (
        (3, 1.0 / 3.0, [2], [1, 2]),
        (6, 1.0 / 6.0, [5], [4, 5]),
    ):
        tie_n = torch.full((1, 4096), -1000.0, dtype=torch.float32)
        tie_n[:, :n_ties] = 0.0
        k_n = torch.tensor([n_ties], dtype=torch.int32)
        p_base = torch.tensor([p_base_scalar], dtype=torch.float32)
        for p_val, expected_ids in (
            (p_base.nextafter(torch.zeros_like(p_base)), below_ids),
            (p_base, at_ids),
            (p_base.nextafter(torch.ones_like(p_base)), at_ids),
        ):
            for k_val in (k_n, None):
                got_tn = mod.apply_top_k_top_p_triton_ascend(tie_n.clone(), k=k_val, p=p_val)
                ref_tn = _ref_stable(tie_n, k=k_val, p=p_val)
                assert torch.equal(got_tn, ref_tn)
                kept_tn = torch.nonzero(torch.isfinite(got_tn[0]), as_tuple=False).flatten().tolist()
                assert len(kept_tn) == len(expected_ids) and kept_tn == expected_ids

    for n_ties, expected_ids in ((2, [1]), (4, [2, 3])):
        tie_bin = torch.full((1, 4096), -1000.0, dtype=torch.float32)
        tie_bin[:, :n_ties] = 0.0
        k_bin = torch.tensor([n_ties], dtype=torch.int32)
        for k_val in (k_bin, None):
            got_bin = mod.apply_top_k_top_p_triton_ascend(tie_bin.clone(), k=k_val, p=p_half)
            ref_bin = _ref_stable(tie_bin, k=k_val, p=p_half)
            assert torch.equal(got_bin, ref_bin)
            kept_bin = torch.nonzero(torch.isfinite(got_bin[0]), as_tuple=False).flatten().tolist()
            assert len(kept_bin) == len(expected_ids) and kept_bin == expected_ids
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    if proc.returncode == 77:
        pytest.skip("Triton interpreter backend unavailable in this CPU environment")
    assert proc.returncode == 0, f"TRITON_INTERPRET verification failed:\n{proc.stdout}\n{proc.stderr}"


def test_topk_topp_pyramid_workspace_pool_reuse_and_capture_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eager workspace reuse, stream separation, and graph-capture bypass."""
    import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod

    pool = pyramid_mod._PyramidWorkspacePool
    pool.clear()
    dev = torch.device("cpu")
    orig_empty = torch.empty
    alloc_count = 0

    def counting_empty(*args, **kwargs):
        nonlocal alloc_count
        alloc_count += 1
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(pyramid_mod.torch, "empty", counting_empty)
    monkeypatch.setattr(pyramid_mod, "_is_stream_capturing", lambda _d: False)
    stream_id = 101
    monkeypatch.setattr(pyramid_mod, "_current_stream_id", lambda _d: stream_id)

    try:
        ws1 = pool.acquire(dev, rows=4, groups=128, supergroups=8)
        assert alloc_count == 1
        for buf in ws1:
            assert buf.is_contiguous()
            assert (buf.data_ptr() - ws1.level1.data_ptr()) % pyramid_mod._WORKSPACE_ALIGN_BYTES == 0

        # Smaller or equal request on the same stream reuses the exact cached slab with zero allocations.
        ws2 = pool.acquire(dev, rows=2, groups=128, supergroups=8)
        assert alloc_count == 1
        assert ws2.level1.data_ptr() == ws1.level1.data_ptr()
        assert ws2.level1.shape == (2, 128)
        assert ws2.fallback_eq_first_idx.shape == (2,)

        # Distinct stream gets an isolated slab.
        stream_id = 202
        ws_other_stream = pool.acquire(dev, rows=4, groups=128, supergroups=8)
        assert alloc_count == 2
        assert ws_other_stream.level1.data_ptr() != ws1.level1.data_ptr()

        # Interleaved streams exceeding _MAX_CACHED_STREAMS trigger FIFO eviction without
        # corrupting views already held by earlier streams.
        ws1.state.fill_(42)
        for sid in range(300, 300 + pyramid_mod._MAX_CACHED_STREAMS):
            stream_id = sid
            ws_tmp = pool.acquire(dev, rows=2, groups=128, supergroups=8)
            ws_tmp.state.fill_(sid)
        assert len(pool._slabs) == pyramid_mod._MAX_CACHED_STREAMS
        assert (dev, 101) not in pool._slabs
        assert ws1.state.tolist() == [42, 42, 42, 42]

        # Stream capture allocates a fresh private slab without aliasing or mutating the eager cache.
        stream_id = 300
        cached_before = pool._slabs[(dev, 300)]
        monkeypatch.setattr(pyramid_mod, "_is_stream_capturing", lambda _d: True)
        ws_cap = pool.acquire(dev, rows=8, groups=128, supergroups=8)
        assert ws_cap.level1.data_ptr() != cached_before.data_ptr()
        assert pool._slabs[(dev, 300)] is cached_before
    finally:
        pool.clear()


def test_apply_top_k_top_p_fallback_all_neginf_row_with_custom_mask_value(monkeypatch):
    """All--inf rows on the non-default mask_value fallback must stay all -inf under top-p."""
    _disable_npu_top_k_top_p(monkeypatch)
    logits = torch.tensor(
        [
            [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
            [1.0, float("-inf"), 3.0, 2.0],
        ],
        dtype=torch.float32,
    )
    logits_orig = logits.clone()
    p = torch.tensor([0.5, 0.5], dtype=torch.float32)
    out = topk_topp_impl_module.apply_top_k_top_p(logits, k=None, p=p, mask_value=-1e9)
    assert torch.equal(logits, logits_orig)
    assert torch.isneginf(out[0]).all()
    assert out[1, 2].item() == 3.0
    assert out[1, 0].item() == -1e9
    assert out[1, 1].item() == -1e9
    assert out[1, 3].item() == -1e9


def test_apply_top_k_top_p_public_custom_mask_value_preserves_input_and_neginf(monkeypatch):
    """Public entry point with custom mask_value leaves original logits untouched and handles kept/masked -inf."""
    _disable_npu_top_k_top_p(monkeypatch)
    logits_k = torch.tensor(
        [
            [4.0, 1.0, float("-inf"), 3.0],
            [4.0, 1.0, float("-inf"), 3.0],
            [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        ],
        dtype=torch.float32,
    )
    logits_k_orig = logits_k.clone()
    out_k = topk_topp_impl_module.apply_top_k_top_p(
        logits_k, k=torch.tensor([4, 3, 2], dtype=torch.int32), p=None, mask_value=-100.0
    )
    assert torch.equal(logits_k, logits_k_orig)
    assert out_k.tolist() == [
        [4.0, 1.0, float("-inf"), 3.0],
        [4.0, 1.0, -100.0, 3.0],
        [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
    ]

    logits_p = torch.tensor([[4.0, 1.0, float("-inf"), 3.0]], dtype=torch.float32)
    logits_p_orig = logits_p.clone()
    out_p = topk_topp_impl_module.apply_top_k_top_p(
        logits_p, k=None, p=torch.tensor([0.5], dtype=torch.float32), mask_value=-100.0
    )
    assert torch.equal(logits_p, logits_p_orig)
    assert out_p.tolist() == [[4.0, -100.0, -100.0, -100.0]]
