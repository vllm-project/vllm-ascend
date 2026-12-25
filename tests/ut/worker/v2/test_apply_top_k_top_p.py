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

import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod
import vllm_ascend.worker.v2.sample.apply_top_k_top_p as topk_topp_impl_module
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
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

    monkeypatch.setattr(pyramid_mod.envs, "VLLM_BATCH_INVARIANT", True)
    fake_npu = MagicMock(device=MagicMock(type="npu"), ndim=2, dtype=torch.float32, shape=(2, 248320))
    fake_npu.stride.return_value = 1
    assert not can_use_topk_topp_pyramid(fake_npu)


@pytest.mark.parametrize(
    ("device_type", "expected_pyramid"),
    [
        (AscendDeviceType.A2, False),
        (AscendDeviceType.A3, False),
        (AscendDeviceType.A5, True),
        (AscendDeviceType._310P, False),
    ],
)
def test_topk_topp_pyramid_default_gate_enabled_only_on_a5(
    monkeypatch: pytest.MonkeyPatch,
    device_type: AscendDeviceType,
    expected_pyramid: bool,
) -> None:
    profile = get_hardware_profile(device_type)
    monkeypatch.setattr(pyramid_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(pyramid_mod, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    monkeypatch.setattr(topk_topp_impl_module, "HAS_TRITON", True)

    fake_dev = MagicMock(type="npu")
    fake_npu = MagicMock(device=fake_dev, ndim=2, dtype=torch.float32, shape=(2, 248320))
    fake_npu.stride.side_effect = lambda dim: 248320 if dim == 0 else 1
    fake_k = MagicMock(device=fake_dev, ndim=1, shape=(2,), dtype=torch.int32)
    fake_k.is_contiguous.return_value = True
    fake_p = MagicMock(device=fake_dev, ndim=1, shape=(2,), dtype=torch.float32)
    fake_p.is_contiguous.return_value = True

    assert can_use_topk_topp_pyramid(fake_npu, k=fake_k, p=fake_p) is expected_pyramid

    sentinel_triton = torch.zeros((2, 4))
    sentinel_aclnn = torch.ones((2, 4))
    fake_triton = MagicMock(return_value=sentinel_triton)
    fake_aclnn = MagicMock(return_value=sentinel_aclnn)
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_triton_ascend", fake_triton)
    monkeypatch.setattr(topk_topp_impl_module.torch_npu, "npu_top_k_top_p", fake_aclnn)

    out = topk_topp_impl_module.apply_top_k_top_p(fake_npu, fake_k, fake_p)
    if expected_pyramid:
        assert out is sentinel_triton
        fake_triton.assert_called_once_with(fake_npu, k=fake_k, p=fake_p)
        fake_aclnn.assert_not_called()
    else:
        assert out is sentinel_aclnn
        fake_aclnn.assert_called_once_with(fake_npu, k=fake_k, p=fake_p)
        fake_triton.assert_not_called()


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

    logits = MagicMock(device=MagicMock(type="npu"), shape=(3, 8), dtype=torch.float32)
    k64 = torch.tensor([2, 4, (1 << 32) + 1], dtype=torch.int64)
    topk_topp_impl_module.apply_top_k_top_p(logits, k64, None)

    fake_aclnn.assert_called_once()
    called_k = fake_aclnn.call_args.kwargs["k"]
    assert called_k.dtype == torch.int32
    assert called_k.tolist() == [2, 4, 8]


def test_apply_top_k_top_p_noop_when_k_and_p_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(topk_topp_impl_module, "_USE_NPU_TOP_K_TOP_P", True)
    fake_triton = MagicMock()
    monkeypatch.setattr(topk_topp_impl_module, "apply_top_k_top_p_triton_ascend", fake_triton)
    logits = torch.tensor([[1.0, float("-inf"), 2.0]])
    assert topk_topp_impl_module.apply_top_k_top_p(logits, None, None, mask_value=-100.0) is logits
    fake_triton.assert_not_called()


def test_topk_topp_pyramid_triton_interpret_smoke_cpu() -> None:
    """Minimal TRITON_INTERPRET=1 CPU smoke test (1 fast row + 1 fallback tie-break row vs FP64)."""
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")

    repo_root = str(Path(pyramid_mod.__file__).resolve().parents[4])
    script = """
import importlib.util, sys, types, torch
from unittest.mock import MagicMock, patch
try:
    import torch_npu  # noqa: F401
except Exception:
    m = types.ModuleType("torch_npu")
    m.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
    m.__path__, m.npu = [], MagicMock()
    m.npu.is_available.return_value = False
    m.float4_e2m1fn_x2, m.hifloat8, m.float8_e8m0fnu = 296, 290, 293
    m.__getattr__ = lambda _n: MagicMock()
    sys.modules["torch_npu"] = m
    torch.npu = m.npu
from vllm.triton_utils import HAS_TRITON
if not HAS_TRITON:
    raise SystemExit(77)
_ti = importlib.import_module("triton.runtime.interpreter")
_orig = getattr(_ti, "_patch_lang_tensor", None)
if _orig is not None:
    def _np2_patch(t, s):
        _orig(t, s)
        s.set_attr(t, "__index__", lambda self: int(self.handle.data.item()))
    _ti._patch_lang_tensor = _np2_patch
import vllm_ascend.ops.triton.sample.topk_topp_pyramid as mod

def _ref_fp64(logits, k, p):
    out = logits.clone()
    s, idx = out.sort(dim=-1, descending=False, stable=True)
    pos = s.size(1) - k.to(torch.long).clamp(1, s.size(1))
    s.masked_fill_(s < s.gather(1, pos.unsqueeze(1)), float("-inf"))
    sf = s.to(torch.float64)
    fin = torch.isfinite(sf)
    rmax = torch.where(fin, sf, -float("inf")).max(dim=-1, keepdim=True).values
    exps = torch.where(fin, torch.exp(sf - torch.where(torch.isfinite(rmax), rmax, 0.0)), 0.0)
    mask = torch.cumsum(exps, dim=-1) <= (1.0 - p.to(torch.float64).unsqueeze(1)) * exps.sum(dim=-1, keepdim=True)
    mask[:, -1] = False
    return out.scatter_(dim=-1, index=idx, src=s.masked_fill(mask, float("-inf")))

# Row 0: fast path (k=20 <= 128, p=0.95) with tied boundary IDs 1500 vs 3800.
# Row 1: multi-split (V=8192, splits=2) non-uniform radix fallback (state=-2, k=8192, p=0.5)
#        with 1,500 peaks at 1.0 + 6,692 tied logits at 0.0 -> keeps 1,500 peaks + highest IDs.
logits = torch.zeros((2, 8192), dtype=torch.float32)
logits[0, :] = -100.0
logits[0, :18] = 1.0
logits[0, 20:22] = 0.8
logits[0, [1500, 3800]] = 0.9
logits[1, :1500] = 1.0
k = torch.tensor([20, 8192], dtype=torch.int32)
p = torch.tensor([0.95, 0.5], dtype=torch.float32)
with patch.object(mod, "init_device_properties_triton"), patch.object(mod, "get_vectorcore_num", return_value=4):
    got = mod.apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=p)
ref = _ref_fp64(logits, k, p)
assert torch.equal(got, ref)
assert torch.isfinite(got[0, 3800]) and torch.isneginf(got[0, 1500])
assert torch.isfinite(got[1, :1500]).all() and int(torch.isfinite(got[1, 1500:]).sum().item()) > 0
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

        # Patch _MAX_CACHED_STREAMS to 2 so a single overflow (stream 300 after 101 and 202)
        # verifies the cap, evicts 101, and leaves ws1's retained view intact.
        monkeypatch.setattr(pyramid_mod, "_MAX_CACHED_STREAMS", 2)
        ws1.state.fill_(42)
        stream_id = 300
        ws_tmp = pool.acquire(dev, rows=2, groups=128, supergroups=8)
        ws_tmp.state.fill_(300)
        assert alloc_count == 3
        assert len(pool._slabs) == 2
        assert (dev, 101) not in pool._slabs
        assert (dev, 202) in pool._slabs
        assert (dev, 300) in pool._slabs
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
