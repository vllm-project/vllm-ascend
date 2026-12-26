#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Tests for lightning attention triton kernels.

Covers the following 4 triton kernels:
  - ``_fwd_diag_kernel``: diagonal block causal attention
  - ``_fwd_kv_parallel``: key-value outer product per block
  - ``_fwd_kv_reduce``: prefix-sum reduction of KV across blocks
  - ``_fwd_none_diag_kernel``: non-diagonal block attention

All kernels are exercised through the public APIs:
  - ``lightning_attention_npu_`` (``_attention.apply``, single d-chunk)
  - ``lightning_attention_npu`` (full function with d-dimension chunking)
  - ``AscendLightningAttentionKernel.jit_linear_forward_prefix``

The reference implementation evaluates the exact token-by-token causal linear
attention recurrence in float64 rather than mirroring the tiled Triton kernels,
so cross-block decay, feature-dimension chunking, and causal masking bugs
cannot be masked by a circular reference. Low-precision inputs use bounded
random values to account for the single intermediate output rounding between
``_fwd_diag_kernel`` and ``_fwd_none_diag_kernel``.

The production BailingMoE path promotes QKV to float32 before calling these
kernels and commonly uses a float32 Mamba cache. Therefore larger accuracy
cases use float32, while bf16/fp16 cases are kept as bounded compatibility
coverage for the raw operator entry points.
"""

import gc

import pytest
import torch
from einops import rearrange

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mamba.lightning_attn import (
    AscendLightningAttentionKernel,
    lightning_attention_npu,
    lightning_attention_npu_,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

# ---------------------------------------------------------------------------
# Naive reference implementations (pure PyTorch, no Triton)
# ---------------------------------------------------------------------------

# The triton lightning attention algorithm processes the sequence in BLOCK-sized
# tiles and follows these steps:
#   1. _fwd_diag_kernel      : causal attention within each diagonal block
#   2. _fwd_kv_parallel      : per-block KV outer product, decayed to block end
#   3. _fwd_kv_reduce        : prefix-sum across blocks, updates kv_history
#   4. _fwd_none_diag_kernel : non-diagonal attention using prefix KV
#
# The reference below evaluates the independent exact FP64 recurrence:
#   S_t = exp(-s) * S_{t-1} + K_t^T V_t,   O_t = Q_t @ S_t
# so any decay, chunking, or masking bug in the tiled kernels is caught directly.

BLOCK_SIZE = 256
TEST_INPUT_SCALE = 0.05
TEST_DECAY_SCALE = 0.02
SEMANTIC_INPUT_SCALE = 0.05
FLOAT32_TOLERANCE = (1e-3, 1e-3)
LOW_PRECISION_TOLERANCE = (2e-2, 2e-3)


def _round_like_kernel_store(x, dtype):
    """Mirror Triton stores to output dtype, then compare in float32."""
    if dtype == torch.float32:
        return x.float()
    return x.to(dtype).float()


def _randn(shape, dtype, device, scale=TEST_INPUT_SCALE):
    return (torch.randn(*shape, dtype=dtype, device=device) * scale).to(dtype)


def _rand_decay(h, device, scale=TEST_DECAY_SCALE):
    return torch.rand(h, dtype=torch.float32, device=device) * scale


def _recurrence_lightning_attention_ref(q, k, v, s, kv_history, block_size=BLOCK_SIZE):
    """Exact token-by-token FP64 recurrence reference for lightning attention.

    Evaluates:
        S_{-1} = kv_history (or zeros)
        S_t    = exp(-s) * S_{t-1} + K_t^T @ V_t
        O_t    = Q_t @ S_t

    Returns:
        (o, kv_return) where:
          o:         [b, h, n, e] attention output (cast to float32 after dtype store)
          kv_return: [b, h, num_blocks + 1, d, e] exclusive per-block prefix states
                     followed by the final state S_{n-1}
    """
    output_dtype = q.dtype
    b, h, n, d = q.shape
    e_dim = v.shape[-1]

    q_f64 = q.detach().cpu().to(torch.float64)
    k_f64 = k.detach().cpu().to(torch.float64)
    v_f64 = v.detach().cpu().to(torch.float64)
    decay_step = torch.exp(-s.detach().cpu().to(torch.float64).reshape(1, h, 1, 1))

    if kv_history is None:
        state = torch.zeros(b, h, d, e_dim, dtype=torch.float64)
    else:
        state = kv_history.detach().cpu().to(torch.float64).clone()

    num_blocks = (n + block_size - 1) // block_size
    o = torch.zeros(b, h, n, e_dim, dtype=torch.float64)
    kv_return = torch.empty(b, h, num_blocks + 1, d, e_dim, dtype=torch.float32)

    for t in range(n):
        if t % block_size == 0:
            kv_return[:, :, t // block_size, :, :] = state.float()
        state = decay_step * state + torch.einsum("bhd,bhe->bhde", k_f64[:, :, t, :], v_f64[:, :, t, :])
        o[:, :, t, :] = torch.einsum("bhd,bhde->bhe", q_f64[:, :, t, :], state)

    kv_return[:, :, -1, :, :] = state.float()
    return _round_like_kernel_store(o, output_dtype), kv_return


def _naive_triton_lightning_attention(q, k, v, s, kv_history, block_size=BLOCK_SIZE):
    """Independent recurrence reference for single-chunk ``lightning_attention_npu_``."""
    return _recurrence_lightning_attention_ref(q, k, v, s, kv_history, block_size=block_size)


def _naive_lightning_attention_npu(q, k, v, ed, block_size, kv_history):
    """Independent recurrence reference for ``lightning_attention_npu``."""
    if ed.dim() == 1:
        ed = ed.view(1, -1, 1, 1)
    return _recurrence_lightning_attention_ref(q, k, v, ed, kv_history, block_size=block_size)


def _naive_jit_linear_forward_prefix(q, k, v, kv_caches, slope_rate, block_size, layer_idx=None):
    """Naive reference for ``AscendLightningAttentionKernel.jit_linear_forward_prefix``."""
    slope_rate = slope_rate.to(torch.float32)
    should_squeeze = q.dim() == 3
    if should_squeeze:
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)

    b, h, n, d = q.shape
    e_dim = v.shape[-1]

    if slope_rate.dim() == 1:
        ed = slope_rate.view(1, -1, 1, 1)
    else:
        ed = slope_rate

    kv_history = kv_caches.reshape(1, h, d, e_dim).contiguous().float()
    output, kv_state = _naive_lightning_attention_npu(
        q,
        k,
        v,
        ed,
        block_size,
        kv_history,
    )

    # The triton kernel updates kv_caches in-place with the final KV state
    kv_caches_out = kv_state[:, :, -1, :, :].reshape_as(kv_caches)

    assert output.shape[0] == 1, "batch size must be 1"
    result = rearrange(output.squeeze(0), "h n d -> n (h d)")
    return result.float(), kv_caches_out


# ---------------------------------------------------------------------------
# Tolerance helpers
# ---------------------------------------------------------------------------


def _get_tolerances(dtype):
    """Return (rtol, atol) appropriate for the given dtype."""
    if dtype == torch.float32:
        return FLOAT32_TOLERANCE
    elif dtype in (torch.float16, torch.bfloat16):
        return LOW_PRECISION_TOLERANCE
    return FLOAT32_TOLERANCE


# ---------------------------------------------------------------------------
# Tests for lightning_attention_npu_  (single d-chunk, exercises all 4 kernels)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("b", "h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"b{case[0]}-h{case[1]}-n{case[2]}-d{case[3]}-e{case[4]}-{str(case[5]).split('.')[-1]}")
        for case in [
            # Partial tail and the exact 256-token block boundary.
            (1, 4, 100, 128, 128, torch.bfloat16),
            (1, 4, 256, 128, 128, torch.float16),
            # Preserve FP32 and the smaller head width with unequal value dimension.
            (1, 4, 128, 128, 128, torch.float32),
            (1, 4, 128, 64, 128, torch.bfloat16),
        ]
    ],
)
def test_lightning_attention_npu_single_chunk(b, h, n, d, e, dtype):
    """Test lightning_attention_npu_ against naive PyTorch reference.

    This exercises all 4 triton kernels through the _attention.apply path.
    All n values are <= BLOCK (256) to ensure single-block correctness.
    """
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    q = _randn((b, h, n, d), dtype, device)
    k = _randn((b, h, n, d), dtype, device)
    v = _randn((b, h, n, e), dtype, device)
    ed = _rand_decay(h, device).view(1, h, 1, 1)
    kv_history = torch.zeros(b, h, d, e, dtype=torch.float32, device=device)

    # NOTE: Must clone kv_history before the triton call because
    # _fwd_kv_reduce modifies it in-place.  The naive reference must
    # receive the ORIGINAL (pre-modification) value.
    o_triton, kv_triton = lightning_attention_npu_(q, k, v, ed, kv_history.clone())
    o_ref, _ = _naive_triton_lightning_attention(q, k, v, ed, kv_history)

    torch.testing.assert_close(
        o_triton.float().cpu(),
        o_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    assert kv_triton.shape == (b, h, (n + BLOCK_SIZE - 1) // BLOCK_SIZE + 1, d, e)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("b", "h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"b{case[0]}-h{case[1]}-n{case[2]}-d{case[3]}-e{case[4]}-{str(case[5]).split('.')[-1]}")
        for case in [
            (1, 4, 256, 128, 128, torch.bfloat16),
            (2, 4, 128, 128, 64, torch.bfloat16),
        ]
    ],
)
def test_lightning_attention_npu_single_chunk_with_kv_history(b, h, n, d, e, dtype):
    """Test lightning_attention_npu_ with non-zero initial KV history."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    q = _randn((b, h, n, d), dtype, device)
    k = _randn((b, h, n, d), dtype, device)
    v = _randn((b, h, n, e), dtype, device)
    ed = _rand_decay(h, device).view(1, h, 1, 1)
    kv_history = _randn((b, h, d, e), torch.float32, device)

    o_triton, kv_triton = lightning_attention_npu_(q, k, v, ed, kv_history.clone())
    o_ref, kv_ref = _naive_triton_lightning_attention(q, k, v, ed, kv_history)

    torch.testing.assert_close(
        o_triton.float().cpu(),
        o_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        kv_triton[:, :, -1, :, :].cpu(),
        kv_ref[:, :, -1, :, :].cpu(),
        rtol=rtol,
        atol=atol,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Tests for multi-block sequences  (n > BLOCK)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("b", "h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"b{case[0]}-h{case[1]}-n{case[2]}-d{case[3]}-e{case[4]}-{str(case[5]).split('.')[-1]}")
        for case in [
            # n > BLOCK, not aligned
            (1, 4, 300, 128, 128, torch.bfloat16),
            # Larger n, production path promotes q/k/v to float32.
            (1, 4, 768, 128, 128, torch.float32),
        ]
    ],
)
def test_lightning_attention_npu_multi_block(b, h, n, d, e, dtype):
    """Test lightning_attention_npu_ with multi-block sequences (n > BLOCK).

    This exercises the _fwd_kv_parallel, _fwd_kv_reduce, and
    _fwd_none_diag_kernel in the multi-block path.
    Uses small decay rates so inter-block numerical differences
    remain within tolerance.
    """
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    q = _randn((b, h, n, d), dtype, device)
    k = _randn((b, h, n, d), dtype, device)
    v = _randn((b, h, n, e), dtype, device)
    # Use small decay rates to keep errors within tolerance
    ed = _rand_decay(h, device, scale=0.01)
    ed = ed.view(1, h, 1, 1)
    kv_history = torch.zeros(b, h, d, e, dtype=torch.float32, device=device)

    o_triton, kv_triton = lightning_attention_npu_(q, k, v, ed, kv_history.clone())
    o_ref, kv_ref = _naive_triton_lightning_attention(q, k, v, ed, kv_history)

    torch.testing.assert_close(
        o_triton.float().cpu(),
        o_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        kv_triton[:, :, -1, :, :].cpu(),
        kv_ref[:, :, -1, :, :].cpu(),
        rtol=rtol,
        atol=atol,
    )

    # Also verify the output is well-formed
    assert not torch.isnan(o_triton).any(), "Output contains NaN values"
    assert not torch.isinf(o_triton).any(), "Output contains Inf values"

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Tests for lightning_attention_npu  (full function with d-dimension chunking)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("b", "h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"b{case[0]}-h{case[1]}-n{case[2]}-d{case[3]}-e{case[4]}-{str(case[5]).split('.')[-1]}")
        for case in [
            # d=128 -> single chunk (m=128)
            (1, 4, 128, 128, 128, torch.bfloat16),
            # d=64  -> single chunk (m=64)
            (1, 4, 128, 64, 64, torch.bfloat16),
            # n not aligned to BLOCK, single-block
            (1, 4, 100, 128, 128, torch.bfloat16),
            # n == BLOCK, production path promotes q/k/v to float32.
            (1, 4, 256, 128, 128, torch.float32),
        ]
    ],
)
def test_lightning_attention_npu(b, h, n, d, e, dtype):
    """Test lightning_attention_npu (with d-dimension chunking) against naive reference."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    q = _randn((b, h, n, d), dtype, device)
    k = _randn((b, h, n, d), dtype, device)
    v = _randn((b, h, n, e), dtype, device)
    ed = _rand_decay(h, device)

    # Triton output
    o_triton, kv_triton = lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=None)

    # Naive reference output
    o_ref, kv_ref = _naive_lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=None)

    torch.testing.assert_close(
        o_triton.float().cpu(),
        o_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        kv_triton[:, :, -1, :, :].cpu(),
        kv_ref[:, :, -1, :, :].cpu(),
        rtol=rtol,
        atol=atol,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("b", "h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"b{case[0]}-h{case[1]}-n{case[2]}-d{case[3]}-e{case[4]}-{str(case[5]).split('.')[-1]}")
        for case in [
            # Production path promotes q/k/v to float32 while cache is float32.
            (1, 4, 128, 128, 128, torch.float32),
            (1, 4, 256, 64, 128, torch.bfloat16),
        ]
    ],
)
def test_lightning_attention_npu_with_kv_history(b, h, n, d, e, dtype):
    """Test lightning_attention_npu with pre-existing KV history."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    q = _randn((b, h, n, d), dtype, device)
    k = _randn((b, h, n, d), dtype, device)
    v = _randn((b, h, n, e), dtype, device)
    ed = _rand_decay(h, device)
    kv_history = _randn((b, h, d, e), torch.float32, device)

    o_triton, kv_triton = lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=kv_history.clone())
    o_ref, kv_ref = _naive_lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=kv_history)

    torch.testing.assert_close(
        o_triton.float().cpu(),
        o_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        kv_triton[:, :, -1, :, :].cpu(),
        kv_ref[:, :, -1, :, :].cpu(),
        rtol=rtol,
        atol=atol,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Tests for AscendLightningAttentionKernel.jit_linear_forward_prefix
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"h{case[0]}-n{case[1]}-d{case[2]}-e{case[3]}-{str(case[4]).split('.')[-1]}")
        for case in [
            (4, 128, 128, 128, torch.bfloat16),
            (8, 256, 128, 128, torch.float32),
            (4, 100, 128, 128, torch.bfloat16),
            (4, 256, 64, 64, torch.bfloat16),
            (4, 128, 128, 128, torch.float16),
        ]
    ],
)
def test_ascend_lightning_attention_kernel_prefix(h, n, d, e, dtype):
    """Test AscendLightningAttentionKernel.jit_linear_forward_prefix."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    # jit_linear_forward_prefix receives one sequence in [h, n, d] layout.
    q = _randn((h, n, d), dtype, device)
    k = _randn((h, n, d), dtype, device)
    v = _randn((h, n, e), dtype, device)

    slope_rate = _rand_decay(h, device)
    kv_caches = torch.zeros(h, d, e, dtype=torch.float32, device=device)

    # Triton output (clone all shared tensors)
    kv_caches_triton = kv_caches.clone()
    out_triton = AscendLightningAttentionKernel.jit_linear_forward_prefix(
        q.clone(), k.clone(), v.clone(), kv_caches_triton, slope_rate.clone(), block_size=256
    )

    # Naive reference output
    out_ref, kv_caches_ref = _naive_jit_linear_forward_prefix(q, k, v, kv_caches, slope_rate, block_size=256)

    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        kv_caches_triton.cpu(),
        kv_caches_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("h", "n", "d", "e", "dtype"),
    [
        pytest.param(*case, id=f"h{case[0]}-n{case[1]}-d{case[2]}-e{case[3]}-{str(case[4]).split('.')[-1]}")
        for case in [
            # Production path promotes q/k/v to float32 while cache is float32.
            (4, 128, 128, 128, torch.float32),
        ]
    ],
)
def test_ascend_lightning_attention_kernel_prefix_with_history(h, n, d, e, dtype):
    """Test AscendLightningAttentionKernel.jit_linear_forward_prefix with
    non-zero initial kv_caches."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = _get_tolerances(dtype)

    q = _randn((h, n, d), dtype, device)
    k = _randn((h, n, d), dtype, device)
    v = _randn((h, n, e), dtype, device)
    slope_rate = _rand_decay(h, device)
    kv_caches = _randn((h, d, e), torch.float32, device)

    kv_caches_triton = kv_caches.clone()
    out_triton = AscendLightningAttentionKernel.jit_linear_forward_prefix(
        q.clone(), k.clone(), v.clone(), kv_caches_triton, slope_rate.clone(), block_size=256
    )

    out_ref, kv_caches_ref = _naive_jit_linear_forward_prefix(q, k, v, kv_caches, slope_rate, block_size=256)

    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        kv_caches_triton.cpu(),
        kv_caches_ref.cpu(),
        rtol=rtol,
        atol=atol,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("h", "n", "d", "e"),
    [
        pytest.param(*case, id=f"h{case[0]}-n{case[1]}-d{case[2]}-e{case[3]}")
        for case in [
            # Multi-block sequence via prefix kernel
            (4, 512, 128, 128),
        ]
    ],
)
def test_ascend_lightning_attention_kernel_prefix_multi_block(h, n, d, e):
    """Smoke test the prefix wrapper with multi-block sequences."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    dtype = torch.bfloat16

    q = _randn((h, n, d), dtype, device)
    k = _randn((h, n, d), dtype, device)
    v = _randn((h, n, e), dtype, device)

    # Small decay rates for multi-block tolerance
    slope_rate = _rand_decay(h, device, scale=0.01)
    kv_caches = torch.zeros(h, d, e, dtype=torch.float32, device=device)

    kv_caches_triton = kv_caches.clone()
    out_triton = AscendLightningAttentionKernel.jit_linear_forward_prefix(
        q.clone(), k.clone(), v.clone(), kv_caches_triton, slope_rate.clone(), block_size=256
    )

    assert out_triton.shape == (n, h * e)
    assert not torch.isnan(out_triton).any(), "Output contains NaN values"
    assert not torch.isinf(out_triton).any(), "Output contains Inf values"
    assert kv_caches_triton.shape == (h, d, e)
    assert not torch.isnan(kv_caches_triton).any(), "KV cache contains NaN values"
    assert not torch.isinf(kv_caches_triton).any(), "KV cache contains Inf values"
    assert not torch.allclose(kv_caches_triton, kv_caches), "KV cache should be updated"

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Output shape and basic sanity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_lightning_attention_npu_output_shapes():
    """Verify output tensor shapes match expected shapes."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    b, h, n, d, e = 1, 4, 256, 128, 128
    q = _randn((b, h, n, d), torch.bfloat16, device)
    k = _randn((b, h, n, d), torch.bfloat16, device)
    v = _randn((b, h, n, e), torch.bfloat16, device)
    ed = _rand_decay(h, device)

    o, kv = lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=None)

    assert o.shape == (b, h, n, e), f"Expected output shape {(b, h, n, e)}, got {o.shape}"
    assert kv.dim() == 5, f"Expected kv_return to be 5D, got {kv.dim()}D"

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_ascend_kernel_prefix_output_shape():
    """Verify AscendLightningAttentionKernel.jit_linear_forward_prefix output shape."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    h, n, d, e = 4, 256, 128, 128
    q = _randn((h, n, d), torch.bfloat16, device)
    k = _randn((h, n, d), torch.bfloat16, device)
    v = _randn((h, n, e), torch.bfloat16, device)
    slope_rate = _rand_decay(h, device)
    kv_caches = torch.zeros(h, d, e, dtype=torch.float32, device=device)

    out = AscendLightningAttentionKernel.jit_linear_forward_prefix(q, k, v, kv_caches, slope_rate, block_size=256)

    expected_shape = (n, h * e)
    assert out.shape == expected_shape, f"Expected output shape {expected_shape}, got {out.shape}"

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_lightning_attention_output_no_nan():
    """Verify the output does not contain NaN or Inf values."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    b, h, n, d, e = 1, 4, 256, 128, 128
    q = _randn((b, h, n, d), torch.bfloat16, device)
    k = _randn((b, h, n, d), torch.bfloat16, device)
    v = _randn((b, h, n, e), torch.bfloat16, device)
    ed = _rand_decay(h, device).view(1, h, 1, 1)

    o, _ = lightning_attention_npu_(q, k, v, ed, torch.zeros(b, h, d, e, dtype=torch.float32, device=device))

    assert not torch.isnan(o).any(), "Output contains NaN values"
    assert not torch.isinf(o).any(), "Output contains Inf values"

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_lightning_attention_causal_property():
    """Verify causal property: output at position t should not depend on
    keys/values at positions > t.

    If we modify V at positions after t, the output at position t should
    remain unchanged.  This tests the diagonal kernel's causal mask.
    Uses float32 for numerical precision.
    """
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    b, h, n, d, e = 1, 4, 128, 64, 64
    q = _randn((b, h, n, d), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    k = _randn((b, h, n, d), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    v = _randn((b, h, n, e), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    ed = _rand_decay(h, device).view(1, h, 1, 1)
    kv_history = torch.zeros(b, h, d, e, dtype=torch.float32, device=device)

    # Output with original V
    o_orig, _ = lightning_attention_npu_(q, k, v, ed, kv_history.clone())

    # Scramble V at positions after t=50
    v_scrambled = v.clone()
    v_scrambled[:, :, 50:, :] = _randn(v_scrambled[:, :, 50:, :].shape, torch.float32, device)

    # Output with scrambled V (should be identical at positions 0..49)
    o_scrambled, _ = lightning_attention_npu_(q, k, v_scrambled, ed, kv_history.clone())

    # Output at positions 0..49 should be unchanged
    torch.testing.assert_close(
        o_orig[:, :, :50, :].cpu(),
        o_scrambled[:, :, :50, :].cpu(),
        rtol=1e-5,
        atol=1e-5,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_lightning_attention_decay_effect():
    """Verify that different decay rates produce different outputs.

    With a larger decay rate, the output is more dominated by recent tokens.
    This test verifies the decay mechanism is active, using the naive
    reference as ground truth since both should produce valid outputs.
    """
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    b, h, n, d, e = 1, 4, 128, 64, 64
    q = _randn((b, h, n, d), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    k = _randn((b, h, n, d), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    v = _randn((b, h, n, e), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    kv_history = torch.zeros(b, h, d, e, dtype=torch.float32, device=device)

    # Small decay rate (slow decay, long memory)
    ed_small = torch.full((1, h, 1, 1), 0.01, dtype=torch.float32, device=device)
    o_small, _ = lightning_attention_npu_(q, k, v, ed_small, kv_history.clone())

    # Large decay rate (fast decay, short memory)
    ed_large = torch.full((1, h, 1, 1), 1.0, dtype=torch.float32, device=device)
    o_large, _ = lightning_attention_npu_(q, k, v, ed_large, kv_history.clone())

    # Verify both produce valid (non-NaN, non-Inf) outputs
    assert not torch.isnan(o_small).any(), "Small decay output contains NaN"
    assert not torch.isinf(o_small).any(), "Small decay output contains Inf"
    assert not torch.isnan(o_large).any(), "Large decay output contains NaN"
    assert not torch.isinf(o_large).any(), "Large decay output contains Inf"

    # The outputs should differ because different decay rates produce
    # different attention distributions.
    assert not torch.allclose(o_small, o_large, rtol=1e-3, atol=1e-3), (
        "Different decay rates should produce different outputs"
    )

    # Verify both outputs match naive reference
    o_ref_small, _ = _naive_triton_lightning_attention(q, k, v, ed_small, kv_history)
    o_ref_large, _ = _naive_triton_lightning_attention(q, k, v, ed_large, kv_history)

    torch.testing.assert_close(
        o_small.cpu(),
        o_ref_small.cpu(),
        rtol=1e-3,
        atol=1e-3,
    )
    torch.testing.assert_close(
        o_large.cpu(),
        o_ref_large.cpu(),
        rtol=1e-3,
        atol=1e-3,
    )

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Regressions for cross-block decay, feature splitting, and causal non-finite
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_lightning_attention_cross_block_decay_and_chunked_prefill():
    """Verify exact cross-block decay (vLLM #63446), empty/boundary lengths,
    and arbitrary-split chunked-prefill invariance.

    Shapes are reused across sub-checks to stay well within the nightly
    compilation budget.
    """
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    # 1. Exact block-boundary probe: unit key/value at t=255, unit query at t=256,
    #    slope=1.0 -> weight must be exp(-1), not 1.0 (reuses (1, 4, 257, 64, 64)).
    q_b = torch.zeros((1, 4, 257, 64), dtype=torch.float32, device=device)
    k_b = torch.zeros((1, 4, 257, 64), dtype=torch.float32, device=device)
    v_b = torch.zeros((1, 4, 257, 64), dtype=torch.float32, device=device)
    k_b[0, 0, 255, 0] = 1.0
    v_b[0, 0, 255, 0] = 1.0
    q_b[0, 0, 256, 0] = 1.0
    s_b = torch.tensor([1.0, 0.5, 0.1, 0.0], dtype=torch.float32, device=device)
    o_b, _ = lightning_attention_npu(q_b, k_b, v_b, s_b, block_size=256, kv_history=None)
    expected = torch.tensor(torch.exp(torch.tensor(-1.0)).item(), dtype=torch.float32)
    torch.testing.assert_close(o_b[0, 0, 256, 0].cpu(), expected, rtol=1e-4, atol=1e-4)

    # 2. Empty sequence (n=0) and boundary lengths (1, 255, 257) against FP64 recurrence.
    for n in (0, 1, 255, 257):
        q = _randn((1, 4, n, 64), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
        k = _randn((1, 4, n, 64), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
        v = _randn((1, 4, n, 64), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
        ed = torch.tensor([0.0, 0.01, 0.5, 0.917], dtype=torch.float32, device=device)
        kv_hist = _randn((1, 4, 64, 64), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)

        o_triton, kv_triton = lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=kv_hist.clone())
        o_ref, kv_ref = _recurrence_lightning_attention_ref(q, k, v, ed, kv_hist)
        assert o_triton.shape == (1, 4, n, 64)
        assert kv_triton.shape == kv_ref.shape
        torch.testing.assert_close(o_triton.cpu(), o_ref.cpu(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(kv_triton.cpu(), kv_ref.cpu(), rtol=1e-3, atol=1e-3)

    # 3. Non-256-aligned chunked-prefill equivalence: 128 + 128 == 256
    #    (reuses (1, 4, 128, 128, 128) and (1, 4, 256, 128, 128) already compiled above).
    q = _randn((1, 4, 256, 128), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    k = _randn((1, 4, 256, 128), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    v = _randn((1, 4, 256, 128), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    ed = torch.tensor([0.0, 0.05, 0.3, 0.8], dtype=torch.float32, device=device)
    kv_init = _randn((1, 4, 128, 128), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)

    o_full, kv_full = lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=kv_init.clone())
    o_p1, kv_p1 = lightning_attention_npu(
        q[:, :, :128], k[:, :, :128], v[:, :, :128], ed, block_size=256, kv_history=kv_init.clone()
    )
    o_p2, kv_p2 = lightning_attention_npu(
        q[:, :, 128:], k[:, :, 128:], v[:, :, 128:], ed, block_size=256, kv_history=kv_p1[:, :, -1].clone()
    )
    torch.testing.assert_close(torch.cat([o_p1, o_p2], dim=2).cpu(), o_full.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(kv_p2[:, :, -1].cpu(), kv_full[:, :, -1].cpu(), rtol=1e-3, atol=1e-3)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("qk_size", [256, 384])
def test_lightning_attention_feature_split(qk_size):
    """Verify d > 128 feature chunking slices kv_history per chunk and
    concatenates returned KV states along the feature axis (vLLM #72895)."""
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    b, h, n, e_dim = 1, 4, 257, 64
    q = _randn((b, h, n, qk_size), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    k = _randn((b, h, n, qk_size), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    v = _randn((b, h, n, e_dim), torch.float32, device, scale=SEMANTIC_INPUT_SCALE)
    ed = torch.tensor([0.0, 0.01, 0.5, 0.917], dtype=torch.float32, device=device)

    for with_history in (False, True):
        kv_hist = (
            _randn((b, h, qk_size, e_dim), torch.float32, device, scale=SEMANTIC_INPUT_SCALE) if with_history else None
        )
        o_triton, kv_triton = lightning_attention_npu(
            q, k, v, ed, block_size=256, kv_history=None if kv_hist is None else kv_hist.clone()
        )
        o_ref, kv_ref = _recurrence_lightning_attention_ref(q, k, v, ed, kv_hist)

        assert o_triton.shape == (b, h, n, e_dim)
        assert kv_triton.shape == (b, h, (n + BLOCK_SIZE - 1) // BLOCK_SIZE + 1, qk_size, e_dim)
        torch.testing.assert_close(o_triton.cpu(), o_ref.cpu(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(kv_triton.cpu(), kv_ref.cpu(), rtol=1e-3, atol=1e-3)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_lightning_attention_causal_future_nonfinite():
    """Verify future NaN/Inf in K or V under causal masking cannot poison
    earlier token outputs while preserving exact IEEE-754 semantics for t >= t_bad.

    Reuses (1, 4, 128, 64, 64) and (1, 4, 257, 64, 64) compiled by earlier tests.
    """
    init_device_properties_triton()
    device = "npu"

    b, h, n, d, e_dim = 1, 4, 128, 64, 64
    q_base = torch.ones((b, h, n, d), dtype=torch.float32, device=device)
    k_base = torch.ones((b, h, n, d), dtype=torch.float32, device=device)
    v_base = torch.ones((b, h, n, e_dim), dtype=torch.float32, device=device)
    ed = torch.zeros((h,), dtype=torch.float32, device=device)

    # 1. Future NaN in K at t=1 must leave t=0 at 64.0 and poison t>=1.
    k_nan = k_base.clone()
    k_nan[:, :, 1, :] = float("nan")
    o_k_nan, _ = lightning_attention_npu(q_base, k_nan, v_base, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_k_nan[0, 0, 0].cpu(), torch.full((e_dim,), 64.0), rtol=1e-5, atol=1e-5)
    assert torch.isnan(o_k_nan[0, 0, 1:]).all()

    # 2. Future NaN in a single column of V at t=1 must leave t=0 and other columns clean.
    v_nan = v_base.clone()
    v_nan[:, :, 1, 0] = float("nan")
    o_v_nan, _ = lightning_attention_npu(q_base, k_base, v_nan, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_v_nan[0, 0, 0].cpu(), torch.full((e_dim,), 64.0), rtol=1e-5, atol=1e-5)
    assert torch.isnan(o_v_nan[0, 0, 1:, 0]).all()
    torch.testing.assert_close(o_v_nan[0, 0, 1, 1:].cpu(), torch.full((e_dim - 1,), 128.0), rtol=1e-5, atol=1e-5)

    # 3. Future +inf in V at t=1 and K at t=1, plus IEEE-754 (+inf)*(+inf)=+inf,
    #    0*(-inf)=NaN, and (+inf)+(-inf)=NaN.
    v_inf = v_base.clone()
    v_inf[:, :, 1, 0] = float("inf")
    o_v_inf, _ = lightning_attention_npu(q_base, k_base, v_inf, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_v_inf[0, 0, 0].cpu(), torch.full((e_dim,), 64.0), rtol=1e-5, atol=1e-5)
    assert torch.isposinf(o_v_inf[0, 0, 1:, 0]).all()
    torch.testing.assert_close(o_v_inf[0, 0, 1, 1:].cpu(), torch.full((e_dim - 1,), 128.0), rtol=1e-5, atol=1e-5)

    k_inf = k_base.clone()
    k_inf[:, :, 1, :] = float("inf")
    o_k_inf, _ = lightning_attention_npu(q_base, k_inf, v_base, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_k_inf[0, 0, 0].cpu(), torch.full((e_dim,), 64.0), rtol=1e-5, atol=1e-5)
    assert torch.isposinf(o_k_inf[0, 0, 1:]).all()

    # (+inf) * (+inf) -> +inf (not NaN); (+inf) + (-inf) -> NaN.
    o_inf_inf, _ = lightning_attention_npu(q_base, k_inf, v_inf, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_inf_inf[0, 0, 0].cpu(), torch.full((e_dim,), 64.0), rtol=1e-5, atol=1e-5)
    assert torch.isposinf(o_inf_inf[0, 0, 1, 0])

    v_cancel = v_base.clone()
    v_cancel[:, :, 1, 0] = float("inf")
    v_cancel[:, :, 2, 0] = float("-inf")
    o_cancel, _ = lightning_attention_npu(q_base, k_base, v_cancel, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_cancel[0, 0, 0].cpu(), torch.full((e_dim,), 64.0), rtol=1e-5, atol=1e-5)
    assert torch.isposinf(o_cancel[0, 0, 1, 0])
    assert torch.isnan(o_cancel[0, 0, 2, 0])

    q_zero = q_base.clone()
    q_zero[:, :, 1, :] = 0.0
    v_ninf = v_base.clone()
    v_ninf[:, :, 1, 0] = float("-inf")
    o_zinf, _ = lightning_attention_npu(q_zero, k_base, v_ninf, ed, block_size=256, kv_history=None)
    torch.testing.assert_close(o_zinf[0, 0, 0, 0].cpu(), torch.tensor(64.0), rtol=1e-5, atol=1e-5)
    assert torch.isnan(o_zinf[0, 0, 1, 0])

    # 4. Cross-block future NaN at t=256 (block 1) leaves block 0 (t<=255) finite;
    #    reuses (1, 4, 257, 64, 64).
    q_cb = torch.ones((1, 4, 257, 64), dtype=torch.float32, device=device)
    k_cb = torch.ones((1, 4, 257, 64), dtype=torch.float32, device=device)
    v_cb = torch.ones((1, 4, 257, 64), dtype=torch.float32, device=device)
    v_cb[:, :, 256, :] = float("nan")
    o_cb, _ = lightning_attention_npu(q_cb, k_cb, v_cb, ed, block_size=256, kv_history=None)
    assert torch.isfinite(o_cb[:, :, :256, :]).all()
    torch.testing.assert_close(o_cb[0, 0, 255].cpu(), torch.full((64,), 256.0 * 64.0), rtol=1e-3, atol=1e-3)
    assert torch.isnan(o_cb[0, 0, 256]).all()

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
