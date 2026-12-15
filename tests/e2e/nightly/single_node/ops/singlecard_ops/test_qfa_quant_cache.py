# SPDX-License-Identifier: Apache-2.0
"""Compare A3 QFA preparation with the split writer, including packet padding."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import AscendQFA3Int8Impl, qfa_int8_paged_cache_views
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op


@pytest.mark.skipif(not get_current_hardware_profile().supports(HardwareCapability.QFA_QUANT_CACHE), reason="A3 only")
@pytest.mark.parametrize("heads", [2, 4, 8, 16])
@pytest.mark.parametrize("n", [1, 4, 16, 47, 48, 49, 128, 256, 512, 1024, 4096, 8192])
@torch.inference_mode()
def test_qfa_quant_cache(n, heads):
    assert enable_custom_op()
    impl = object.__new__(AscendQFA3Int8Impl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, 1, 256
    impl.kv_sharing_target_layer_name = None
    impl.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
    )
    with patch.object(AscendAttentionBackendImpl, "__init__", return_value=None):
        impl.__init__()
    assert impl._fused_quant_cache
    if n == 1:
        with patch.object(AscendAttentionBackendImpl, "__init__", return_value=None):
            unsupported = object.__new__(AscendQFA3Int8Impl)
            unsupported.num_heads, unsupported.num_kv_heads, unsupported.head_size = 1, 1, 256
            unsupported.vllm_config = impl.vllm_config
            unsupported.__init__()
        assert not unsupported._fused_quant_cache
    pitch = 66048 + 256
    blocks = n // 128 + 4
    raw = torch.full((blocks * pitch + 32,), 13, dtype=torch.int8, device="npu")
    cache = qfa_int8_paged_cache_views(raw[32:], blocks, 1, 256, 128, page_stride_bytes=pitch)
    q, k, v = [torch.randn(n + 1, h, 256, dtype=torch.bfloat16, device="npu") for h in (heads, 1, 1)]
    q[0].zero_()
    k[0].zero_()
    v[0, 0, :6].copy_(torch.tensor([-256, -128, -2.5, 0.5, 1.5, 256], dtype=v.dtype, device="npu"))
    scale = torch.ones(1, device="npu")
    slots = torch.arange(n, device="npu") + 127
    metadata = SimpleNamespace(num_actual_tokens=n, slot_mapping=slots)

    if n == 1:
        op = torch.ops._C_ascend.qfa_quant_cache
        args = (q[:n], k[:n], v[:n], scale, slots // 128, slots % 128, *cache)
        meta_q, meta_scale = op(*(t.to("meta") for t in args))
        assert meta_q.shape == (n, heads, 256) and meta_q.dtype == torch.int8
        assert meta_scale.shape == (heads, n) and meta_scale.dtype == torch.float32
        with pytest.raises(RuntimeError, match="Unsupported Q head count"):
            op(q[:n, :1], *args[1:])

    def prepare():
        return impl._prepare_qfa_inputs(q, k, v, cache, metadata, None, scale)

    with patch("vllm_ascend.attention.attention_int8_gqa.notify_kv_cache_written") as notify:
        impl._fused_quant_cache = False
        expected = prepare()
        packet = raw.clone()
        raw.fill_(13)
        impl._fused_quant_cache = True
        notify.reset_mock()
        with patch.object(impl, "reshape_and_cache", side_effect=AssertionError("unexpected fallback")):
            actual = prepare()
        notify.assert_called_once_with()
        assert torch.equal(raw, packet)
        for a, b in zip(actual, expected):
            assert a.is_contiguous()
            assert torch.equal(a.flatten().view(torch.uint8), b.flatten().view(torch.uint8))


@pytest.mark.skipif(not get_current_hardware_profile().supports(HardwareCapability.QFA_QUANT_CACHE), reason="A3 only")
@torch.inference_mode()
def test_qfa_quant_cache_queued_views():
    """Drop temporary views between launches without a host sync in the loop."""
    assert enable_custom_op()
    op = torch.ops._C_ascend.qfa_quant_cache
    pitch = 66048 + 256
    raw = torch.full((2 * pitch,), 13, dtype=torch.int8, device="npu")
    cache = qfa_int8_paged_cache_views(raw, 2, 1, 256, 128, page_stride_bytes=pitch)
    q, k, v = [torch.randn(16, h, 256, dtype=torch.bfloat16, device="npu") for h in (16, 1, 1)]
    scale = torch.ones(1, device="npu")
    slots = torch.arange(16, device="npu") + 128
    expected = op(q, k, v, scale, slots // 128, slots % 128, *cache)
    packet = raw.clone()
    torch.npu.synchronize()

    # Exercise transient Python-backed views and allocator reuse on the same stream.
    results = []
    for _ in range(16):
        for n in (4, 15, 14, 16):
            raw.fill_(13)
            results.append(op(q[:n], k[:n], v[:n], scale, slots[:n] // 128, slots[:n] % 128, *cache))
    torch.npu.synchronize()

    assert torch.equal(raw, packet)
    for q_int8, descale in results:
        n = q_int8.shape[0]
        assert torch.equal(q_int8, expected[0][:n])
        assert torch.equal(descale, expected[1][:, :n])
