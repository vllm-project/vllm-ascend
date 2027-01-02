# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention import mla_v1


def test_bnsd_nbsd_succeeds_without_fallback():
    B, N, S, D = 2, 4, 1, 16
    nbsd_out = torch.randn(N, B, S, D)
    calls = []

    def fake_fia_v2(q, k, v, **kwargs):
        calls.append(kwargs["input_layout"])
        return nbsd_out, torch.zeros(B)

    impl = mla_v1.AscendMLAImpl.__new__(mla_v1.AscendMLAImpl)
    q = torch.zeros(B, N, S, D)
    k = torch.zeros(B, 1, S, D)

    with patch.object(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", side_effect=fake_fia_v2):
        out, _ = mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, q, k, {"input_layout": "BNSD_NBSD"})

    assert torch.equal(out, nbsd_out)
    assert not getattr(impl, "_bnsd_nbsd_unsupported", False)
    assert calls == ["BNSD_NBSD"]


def test_bnsd_nbsd_unsupported_falls_back_transposes_and_caches():
    B, N, S, D = 2, 4, 1, 16
    bnsd_out = torch.arange(B * N * S * D, dtype=torch.float32).reshape(B, N, S, D)
    expected_nbsd = bnsd_out.transpose(0, 1).contiguous()
    calls = []

    def fake_fia_v2(q, k, v, **kwargs):
        calls.append(kwargs["input_layout"])
        if kwargs["input_layout"] == "BNSD_NBSD":
            raise RuntimeError("input_layout BNSD_NBSD is not supported on this CANN build")
        return bnsd_out, torch.zeros(B)

    impl = mla_v1.AscendMLAImpl.__new__(mla_v1.AscendMLAImpl)
    q = torch.zeros(B, N, S, D)
    k = torch.zeros(B, 1, S, D)

    with patch.object(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", side_effect=fake_fia_v2):
        out1, _ = mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, q, k, {"input_layout": "BNSD_NBSD"})
        out2, _ = mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, q, k, {"input_layout": "BNSD_NBSD"})

    assert torch.equal(out1, expected_nbsd)
    assert torch.equal(out2, expected_nbsd)
    assert impl._bnsd_nbsd_unsupported is True
    assert calls == ["BNSD_NBSD", "BNSD", "BNSD"]


def test_unrelated_runtime_error_is_not_swallowed():
    B, N, S, D = 2, 4, 1, 16
    calls = []

    def fake_fia_v2(q, k, v, **kwargs):
        calls.append(kwargs["input_layout"])
        raise RuntimeError("NPU out of memory")

    impl = mla_v1.AscendMLAImpl.__new__(mla_v1.AscendMLAImpl)
    q = torch.zeros(B, N, S, D)
    k = torch.zeros(B, 1, S, D)

    with (
        patch.object(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", side_effect=fake_fia_v2),
        pytest.raises(RuntimeError, match="NPU out of memory"),
    ):
        mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, q, k, {"input_layout": "BNSD_NBSD"})

    assert not getattr(impl, "_bnsd_nbsd_unsupported", False)
    assert calls == ["BNSD_NBSD"]


def test_failed_fallback_does_not_cache_flag():
    B, N, S, D = 2, 4, 1, 16
    calls = []

    def fake_fia_v2(q, k, v, **kwargs):
        calls.append(kwargs["input_layout"])
        if kwargs["input_layout"] == "BNSD_NBSD":
            raise RuntimeError("BNSD_NBSD layout unsupported")
        raise RuntimeError("BNSD failed with device error")

    impl = mla_v1.AscendMLAImpl.__new__(mla_v1.AscendMLAImpl)
    q = torch.zeros(B, N, S, D)
    k = torch.zeros(B, 1, S, D)

    with (
        patch.object(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", side_effect=fake_fia_v2),
        pytest.raises(RuntimeError, match="BNSD failed with device error"),
    ):
        mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, q, k, {"input_layout": "BNSD_NBSD"})

    assert not getattr(impl, "_bnsd_nbsd_unsupported", False)
    assert calls == ["BNSD_NBSD", "BNSD"]


@pytest.mark.parametrize(
    "message",
    [
        "query tensor dim does not match input_layout shape",
        "invalid query shape for input_layout BNSD_NBSD",
        "BNSD_NBSD query dtype is not supported",
    ],
)
def test_layout_shape_or_dtype_error_is_not_swallowed(message):
    B, N, S, D = 2, 4, 1, 16
    calls = []

    def fake_fia_v2(q, k, v, **kwargs):
        calls.append(kwargs["input_layout"])
        raise RuntimeError(message)

    impl = mla_v1.AscendMLAImpl.__new__(mla_v1.AscendMLAImpl)
    q = torch.zeros(B, N, S, D)
    k = torch.zeros(B, 1, S, D)

    with (
        patch.object(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", side_effect=fake_fia_v2),
        pytest.raises(RuntimeError, match=message),
    ):
        mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, q, k, {"input_layout": "BNSD_NBSD"})

    assert not getattr(impl, "_bnsd_nbsd_unsupported", False)
    assert calls == ["BNSD_NBSD"]


def test_cached_fallback_does_not_change_other_layouts():
    impl = mla_v1.AscendMLAImpl.__new__(mla_v1.AscendMLAImpl)
    impl._bnsd_nbsd_unsupported = True
    query = torch.zeros(2, 1, 4, 16)
    key = torch.zeros(2, 1, 1, 16)
    nbsd_output = torch.zeros(4, 2, 1, 16)

    with patch.object(mla_v1.torch_npu, "npu_fused_infer_attention_score_v2", return_value=(nbsd_output, None)) as fia:
        output, _ = mla_v1._exec_fia_v2_decode_with_bnsd_fallback(impl, query, key, {"input_layout": "BSND_NBSD"})

    fia.assert_called_once_with(query, key, key, input_layout="BSND_NBSD")
    assert output is nbsd_output
