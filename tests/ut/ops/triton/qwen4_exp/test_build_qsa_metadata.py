# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Ascend uniform QSA metadata guard and builder config binding.

Runs on CPU in ``tests/ut`` without requiring an NPU device or Triton compilation.
Real NPU Triton parity tests live in ``tests/e2e/pull_request/one_card/test_build_qsa_metadata.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp import build_qsa_metadata as mod


def _npu_view(
    dtype: torch.dtype,
    *shape: int,
    contiguous: bool = True,
    device_type: str = "npu",
) -> SimpleNamespace:
    """Metadata-only tensor view for exercising every guard rule on CPU."""
    return SimpleNamespace(
        device=SimpleNamespace(type=device_type),
        dtype=dtype,
        shape=shape,
        ndim=len(shape),
        numel=lambda: shape[0],
        is_contiguous=lambda: contiguous,
    )


def _make_view_case(ring: int, query_len: int, num_reqs: int = 2, compress_ratio: int | None = None):
    num_tokens = num_reqs * query_len
    offsets = torch.arange(num_reqs + 1, dtype=torch.int32) * query_len
    comp = 1 if ring else (4 if compress_ratio is None else compress_ratio)
    common = SimpleNamespace(
        num_reqs=num_reqs,
        max_query_len=query_len,
        num_actual_tokens=num_tokens,
        query_start_loc_cpu=offsets,
        query_start_loc=_npu_view(torch.int32, num_reqs + 1),
        seq_lens=_npu_view(torch.int32, num_reqs),
        block_table_tensor=_npu_view(torch.int32, num_reqs, 8),
        slot_mapping=_npu_view(torch.int64, num_tokens),
        pcp_context=None,
    )
    bufs = [_npu_view(dtype, num_tokens + 127) for dtype in (torch.int32, torch.int64, torch.int32, torch.int64)]
    kw = dict(storage_block_size=1 if ring else 16, compress_ratio=comp, circular_buffer_size=ring)
    return common, bufs, kw


@pytest.mark.parametrize("ring", [0, 16])
@pytest.mark.parametrize(
    "case_name",
    [
        "valid",
        "no_spec",
        "adaptive",
        "unknown_config",
        "pcp",
        "bad_cpu_offsets",
        "trimmed_cpu_offsets",
        "padded_actual_tokens",
        "q5",
        "q4096",
        "non_contiguous_slot",
        "wrong_dtype",
        "cpu_device",
    ],
)
def test_guard_isolated_rules_and_fallback_cpu(monkeypatch, ring: int, case_name: str):
    """Every individual guard condition must reject an otherwise-eligible batch on CPU."""
    query_len = 4096 if case_name == "q4096" else (5 if case_name == "q5" else 3)
    common, bufs, kw = _make_view_case(ring, query_len)
    config = SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=case_name == "adaptive"))

    if case_name == "unknown_config":
        config = None
    elif case_name == "no_spec":
        config.speculative_config = None
    elif case_name == "pcp":
        common.pcp_context = object()
    elif case_name == "bad_cpu_offsets":
        common.query_start_loc_cpu = torch.tensor([0, 2, 6], dtype=torch.int32)
    elif case_name == "trimmed_cpu_offsets":
        common.query_start_loc_cpu = common.query_start_loc_cpu[:2]
    elif case_name == "padded_actual_tokens":
        common.num_actual_tokens = common.num_actual_tokens + 3
    elif case_name == "non_contiguous_slot":
        bufs[3] = _npu_view(torch.int64, common.num_actual_tokens + 127, contiguous=False)
    elif case_name == "wrong_dtype":
        bufs[1] = _npu_view(torch.int32, common.num_actual_tokens + 127)
    elif case_name == "cpu_device":
        common.seq_lens = _npu_view(torch.int32, common.num_reqs, device_type="cpu")

    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: config)
    eligible = mod.can_use_ascend_uniform_qsa_metadata(common, *bufs, **kw)

    if case_name in ("valid", "no_spec"):
        assert eligible
        return

    assert not eligible
    fallback = Mock(return_value=tuple(bufs))
    result = mod.build_qsa_metadata_ascend(common, *bufs, fallback_fn=fallback, request_capacity=48, **kw)
    assert result is fallback.return_value
    fallback.assert_called_once_with(common, *bufs, k_work_metadata_buffer=None, request_capacity=48, **kw)


def test_guard_rejects_query_len_exceeding_compress_ratio_cpu(monkeypatch):
    common, bufs, kw = _make_view_case(ring=0, query_len=3, compress_ratio=2)
    config = SimpleNamespace(speculative_config=None)
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: config)

    assert not mod.can_use_ascend_uniform_qsa_metadata(common, *bufs, **kw)
    fallback = Mock(return_value=tuple(bufs))
    mod.build_qsa_metadata_ascend(common, *bufs, fallback_fn=fallback, request_capacity=2, **kw)
    fallback.assert_called_once()


@pytest.mark.parametrize("ring", [0, 16])
@pytest.mark.parametrize(
    ("builder_adaptive", "global_adaptive", "expected_eligible"),
    [
        (True, True, False),
        (True, None, False),  # Draft capture / missing global context with adaptive builder
        (True, False, False),  # Builder adaptive ON overrides stale/mismatched global config
        (False, None, True),  # Draft capture with non-adaptive builder stays on fast path
        (False, False, True),
        (False, True, True),  # Builder's own vllm_config takes precedence over global context
        (None, False, False),  # Unknown builder vllm_config fails closed
    ],
)
def test_builder_context_takes_precedence_over_global_config(
    monkeypatch,
    ring: int,
    builder_adaptive: bool | None,
    global_adaptive: bool | None,
    expected_eligible: bool,
):
    """Builder-bound ``vllm_config`` must govern dispatch regardless of global config state."""
    common, bufs, kw = _make_view_case(ring, query_len=3)
    builder_cfg = (
        None
        if builder_adaptive is None
        else SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=builder_adaptive))
    )
    global_cfg = (
        None
        if global_adaptive is None
        else SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=global_adaptive))
    )
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: global_cfg)

    with mod.qsa_metadata_builder_context(builder_cfg):
        assert mod.can_use_ascend_uniform_qsa_metadata(common, *bufs, **kw) is expected_eligible

    # ContextVar must reset cleanly after exiting the builder context.
    assert mod._ACTIVE_BUILDER_ADAPTIVE_VERIFICATION.get() is None


def test_builder_context_resets_on_exception():
    cfg = SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=False))
    with pytest.raises(ValueError, match="boom"), mod.qsa_metadata_builder_context(cfg):
        assert mod._ACTIVE_BUILDER_ADAPTIVE_VERIFICATION.get() is False
        raise ValueError("boom")
    assert mod._ACTIVE_BUILDER_ADAPTIVE_VERIFICATION.get() is None


def test_real_cpu_tensors_delegate_to_fallback(monkeypatch):
    """Sanity check with real CPU torch.Tensors (always rejected due to non-NPU device)."""
    device = torch.device("cpu")
    config = SimpleNamespace(speculative_config=None)
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: config)

    q_cpu = torch.tensor([0, 3, 6], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=6,
        max_query_len=3,
        query_start_loc_cpu=q_cpu,
        query_start_loc=q_cpu,
        seq_lens=torch.tensor([12, 20], dtype=torch.int32, device=device),
        block_table_tensor=torch.ones((2, 4), dtype=torch.int32, device=device),
        slot_mapping=torch.arange(6, dtype=torch.int64, device=device),
        pcp_context=None,
    )
    bufs = (
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int64),
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int64),
    )
    fallback = Mock(return_value=bufs)
    out = mod.build_qsa_metadata_ascend(
        common,
        *bufs,
        storage_block_size=16,
        compress_ratio=4,
        fallback_fn=fallback,
    )
    assert out is bufs
    fallback.assert_called_once()


@pytest.mark.parametrize("ring", [0, 16])
@pytest.mark.parametrize(
    "fault",
    ["device_offsets", "extra_cpu_row", "offset_origin", "short_token_to_req", "short_block_table"],
)
def test_qsa_malformed_layout_rejects(monkeypatch, ring: int, fault: str):
    """Keep every unrelated layout constraint valid so a bad layout cannot hide behind another rejection."""
    common, bufs, kw = _make_view_case(ring, query_len=3)
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: SimpleNamespace(speculative_config=None))
    assert mod.can_use_ascend_uniform_qsa_metadata(common, *bufs, **kw)
    if fault == "device_offsets":
        common.query_start_loc = _npu_view(torch.int32, common.num_reqs)
    elif fault == "extra_cpu_row":
        common, bufs, kw = _make_view_case(ring, query_len=3, num_reqs=1)
        common.query_start_loc_cpu = torch.tensor([0, 0, 3], dtype=torch.int32)
    elif fault == "offset_origin":
        common.query_start_loc_cpu = common.query_start_loc_cpu + 1
    elif fault == "short_token_to_req":
        bufs[0] = _npu_view(torch.int32, common.num_actual_tokens - 1)
    elif fault == "short_block_table":
        common.block_table_tensor = _npu_view(torch.int32, common.num_reqs - 1, 8)
    assert not mod.can_use_ascend_uniform_qsa_metadata(common, *bufs, **kw)
    fallback = Mock(return_value=tuple(bufs))
    result = mod.build_qsa_metadata_ascend(common, *bufs, fallback_fn=fallback, request_capacity=48, **kw)
    assert result is fallback.return_value
    fallback.assert_called_once_with(common, *bufs, k_work_metadata_buffer=None, request_capacity=48, **kw)
