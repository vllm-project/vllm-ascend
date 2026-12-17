# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fallback-gate tests for ``triton_decode_attn``.

The gate runs inside ACL-graph capture, so every unsupported input must return
``False`` (fall back to FIA) instead of raising. These tests build the impl
without the engine to exercise that contract directly.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendAttentionState,
    AscendMetadata,
)

_BLOCK_SIZE = 128
_NUM_HEADS = 8
_NUM_KV_HEADS = 2
_HEAD_SIZE = 64


def _make_impl(**overrides) -> AscendAttentionBackendImpl:
    impl = object.__new__(AscendAttentionBackendImpl)
    impl._triton_decode_attn = True
    impl.sliding_window = None
    impl.sinks = None
    impl.enable_c8_quant = False
    impl.attn_type = AttentionType.DECODER
    impl.is_pcp_decode_sharded = False
    impl.use_pcp = False
    impl.num_heads = _NUM_HEADS
    impl.num_kv_heads = _NUM_KV_HEADS
    impl.head_size = _HEAD_SIZE
    impl.scale = _HEAD_SIZE**-0.5
    impl.key_cache = torch.empty(4, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_SIZE, dtype=torch.bfloat16)
    impl.value_cache = torch.empty(4, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_SIZE, dtype=torch.bfloat16)
    for name, value in overrides.items():
        setattr(impl, name, value)
    return impl


def _make_metadata(**overrides) -> AscendMetadata:
    metadata = AscendMetadata(
        attn_state=AscendAttentionState.DecodeOnly,
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
        seq_lens_gpu=torch.ones((2,), dtype=torch.int32),
        actual_seq_lengths_q=[1, 2],
    )
    for name, value in overrides.items():
        setattr(metadata, name, value)
    return metadata


def _active(impl, metadata) -> bool:
    with patch("vllm_ascend.attention.attention_v1.is_dcp_enabled", return_value=False):
        return impl._triton_decode_active(metadata)


def test_accepts_supported_decode():
    assert _active(_make_impl(), _make_metadata())


def test_rejects_when_switch_is_off():
    impl = _make_impl()
    impl._triton_decode_attn = False
    assert not _active(impl, _make_metadata())


@pytest.mark.parametrize(
    "overrides",
    [
        {"attn_state": AscendAttentionState.ChunkedPrefill},
        {"actual_seq_lengths_q": [1, 3]},
        {"block_tables": torch.zeros((2, 4), dtype=torch.int64)},
        {"block_tables": torch.zeros((4, 2), dtype=torch.int32).t()},
        {"seq_lens_gpu": torch.ones((2,), dtype=torch.int64)},
        {"seq_lens_gpu": torch.ones((3,), dtype=torch.int32)},
        {"block_tables": None},
        {"seq_lens_gpu": None},
        {"actual_seq_lengths_q": []},
    ],
)
def test_rejects_bad_metadata(overrides):
    assert not _active(_make_impl(), _make_metadata(**overrides))


@pytest.mark.parametrize(
    "attr,value",
    [
        ("sliding_window", 1024),
        ("sinks", torch.zeros(1, dtype=torch.bfloat16)),
        ("enable_c8_quant", True),
        ("use_pcp", True),
        ("is_pcp_decode_sharded", True),
        ("head_size", 96),
        ("head_size", 512),
    ],
)
def test_rejects_unsupported_impl(attr, value):
    assert not _active(_make_impl(**{attr: value}), _make_metadata())


def test_rejects_non_decoder_attention_type():
    impl = _make_impl(attn_type=AttentionType.ENCODER)
    assert not _active(impl, _make_metadata())


def test_rejects_dcp():
    impl, metadata = _make_impl(), _make_metadata()
    with patch("vllm_ascend.attention.attention_v1.is_dcp_enabled", return_value=True):
        assert not impl._triton_decode_active(metadata)


def test_rejects_fp8_kv_cache():
    impl = _make_impl(
        key_cache=torch.empty(4, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_SIZE, dtype=torch.float8_e4m3fn),
        value_cache=torch.empty(4, _BLOCK_SIZE, _NUM_KV_HEADS, _HEAD_SIZE, dtype=torch.float8_e4m3fn),
    )
    assert not _active(impl, _make_metadata())


def test_rejects_mismatched_kv_caches():
    impl = _make_impl(value_cache=torch.empty(4, _BLOCK_SIZE, _NUM_KV_HEADS + 1, _HEAD_SIZE))
    assert not _active(impl, _make_metadata())


def test_rejects_unknown_kv_layout():
    impl = _make_impl(
        key_cache=torch.empty(4, 64, _NUM_KV_HEADS, _HEAD_SIZE),
        value_cache=torch.empty(4, 64, _NUM_KV_HEADS, _HEAD_SIZE),
    )
    assert not _active(impl, _make_metadata())


def test_rejects_non_multiple_heads():
    assert not _active(_make_impl(num_heads=7), _make_metadata())


def test_rejects_bnsd_layout_gate_still_active_only_if_valid():
    impl = _make_impl(
        key_cache=torch.empty(4, _NUM_KV_HEADS, _BLOCK_SIZE, _HEAD_SIZE, dtype=torch.bfloat16),
        value_cache=torch.empty(4, _NUM_KV_HEADS, _BLOCK_SIZE, _HEAD_SIZE, dtype=torch.bfloat16),
    )
    assert _active(impl, _make_metadata())


def test_triton_path_pads_seq_lens_and_uses_table_width():
    impl = _make_impl()
    metadata = _make_metadata(seq_lens_gpu=torch.ones((1,), dtype=torch.int32))
    output = torch.empty((2, _NUM_HEADS, _HEAD_SIZE))

    with (
        patch("vllm_ascend.attention.attention_v1.paged_decode_attention") as kernel,
        patch("vllm_ascend.attention.attention_v1.logger"),
    ):
        result, num_tokens = impl._full_graph_fia_triton(
            torch.empty((2, _NUM_HEADS, _HEAD_SIZE)), metadata, output
        )

    assert num_tokens == 2
    assert result is output
    kwargs = kernel.call_args.kwargs
    assert kwargs["max_pages"] == metadata.block_tables.shape[1]
    assert kwargs["block_size"] == _BLOCK_SIZE
    assert kwargs["block_table"] is metadata.block_tables
    assert kwargs["seq_lens"].tolist() == [1, 1]
    assert kwargs["seq_lens"].dtype == torch.int32
    assert kwargs["out"].shape == (2, _NUM_HEADS, _HEAD_SIZE)


class _FiaPathTaken(Exception):
    """Sentinel raised by the stubbed FIA entry point."""


def test_full_graph_fia_falls_back_when_gate_closed():
    impl = _make_impl()
    impl._triton_decode_attn = False
    metadata = _make_metadata()
    query = torch.empty((2, _NUM_HEADS, _HEAD_SIZE))

    # The sentinel proves control reached ``_get_fia_params``; everything after
    # it needs the full engine and is irrelevant to the dispatch check.
    with patch.object(impl, "_get_fia_params", side_effect=_FiaPathTaken) as get_params:
        with pytest.raises(_FiaPathTaken):
            impl.full_graph_fia(query, None, None, metadata, torch.empty_like(query))

    get_params.assert_called_once()


def test_full_graph_fia_uses_triton_when_gate_open():
    impl = _make_impl()
    metadata = _make_metadata()
    query = torch.empty((2, _NUM_HEADS, _HEAD_SIZE))
    output = torch.empty_like(query)

    with (
        patch.object(impl, "_get_fia_params", side_effect=AssertionError("FIA must not run")) as get_params,
        patch.object(impl, "_full_graph_fia_triton", return_value=(output, 2)) as triton_path,
        patch("vllm_ascend.attention.attention_v1.is_dcp_enabled", return_value=False),
    ):
        result, num_tokens = impl.full_graph_fia(query, None, None, metadata, output)

    assert result is output
    assert num_tokens == 2
    triton_path.assert_called_once_with(query, metadata, output)
    get_params.assert_not_called()
