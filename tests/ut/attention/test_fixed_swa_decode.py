# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fixed-length sliding-window decode (fixed_swa_decode_config)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

import vllm_ascend.attention.attention_v1 as attn_module
from vllm_ascend.ascend_config import AscendConfig, FixedSwaDecodeConfig
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendMetadata,
    build_fixed_swa_inputs,
    fixed_swa_num_window_blocks,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm_ascend.worker.v2 import attn_utils


def _reference_visible(seq_len: int, query_len: int, window: int) -> list[set[int]]:
    """Absolute KV positions each query row reads (FIA sparse_mode=4, pre_tokens=window, next_tokens=0)."""
    seq_len = max(seq_len, query_len)
    rows = []
    for j in range(query_len):
        pos = seq_len - query_len + j
        rows.append(set(range(max(0, pos - window), pos + 1)))
    return rows


def _check_against_reference(seq_lens, query_len, window, block_size, max_blocks):
    num_reqs = len(seq_lens)
    # Distinct physical ids so that a wrong gather is visible: logical block i of request b -> 1000 * b + i.
    block_tables = torch.tensor(
        [[1000 * b + i for i in range(max_blocks)] for b in range(num_reqs)],
        dtype=torch.int32,
    )
    bt_win, mask, kv_len = build_fixed_swa_inputs(
        torch.tensor(seq_lens, dtype=torch.int32), block_tables, query_len, window, block_size
    )
    nwb = fixed_swa_num_window_blocks(window, query_len, block_size)
    assert kv_len == nwb * block_size
    assert bt_win.shape == (num_reqs, nwb) and bt_win.dtype == torch.int32
    assert mask.shape == (num_reqs, 1, query_len, kv_len) and mask.dtype == torch.bool
    for b, seq_len in enumerate(seq_lens):
        for j, expected in enumerate(_reference_visible(seq_len, query_len, window)):
            seen = set()
            for col in range(kv_len):
                if mask[b, 0, j, col]:
                    continue
                physical = int(bt_win[b, col // block_size])
                logical_block, request = physical % 1000, physical // 1000
                assert request == b
                seen.add(logical_block * block_size + col % block_size)
            assert seen == expected, (seq_len, j)
            assert seen, "a query row must never be fully masked"


@pytest.mark.parametrize(
    ("window", "query_len", "block_size", "expected"),
    [(1024, 4, 128, 10), (1024, 5, 128, 10), (1024, 1, 128, 9), (8, 3, 4, 4), (10, 2, 4, 4)],
)
def test_num_window_blocks(window, query_len, block_size, expected):
    assert fixed_swa_num_window_blocks(window, query_len, block_size) == expected


@pytest.mark.parametrize("query_len", [1, 2, 4, 5])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [1, 3, 7, 8, 9],  # below the window, including padding rows (seq_len < query_len)
        [16, 17, 19, 20],  # around the window (W = 16) and block boundaries
        [23, 24, 25, 31, 32, 33],  # on and next to block boundaries past the window
        [61, 64, 70],  # long context
    ],
)
@pytest.mark.parametrize(("window", "block_size"), [(16, 4), (10, 4)])  # W a multiple of the block size, and not
def test_mask_and_window_view_match_reference(seq_lens, query_len, window, block_size):
    _check_against_reference(seq_lens, query_len, window, block_size, max_blocks=20)


def test_short_block_table_is_clamped():
    # Fewer block-table columns than window blocks: gathered columns are clamped and the
    # positions past the end stay masked.
    _check_against_reference([5, 6], query_len=2, window=16, block_size=4, max_blocks=2)


def _impl(**overrides):
    impl = AscendAttentionBackendImpl.__new__(AscendAttentionBackendImpl)
    impl.sliding_window = 16
    impl.sinks = None
    impl.enable_c8_quant = False
    impl.use_bnsd_kv_cache = True
    impl.key_cache = torch.zeros(8, 2, 4, 8)
    impl.value_cache = torch.zeros(8, 2, 4, 8)
    impl._fixed_swa_decode_enabled = True
    impl._layer_name = "model.layers.0.self_attn.attn"
    for name, value in overrides.items():
        setattr(impl, name, value)
    return impl


def _device_seq_lens(num_reqs):
    # Stand-in for the persistent device buffer: only its device type and length are inspected.
    return SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(num_reqs,))


def _metadata(num_reqs=3, query_len=4, **overrides):
    metadata = AscendMetadata(
        actual_seq_lengths_q=[query_len * (i + 1) for i in range(num_reqs)],
        seq_lens_gpu=_device_seq_lens(num_reqs),
        block_tables=torch.zeros(num_reqs, 8, dtype=torch.int32),
    )
    for name, value in overrides.items():
        setattr(metadata, name, value)
    return metadata


def _shape(impl, metadata, num_tokens=12, is_draft_model=False):
    query = torch.zeros(num_tokens, 4, 8)
    with patch.object(attn_module, "_EXTRA_CTX", SimpleNamespace(is_draft_model=is_draft_model)):
        return impl._fixed_swa_shape(query, metadata)


def test_eligible_step_uses_fixed_path():
    assert _shape(_impl(), _metadata()) == (3, 4)


@pytest.mark.parametrize(
    ("impl_overrides", "metadata_overrides", "kwargs"),
    [
        ({"_fixed_swa_decode_enabled": False}, {}, {}),
        ({"sliding_window": None}, {}, {}),
        ({}, {}, {"is_draft_model": True}),
        ({"sinks": torch.zeros(4)}, {}, {}),
        ({"enable_c8_quant": True}, {}, {}),
        ({"use_bnsd_kv_cache": False}, {}, {}),
        ({"key_cache": None}, {}, {}),
        ({"key_cache": torch.zeros(8, 4, 2, 8).transpose(1, 2)}, {}, {}),
        ({}, {"actual_seq_lengths_q": [4, 9, 12]}, {}),
        ({}, {"actual_seq_lengths_q": [4, 8]}, {"num_tokens": 9}),
        ({}, {"seq_lens_gpu": None}, {}),
        ({}, {"block_tables": torch.zeros(2, 8, dtype=torch.int32)}, {}),
    ],
    ids=[
        "disabled",
        "full_attention",
        "draft_model",
        "sinks",
        "c8",
        "token_major_cache",
        "no_cache",
        "non_contiguous_cache",
        "non_uniform_query",
        "ragged_tokens",
        "no_device_seq_lens",
        "short_block_table",
    ],
)
def test_ineligible_steps_keep_current_path(impl_overrides, metadata_overrides, kwargs):
    assert _shape(_impl(**impl_overrides), _metadata(**metadata_overrides), **kwargs) is None


def test_host_seq_lens_keep_current_path():
    # A CPU tensor is not the persistent device buffer that graph replay refreshes.
    metadata = _metadata(seq_lens_gpu=torch.full((3,), 20, dtype=torch.int32))
    assert _shape(_impl(), metadata) is None


def test_config_defaults_off_and_accepts_enabled():
    assert FixedSwaDecodeConfig().enabled is False
    assert FixedSwaDecodeConfig(enabled=True).enabled is True
    assert "fixed_swa_decode_config" in AscendConfig.__dataclass_fields__


@pytest.mark.parametrize("enabled", [False, True])
def test_sliding_layers_packed_with_full_layers_get_private_kv(monkeypatch, enabled):
    full_name, sliding_name = "model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"
    full = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(block_size=8, num_kv_heads=1, head_size=4, dtype=torch.bfloat16, sliding_window=16)
    assert full.page_size_bytes == sliding.page_size_bytes
    num_blocks = 4
    layer_size = num_blocks * full.page_size_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * layer_size,
                layers=[full_name, sliding_name],
                layer_stride=layer_size,
                block_stride=full.page_size_bytes,
                offset=0,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[full_name], kv_cache_spec=full),
            KVCacheGroupSpec(layer_names=[sliding_name], kv_cache_spec=sliding),
        ],
    )
    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto"),
        kv_transfer_config=object(),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace()),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        quant_config=None,
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(attn_utils, "is_c8_mxfp_kv_quant", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(attn_utils, "is_qfa_int8_kv_quant", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(attn_utils, "requires_contiguous_pa_kv_cache", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {full_name: SimpleNamespace(get_attn_backend=lambda: None)},
    )
    monkeypatch.setattr(
        attn_utils,
        "get_ascend_config",
        lambda: SimpleNamespace(fixed_swa_decode_config=FixedSwaDecodeConfig(enabled=enabled)),
    )

    raw = attn_utils._allocate_kv_cache(kv_cache_config, {}, torch.device("cpu"))

    assert isinstance(raw[full_name], torch.Tensor)
    if enabled:
        k_raw, v_raw = raw[sliding_name]
        assert k_raw.numel() + v_raw.numel() == layer_size
        assert k_raw.untyped_storage().data_ptr() != v_raw.untyped_storage().data_ptr()
    else:
        assert isinstance(raw[sliding_name], torch.Tensor)
        assert raw[sliding_name].numel() == layer_size
