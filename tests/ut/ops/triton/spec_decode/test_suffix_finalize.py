# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm_ascend.ops.triton.spec_decode import suffix_finalize as ops


def _base_options():
    return dict(
        HAS_CORPUS=True,
        ADAPTIVE=True,
        HASH_MUL=-7046029254386353131,
        NUM_BUCKETS=64,
        SLOTS=8,
        MAX_DEPTH=3,
        DEPTH_PO2=2,
        K=1,
        K_PO2=1,
        NB_PO2=4,
    )


def test_finalize_uses_active_mapping_strides_and_internal_padding(monkeypatch):
    """19-argument pre-vllm#76995 call disables match_len output and preserves padding."""
    kernel = MagicMock()
    monkeypatch.setattr(ops, "_suffix_finalize_kernel", kernel)
    token_ids = SimpleNamespace(shape=(128, 2048), stride=lambda axis: (2056, 1)[axis])
    mapping = SimpleNamespace(shape=(7,))
    scratch = SimpleNamespace(shape=(128, 8), stride=lambda axis: (12, 1)[axis])
    num_valid = object()
    trailing = [object() for _ in range(4)]
    args = (
        token_ids,
        2048,
        mapping,
        object(),
        object(),
        object(),
        scratch,
        8,
        8,
        2049,
        object(),
        64,
        object(),
        object(),
        num_valid,
        *trailing,
    )
    options = _base_options()

    ops.launch_suffix_finalize(*args, **options)

    kernel.__getitem__.assert_called_once_with((7,))
    expected_args = (token_ids, 2056, *args[2:7], 12, *args[8:15], num_valid, *trailing)
    expected_options = options | {"K_PO2": 2, "DEPTH_PO2": 4, "NB_PO2": 8, "WRITE_MATCH_LEN": False}
    kernel.__getitem__.return_value.assert_called_once_with(*expected_args, **expected_options)


def test_finalize_captures_match_len_for_pre_cascade_abi(monkeypatch):
    """capture_suffix_match_len binds match_len_ptr on 19-argument pre-vllm#76995 calls."""
    kernel = MagicMock()
    monkeypatch.setattr(ops, "_suffix_finalize_kernel", kernel)
    token_ids = SimpleNamespace(shape=(16, 128), stride=lambda axis: (128, 1)[axis])
    mapping = SimpleNamespace(shape=(3,))
    scratch = SimpleNamespace(shape=(16, 4), stride=lambda axis: (4, 1)[axis])
    num_valid = object()
    match_len = object()
    trailing = [object() for _ in range(4)]
    args = (
        token_ids,
        128,
        mapping,
        object(),
        object(),
        object(),
        scratch,
        4,
        4,
        129,
        object(),
        64,
        object(),
        object(),
        num_valid,
        *trailing,
    )
    options = _base_options()

    with ops.capture_suffix_match_len(match_len):
        ops.launch_suffix_finalize(*args, **options)

    expected_args = (token_ids, 128, *args[2:7], 4, *args[8:15], match_len, *trailing)
    expected_options = options | {"K_PO2": 2, "DEPTH_PO2": 4, "NB_PO2": 4, "WRITE_MATCH_LEN": True}
    kernel.__getitem__.return_value.assert_called_once_with(*expected_args, **expected_options)


def test_finalize_supports_vllm_76995_20_arg_abi(monkeypatch):
    """20-argument vllm#76995 call forwards match_len_ptr directly."""
    kernel = MagicMock()
    monkeypatch.setattr(ops, "_suffix_finalize_kernel", kernel)
    token_ids = SimpleNamespace(shape=(16, 128), stride=lambda axis: (128, 1)[axis])
    mapping = SimpleNamespace(shape=(4,))
    scratch = SimpleNamespace(shape=(16, 4), stride=lambda axis: (4, 1)[axis])
    num_valid = object()
    match_len = object()
    trailing = [object() for _ in range(4)]
    args = (
        token_ids,
        128,
        mapping,
        object(),
        object(),
        object(),
        scratch,
        4,
        4,
        129,
        object(),
        64,
        object(),
        object(),
        num_valid,
        match_len,
        *trailing,
    )
    options = _base_options()

    ops.launch_suffix_finalize(*args, **options)

    expected_args = (token_ids, 128, *args[2:7], 4, *args[8:15], match_len, *trailing)
    expected_options = options | {"K_PO2": 2, "DEPTH_PO2": 4, "NB_PO2": 4, "WRITE_MATCH_LEN": True}
    kernel.__getitem__.return_value.assert_called_once_with(*expected_args, **expected_options)


def test_finalize_skips_empty_grid(monkeypatch):
    kernel = MagicMock()
    monkeypatch.setattr(ops, "_suffix_finalize_kernel", kernel)
    token_ids = SimpleNamespace(shape=(16, 128), stride=lambda axis: (128, 1)[axis])
    mapping = SimpleNamespace(shape=(0,))
    scratch = SimpleNamespace(shape=(16, 4), stride=lambda axis: (4, 1)[axis])
    args = (token_ids, 128, mapping, object(), object(), object(), scratch, 4, 4, 129, *[object() for _ in range(9)])

    ops.launch_suffix_finalize(*args, **_base_options())

    kernel.__getitem__.assert_not_called()
