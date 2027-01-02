# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from vllm_ascend.ops.triton.spec_decode import suffix_finalize as ops
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize("adaptive", [False, True])
def test_finalize_uses_active_mapping_strides_and_internal_padding(monkeypatch, adaptive):
    kernel = MagicMock()
    monkeypatch.setattr(ops, "_suffix_finalize_kernel", kernel)
    token_ids = SimpleNamespace(shape=(128, 2048), stride=lambda axis: (2056, 1)[axis])
    mapping = SimpleNamespace(shape=(7,))
    scratch = SimpleNamespace(shape=(128, 8), stride=lambda axis: (12, 1)[axis])
    args: tuple[Any, ...] = (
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
        *[object() for _ in range(4)],
    )
    counts, stats, buckets, per_req, confidence = (object() for _ in range(5))
    if vllm_version_is("0.36.0"):
        args += (counts,)
    else:
        counts = None
    args += (stats, buckets, per_req, confidence)
    options = dict(
        HAS_CORPUS=True,
        ADAPTIVE=adaptive,
        HASH_MUL=-7046029254386353131,
        NUM_BUCKETS=64,
        SLOTS=8,
        MAX_DEPTH=3,
        DEPTH_PO2=2,
        K=1,
        K_PO2=1,
        NB_PO2=4,
    )

    ops.launch_suffix_finalize(*args, **options)

    kernel.__getitem__.assert_called_once_with((7,))
    if vllm_version_is("0.36.0") and not adaptive:
        per_req = None
    expected_args = (token_ids, 2056, *args[2:7], 12, *args[8:14], counts, stats, buckets, per_req, confidence)
    expected_options = options | {"K_PO2": 2, "DEPTH_PO2": 4, "NB_PO2": 8}
    kernel.__getitem__.return_value.assert_called_once_with(*expected_args, **expected_options)
