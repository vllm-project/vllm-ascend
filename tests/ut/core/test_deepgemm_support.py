# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend import utils as ascend_utils

MQA_OPS = (
    "get_paged_mqa_logits_metadata",
    "fp8_fp4_paged_mqa_logits",
    "get_paged_sparse_mqa_logits_metadata",
    "fp8_fp4_paged_sparse_mqa_logits",
)


@pytest.mark.parametrize(
    ("tilelang", "tile_kernels", "loader_error", "missing_op", "expected"),
    [
        (False, True, None, None, False),
        (True, False, None, None, False),
        (True, True, ModuleNotFoundError, None, False),
        (True, True, OSError, None, False),
        (True, True, RuntimeError, None, False),
        *((True, True, None, op, False) for op in MQA_OPS),
        (True, True, None, None, True),
    ],
)
def test_deepgemm_mqa_support(monkeypatch, tilelang, tile_kernels, loader_error, missing_op, expected):
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang", SimpleNamespace(HAS_TILELANG=tilelang))
    monkeypatch.setattr(
        ascend_utils, "find_spec", lambda name: object() if name == "tile_kernels" and tile_kernels else None
    )
    module = SimpleNamespace(**{op: Mock() for op in MQA_OPS if op != missing_op})
    loader = Mock(return_value=module, side_effect=loader_error)
    monkeypatch.setitem(sys.modules, "vllm_ascend.third_party.deepgemm", SimpleNamespace(load_deepgemm=loader))

    assert ascend_utils._has_deepgemm_mqa() == expected
    assert loader.call_count == int(tilelang and tile_kernels)
