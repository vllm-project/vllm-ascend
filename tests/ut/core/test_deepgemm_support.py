# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend import utils as ascend_utils
from vllm_ascend.ops.third_party_ops import deep_gemm as deep_gemm_ops
from vllm_ascend.ops.third_party_ops import tile_kernels as tile_kernels_ops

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
    monkeypatch.setattr(tile_kernels_ops, "is_available", lambda: tile_kernels)
    module = SimpleNamespace(**{op: Mock() for op in MQA_OPS if op != missing_op})
    loader = Mock(return_value=module, side_effect=loader_error)
    monkeypatch.setattr(deep_gemm_ops, "load_deepgemm", loader)

    assert ascend_utils._has_deepgemm_mqa() == expected
    assert loader.call_count == int(tilelang and tile_kernels)
