# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm_ascend.ops.tilelang_recoverssm.constraints import validate_geometry


@pytest.mark.parametrize("hk,hv", [(1, 1), (1, 3), (8, 24), (4, 16), (8, 32)])
@pytest.mark.parametrize("platform", ["a3", "a5"])
def test_tensor_geometry_is_independent_of_model_and_tp(platform, hk, hv):
    validate_geometry(platform, hk, hv, 128, 128, 4, "float32")


@pytest.mark.parametrize(
    "args",
    [
        ("a2", 2, 8, 128, 128, 4, "float32"),
        ("a3", 2, 8, 128, 128, 4, "bfloat16"),
        ("a3", 2, 8, 128, 128, 2, "float32"),
        ("a3", 16, 64, 128, 128, 4, "float32"),
        ("a5", 0, 8, 128, 128, 4, "float32"),
        ("a5", 3, 8, 128, 128, 4, "float32"),
        ("a5", 1, 32, 128, 128, 4, "float32"),
        ("a5", 2, 8, 64, 128, 4, "float32"),
        ("a5", 2, 8, 128, 128, 33, "float32"),
    ],
)
def test_unsupported_geometry_fails_before_compiler_import(args):
    with pytest.raises(ValueError):
        validate_geometry(*args)
