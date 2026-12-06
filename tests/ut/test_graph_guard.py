#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""UTs for the Python-only custom op graph guard (issue #23792)."""

import pytest
import torch
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode

from vllm_ascend.graph_guard import (
    PythonOnlyOpsRegistry,
    register_python_only_custom_op,
    verify_python_only_ops_graph_safe,
)


def _dummy_op(x: torch.Tensor, out: torch.Tensor) -> None:
    out.copy_(x)


def _dummy_fake(x: torch.Tensor, out: torch.Tensor) -> None:
    return None


def _make_piecewise_config(splitting_ops):
    config = CompilationConfig()
    config.mode = CompilationMode.VLLM_COMPILE
    config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    config.splitting_ops = splitting_ops
    return config


@pytest.fixture(scope="module")
def registered_op():
    register_python_only_custom_op("ut_graph_guard_op", _dummy_op, mutates_args=["out"], fake_impl=_dummy_fake)
    yield "vllm::ut_graph_guard_op"


def test_register_tracks_op_name(registered_op):
    assert registered_op in PythonOnlyOpsRegistry.get_ops()


def test_guard_raises_when_python_only_op_captured(registered_op):
    config = _make_piecewise_config(splitting_ops=["vllm::mla_forward"])
    with pytest.raises(RuntimeError, match=registered_op):
        verify_python_only_ops_graph_safe(config)


def test_guard_passes_when_op_is_split_point(registered_op):
    config = _make_piecewise_config(splitting_ops=list(PythonOnlyOpsRegistry.get_ops()))
    verify_python_only_ops_graph_safe(config)


def test_guard_noop_without_piecewise_compilation(registered_op):
    config = _make_piecewise_config(splitting_ops=[])
    config.cudagraph_mode = CUDAGraphMode.FULL
    verify_python_only_ops_graph_safe(config)

    config.mode = CompilationMode.NONE
    config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    verify_python_only_ops_graph_safe(config)


def test_guard_error_message_lists_remediations(registered_op):
    config = _make_piecewise_config(splitting_ops=[])
    with pytest.raises(RuntimeError, match="splitting_ops") as exc_info:
        verify_python_only_ops_graph_safe(config)
    assert "VLLM_USE_BREAKABLE_CUDAGRAPH" in str(exc_info.value)


@pytest.fixture(scope="module")
def custom_lib_op():
    lib = torch.library.Library("ut_graph_guard_model", "FRAGMENT")
    token = register_python_only_custom_op(
        "ut_custom_lib_op",
        _dummy_op,
        mutates_args=["out"],
        fake_impl=_dummy_fake,
        target_lib=lib,
    )
    assert token == "ut_graph_guard_model::ut_custom_lib_op"
    yield token


def test_custom_library_op_tracks_effective_namespace(registered_op, custom_lib_op):
    # A custom target_lib must be tracked under its own namespace, not "vllm::".
    assert custom_lib_op in PythonOnlyOpsRegistry.get_ops()
    assert "vllm::ut_custom_lib_op" not in PythonOnlyOpsRegistry.get_ops()


def test_custom_library_op_passes_when_namespaced_split_point(registered_op, custom_lib_op):
    config = _make_piecewise_config(splitting_ops=list(PythonOnlyOpsRegistry.get_ops()))
    verify_python_only_ops_graph_safe(config)


def test_custom_library_op_raises_when_split_point_missing(registered_op, custom_lib_op):
    splitting_ops = [op for op in PythonOnlyOpsRegistry.get_ops() if op != custom_lib_op]
    config = _make_piecewise_config(splitting_ops=splitting_ops)
    with pytest.raises(RuntimeError, match=custom_lib_op):
        verify_python_only_ops_graph_safe(config)
