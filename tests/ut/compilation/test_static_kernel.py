# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.compilation.static_kernel import initialize_static_kernel_runtime


def _stub_npugraph_ex(monkeypatch):
    npugraph_ex = ModuleType("npugraph_ex")
    npugraph_ex._finalize = lambda: None
    concrete_graph = ModuleType("npugraph_ex._acl_concrete_graph")
    static_kernel = ModuleType("npugraph_ex._acl_concrete_graph.static_kernel")
    static_kernel._use_process_isolation = True
    static_kernel._set_static_kernel_blacklist = MagicMock()
    monkeypatch.setitem(sys.modules, "npugraph_ex", npugraph_ex)
    monkeypatch.setitem(sys.modules, "npugraph_ex._acl_concrete_graph", concrete_graph)
    monkeypatch.setitem(sys.modules, "npugraph_ex._acl_concrete_graph.static_kernel", static_kernel)
    monkeypatch.setattr("vllm_ascend.compilation.static_kernel.atexit.unregister", MagicMock())
    monkeypatch.setattr("vllm_ascend.compilation.static_kernel.signal.signal", MagicMock())
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    return static_kernel


@pytest.mark.parametrize(
    "spec_present,model_eager,cudagraph_mode,spec_enforce_eager,expect_tp_error",
    [
        (False, False, CUDAGraphMode.FULL_DECODE_ONLY, True, False),
        (True, True, CUDAGraphMode.NONE, False, False),
        (True, False, CUDAGraphMode.NONE, True, False),
        (True, False, CUDAGraphMode.FULL_DECODE_ONLY, False, True),
        (True, False, CUDAGraphMode.FULL_DECODE_ONLY, True, True),
        (True, False, CUDAGraphMode.FULL_DECODE_ONLY, None, True),
        (True, False, CUDAGraphMode.FULL_AND_PIECEWISE, True, True),
    ],
)
def test_static_kernel_tp_check_uses_draft_effective_graph_mode(
    monkeypatch, spec_present, model_eager, cudagraph_mode, spec_enforce_eager, expect_tp_error
):
    sk_module = _stub_npugraph_ex(monkeypatch)
    parallel = SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=2)
    speculative_config = None
    if spec_present:
        speculative_config = SimpleNamespace(
            enforce_eager=spec_enforce_eager,
            draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
        )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=model_eager),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        parallel_config=parallel,
        speculative_config=speculative_config,
    )
    if expect_tp_error:
        with pytest.raises(RuntimeError, match="same TP ranks"):
            initialize_static_kernel_runtime(vllm_config, capture=True)
        sk_module._set_static_kernel_blacklist.assert_not_called()
    else:
        initialize_static_kernel_runtime(vllm_config, capture=True)
        sk_module._set_static_kernel_blacklist.assert_called_once()
