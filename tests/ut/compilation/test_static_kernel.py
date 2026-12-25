# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.compilation.static_kernel import initialize_static_kernel_runtime


def _stub_npugraph_ex(monkeypatch_modules) -> MagicMock:
    npugraph_ex = MagicMock()
    npugraph_ex._finalize = lambda: None
    static_kernel = MagicMock()
    static_kernel._use_process_isolation = True
    monkeypatch_modules["npugraph_ex"] = npugraph_ex
    monkeypatch_modules["npugraph_ex._acl_concrete_graph"] = MagicMock()
    monkeypatch_modules["npugraph_ex._acl_concrete_graph.static_kernel"] = static_kernel
    return static_kernel


class TestStaticKernelRuntime(unittest.TestCase):
    def test_tp_check_uses_draft_effective_graph_mode(self):
        cases = [
            (False, False, CUDAGraphMode.FULL_DECODE_ONLY, True, False),
            (True, True, CUDAGraphMode.NONE, False, False),
            (True, False, CUDAGraphMode.NONE, True, False),
            (True, False, CUDAGraphMode.FULL_DECODE_ONLY, False, True),
            (True, False, CUDAGraphMode.FULL_DECODE_ONLY, True, True),
            (True, False, CUDAGraphMode.FULL_DECODE_ONLY, None, True),
            (True, False, CUDAGraphMode.FULL_AND_PIECEWISE, True, True),
        ]
        for spec_present, model_eager, cudagraph_mode, spec_enforce_eager, expect_tp_error in cases:
            with self.subTest(
                spec_present=spec_present,
                model_eager=model_eager,
                cudagraph_mode=cudagraph_mode,
                spec_enforce_eager=spec_enforce_eager,
            ):
                modules: dict[str, MagicMock] = {}
                sk_module = _stub_npugraph_ex(modules)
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
                with (
                    patch.dict(sys.modules, modules),
                    patch("vllm_ascend.compilation.static_kernel.atexit.unregister"),
                    patch("vllm_ascend.compilation.static_kernel.signal.signal"),
                    patch.dict("os.environ", {"LOCAL_WORLD_SIZE": "1"}),
                ):
                    if expect_tp_error:
                        with self.assertRaisesRegex(RuntimeError, "same TP ranks"):
                            initialize_static_kernel_runtime(vllm_config, capture=True)  # type: ignore[arg-type]
                        sk_module._set_static_kernel_blacklist.assert_not_called()
                    else:
                        initialize_static_kernel_runtime(vllm_config, capture=True)  # type: ignore[arg-type]
                        sk_module._set_static_kernel_blacklist.assert_called_once()


if __name__ == "__main__":
    unittest.main()
