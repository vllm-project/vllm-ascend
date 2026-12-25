# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import vllm.distributed.device_communicators.cuda_communicator as cuda_comm_mod
from vllm.v1.worker.gpu import cudagraph_utils, model_runner, pp_utils

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import utils as v2_utils


def test_v2_utils_context_managers_switch_and_restore():
    fake_cuda = MagicMock()
    fake_npu = MagicMock()
    fake_npu.graph.return_value = nullcontext()
    original_comm = cuda_comm_mod.CudaCommunicator
    npu_cls = object()

    with (
        ExitStack() as stack,
        patch.object(v2_utils, "torch", SimpleNamespace(cuda=fake_cuda, npu=fake_npu)),
        patch.object(v2_utils, "breakable_cudagraph", MagicMock()),
        patch.object(
            v2_utils,
            "get_ascend_config",
            return_value=SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
        ),
        patch.object(v2_utils.logger, "info_once", create=True),
        patch.object(v2_utils.logger, "debug"),
        patch(
            "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator",
            npu_cls,
        ),
    ):
        if not vllm_version_is("0.35.0"):
            for module in (model_runner, pp_utils, cudagraph_utils):
                stack.enter_context(patch.object(module, "current_stream"))
        with v2_utils.torch_cuda_wrapper():
            assert fake_cuda.Event is fake_npu.Event
            assert fake_cuda.graph is v2_utils.torch_npu_graph_wrapper
            assert fake_cuda.is_current_stream_capturing is fake_npu.is_current_stream_capturing
            assert v2_utils.breakable_cudagraph.weak_ref_tensor is v2_utils.weak_ref_tensor
        # Mapping is process-wide and must survive runner init so GPU V2
        # load_model / PrefetchOffloader can query capture state on NPU.
        assert fake_cuda.is_current_stream_capturing is fake_npu.is_current_stream_capturing

        if not vllm_version_is("0.35.0"):
            main, capture = object(), object()
            fake_npu.current_stream.return_value = main
            assert pp_utils.current_stream() is main
            fake_npu.current_stream.return_value = capture
            assert cudagraph_utils.current_stream() is capture
            fake_npu.current_stream.return_value = main
            assert model_runner.current_stream() is main

        with v2_utils.communicator_switch():
            assert cuda_comm_mod.CudaCommunicator is npu_cls
        assert cuda_comm_mod.CudaCommunicator is original_comm

        with v2_utils.torch_npu_graph_wrapper("capture"):
            pass
