# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import vllm.distributed.device_communicators.cuda_communicator as cuda_comm
from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

from vllm_ascend.worker.v2 import utils
from vllm_ascend.worker.v2.mm_encoder_model_runner import NPUMMEncoderModelRunner


class TestNPUMMEncoderModelRunner(TestCase):
    def test_capture_context_and_restoration(self):
        runner = NPUMMEncoderModelRunner.__new__(NPUMMEncoderModelRunner)
        original_communicator = cuda_comm.CudaCommunicator
        npu_communicator = object()
        cuda, npu = MagicMock(), MagicMock()

        for profile_only in (False, True):
            for fail_capture in (False, True):
                with self.subTest(profile_only=profile_only, fail_capture=fail_capture):

                    def capture(instance, *, profile_only, fail_capture=fail_capture):
                        self.assertIs(instance, runner)
                        self.assertIs(cuda_comm.CudaCommunicator, npu_communicator)
                        self.assertIs(cuda.Stream, npu.Stream)
                        if fail_capture:
                            raise RuntimeError("encoder capture failed")
                        return 42

                    with (
                        patch.object(
                            MMEncoderModelRunner, "capture_model", autospec=True, side_effect=capture
                        ) as parent,
                        patch.object(utils, "torch", SimpleNamespace(cuda=cuda, npu=npu)),
                        patch.object(utils, "breakable_cudagraph", MagicMock()),
                        patch.object(utils, "vllm_version_is", return_value=True),
                        patch(
                            "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator",
                            npu_communicator,
                        ),
                    ):
                        if fail_capture:
                            with self.assertRaisesRegex(RuntimeError, "encoder capture failed"):
                                runner.capture_model(profile_only=profile_only)
                        else:
                            self.assertEqual(runner.capture_model(profile_only=profile_only), 42)
                        parent.assert_called_once_with(runner, profile_only=profile_only)
                    self.assertIs(cuda_comm.CudaCommunicator, original_communicator)

    def test_disabled_encoder_graph_preserves_upstream_noop(self):
        runner = NPUMMEncoderModelRunner.__new__(NPUMMEncoderModelRunner)
        encoder = MagicMock()
        encoder.has_cudagraph.return_value = False
        runner.model_state = SimpleNamespace(encoder_runner=encoder)
        with (
            patch("vllm_ascend.worker.v2.mm_encoder_model_runner.torch_cuda_wrapper"),
            patch("vllm_ascend.worker.v2.mm_encoder_model_runner.communicator_switch"),
        ):
            self.assertEqual(runner.capture_model(), 0)
        encoder.capture.assert_not_called()
