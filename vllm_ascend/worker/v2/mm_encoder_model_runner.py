# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

from vllm_ascend.worker.v2.utils import communicator_switch, torch_cuda_wrapper


class NPUMMEncoderModelRunner(MMEncoderModelRunner):
    """Keep the upstream encoder-only lifecycle with Ascend graph capture."""

    def capture_model(self, *, profile_only: bool = False) -> int:
        # Unlike NPUModelRunner, the standalone encoder inherits directly from
        # the upstream runner. EncoderRunner.capture() still enters the generic
        # graph_capture(), whose communicator check needs the NPU binding.
        # The existing EncoderAclGraphManager owns its lazy replay update stream.
        with torch_cuda_wrapper(), communicator_switch():
            return super().capture_model(profile_only=profile_only)
