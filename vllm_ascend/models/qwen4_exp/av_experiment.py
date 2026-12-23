# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in worker for the Qwen4 PP1 adaptive verification experiment."""

from unittest.mock import patch

from vllm.config import CUDAGraphMode

from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLELayer
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type
from vllm_ascend.worker.worker import NPUWorker


class ValidationPLEBackend(AscendPLEBackend):
    """Only the experiment worker opts in until the state and replay checks pass."""

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls):
        # Speculative convolution consumes device starts. The CPU split only
        # describes the invariant total of the contiguous verification prefix.
        return True


class ValidationPLELayer(AscendPLELayer):
    def get_attn_backend(self):
        return ValidationPLEBackend


class AVExperimentWorker(NPUWorker):
    def load_model(self):
        from vllm_ascend.models.qwen4_exp import model
        from vllm_ascend.models.qwen4_exp.qsa import _adaptive_qsa_bound

        config = self.vllm_config
        parallel = config.parallel_config
        if (
            get_ascend_device_type() != AscendDeviceType.A3
            or parallel.tensor_parallel_size != 2
            or parallel.data_parallel_size != 1
            or _adaptive_qsa_bound(config) not in (4, 8)
            or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or config.model_config.hf_config.model_type != "qwen4_exp"
        ):
            raise ValueError("AV experiment requires Qwen4Exp DFlash2, A3 TP2 DP1 PP1 CP1 and K=3/7")
        draft = config.speculative_config.draft_model_config
        if "DFlash2DraftModel" not in (draft.architectures or []) or list(
            draft.hf_config.dflash_config.get("target_layer_ids", ())
        ) != [19, 23, 27, 31, 35]:
            raise ValueError("AV experiment requires a DFlash2 selector checkpoint")
        # Register the candidate layer before allocating its host tables.
        # Leave the upstream builder, manager and graph admission checks intact.
        with patch.object(model.upstream_model, "Qwen4ExpPLELayer", ValidationPLELayer):
            super().load_model()
