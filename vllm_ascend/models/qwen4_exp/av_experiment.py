# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in worker for the Qwen4 PP1 adaptive verification experiment."""

from unittest.mock import patch

from vllm.config import CUDAGraphMode
from vllm.logger import logger

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type
from vllm_ascend.worker.worker import NPUWorker


class AVExperimentWorker(NPUWorker):
    def load_model(self):
        from vllm_ascend.models.qwen4_exp import model
        from vllm_ascend.models.qwen4_exp.ple import AscendAVExperimentPLELayer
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
        draft_config = getattr(draft.hf_config, "dflash_config", None) if draft else None
        if (
            draft is None
            or "DFlash2DraftModel" not in (draft.architectures or [])
            or not isinstance(draft_config, dict)
            or not draft_config.get("selector_top_k")
            or list(draft_config.get("target_layer_ids", ())) != [19, 23, 27, 31, 35]
        ):
            raise ValueError("AV experiment requires a DFlash2 selector checkpoint")
        # Register the candidate layer before allocating its host tables.
        # Leave the upstream builder, manager and graph admission checks intact.
        with patch.object(model.upstream_model, "Qwen4ExpPLELayer", AscendAVExperimentPLELayer):
            super().load_model()

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
        from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

        runner = self.model_runner
        if (
            not isinstance(getattr(runner, "speculator", None), AscendDFlash2Speculator)
            or not isinstance(runner.model_state, AscendQwen4ExpModelState)
            or runner.adaptive_verification is None
            or runner.use_fia
        ):
            raise RuntimeError("AV experiment did not initialize the expected Qwen4 DFlash2 MRV2 path")
        runner.model_state.validate_adaptive_calibration(runner)
        logger.info(
            "Qwen4 AV experiment ready: speculator=%s K=%d captured_token_counts=%s",
            type(runner.speculator).__name__,
            runner.adaptive_verification.num_speculative_steps,
            runner.cudagraph_manager.captured_token_counts(),
        )
        return result
