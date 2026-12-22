# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Import the worker stack under spawn, before the NPU is available."""

from vllm.model_executor.model_loader.utils import configure_quant_config, get_model_cls
from vllm.utils.gc_utils import freeze_gc_heap

from vllm_ascend.device_allocator.checkpoint_preload import wait_for_wake
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.worker.worker import NPUWorker


class CheckpointWorker(NPUWorker):
    def __init__(self, vllm_config, **kwargs):
        path = vllm_config.load_config.model_loader_extra_config.pop("wake_gate")
        # Renaming the ModelSlim description is CPU-only, and can involve
        # hundreds of thousands of expert keys. Reuse it at model creation.
        if isinstance(vllm_config.quant_config, AscendModelSlimConfig):
            configure_quant_config(vllm_config.quant_config, get_model_cls(vllm_config.model_config))
        # Collect and freeze the CPU import heap before creating any NPU
        # state. Model loading and profiling can still collect new objects
        # without repeatedly scanning the imported modules on every rank.
        freeze_gc_heap()
        wait_for_wake(path)
        super().__init__(vllm_config=vllm_config, **kwargs)
