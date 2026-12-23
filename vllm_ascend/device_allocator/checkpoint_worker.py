# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Import the worker stack under spawn, before the NPU is available."""

import torch
from vllm.model_executor.model_loader import DummyModelLoader, register_model_loader
from vllm.model_executor.model_loader.utils import configure_quant_config, get_model_cls
from vllm.utils.gc_utils import freeze_gc_heap

from vllm_ascend.device_allocator.checkpoint_preload import wait_for_wake
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.worker.worker import NPUWorker

_RESTORE_FORMAT = "ascend_checkpoint_dummy"


@register_model_loader(_RESTORE_FORMAT)
class _CheckpointLoader(DummyModelLoader):
    """Use standard dummy loading and postprocessing for the L1 destination."""

    def load_model(self, vllm_config, model_config, prefix=""):
        # Only loader selection needs the private format. Model constructors
        # and compilation must see the original dummy configuration.
        self.load_config.load_format = "dummy"
        return super().load_model(vllm_config, model_config, prefix)

    def load_weights(self, model, model_config):
        # The snapshot overwrites these matrices before the first forward.
        # Use the loader's scalar fill contract without replacing its initializer.
        marked = []
        try:
            for name, param in model.named_parameters():
                if (
                    param.device.type == "npu"
                    and param.dtype in (torch.int8, torch.float16, torch.bfloat16, torch.float32)
                    and param.ndim >= 2
                    and name.endswith("weight")
                    and not hasattr(param, "dummy_weight_value")
                ):
                    param.dummy_weight_value = 0
                    marked.append(param)
            super().load_weights(model, model_config)
        finally:
            for param in marked:
                del param.dummy_weight_value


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
        if vllm_config.load_config.load_format == "dummy":
            vllm_config.load_config.load_format = _RESTORE_FORMAT
        else:
            from vllm_ascend.device_allocator.checkpoint_experts import select_expert_loader

            select_expert_loader(vllm_config)
