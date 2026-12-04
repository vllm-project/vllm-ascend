# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec
from typing import TYPE_CHECKING, ClassVar

from vllm.config import ModelConfig
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM

# vLLM main moved Qwen2 to the Transformers backend. Keep the native
# implementation on supported release pins where it is still registered.
if TYPE_CHECKING or find_spec("vllm.model_executor.models.qwen2") is None:
    from vllm.model_executor.models.transformers import TransformersForCausalLM as Qwen2ForCausalLM
else:
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM


class _SleepGraphOffload:
    _sleep_graph_model_type: ClassVar[str]

    @classmethod
    def supports_sleep_graph_offload(cls, config: ModelConfig) -> bool:
        # A subclass must opt in itself. A checkpoint with a different
        # model type can also reuse the same registry architecture.
        model_type = cls.__dict__.get("_sleep_graph_model_type")
        return model_type is not None and config.hf_text_config.model_type == model_type


class AscendQwen2ForCausalLM(_SleepGraphOffload, Qwen2ForCausalLM):
    _sleep_graph_model_type = "qwen2"


class AscendQwen3ForCausalLM(_SleepGraphOffload, Qwen3ForCausalLM):
    _sleep_graph_model_type = "qwen3"


class AscendQwen3MoeForCausalLM(_SleepGraphOffload, Qwen3MoeForCausalLM):
    _sleep_graph_model_type = "qwen3_moe"
