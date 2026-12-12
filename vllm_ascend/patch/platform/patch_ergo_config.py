# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import AutoTokenizer
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.transformers_utils.config import _CONFIG_REGISTRY

from vllm_ascend.models.ergo.config import ErgoConfig
from vllm_ascend.models.ergo.tokenizer import ErgoTokenizer

_CONFIG_REGISTRY["ergo"] = ErgoConfig
AutoTokenizer.register(ErgoConfig, fast_tokenizer_class=ErgoTokenizer, exist_ok=True)

ReasoningParserManager.register_lazy_module("ergo", "vllm_ascend.models.ergo.parser", "ErgoReasoningParser")
ToolParserManager.register_lazy_module("ergo", "vllm_ascend.models.ergo.parser", "ErgoToolParser")
