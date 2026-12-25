# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, cast

from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from .compressed_tensors_config import AscendCompressedTensorsConfig
from .modelslim_config import AscendModelSlimConfig


@register_quantization_config("mxfp4")
class AscendMxfp4Config(QuantizationConfig):
    """Select a concrete backend from the checkpoint metadata before model construction."""

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        # vLLM only consults this fallback when no embedded recipe was found.
        raise ValueError("Ascend mxfp4 requires quantization_config in config.json.")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> AscendCompressedTensorsConfig | AscendModelSlimConfig:
        if "fp8_channelwise_layers" in config:
            if "config_groups" in config:
                raise ValueError("Ambiguous mxfp4 metadata: both config_groups and fp8_channelwise_layers")
            # Delay importing the model loader until vLLM has initialized the platform.
            from vllm_ascend.model_loader.glm_mxfp4 import modelslim_description

            return AscendModelSlimConfig(modelslim_description(config))
        return AscendMxfp4CompressedTensorsConfig.from_config(config)


class AscendMxfp4CompressedTensorsConfig(AscendCompressedTensorsConfig):
    """Handle vLLM's mxfp4 alias for weight-only packed compressed-tensors."""

    def get_name(self) -> str:
        return "mxfp4"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AscendMxfp4CompressedTensorsConfig":
        config_groups = config.get("config_groups")
        if not isinstance(config_groups, dict) or not config_groups:
            raise ValueError("Ascend mxfp4 requires compressed-tensors config_groups.")

        # Check the raw metadata before the shared parser can discard an
        # activation recipe whose packing format is not an activation format.
        for group_name, group in config_groups.items():
            if not isinstance(group, dict) or not isinstance(group.get("targets"), list):
                raise ValueError(f"Invalid mxfp4 config_groups entry: {group_name}")
            if group.get("input_activations") is not None:
                raise ValueError(
                    f"Ascend mxfp4 only supports checkpoints without an input activation recipe; "
                    f"found one in {group_name}."
                )

        parsed = cast("AscendMxfp4CompressedTensorsConfig", super().from_config(config))
        if not parsed.target_scheme_map:
            raise ValueError("Ascend mxfp4 requires at least one quantized target.")
        for target, scheme in parsed.target_scheme_map.items():
            quant_format = scheme["format"] if scheme["format"] is not None else parsed.quant_format
            if not parsed._is_only_weight_mxfp4_packed(scheme["weights"], scheme["input_activations"], quant_format):
                raise ValueError(
                    f"Unsupported Ascend mxfp4 recipe for {target}: expected mxfp4-pack-quantized "
                    "with static symmetric FP4 group weights, group_size=32, and no input activation recipe."
                )
        return parsed
