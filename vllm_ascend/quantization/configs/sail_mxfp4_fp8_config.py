# SPDX-License-Identifier: Apache-2.0
"""Adapt SAIL checkpoints with MXFP4 experts and channelwise FP8 projections."""

from typing import Any

from vllm.model_executor.layers.quantization import register_quantization_config

from ..sail_checkpoint import SailCheckpointWeightCheck
from .modelslim_config import AscendModelSlimConfig

SAIL_MXFP4_FP8 = "sail_mxfp4_fp8"


@register_quantization_config(SAIL_MXFP4_FP8)
class AscendSailMxFp4Fp8Config(AscendModelSlimConfig):
    """Translate SAIL metadata into ModelSlim recipes.

    The registry key selects the checkpoint adapter. Inherit ModelSlim's
    get_name() so runtime consumers still see the Ascend backend.
    """

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None) -> str | None:
        if user_quant not in (None, "mxfp4", SAIL_MXFP4_FP8):
            return None
        if (
            isinstance(hf_quant_cfg, dict)
            and hf_quant_cfg.get("quant_method") == "mxfp4"
            and "fp8_channelwise_layers" in hf_quant_cfg
            and "config_groups" not in hf_quant_cfg
        ):
            return SAIL_MXFP4_FP8
        return None

    def __init__(self, config: dict[str, Any] | None = None):
        if config is None or self.override_quantization_method(config, None) is None:
            raise ValueError("Expected embedded SAIL MXFP4/FP8 checkpoint metadata")
        channels = config["fp8_channelwise_layers"]
        ignored = config.get("ignore", [])
        if config.get("group_size", 32) != 32:
            raise ValueError("Expected mxfp4 with group_size=32")
        if not isinstance(channels, list) or not channels or not isinstance(ignored, list):
            raise ValueError("Expected a nonempty fp8_channelwise_layers list and an optional ignore list")
        if any(not isinstance(name, str) or not name or ".experts." in name for name in channels + ignored):
            raise ValueError("Expected non-routed projection names in fp8_channelwise_layers and ignore")
        if set(channels).intersection(ignored):
            raise ValueError("A projection cannot be both ignored and channelwise FP8")

        super().__init__(
            {
                "group_size": 32,
                **{f"{name}.weight": "FLOAT" for name in ignored},
                **{f"{name}.weight": "W8A8FP8_DYNAMIC" for name in channels},
            }
        )

    def maybe_update_config(self, model_name: str, hf_config=None, revision: str | None = None) -> None:
        text = getattr(hf_config, "text_config", hf_config)
        if not self._mapper_applied:
            describe = getattr(type(text), "get_sail_mxfp4_expert_quant_description", None)
            if describe is None:
                raise ValueError("MXFP4 with channelwise FP8 requires a supported expert layout")
            self.quant_description.update(describe(text))
        super().maybe_update_config(model_name, hf_config, revision)

    def get_quant_method(self, layer, prefix):
        from ..method_adapters import AscendFusedMoEMethod, AscendLinearMethod

        method = super().get_quant_method(layer, prefix)
        if isinstance(method, (AscendLinearMethod, AscendFusedMoEMethod)):
            method.weight_check = SailCheckpointWeightCheck.for_checkpoint(prefix)
        return method
