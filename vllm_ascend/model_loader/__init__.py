# SPDX-License-Identifier: Apache-2.0

GLM_MXFP4_LOAD_FORMAT = "glm54_mxfp4"


def is_glm_mxfp4_checkpoint(model_config) -> bool:
    """Only the GLM Loop mixed format needs the projection and exponent conversions."""
    if getattr(model_config, "quantization", None) != "mxfp4":
        return False
    hf = model_config.hf_config
    metadata = getattr(hf, "quantization_config", None)
    if metadata is None:
        metadata = getattr(getattr(hf, "text_config", None), "quantization_config", None)
    if not isinstance(metadata, dict) or "fp8_channelwise_layers" not in metadata:
        return False
    if getattr(hf, "model_type", None) not in ("glm_loop", "glm_loop_text"):
        raise ValueError("MXFP4 with channelwise FP8 currently supports only GLM Loop checkpoints.")
    return True
