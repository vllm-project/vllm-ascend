# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Load image processor settings for local and remote ModelScope models."""

from pathlib import Path
from typing import Any

from vllm import envs
from vllm.config import model as model_config
from vllm.logger import logger
from vllm.transformers_utils import config

_original_get_config = config.get_hf_image_processor_config


def get_hf_image_processor_config(
    model: str | Path,
    hf_token: bool | str | None = None,
    revision: str | None = None,
    **kwargs,
) -> dict[str, Any]:
    if not envs.VLLM_USE_MODELSCOPE:
        return _original_get_config(model, hf_token=hf_token, revision=revision, **kwargs)

    try:
        local_dir = model
        if not Path(model).is_dir():
            # ModelScope is optional and only needed for remote IDs.
            from modelscope.hub.snapshot_download import snapshot_download  # type: ignore[import-untyped]

            local_dir = snapshot_download(model_id=str(model), revision=revision, allow_file_pattern=["*config*.json"])
        return config.get_image_processor_config(str(local_dir), token=hf_token, revision=revision, **kwargs)
    except Exception:
        logger.warning("Failed to load image processor config for ModelScope model %s", model, exc_info=True)
        return {}


# ModelConfig imports the helper by name before platform registration.
config.get_hf_image_processor_config = get_hf_image_processor_config
model_config.get_hf_image_processor_config = get_hf_image_processor_config
