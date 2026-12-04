# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Map only encoded items for multimodal tower/connector LoRA.

vLLM PR #68754 makes ``set_active_mm_loras`` mirror
``EncoderRunner.prepare_mm_inputs``: items without processor data and items
whose encoder output is already cached are not re-encoded, so they must not
enter the tower/connector mapping. The vLLM main pin used by Ascend already
contains that fix, but the ``v0.34.0`` release tag does not. The old mapping is
longer than the encoder output and the LoRA kernels can read and write past
their buffers.
"""

import sys
from functools import wraps
from typing import Any

import vllm.v1.worker.gpu.mm.lora as _mm_lora

from vllm_ascend.utils import vllm_version_is

_PATCH_MARKER = "_vllm_ascend_mm_lora_encoded_only"
_original_set_active_mm_loras = _mm_lora.set_active_mm_loras


def _filter_scheduled_encoder_inputs(
    encoder_cache: Any,
    scheduled_encoder_inputs: dict[str, list[int]],
) -> dict[str, list[int]]:
    """Drop entries that the encoder runner will not encode this step."""
    encoder_outputs = encoder_cache.encoder_outputs
    filtered: dict[str, list[int]] = {}
    for req_id, input_ids in scheduled_encoder_inputs.items():
        features = encoder_cache.mm_features.get(req_id)
        if features is None:
            # Keep the request so the original function raises its usual
            # KeyError for an unknown request id.
            filtered[req_id] = input_ids
            continue

        # Keep the key even when every item is filtered out: the original
        # function still uses the request to collect active LoRA requests.
        filtered[req_id] = [
            i
            for i in input_ids
            if features[i].modality != "prompt_embeds"
            and features[i].data is not None
            and features[i].identifier not in encoder_outputs
        ]
    return filtered


def _patched_set_active_mm_loras(
    model: Any,
    lora_manager: Any,
    encoder_cache: Any,
    req_id_to_index: dict[str, int],
    lora_state: Any,
    scheduled_encoder_inputs: dict[str, list[int]],
) -> None:
    if (
        scheduled_encoder_inputs
        and encoder_cache is not None
        and lora_manager is not None
        and lora_manager.supports_tower_connector_lora()
    ):
        scheduled_encoder_inputs = _filter_scheduled_encoder_inputs(encoder_cache, scheduled_encoder_inputs)

    _original_set_active_mm_loras(
        model,
        lora_manager,
        encoder_cache,
        req_id_to_index,
        lora_state,
        scheduled_encoder_inputs,
    )


def _apply_patch() -> None:
    original = _mm_lora.set_active_mm_loras
    if getattr(original, _PATCH_MARKER, False):
        return

    patched = wraps(original)(_patched_set_active_mm_loras)
    setattr(patched, _PATCH_MARKER, True)

    # Importers use ``from ... import set_active_mm_loras``, so rebind every
    # module that already holds the old function as well as the defining module.
    for module in tuple(sys.modules.values()):
        if getattr(module, "set_active_mm_loras", None) is original:
            module.__dict__["set_active_mm_loras"] = patched


# The verified-main pin already contains PR #68754; only v0.34.0 needs it.
if vllm_version_is("0.34.0"):
    _apply_patch()
