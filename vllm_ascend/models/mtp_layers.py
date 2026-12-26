# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Normalized, read-only MTP draft layer accounting.

How many MTP draft layers a checkpoint declares is a property of the model, and
the model families do not name it the same way. At the pinned Core revision
``SpeculativeConfig.hf_config_override`` and the ``*MTPModelArchConfigConvertor``
subclasses read it like this:

- **Qwen4Exp** declares ``mtp_num_hidden_layers`` in the text config and falls
  back to ``num_nextn_predict_layers`` of the same config;
- **Qwen3.5** declares ``mtp_num_hidden_layers`` at the top level and falls back
  to the text config;
- **InternS2** declares ``mtp_num_hidden_layers`` in the text config;
- **every other MTP family** declares ``num_nextn_predict_layers`` in the text
  config.

``get_mtp_draft_layers()`` exposes those rules as a read-only accessor. Callers
that only need the number - the startup warning in :mod:`vllm_ascend.platform`
for example - do not derive a precedence of their own, and do not have to invoke
the mutating draft-config setup that upstream runs when speculative decoding is
enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import ModelConfig

# The field that declares the count for the Qwen families and InternS2.
_QWEN_MTP_LAYER_FIELD = "mtp_num_hidden_layers"
# The field every other MTP family declares.
_NEXTN_LAYER_FIELD = "num_nextn_predict_layers"

# Model types whose count lives in the text config, first field declared wins.
_QWEN4_EXP_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text"})
# Model types whose count is read from the top level before the text config.
_QWEN3_5_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"})
# Model types whose count lives in the text config only.
_INTERN_S2_MODEL_TYPES = frozenset({"intern_s2_preview", "interns2_mobius"})

_MISSING = object()


@dataclass(frozen=True)
class MtpDraftLayers:
    """The MTP draft layers a checkpoint declares."""

    count: int
    """Number of draft layers, ``0`` when the checkpoint declares none."""
    field: str | None = None
    """Config field the count was read from, ``None`` when nothing declares one."""


def _read(config: Any, field: str) -> Any:
    """Read ``field``, or ``_MISSING`` when ``config`` does not declare it."""
    return getattr(config, field, _MISSING)


def _as_count(value: Any) -> int:
    """Turn a declared value into a layer count; anything that is not one is ``0``."""
    # ``bool`` is an ``int`` subclass; a flag is not a layer count.
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def get_mtp_draft_layers(model_config: ModelConfig) -> MtpDraftLayers:
    """Read the MTP draft layer count the way the model adapters do.

    Read-only: no configuration is mutated, and the draft-config setup upstream
    runs when speculative decoding is enabled is not invoked. A field the
    adapters read decides on its own - a count declared as ``0``, or a field the
    checkpoint declares with a value that is not a layer count, means the model
    ships no draft layers, whatever another config or field says.
    """
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    # Text-only checkpoints expose the same object as both configs.
    if hf_text_config is None:
        hf_text_config = hf_config
    if hf_config is None:
        hf_config = hf_text_config

    model_type = getattr(hf_config, "model_type", None) or getattr(hf_text_config, "model_type", None)

    if model_type in _QWEN4_EXP_MODEL_TYPES:
        # ``getattr(text_config, "mtp_num_hidden_layers", getattr(text_config,
        # "num_nextn_predict_layers", None))``: the first field the text config
        # declares decides.
        for field in (_QWEN_MTP_LAYER_FIELD, _NEXTN_LAYER_FIELD):
            value = _read(hf_text_config, field)
            if value is not _MISSING:
                return MtpDraftLayers(_as_count(value), field)
        return MtpDraftLayers(0)

    if model_type in _QWEN3_5_MODEL_TYPES:
        # The top-level field decides, and only an absent or ``None`` value
        # falls back to the text config.
        value = _read(hf_config, _QWEN_MTP_LAYER_FIELD)
        if value is _MISSING or value is None:
            value = _read(hf_text_config, _QWEN_MTP_LAYER_FIELD)
        if value is _MISSING:
            return MtpDraftLayers(0)
        return MtpDraftLayers(_as_count(value), _QWEN_MTP_LAYER_FIELD)

    if model_type in _INTERN_S2_MODEL_TYPES:
        value = _read(hf_text_config, _QWEN_MTP_LAYER_FIELD)
        if value is _MISSING:
            return MtpDraftLayers(0)
        return MtpDraftLayers(_as_count(value), _QWEN_MTP_LAYER_FIELD)

    value = _read(hf_text_config, _NEXTN_LAYER_FIELD)
    if value is _MISSING:
        return MtpDraftLayers(0)
    return MtpDraftLayers(_as_count(value), _NEXTN_LAYER_FIELD)
