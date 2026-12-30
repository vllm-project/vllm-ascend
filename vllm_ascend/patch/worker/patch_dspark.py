#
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
#
"""Patch DSpark draft loading to inherit the target quant config.

DSpark drafts can use different quantization schemes from their targets:

* Self-contained drafts (e.g. Qwen3 DSpark speculators) ship their own weights
  and ``quantization_config``; ``get_draft_quant_config`` resolves their own
  quant scheme and must be left alone.
* DeepSeek-V4 DSpark drafts stored under ``mtp.*`` use the target's quantization
  scheme. Upstream ``load_dspark_model`` derives the draft quant config via
  ``get_draft_quant_config``, which returns ``None`` here. That builds an
  unquantized draft, and a W4A8/W8A8 target checkpoint cannot be loaded into it
  (the draft linear layers lack the ``weight_offset``/``weight_scale``/
  ``scale_bias`` params the checkpoint ships), failing with a KeyError.
* Mistral Large 4 DSpark stores BF16 draft weights in the target checkpoint.
  Upstream's draft quantization setting must be preserved for these weights.

This compatibility patch can be removed once upstream supports loading the
same-checkpoint drafts that need the target quantization scheme.

For a HiF4 target whose draft mixes formats, the inherited config is a copy
without the target's checkpoint-wide ``group_size``; each native scheme then
uses its own block size instead of the target's value.

Mark draft reconstruction so disabled drafts can inherit the target collection phase.
"""

from contextlib import AbstractContextManager, nullcontext
from copy import copy
from typing import cast
from unittest.mock import patch

import vllm.envs as vllm_envs
import vllm.model_executor.models.utils as model_utils
import vllm.v1.worker.gpu.spec_decode.dspark.speculator as speculator_module
import vllm.v1.worker.gpu.spec_decode.dspark.utils as dspark_utils
import vllm.v1.worker.gpu.spec_decode.eagle.utils as eagle_utils
from vllm.distributed.parallel_state import get_pp_group

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.distributed.pp_transport.pp_util import resolve_spec_pp_support

_original_get_draft_quant_config = model_utils.get_draft_quant_config
_original_load_dspark_model = dspark_utils.load_dspark_model
_original_maybe_share_target_embed = eagle_utils.maybe_share_target_embed


def _pp_safe_maybe_share_target_embed(draft_model, draft_inner, target_inner):
    # PP stages past the first have no target embedding to alias. Drafts
    # whose post_process loads this stage's own vocab shard (e.g. the
    # Ascend DSpark align step) run after the share check, so skip the
    # share here instead of letting upstream raise; every other case keeps
    # the original behavior.
    target_embed = getattr(target_inner, "embed_tokens", None) or getattr(target_inner, "embedding", None)
    if isinstance(target_embed, model_utils.PPMissingLayer):
        target_embed = None
    if target_embed is None and get_pp_group().world_size > 1 and hasattr(draft_model, "post_process"):
        return
    return _original_maybe_share_target_embed(draft_model, draft_inner, target_inner)


def _get_inherited_quant_config(quant_config):
    """Adjust the target quant config for a same-checkpoint draft.

    A HiF4 target can have a draft that mixes formats (MXFP4 experts and HiF4
    shared experts). The target's checkpoint-wide ``group_size`` describes the
    target layers, not the draft, so it must not be inherited. Removing it
    lets each native scheme fall back to the block size of its own format (for
    example 32 for MXFP and 64 for HiF4). Only the top-level key is dropped
    from a shallow copy; per-layer overrides and the target config itself are
    left untouched.
    """
    quant_description = getattr(quant_config, "quant_description", None)
    if not isinstance(quant_description, dict) or "group_size" not in quant_description:
        return quant_config
    # Modelslim spells the type W4A4_HIFP4 while the framework also registers
    # W4A4_HIF4/W4A8_HIF4 aliases; accept both markers.
    model_quant_type = str(quant_description.get("model_quant_type", ""))
    if "HIF4" not in model_quant_type and "HIFP4" not in model_quant_type:
        return quant_config
    draft_quant_config = copy(quant_config)
    draft_quant_config.quant_description = {
        key: value for key, value in quant_description.items() if key != "group_size"
    }
    return draft_quant_config


def _load_dspark_model_with_target_quant(target_model, vllm_config):
    # ``load_dspark_model`` imports ``get_draft_quant_config`` from inside the
    # function body, so overriding the module attribute before the call and
    # restoring it afterwards is enough to redirect it.
    speculative_config = vllm_config.speculative_config
    draft_model_config = speculative_config.draft_model_config
    inherits_target_quant = (
        draft_model_config.model == vllm_config.model_config.model
        and "MistralLarge4DSparkModel" not in draft_model_config.architectures
    )
    spec_pp_support = resolve_spec_pp_support(vllm_config)
    if inherits_target_quant:
        # Mixed HiF4 targets can carry one checkpoint-wide group_size while
        # draft layers use their own native block sizes.
        draft_quant_config = _get_inherited_quant_config(vllm_config.quant_config)
        model_utils.get_draft_quant_config = lambda _vllm_config: draft_quant_config
    eagle_utils.maybe_share_target_embed = _pp_safe_maybe_share_target_embed
    try:
        # Native draft loading already sets PP=1, but still reads the target's
        # manual layer partition. Keep it scoped to the target model.
        partition_mask = cast(AbstractContextManager[None], nullcontext())
        if spec_pp_support is not None:
            partition_mask = patch.object(vllm_envs, "VLLM_PP_LAYER_PARTITION", None)
        with partition_mask, draft_config_context():
            return _original_load_dspark_model(target_model, vllm_config)
    finally:
        eagle_utils.maybe_share_target_embed = _original_maybe_share_target_embed
        if inherits_target_quant:
            model_utils.get_draft_quant_config = _original_get_draft_quant_config


# The speculator binds ``load_dspark_model`` by name at import time, so both
# the utils module and the speculator module must point at the wrapper.
dspark_utils.load_dspark_model = _load_dspark_model_with_target_quant
speculator_module.load_dspark_model = _load_dspark_model_with_target_quant
