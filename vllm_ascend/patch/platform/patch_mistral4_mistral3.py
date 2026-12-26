# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

"""Adapt the upstream Mistral 3 multimodal wrapper to Mistral-Small-4.

Mistral-Small-4 is published as a ``Mistral3ForConditionalGeneration``
checkpoint whose ``text_config.model_type`` is ``mistral4``. Upstream vLLM
only knows the wrapper, so the three model-side adjustments are applied here
instead of patching vLLM:

1. The nested text model is resolved as ``Mistral4ForCausalLM``, which is
   registered from :mod:`vllm_ascend.models.mistral4`.
2. The HF processor expands ``[IMG]`` placeholders with the tokenizer of the
   checkpoint instead of the Tekken backend, whose control tokens are not
   part of its ordinary vocabulary.
3. Prompts encoded by Tekken v15+ are scanned for raw image placeholders and
   the matching control tokens are restored before the prompt updates are
   applied.

The multimodal processor is built in the vLLM main process, so these hooks
have to be installed with the platform patches rather than with the worker
patches.
"""

import regex as re
import vllm.model_executor.models.mistral3 as mistral3
from mistral_common.tokens.tokenizers.tekken import SpecialTokenPolicy
from transformers.models.pixtral import PixtralProcessor
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.transformers_utils.processor import cached_processor_from_config

MISTRAL4_ARCHITECTURE = "Mistral4ForCausalLM"
# Tekken v15 keeps its control tokens outside of the BPE vocabulary, so a raw
# "[IMG]" string can no longer be encoded or decoded as ordinary text.
TEKKEN_VERSION_WITH_PROTOCOL_CONTROL_TOKENS = 15

_ORIGINAL_GET_HF_PROCESSOR = mistral3.Mistral3ProcessingInfo.get_hf_processor
_ORIGINAL_INIT_VLLM_REGISTERED_MODEL = mistral3.init_vllm_registered_model


def _uses_tekken_image_control_tokens(tokenizer) -> bool:
    """Whether ``tokenizer`` encodes image placeholders as control tokens."""
    return isinstance(tokenizer, MistralTokenizer) and tokenizer.version >= TEKKEN_VERSION_WITH_PROTOCOL_CONTROL_TOKENS


def _patched_get_hf_processor(self, **kwargs: object) -> PixtralProcessor:
    tokenizer = self.ctx.get_tokenizer()
    if _uses_tekken_image_control_tokens(tokenizer):
        # Tekken encodes control tokens through the instruct protocol, while
        # PixtralProcessor expands raw [IMG] strings before that protocol is
        # applied. Use the checkpoint's ID-compatible HF tokenizer only for
        # multimodal placeholder expansion.
        merged_kwargs = self.ctx.get_merged_mm_kwargs(kwargs)
        merged_kwargs.pop("tokenizer", None)
        return cached_processor_from_config(
            self.ctx.model_config,
            processor_cls=PixtralProcessor,
            **merged_kwargs,
        )

    return _ORIGINAL_GET_HF_PROCESSOR(self, **kwargs)


def _patched_init_vllm_registered_model(vllm_config, *args, **kwargs):
    """Select the Mistral 4 architecture for a nested Mistral 4 text config."""
    hf_config = kwargs.get("hf_config")
    if "architectures" not in kwargs and getattr(hf_config, "model_type", None) == "mistral4":
        kwargs["architectures"] = [MISTRAL4_ARCHITECTURE]
    return _ORIGINAL_INIT_VLLM_REGISTERED_MODEL(vllm_config, *args, **kwargs)


def _postprocess_prompt(self, prompt: list[int]) -> list[int]:
    """Restore the image control tokens of prompts encoded by Tekken v15+.

    Tekken keeps its control tokens outside of the BPE vocabulary, so
    ``encode`` turns a raw ``[IMG]`` into ordinary word pieces, while the
    checkpoint's HF tokenizer maps it to the image token ID. Prompts built
    by the Mistral chat template already carry the control token; fix up
    the remaining raw-text prompts, such as the dummy prompt created while
    the engine starts up.
    """
    tokenizer = self.info.get_tokenizer()
    if not _uses_tekken_image_control_tokens(tokenizer):
        return prompt

    processor = self.info.get_hf_processor()
    vocab = tokenizer.get_vocab()
    # Longest first so that "[IMG]" never splits "[IMG_BREAK]".
    raw_control_tokens = (
        getattr(processor, "image_end_token", None),
        getattr(processor, "image_break_token", None),
        getattr(processor, "image_token", None),
    )
    control_token_strs = sorted(
        (token for token in raw_control_tokens if isinstance(token, str) and token in vocab),
        key=len,
        reverse=True,
    )
    image_token = getattr(processor, "image_token", None)
    if not control_token_strs or not isinstance(image_token, str) or image_token not in vocab:
        return prompt
    control_token_ids = {vocab[token]: token for token in control_token_strs}
    if vocab[image_token] in prompt:
        return prompt

    tekken = tokenizer.tokenizer
    num_special_tokens = tekken.num_special_tokens
    control_ids = {token: token_id for token_id, token in control_token_ids.items()}
    # The capturing group makes re.split() keep the matched placeholders.
    control_pattern = re.compile("(" + "|".join(re.escape(token) for token in control_token_strs) + ")")

    def restore(run: list[int]) -> list[int]:
        if not run:
            return []
        text = tekken.decode(run, special_token_policy=SpecialTokenPolicy.KEEP)
        if not control_pattern.search(text):
            return run
        restored: list[int] = []
        for segment in control_pattern.split(text):
            if not segment:
                continue
            if segment in control_ids:
                restored.append(control_ids[segment])
            else:
                restored.extend(tekken.encode(segment, bos=False, eos=False))
        return restored

    restored_prompt: list[int] = []
    run: list[int] = []
    for token_id in prompt:
        if token_id < num_special_tokens:
            # Control tokens are kept as they are; only the word pieces
            # between them can spell out a raw image placeholder.
            restored_prompt.extend(restore(run))
            run = []
            restored_prompt.append(token_id)
        else:
            run.append(token_id)
    restored_prompt.extend(restore(run))
    return restored_prompt


mistral3.Mistral3ProcessingInfo.get_hf_processor = _patched_get_hf_processor
mistral3.Mistral3MultiModalProcessor._postprocess_prompt = _postprocess_prompt
mistral3.init_vllm_registered_model = _patched_init_vllm_registered_model
