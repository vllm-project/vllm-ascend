#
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
#

"""Mistral-Small-4 on Ascend.

The tests exercise the Mistral 4 text model registered from
`vllm_ascend.models.mistral4` and the Mistral 3 wrapper hooks installed by
`vllm_ascend.patch.platform.patch_mistral4_mistral3`.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import (
    Mistral4RotaryEmbedding,
)
from transformers.models.pixtral import PixtralProcessor
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.mistral3 import (
    Mistral3MultiModalProcessor,
    Mistral3ProcessingInfo,
)
from vllm.tokenizers.mistral import MistralTokenizer

from tests.ut.base import PytestBase
from vllm_ascend.models.mistral4 import (
    prepare_mistral4_config,
    unpack_mistral4_expert_weights,
)


class _FakeTekken:
    """Mimic Tekken: control tokens live below ``num_special_tokens`` and
    ``encode`` can only produce ordinary word pieces."""

    num_special_tokens = 32

    def encode(self, text: str, bos: bool, eos: bool) -> list[int]:
        assert not bos and not eos
        return [ord(char) + self.num_special_tokens for char in text]

    def decode(self, tokens: list[int], special_token_policy) -> str:
        assert special_token_policy is not None
        return "".join(chr(token - self.num_special_tokens) for token in tokens)


def _make_mistral4_processor(version: int = 15) -> Mistral3MultiModalProcessor:
    tokenizer = object.__new__(MistralTokenizer)
    tokenizer.version = version
    tokenizer.tokenizer = _FakeTekken()
    vocab = {"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13}
    tokenizer.get_vocab = lambda: vocab
    hf_processor = SimpleNamespace(
        image_token="[IMG]",
        image_break_token="[IMG_BREAK]",
        image_end_token="[IMG_END]",
    )
    processor = object.__new__(Mistral3MultiModalProcessor)
    processor.info = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        get_hf_processor=lambda: hf_processor,
    )
    return processor


class TestMistral4(PytestBase):
    def test_mistral4_processor_uses_checkpoint_hf_tokenizer(self) -> None:
        tokenizer = object.__new__(MistralTokenizer)
        tokenizer.version = 15
        hf_tokenizer = object()
        model_config = MagicMock()
        ctx = MagicMock(model_config=model_config)
        ctx.get_tokenizer.return_value = tokenizer
        ctx.get_merged_mm_kwargs.return_value = {
            "size": {"longest_edge": 1540},
            "tokenizer": hf_tokenizer,
        }
        expected_processor = MagicMock()

        with patch(
            "vllm_ascend.patch.platform.patch_mistral4_mistral3.cached_processor_from_config",
            return_value=expected_processor,
        ) as get_processor:
            processor = Mistral3ProcessingInfo(ctx).get_hf_processor()

        assert processor is expected_processor
        get_processor.assert_called_once_with(
            model_config,
            processor_cls=PixtralProcessor,
            size={"longest_edge": 1540},
        )

    def test_postprocess_prompt_restores_raw_image_placeholders(self) -> None:
        processor = _make_mistral4_processor()
        tekken = processor.info.get_tokenizer().tokenizer
        bos_id = 1

        # The startup dummy prompt is the raw text "[IMG]" encoded by the
        # Mistral tokenizer, i.e. BOS followed by plain word pieces.
        dummy_prompt = [bos_id, *tekken.encode("[IMG]", bos=False, eos=False)]
        assert 10 not in dummy_prompt
        assert processor._postprocess_prompt(dummy_prompt) == [bos_id, 10]

        text = "describe [IMG_BREAK] then [IMG] and [IMG_END] now"
        prompt = [bos_id, *tekken.encode(text, bos=False, eos=False)]
        assert processor._postprocess_prompt(prompt) == [
            bos_id,
            *tekken.encode("describe ", bos=False, eos=False),
            12,
            *tekken.encode(" then ", bos=False, eos=False),
            10,
            *tekken.encode(" and ", bos=False, eos=False),
            13,
            *tekken.encode(" now", bos=False, eos=False),
        ]

    def test_postprocess_prompt_leaves_protocol_prompts_untouched(self) -> None:
        processor = _make_mistral4_processor()
        tekken = processor.info.get_tokenizer().tokenizer

        plain = [1, *tekken.encode("no placeholder here [IM] [IMGX]", bos=False, eos=False)]
        assert processor._postprocess_prompt(plain) == plain

        # Prompts from the Mistral chat template already carry the control
        # token, so any raw "[IMG]" text in them stays plain text.
        from_chat_template = [
            1,
            3,
            *tekken.encode("what is in [IMG] this picture?", bos=False, eos=False),
            10,
            4,
        ]
        assert processor._postprocess_prompt(from_chat_template) is from_chat_template

    def test_postprocess_prompt_ignores_older_tekken_versions(self) -> None:
        processor = _make_mistral4_processor(version=14)
        tekken = processor.info.get_tokenizer().tokenizer
        prompt = [1, *tekken.encode("[IMG]", bos=False, eos=False)]

        assert processor._postprocess_prompt(prompt) is prompt

    def test_prepare_mistral4_config(self) -> None:
        original_rope_parameters = {
            "rope_type": "yarn",
            "original_max_position_embeddings": 8192,
            "llama_4_scaling_beta": 0.1,
            "partial_rotary_factor": 0.5,
        }
        text_config = SimpleNamespace(rope_parameters=original_rope_parameters)
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=text_config))

        prepare_mistral4_config(vllm_config)

        assert text_config.llama_4_scaling == {
            "original_max_position_embeddings": 8192,
            "beta": 0.1,
        }
        assert text_config.rope_parameters["partial_rotary_factor"] == 1.0
        # vLLM no longer reads the knobs used by the original patch; the unscaled
        # attention is selected through ``attention_factor`` (see the next test).
        assert "apply_yarn_scaling" not in text_config.rope_parameters
        assert "attn_factor" not in text_config.rope_parameters
        assert "apply_yarn_scaling" not in original_rope_parameters
        assert original_rope_parameters["partial_rotary_factor"] == 0.5

    def test_prepared_config_selects_unscaled_attention(self) -> None:
        """Mistral 4 must keep its attention logits unscaled.

        DeepseekV2Attention rewrites the rope type to "deepseek_llama_scaling"
        when ``attention_factor == 1.0`` and to "deepseek_yarn" otherwise. Only the
        latter applies the ``mscale_all_dim ** 2`` attention-scale factor.
        """
        rope_parameters = {
            "rope_type": "yarn",
            "original_max_position_embeddings": 8192,
            "llama_4_scaling_beta": 0.1,
        }
        text_config = SimpleNamespace(rope_parameters=rope_parameters)
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=text_config))

        prepare_mistral4_config(vllm_config)

        prepared = text_config.rope_parameters
        selected_rope_type = "deepseek_llama_scaling" if prepared.get("attention_factor") == 1.0 else "deepseek_yarn"
        assert selected_rope_type == "deepseek_llama_scaling"
        # The caller's mapping is copied, not mutated in place.
        assert "attention_factor" not in rope_parameters

    @pytest.mark.parametrize(
        ("config_overrides", "error_match"),
        [
            ({"rope_interleave": False}, "rope_interleave=True"),
            ({"n_group": 2, "topk_group": 1}, "grouped expert routing"),
        ],
    )
    def test_prepare_mistral4_config_rejects_unsupported_semantics(
        self, config_overrides: dict[str, object], error_match: str
    ) -> None:
        text_config = SimpleNamespace(
            rope_parameters={
                "rope_type": "yarn",
                "original_max_position_embeddings": 8192,
                "llama_4_scaling_beta": 0.1,
            },
            **config_overrides,
        )
        vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=text_config))

        with pytest.raises(NotImplementedError, match=error_match):
            prepare_mistral4_config(vllm_config)

    def test_prepared_rope_matches_transformers_rotary_dimensions(self) -> None:
        config = Mistral4Config(
            max_position_embeddings=64,
            rope_parameters={
                "rope_type": "yarn",
                "factor": 2.0,
                "rope_theta": 10000.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "llama_4_scaling_beta": 0.1,
            },
        )
        hf_rope = Mistral4RotaryEmbedding(config)
        positions = torch.arange(64).unsqueeze(0)
        hf_cos, hf_sin = hf_rope(torch.empty(1, 64, config.qk_rope_head_dim), positions)

        prepare_mistral4_config(SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
        # This is the rope type DeepseekV2Attention selects for Mistral 4.
        config.rope_parameters["rope_type"] = "deepseek_llama_scaling"
        with (
            set_current_vllm_config(VllmConfig()),
            patch("vllm_ascend.ops.rotary_embedding.NPUPlatform.device_type", "cpu"),
        ):
            vllm_rope = get_rope(
                config.qk_rope_head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters=config.rope_parameters,
                dtype=torch.float32,
            )
        vllm_cos, vllm_sin = vllm_rope.get_cos_sin(64)

        assert vllm_rope.rotary_dim == config.qk_rope_head_dim
        # The vLLM RoPE buffers live on the Ascend device, the HF reference on CPU.
        torch.testing.assert_close(vllm_cos.cpu(), hf_cos[0, :, :32])
        torch.testing.assert_close(vllm_sin.cpu(), hf_sin[0, :, :32])

    def test_unpack_mistral4_expert_weights(self) -> None:
        gate_up = torch.arange(2 * 6 * 4).reshape(2, 6, 4)
        down = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
        other = torch.ones(2)

        unpacked = dict(
            unpack_mistral4_expert_weights(
                [
                    ("layers.0.mlp.experts.gate_up_proj", gate_up),
                    ("layers.0.mlp.experts.down_proj", down),
                    ("layers.0.input_layernorm.weight", other),
                ],
                num_experts=2,
            )
        )

        assert len(unpacked) == 7
        torch.testing.assert_close(unpacked["layers.0.mlp.experts.0.gate_proj.weight"], gate_up[0, :3])
        torch.testing.assert_close(unpacked["layers.0.mlp.experts.1.up_proj.weight"], gate_up[1, 3:])
        torch.testing.assert_close(unpacked["layers.0.mlp.experts.1.down_proj.weight"], down[1])
        assert unpacked["layers.0.input_layernorm.weight"] is other
