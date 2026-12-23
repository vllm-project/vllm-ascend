from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from vllm import ModelRegistry
from vllm.reasoning import ReasoningParserManager

from vllm_ascend.models.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerProcessingInfo,
)
from vllm_ascend.models.muse_glimmer_parser import MuseGlimmerReasoningParser


class TestMuseGlimmerAdapter(TestCase):
    def test_checkpoint_names_map_to_vllm_modules(self):
        source = [
            "model.vision_tower.layers.0.attn.proj.weight",
            "model.vision_tower.layers.0.mlp.fc1.weight",
            "model.vision_tower.layers.0.mlp.fc2.weight_scale_inv",
            "model.language_model.layers.0.self_attn.gate_proj.weight",
        ]
        self.assertEqual(
            MuseGlimmerForCausalLM.hf_to_vllm_mapper.apply_list(source),
            [
                "vision_encoder.transformer.0.attn.o_proj.weight",
                "vision_encoder.transformer.0.mlp.c_fc.weight",
                "vision_encoder.transformer.0.mlp.c_proj.weight_scale",
                "model.layers.0.self_attn.output_gate_proj.weight",
            ],
        )

    def test_v032_processor_defaults_are_complete_and_keep_overrides(self):
        image = SimpleNamespace(patch_size=14, merge_size=2, max_image_tokens=4096)
        video = SimpleNamespace(
            patch_size=14,
            merge_size=2,
            temporal_patch_size=2,
            max_video_frame_tokens=256,
            fps=2.0,
            num_frames=600,
            do_resize=True,
        )
        processor = SimpleNamespace(image_processor=image, video_processor=video)
        info = object.__new__(MuseGlimmerProcessingInfo)
        with (
            patch.object(MuseGlimmerProcessingInfo, "get_hf_processor", return_value=processor),
            patch.object(
                MuseGlimmerProcessingInfo,
                "_merge_and_resolve_mm_processor_kwargs",
                return_value={"videos_kwargs": {"max_video_frame_tokens": 128}},
            ),
        ):
            resolved = info._get_effective_mm_processor_kwargs({})
        self.assertEqual(resolved["images_kwargs"]["max_image_tokens"], 4096)
        self.assertEqual(resolved["videos_kwargs"]["max_video_frame_tokens"], 128)
        self.assertEqual(resolved["videos_kwargs"]["fps"], 2.0)

    def test_registration_resolves_multimodal_architecture(self):
        from vllm_ascend import register_model

        register_model()
        resolved = ModelRegistry._try_load_model_cls("MuseGlimmerForConditionalGeneration")
        self.assertIs(resolved, MuseGlimmerForCausalLM)

    def test_reasoning_parser_exposes_only_final_user_content(self):
        class Tokenizer:
            def decode(self, ids, skip_special_tokens=False):
                return "assistant to=useranswer:3"

            def encode(self, text, add_special_tokens=False):
                return [9, 10]

        parser = MuseGlimmerReasoningParser(Tokenizer())
        output = " to=selfWe need think. Question: hidden\nassistant to=useranswer:3"
        reasoning, content = parser.extract_reasoning(output, None)
        self.assertNotIn("Question:", content)
        self.assertEqual(content, "answer:3")
        self.assertIn("We need think", reasoning)
        self.assertEqual(parser.extract_content_ids([1, 9, 10, 11, 12]), [11, 12])

        previous = " to=selfWe need think."
        current = previous + "\nassistant to=useranswer:3"
        delta = parser.extract_reasoning_streaming(previous, current, "unused", [], [], [])
        self.assertEqual(delta.content, "answer:3")

    def test_reasoning_parser_is_registered(self):
        from vllm_ascend import register_model

        register_model()
        self.assertIs(
            ReasoningParserManager.get_reasoning_parser("muse_glimmer"),
            MuseGlimmerReasoningParser,
        )

    def test_video_token_limits_do_not_mutate_cached_layout(self):
        info = object.__new__(MuseGlimmerProcessingInfo)
        info._video_text_tokens = [1]
        info.ctx = SimpleNamespace(get_mm_config=lambda: SimpleNamespace(media_io_kwargs={}))
        info.get_hf_processor = lambda **kwargs: SimpleNamespace(video_processor=SimpleNamespace(num_frames=4, fps=2.0))
        info.get_tokenizer = lambda: SimpleNamespace(encode=lambda text, add_special_tokens=False: [0] * 7)
        kwargs = {"temporal_patch_size": 2, "max_video_frame_tokens": 2}
        first = info._get_video_limits(32768, 1, kwargs)[2]
        second = info._get_video_limits(32768, 1, kwargs)[2]
        self.assertEqual(first, second)
        self.assertEqual(info._video_text_tokens, [1])

    def test_content_ids_fall_back_to_decoded_token_boundaries(self):
        class ContextTokenizer:
            pieces = {1: "assistant", 2: " to=", 3: "user", 4: "answer:3"}

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self.pieces[item] for item in ids)

            def encode(self, text, add_special_tokens=False):
                return [99]

        parser = MuseGlimmerReasoningParser(ContextTokenizer())
        self.assertEqual(parser.extract_content_ids([1, 2, 3, 4]), [4])
