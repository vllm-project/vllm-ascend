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
