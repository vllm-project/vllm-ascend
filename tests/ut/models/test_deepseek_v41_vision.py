# ruff: noqa: E402

from types import SimpleNamespace

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
from vllm.model_executor.models.interfaces import requires_raw_input_tokens, supports_multimodal
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_SENTINEL_BASE_ID,
    IMAGE_START,
    DeepseekV4VLProcessingInfo,
    DeepseekV4VLProcessor,
    image_sentinel_mask,
    image_token_types,
)
from vllm.multimodal.processing import InputProcessingContext
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config as UpstreamDeepseekV41Config
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.model_states.interface import ModelState

from vllm_ascend.models.deepseek_v41.engram.common import (
    engram_enabled,
    valid_engram_token_mask,
)
from vllm_ascend.models.deepseek_v41.model import (
    AscendDeepseekV41LLMForCausalLM,
    DeepseekV41Model,
    _engram_enabled_for_runtime,
)
from vllm_ascend.models.deepseek_v41.vl_model import (
    AscendDeepseekV41ForCausalLM,
)
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding
from vllm_ascend.utils import normalize_deepseek_v41_config
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def make_v41_config(**kwargs):
    return normalize_deepseek_v41_config(UpstreamDeepseekV41Config(**kwargs))


def test_v41_vision_wrapper_uses_v41_language_backbone():
    assert supports_multimodal(AscendDeepseekV41ForCausalLM)
    assert requires_raw_input_tokens(AscendDeepseekV41ForCausalLM)
    assert AscendDeepseekV41ForCausalLM.language_model_cls is AscendDeepseekV41LLMForCausalLM
    assert "_processor_factory" in AscendDeepseekV41ForCausalLM.__dict__


def test_v41_processing_info_accepts_v41_config():
    config = make_v41_config(
        text_config={},
        vision_config={
            "num_hidden_layers": 1,
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
        },
    )
    model_config = SimpleNamespace(hf_config=config)
    ctx = InputProcessingContext(model_config=model_config, tokenizer=None)

    assert DeepseekV4VLProcessingInfo(ctx).get_hf_config() is config
    assert config.image_sentinel_base_id == IMAGE_SENTINEL_BASE_ID
    # vLLM main (#56554) removed the compressor-alignment pad; the mm-prefix
    # flags moved to the model-config arch converter.
    assert config.image_pad_token_id == IMAGE_SENTINEL_BASE_ID + 1
    assert not hasattr(config, "mm_prefix_span_leading_pad_modulus")


def test_v41_image_roles_use_reference_reading_order():
    assert image_token_types(2, 3).tolist() == [
        IMAGE_START,
        IMAGE,
        IMAGE,
        IMAGE,
        IMAGE_NEW_LINE,
        IMAGE,
        IMAGE,
        IMAGE,
        IMAGE_NEW_LINE,
        IMAGE_END,
    ]


def test_v41_processor_emits_types_without_v4_perm():
    config = make_v41_config(
        text_config={},
        vision_config={
            "num_hidden_layers": 1,
            "hidden_size": 16,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "downsample_ratio": 3,
            "max_image_tokens": 64,
            "min_pixels": 0,
            "max_wh_ratio": None,
        },
    )
    result = DeepseekV4VLProcessor(config)(images=[Image.new("RGB", (84, 42))])

    assert result["vit_grid"].tolist() == [[3, 6]]
    assert result["llm_grid"].tolist() == [[1, 2]]
    assert result["types"].tolist() == [
        IMAGE_START,
        IMAGE,
        IMAGE,
        IMAGE_NEW_LINE,
        IMAGE_END,
    ]
    assert "perm" not in result


def test_v41_image_and_alignment_pad_are_dead_to_engram():
    # vLLM main (#56554) removed the alignment pad; only the image sentinel
    # is dead to engram.
    token_ids = torch.tensor([17, IMAGE_SENTINEL_BASE_ID, 18])
    expected = torch.tensor([True, False, True])

    torch.testing.assert_close(image_sentinel_mask(token_ids), ~expected)
    torch.testing.assert_close(
        valid_engram_token_mask(token_ids, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID + 1),
        expected,
    )


def test_v41_engram_checkpoint_contract_is_unchanged():
    checkpoint = SimpleNamespace(engram_layer_ids=[1, 14])

    assert engram_enabled(checkpoint)
    assert not engram_enabled(SimpleNamespace(engram_layer_ids=[]))


def test_v41_a5_engram_requires_runtime_opt_in(monkeypatch):
    checkpoint = SimpleNamespace(engram_layer_ids=[1, 14])
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.model.DeviceOperator.get_dsv41_packed_cache_ops",
        lambda: object(),
    )

    assert not _engram_enabled_for_runtime(checkpoint, SimpleNamespace(engram_config=None))
    assert _engram_enabled_for_runtime(checkpoint, SimpleNamespace(engram_config=object()))


def test_v41_span_has_three_delimiters_and_no_image_pad_parameter():
    wrapper = object.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.image_start = nn.Parameter(torch.tensor([1.0, 1.0]))
    wrapper.image_newline = nn.Parameter(torch.tensor([2.0, 2.0]))
    wrapper.image_end = nn.Parameter(torch.tensor([3.0, 3.0]))
    image_embeds = torch.tensor([[10.0, 10.0], [20.0, 20.0]])

    span = wrapper._build_image_span(
        image_embeds,
        image_token_types(1, 2),
    )

    torch.testing.assert_close(
        span,
        torch.tensor(
            [
                [1.0, 1.0],
                [10.0, 10.0],
                [20.0, 20.0],
                [2.0, 2.0],
                [3.0, 3.0],
            ]
        ),
    )
    assert "image_pad" not in dict(wrapper.named_parameters())


def test_v41_alignment_pad_uses_plain_image_token_embedding():
    class LanguageModel(nn.Module):
        def embed_input_ids(self, input_ids):
            return input_ids.unsqueeze(-1)

    wrapper = object.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.language_model = LanguageModel()

    embeddings = wrapper.embed_input_ids(torch.tensor([7, IMAGE_SENTINEL_BASE_ID]))
    assert embeddings.squeeze(-1).tolist() == [7, IMAGE_SENTINEL_BASE_ID]


@pytest.mark.parametrize("publishes_length", [True, False], ids=["v41-wrapper", "model-without-hook"])
def test_mrv2_embedding_preparation_preserves_valid_rows_and_padded_buffer(monkeypatch, publishes_length):
    # Retain the real state -> wrapper -> language model -> embedding chain,
    # plus the upstream merge and persistent encoder buffer. Only image encoding
    # and cache selection are outside this test's scope.
    embedding = AscendVocabParallelEmbedding(8, 2, padding_size=4, disable_tp=True)
    weight = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    embedding.weight_loader(embedding.weight, weight)
    lookup_batches = []
    embedding.register_forward_pre_hook(
        lambda layer, args: lookup_batches.append((args[0].numel(), layer._embedding_num_tokens_padded))
    )
    backbone = DeepseekV41Model.__new__(DeepseekV41Model)
    nn.Module.__init__(backbone)
    backbone.embed_tokens = embedding
    language_model = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
    nn.Module.__init__(language_model)
    language_model.model = backbone
    wrapper = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.language_model = language_model
    model = wrapper if publishes_length else SimpleNamespace(embed_input_ids=wrapper.embed_input_ids)
    state = AscendModelState.__new__(AscendModelState)
    state.model = model
    state.supports_mm_inputs = True
    state.mm_pruner = state.prompt_embeds_state = None
    state.encoder_runner = EncoderRunner(model, 8, 2, None, torch.float32, torch.device("cpu"))
    monkeypatch.setattr(state, "execute_mm_encoder", lambda scheduled: None)
    monkeypatch.setattr(ModelState, "gather_mm_embeddings", lambda self, batch: (batch.mm_embeds, batch.mm_mask))
    buffer_address = state.encoder_runner.inputs_embeds.data_ptr()

    # The second step must replace the first span, and an idle step must not
    # inherit it. MM fusion receives actual rows; the runner gets padded rows.
    for num_tokens, padded_tokens in [(3, 5), (1, 2), (0, 0)]:
        ids = torch.arange(padded_tokens, dtype=torch.long)
        mask = torch.zeros(num_tokens, dtype=torch.bool)
        has_image = num_tokens > 1
        if has_image:
            mask[1] = True
        image_embedding = torch.tensor([[100.0, 101.0]])
        batch = SimpleNamespace(
            input_ids=ids,
            num_tokens=num_tokens,
            num_tokens_after_padding=padded_tokens,
            mm_embeds=[image_embedding] if has_image else [],
            mm_mask=mask,
        )
        output = state.prepare_inputs_embeds({}, batch, None)
        expected = weight[ids[:num_tokens]].clone()
        if has_image:
            expected[mask] = image_embedding
        torch.testing.assert_close(output[:num_tokens], expected)
        assert output.shape == (padded_tokens, 2)
        assert output.untyped_storage().data_ptr() == buffer_address
        assert lookup_batches[-1] == (num_tokens, max(1, padded_tokens) if publishes_length else None)


@pytest.mark.parametrize("image_enabled", [False, True])
@pytest.mark.parametrize("first_pp_rank", [False, True])
@pytest.mark.parametrize("prefix", ["", "model."])
def test_v41_loads_only_local_vision_weights(monkeypatch, image_enabled, first_pp_rank, prefix):
    monkeypatch.setattr("vllm.model_executor.models.utils._model_to_pp_missing_layer_names", {})

    class LanguageModel(nn.Module):
        def load_weights(self, weights):
            self.loaded = list(weights)
            return {name for name, _ in self.loaded}

    wrapper = object.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: SimpleNamespace(is_first_rank=first_pp_rank))
    monkeypatch.setattr(
        "vllm.model_executor.offloader.get_offloader", lambda: SimpleNamespace(supports_tower_offload=False)
    )
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda modality: int(image_enabled))
    config = SimpleNamespace(model_config=SimpleNamespace(get_multimodal_config=lambda: mm_config))
    with wrapper._mark_tower_model(config, {"image"}):
        wrapper.vision = None
        if image_enabled:
            wrapper.vision = nn.Linear(2, 2, bias=False)
            wrapper.aligner = nn.ModuleDict({"w1": nn.Linear(2, 2)})
            wrapper.image_end = nn.Parameter(torch.empty(2))
    wrapper.language_model = LanguageModel()
    text_weight = torch.tensor([1.0])
    vision_weights = {
        "aligner.w1.bias": torch.tensor([2.0, 3.0]),
        "vision.weight": torch.ones(2, 2),
        "image_end": torch.tensor([4.0, 5.0]),
    }

    loaded = wrapper.load_weights(
        iter(
            [
                *((prefix + name, tensor) for name, tensor in vision_weights.items()),
                ("model.layers.0.weight", text_weight),
            ]
        )
    )

    assert wrapper.language_model.loaded == [("model.layers.0.weight", text_weight)]
    expected = {"language_model.model.layers.0.weight"}
    if image_enabled:
        # Raw sentinel parameters remain local even when tower modules are skipped.
        expected.add("image_end")
        if first_pp_rank:
            expected.update(vision_weights)
            torch.testing.assert_close(wrapper.image_end, vision_weights["image_end"])
            torch.testing.assert_close(wrapper.vision.weight, vision_weights["vision.weight"])
            torch.testing.assert_close(wrapper.aligner["w1"].bias, vision_weights["aligner.w1.bias"])
        else:
            assert isinstance(wrapper.vision, StageMissingLayer)
            assert isinstance(wrapper.aligner, StageMissingLayer)
            assert wrapper.image_end.is_meta
    assert loaded == expected


def test_v41_enabled_vision_load_rejects_unknown_parameters(monkeypatch):
    monkeypatch.setattr("vllm.model_executor.models.utils._model_to_pp_missing_layer_names", {})
    wrapper = object.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.vision = nn.Linear(2, 2)
    wrapper.language_model = SimpleNamespace(load_weights=lambda weights: set(weights))

    with pytest.raises(KeyError, match="vision.unknown"):
        wrapper.load_weights([("model.vision.unknown", torch.ones(2))])


@pytest.mark.parametrize("filter_engram", [False, True])
def test_v41_is_unused_checkpoint_weight_skips_mtp_and_retains_multimodal(tmp_path, filter_engram):
    llm = object.__new__(AscendDeepseekV41LLMForCausalLM)
    nn.Module.__init__(llm)
    llm.config = SimpleNamespace(engram_layer_ids=[1, 14])
    llm.filter_unused_checkpoint_weights = filter_engram

    wrapper = object.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.language_model = llm

    always_unused = [
        "mtp.0.attn.wkv.weight",
        "mtp.1.ffn.experts.0.w1.weight",
        "mtp.2.head.weight",
    ]
    always_retained = [
        "model.layers.0.self_attn.wq_a.weight",
        "layers.0.attn.wq_a.weight",
        "embed.weight",
        "head.weight",
        "model.norm.weight",
        "model.layers.2.engram.embed.weight",
        "vision.blocks.0.attn.qkv.weight",
        "model.vision.blocks.0.attn.qkv.weight",
        "aligner.w1.weight",
        "model.aligner.w1.weight",
        "image_start",
        "image_end",
        "image_newline",
    ]
    engram_weights = [
        "model.layers.1.engram.embed.weight",
        "layers.14.engram.embed.scale",
    ]

    for model in (llm, wrapper):
        for name in always_unused:
            assert model.is_unused_checkpoint_weight(name), (type(model).__name__, name)
        for name in always_retained:
            assert not model.is_unused_checkpoint_weight(name), (type(model).__name__, name)
        for name in engram_weights:
            assert model.is_unused_checkpoint_weight(name) is filter_engram, (type(model).__name__, name)

    target_shard = tmp_path / "model-00001-of-00004.safetensors"
    vision_shard = tmp_path / "model-00002-of-00004.safetensors"
    engram_shard = tmp_path / "model-00003-of-00004.safetensors"
    mtp_shard = tmp_path / "model-00004-of-00004.safetensors"

    save_file({"model.layers.0.self_attn.wq_a.weight": torch.zeros(4)}, target_shard)
    save_file({"vision.blocks.0.attn.qkv.weight": torch.zeros(4), "image_start": torch.zeros(4)}, vision_shard)
    save_file({"model.layers.1.engram.embed.weight": torch.zeros(4)}, engram_shard)
    save_file({"mtp.0.attn.wkv.weight": torch.zeros(4), "mtp.2.head.weight": torch.zeros(4)}, mtp_shard)

    shards = [str(target_shard), str(vision_shard), str(engram_shard), str(mtp_shard)]
    expected = (
        [str(target_shard), str(vision_shard)]
        if filter_engram
        else [str(target_shard), str(vision_shard), str(engram_shard)]
    )
    assert filter_safetensors_files_by_weight_name(shards, wrapper.is_unused_checkpoint_weight) == expected
