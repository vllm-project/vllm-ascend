# SPDX-License-Identifier: Apache-2.0
"""W8A16_FP8 linear and MoE checkpoint loading and numerical regression on A5."""

import gc
import json
import math

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig
from vllm import LLM, SamplingParams

from vllm_ascend.utils import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="W8A16_FP8 requires Ascend 950")

HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 256
NUM_EXPERTS = 8
VOCAB_SIZE = 256
MAX_MODEL_LEN = 64
MAX_TOKENS = 8
FP8_E4M3_MAX = 448.0
KV_CACHE_MEMORY_BYTES = 32 * 1024 * 1024


@pytest.fixture(autouse=True)
def use_spawn(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def _floating_weights(generator, shape, *, norm=False):
    if norm:
        return torch.ones(shape, dtype=torch.bfloat16)
    return (torch.randn(shape, generator=generator) * 0.02).to(torch.bfloat16)


def _write_checkpoints(quantized_root, reference_root):
    generator = torch.Generator().manual_seed(17)
    quantized_weights = {}
    reference_weights = {}
    quantized_description = {"model_quant_type": "W8A16_FP8"}
    reference_description = {"model_quant_type": "FLOAT"}

    def add_floating(name, shape, *, norm=False):
        weight = _floating_weights(generator, shape, norm=norm)
        quantized_weights[name] = weight
        reference_weights[name] = weight
        quantized_description[name] = "FLOAT"
        reference_description[name] = "FLOAT"

    def add_fp8(name, weight):
        scale = weight.abs().amax(dim=1, keepdim=True).to(torch.float32) / FP8_E4M3_MAX
        quantized = (weight.to(torch.float32) / scale).to(torch.float8_e4m3fn)
        quantized_weights[name] = quantized
        quantized_weights[f"{name}_scale"] = scale
        reference_weights[name] = quantized.to(torch.bfloat16) * scale.to(torch.bfloat16)
        quantized_description[name] = "W8A16_FP8"
        reference_description[name] = "FLOAT"

    add_floating("model.embed_tokens.weight", (VOCAB_SIZE, HIDDEN_SIZE))
    add_floating("model.norm.weight", (HIDDEN_SIZE,), norm=True)
    add_floating("lm_head.weight", (VOCAB_SIZE, HIDDEN_SIZE))
    prefix = "model.layers.0"
    for name in ("input_layernorm", "post_attention_layernorm"):
        add_floating(f"{prefix}.{name}.weight", (HIDDEN_SIZE,), norm=True)
    for name, output_size in (("q_proj", HIDDEN_SIZE), ("k_proj", 128), ("v_proj", 128), ("o_proj", HIDDEN_SIZE)):
        weight_name = f"{prefix}.self_attn.{name}.weight"
        if name == "o_proj":
            add_fp8(weight_name, _floating_weights(generator, (output_size, HIDDEN_SIZE)))
        else:
            add_floating(weight_name, (output_size, HIDDEN_SIZE))
    for name in ("q_norm", "k_norm"):
        add_floating(f"{prefix}.self_attn.{name}.weight", (64,), norm=True)
    add_floating(f"{prefix}.mlp.gate.weight", (NUM_EXPERTS, HIDDEN_SIZE))

    for expert in range(NUM_EXPERTS):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            output_size, input_size = (
                (HIDDEN_SIZE, INTERMEDIATE_SIZE)
                if projection == "down_proj"
                else (INTERMEDIATE_SIZE, HIDDEN_SIZE)
            )
            name = f"{prefix}.mlp.experts.{expert}.{projection}.weight"
            weight = _floating_weights(generator, (output_size, input_size))
            add_fp8(name, weight)

    config = Qwen3MoeConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=512,
        moe_intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=MAX_MODEL_LEN,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        architectures=["Qwen3MoeForCausalLM"],
        quantization_config={"quant_method": "ascend", "model_quant_type": "W8A16_FP8"},
    )
    for root, weights, description in (
        (quantized_root, quantized_weights, quantized_description),
        (reference_root, reference_weights, reference_description),
    ):
        config.quantization_config["model_quant_type"] = description["model_quant_type"]
        config.save_pretrained(root)
        save_file(weights, root / "model.safetensors", metadata={"format": "pt"})
        (root / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")


@pytest.fixture(scope="module")
def tiny_checkpoints(tmp_path_factory):
    quantized_root = tmp_path_factory.mktemp("w8a16-fp8-qwen3-moe")
    reference_root = tmp_path_factory.mktemp("bf16-reference-qwen3-moe")
    _write_checkpoints(quantized_root, reference_root)
    return str(quantized_root), str(reference_root)


def _generate(model):
    llm = LLM(
        model=model,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        quantization="ascend",
        async_scheduling=False,
        enforce_eager=True,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=2,
        max_num_batched_tokens=MAX_MODEL_LEN,
        kv_cache_memory_bytes=KV_CACHE_MEMORY_BYTES,
        enable_prefix_caching=False,
        seed=17,
    )
    try:
        prompts = [[2 + (offset + index) % 200 for index in range(16)] for offset in range(2)]
        sampling = SamplingParams(temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=1)
        outputs = llm.generate([{"prompt_token_ids": tokens} for tokens in prompts], sampling, use_tqdm=False)
        result = []
        for output in outputs:
            completion = output.outputs[0]
            assert len(completion.token_ids) == MAX_TOKENS
            logprobs = [entry[token].logprob for token, entry in zip(completion.token_ids, completion.logprobs)]
            assert all(math.isfinite(value) for value in logprobs)
            result.append((list(completion.token_ids), logprobs))
        return result
    finally:
        llm.llm_engine.engine_core.shutdown()
        gc.collect()
        torch.npu.empty_cache()


def test_w8a16_fp8_linear_and_moe_match_dequantized_reference(tiny_checkpoints):
    quantized_model, reference_model = tiny_checkpoints
    actual = _generate(quantized_model)
    expected = _generate(reference_model)

    assert len(actual) == len(expected)
    for (actual_tokens, actual_logprobs), (expected_tokens, expected_logprobs) in zip(actual, expected):
        assert actual_tokens == expected_tokens
        torch.testing.assert_close(torch.tensor(actual_logprobs), torch.tensor(expected_logprobs), rtol=1e-2, atol=1e-2)
