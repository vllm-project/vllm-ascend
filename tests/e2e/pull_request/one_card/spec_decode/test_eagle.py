from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.tokenizers.registry import resolve_tokenizer_args
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.one_card.spec_decode.utils import BASELINES, MODELS, calculate_acceptance_per_pos
from vllm_ascend.utils import vllm_version_is

MAX_NUM_SEQS = 256


@pytest.mark.parametrize("method", MODELS.keys())
@pytest.mark.parametrize("num_speculative_tokens", [3])
@pytest.mark.parametrize("draft_tensor_parallel_size", [1])
@pytest.mark.parametrize("async_scheduling", [True])
@pytest.mark.parametrize(
    "dynamic_num_speculative_tokens",
    [
        pytest.param(None, id="static"),
        pytest.param(2, id="dynamic"),
    ],
)
def test_qwen_eagle3_acceptance(
    method: str,
    num_speculative_tokens: int,
    draft_tensor_parallel_size: None | int,
    async_scheduling: bool,
    dynamic_num_speculative_tokens: int | None,
):
    """Check acceptance for static K and dynamic K reduction."""
    main_model_name = MODELS[method]["main"]
    spec_model_name = MODELS[method]["spec"]

    tokenizer_path = resolve_tokenizer_args(main_model_name)[1]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        temperature=0,
        ignore_eos=False,
        max_tokens=256,
    )

    prompts = [
        {"role": "user", "content": "Hello, my name is"},
        {"role": "user", "content": "The president of the United States is"},
        {"role": "user", "content": "The capital of France is"},
        {"role": "user", "content": "The future of AI is"},
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [prompt],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    speculative_config = {
        "method": method,
        "num_speculative_tokens": num_speculative_tokens,
        "draft_tensor_parallel_size": draft_tensor_parallel_size,
        "model": spec_model_name,
    }
    if dynamic_num_speculative_tokens is not None:
        speculative_config["num_speculative_tokens_per_batch_size"] = [
            [1, MAX_NUM_SEQS, dynamic_num_speculative_tokens]
        ]

    cudagraph_mode = "FULL_DECODE_ONLY" if dynamic_num_speculative_tokens is None else "PIECEWISE"
    compilation_config = CompilationConfig(cudagraph_mode=cudagraph_mode, cudagraph_capture_sizes=[12])

    with VllmRunner(
        main_model_name,
        max_model_len=2048,
        disable_log_stats=False,
        tensor_parallel_size=1,
        max_num_seqs=MAX_NUM_SEQS,
        distributed_executor_backend="mp",
        gpu_memory_utilization=0.7,
        speculative_config=speculative_config,
        compilation_config=compilation_config,
        async_scheduling=async_scheduling,
    ) as llm:
        outputs = llm.model.generate(prompts, sampling_params)
        metrics = llm.model.get_metrics()

    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        output_tokens = output.outputs[0].token_ids
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
        print(f"Output tokens: {output_tokens}")

    acceptance_per_pos = calculate_acceptance_per_pos(metrics, num_speculative_tokens, Counter, Vector)
    effective_num_speculative_tokens = (
        num_speculative_tokens if dynamic_num_speculative_tokens is None else dynamic_num_speculative_tokens
    )
    assert len(acceptance_per_pos) == num_speculative_tokens
    active_acceptance_per_pos = acceptance_per_pos[:effective_num_speculative_tokens]
    golden = BASELINES[method][:effective_num_speculative_tokens]

    # Eagle3 drafts autoregressively, so reducing K does not alter the active
    # prefix within a drafting step. Keep the acceptance-quality regression
    # against the corresponding baseline prefix; unlike DFlash, K does not
    # change a parallel block-prediction input shape.
    match = all(abs(a - b) < 0.08 for a, b in zip(active_acceptance_per_pos, golden, strict=True))
    assert match, f"acceptance_per_pos {acceptance_per_pos} does not match golden {golden}"
    if dynamic_num_speculative_tokens is not None:
        assert all(rate == 0 for rate in acceptance_per_pos[dynamic_num_speculative_tokens:])


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="The release truncates the target vocabulary to the draft width")
@pytest.mark.parametrize("draft_vocab_size", [8201, 8193], ids=["equal_vocab", "narrow_vocab"])
def test_eagle_vocabulary_width_preserves_target_distribution(tmp_path, draft_vocab_size: int):
    """Equal and narrow EAGLE vocabularies must preserve the target output distribution."""
    vocab_size, hidden_size = 8201, 128
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    target = LlamaForCausalLM(config)
    support = [0, 1, vocab_size - 1]
    probabilities = torch.tensor([0.5, 0.3, 0.2])
    with torch.no_grad():
        for parameter in target.parameters():
            parameter.zero_()
        target.model.embed_tokens.weight.fill_(1)
        target.model.norm.weight.fill_(1)
        target.lm_head.weight.fill_(-1)
        target.lm_head.weight[support] = probabilities.log()[:, None] / hidden_size

    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    target.save_pretrained(target_path)
    config.num_hidden_layers = 1
    config.vocab_size = draft_vocab_size
    config.architectures = ["EagleLlamaForCausalLM"]
    config.save_pretrained(draft_path)
    weights = {
        name.removeprefix("model."): value.contiguous()
        for name, value in target.state_dict().items()
        if name.startswith("model.layers.0.") and "input_layernorm" not in name
    }
    weights["fc.weight"] = torch.cat([torch.eye(hidden_size), torch.zeros(hidden_size, hidden_size)], dim=1)
    save_file(weights, draft_path / "model.safetensors")

    with VllmRunner(
        str(target_path),
        dtype="float16",
        skip_tokenizer_init=True,
        enforce_eager=True,
        disable_log_stats=False,
        max_model_len=128,
        max_num_seqs=256,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=False,
        speculative_config={
            "method": "eagle",
            "model": str(draft_path),
            "num_speculative_tokens": 3,
            "draft_sample_method": "probabilistic",
        },
    ) as llm:
        outputs = llm.model.generate(
            [{"prompt_token_ids": [0, 1, 0]} for _ in range(512)],
            [SamplingParams(temperature=1, max_tokens=16, ignore_eos=True, seed=i) for i in range(512)],
        )
        metrics = llm.model.get_metrics()

    # Exclude the prefill-sampled first token so every counted token comes from speculative verification.
    tokens = torch.tensor([token for output in outputs for token in output.outputs[0].token_ids[1:]])
    assert tokens.numel() == 512 * 15
    assert torch.isin(tokens, torch.tensor(support)).all()
    observed = torch.bincount(tokens, minlength=vocab_size)[support] / tokens.numel()
    torch.testing.assert_close(observed, probabilities, atol=0.035, rtol=0)

    acceptance_per_pos = calculate_acceptance_per_pos(metrics, 3, Counter, Vector)
    if draft_vocab_size == vocab_size:
        assert acceptance_per_pos[0] > 0.9
    else:
        assert 0.6 < acceptance_per_pos[0] < 0.9
