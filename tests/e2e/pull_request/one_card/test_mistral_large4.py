# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Run a reduced Mistral Large 4 model with dummy weights in eager and graph modes."""

import json
import math
from typing import Any, TypedDict

import pytest
import torch
from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free


class _GraphRunnerOptions(TypedDict, total=False):
    compilation_config: dict[str, str | list[int]]


NUM_LAYERS = 8
VOCAB_SIZE = 4096
PROMPT_LENGTH = 64
PROMPT_OFFSETS = (1, 2)
OUTPUT_TOKENS = 8
NUM_LOGPROBS = 5
LOGPROB_ATOL = 1e-5

# NoPE on every fourth layer, as in the full model (idx % 4 == 3).
NOPE_FLAGS = [idx % 4 == 3 for idx in range(NUM_LAYERS)]
# Layer 7 reads layer 3's latent; both are NoPE layers, which is the pairing
# the real checkpoint uses (39..71 all read 35).
KV_SOURCE_LAYERS = [0, 1, 2, 3, 4, 5, 6, 3]
# Two layers reuse a neighbour's top-k rather than running their own indexer.
INDEX_SHARING = ["full", "full", "shared", "full", "full", "shared", "full", "full"]

SHARING_LAYERS = [i for i, src in enumerate(KV_SOURCE_LAYERS) if src != i]
INDEXER_LAYERS = [i for i, kind in enumerate(INDEX_SHARING) if kind == "full"]

CONFIG: dict[str, Any] = {
    "model_type": "mistral_large4",
    "architectures": ["MistralLarge4ForCausalLM"],
    "vocab_size": VOCAB_SIZE,
    # HCCL MoE dispatch requires a hidden width of at least 1024.
    "hidden_size": 1024,
    "intermediate_size": 2048,
    "num_hidden_layers": NUM_LAYERS,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    # MLA: no q-LoRA, which is what switches the fused prolog off.
    "q_lora_rank": None,
    # Keep the fused sparse-MLA kernel's supported latent/head dimensions.
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "head_dim": 128,
    # LightningIndexer requires at least eight heads and 128-wide keys.
    "index_topk": 2048,
    "index_n_heads": 8,
    "index_head_dim": 128,
    "indexer_norm_eps": 1e-5,
    "indexer_ssmax_scaling": True,
    "ssmax_scaling": True,
    # Per-layer patterns, in the field names the upstream draft reads.
    "nope_layer_flags": NOPE_FLAGS,
    "indexer_nope_layer_flags": NOPE_FLAGS,
    "kv_source_layers": KV_SOURCE_LAYERS,
    "index_sharing": INDEX_SHARING,
    # MoE: one dense layer, then routed experts with an always-on shared one.
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
    "moe_intermediate_size": 256,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "scoring_func": "softmax",
    "topk_method": None,
    "n_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.0,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 4096,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "softmax_tanh_gating": 30.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}


class MistralLarge4Worker:
    """Inspect model paths and initialize dummy-weight rotary metadata."""

    model_runner: Any  # Supplied by the worker extension host at runtime.

    def _local_layer_indices(self) -> range:
        model = self.model_runner.model.model
        return range(getattr(model, "start_layer", 0), getattr(model, "end_layer", len(model.layers)))

    def check_mistral_large4_paths(self) -> bool:
        from vllm_ascend.models.mistral_large4 import AscendMistralMLAAttention

        model = self.model_runner.model
        # DummyModelLoader skips the model's load_weights hook, which normally
        # publishes the final LeRoPE table for the Ascend metadata builder.
        from vllm_ascend.ops.rotary_embedding import refresh_cos_and_sin_cache_interleaved

        rotary_emb = model.model.rotary_emb
        refresh_cos_and_sin_cache_interleaved(rotary_emb, rotary_emb.cos_sin_cache)
        layers = model.model.layers
        local = self._local_layer_indices()
        assert len(layers) == NUM_LAYERS and local
        for i in local:
            attn = layers[i].self_attn
            assert isinstance(attn, AscendMistralMLAAttention)
            assert attn.indexer_stream is None
            assert attn.indexer_events == []
            assert attn.spec.kv_source_layer == KV_SOURCE_LAYERS[i]
            assert attn.spec.use_rope == (not NOPE_FLAGS[i])
            assert (attn.indexer is not None) == (i in INDEXER_LAYERS)
            if i in SHARING_LAYERS:
                assert not hasattr(attn, "kv_a_proj_with_mqa")
                assert attn.spec.kv_source_layer in local
                owner = layers[attn.spec.kv_source_layer].self_attn
                # An independent cache would also leave the owner's contents unchanged.
                assert owner.attn.kv_cache and any(t.numel() for t in owner.attn.kv_cache)
                for borrowed, source in zip(attn.attn.kv_cache, owner.attn.kv_cache, strict=True):
                    assert borrowed.data_ptr() == source.data_ptr()
                    assert borrowed.shape == source.shape and borrowed.stride() == source.stride()
                    assert borrowed.dtype == source.dtype

        # The HIP-only decode runtime is never built.
        assert model.model.specialized_decode is None
        assert model.model.specialized_decode_config is None

        assert model.moe_layers
        for moe_layer in model.moe_layers:
            assert moe_layer.ascend_shared_experts.enable_block_fp8_swiglu_mx

        return True

    def watch_shared_kv_cache(self) -> None:
        layers = self.model_runner.model.model.layers
        local = self._local_layer_indices()
        self.shared_kv_checks = {i: 0 for i in SHARING_LAYERS if i in local}
        self.shared_kv_hooks: list[Any] = []
        for index in self.shared_kv_checks:
            attention = layers[index].self_attn
            owner = layers[attention.spec.kv_source_layer].self_attn
            snapshots: list[tuple[torch.Tensor, ...]] = []

            def before(module, inputs, owner=owner, snapshots=snapshots):
                cache = owner.attn.kv_cache
                assert cache
                snapshots.append(tuple(tensor.clone() for tensor in cache))

            def after(module, inputs, output, owner=owner, snapshots=snapshots, index=index):
                for actual, expected in zip(owner.attn.kv_cache, snapshots.pop(), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                self.shared_kv_checks[index] += 1

            self.shared_kv_hooks.append(attention.register_forward_pre_hook(before))
            self.shared_kv_hooks.append(attention.register_forward_hook(after))

    def finish_shared_kv_checks(self) -> list[int]:
        for hook in self.shared_kv_hooks:
            hook.remove()
        self.shared_kv_hooks.clear()
        return [i for i, count in self.shared_kv_checks.items() if count > 0]

    def decode_graphs_captured(self) -> tuple[bool, str]:
        """Whether the decode path really ended up captured, and what it is.

        What the engine settles on is not what was asked: the platform lowers
        cudagraph_mode for a model it will not capture, so a test that only
        passed the flag would pass against a run that fell back to eager. The
        mode is read rather than its name matched, because it can be a pair of
        values whose string form says neither.
        """
        from vllm.config import CUDAGraphMode

        mode = self.model_runner.compilation_config.cudagraph_mode
        return mode.decode_mode() == CUDAGraphMode.FULL, str(mode)


def _write_model(destination, config: dict[str, Any] = CONFIG) -> None:
    destination.mkdir()
    (destination / "config.json").write_text(json.dumps(config))
    # ML4's native config is adapted from params.json; it is not registered
    # with Transformers AutoConfig under the synthetic model_type above.
    params = {
        "dim": config["hidden_size"],
        "hidden_dim": config["intermediate_size"],
        "n_layers": config["num_hidden_layers"],
        "n_heads": config["num_attention_heads"],
        "n_kv_heads": config["num_key_value_heads"],
        "head_dim": config["head_dim"],
        "norm_eps": config["rms_norm_eps"],
        "vocab_size": config["vocab_size"],
        "max_position_embeddings": config["max_position_embeddings"],
        "tied_embeddings": False,
        "rope_theta": config["rope_parameters"]["rope_theta"],
        "q_lora_rank": None,
        "kv_lora_rank": config["kv_lora_rank"],
        "qk_nope_head_dim": config["qk_nope_head_dim"],
        "qk_rope_head_dim": config["qk_rope_head_dim"],
        "v_head_dim": config["v_head_dim"],
        "ssmax_scaling": True,
        "softmax_tanh_gating": config["softmax_tanh_gating"],
        "nope": ",".join("nope" if flag else "rope" for flag in config["nope_layer_flags"]),
        "kv_sharing": {"source_layers_str": ",".join(map(str, config["kv_source_layers"]))},
        "dsa": {
            "topk": config["index_topk"],
            "n_heads": config["index_n_heads"],
            "head_dim": config["index_head_dim"],
            "rope_head_dim": config["qk_rope_head_dim"],
            "norm_eps": config["indexer_norm_eps"],
            "ssmax_scaling": True,
            "match_nope": True,
            "sharing": ",".join(config["index_sharing"]),
        },
        "moe": {
            "route_every_n": config["moe_layer_freq"],
            "first_k_dense_replace": config["first_k_dense_replace"],
            "num_experts": config["n_routed_experts"],
            "num_experts_per_tok": config["num_experts_per_tok"],
            "num_shared_experts": config["n_shared_experts"],
            "expert_hidden_dim": config["moe_intermediate_size"],
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 1.0,
        },
    }
    (destination / "params.json").write_text(json.dumps(params))


def _generate(runner: VllmRunner) -> list[tuple[list[int], list[dict]]]:
    params = SamplingParams(
        temperature=0,
        max_tokens=OUTPUT_TOKENS,
        logprobs=NUM_LOGPROBS,
        ignore_eos=True,
        detokenize=False,
    )
    prompts = [
        {"prompt_token_ids": [(7 * i + offset) % VOCAB_SIZE for i in range(PROMPT_LENGTH)]} for offset in PROMPT_OFFSETS
    ]
    outputs = runner.model.generate(prompts, params, use_tqdm=False)
    return [(list(output.outputs[0].token_ids), output.outputs[0].logprobs) for output in outputs]


def _assert_replay_matches(baseline, replay) -> None:
    assert len(baseline) == len(replay) == len(PROMPT_OFFSETS)
    for (baseline_ids, baseline_logprobs), (replay_ids, replay_logprobs) in zip(baseline, replay):
        assert len(baseline_ids) == OUTPUT_TOKENS
        assert all(0 <= token < VOCAB_SIZE for token in baseline_ids)
        assert baseline_ids == replay_ids
        assert len(baseline_logprobs) == len(replay_logprobs) == OUTPUT_TOKENS
        for step, (baseline_topk, replay_topk) in enumerate(zip(baseline_logprobs, replay_logprobs)):
            assert baseline_topk.keys() == replay_topk.keys(), f"top-k token mismatch at decode step {step}"
            for token_id, baseline_value in baseline_topk.items():
                assert math.isfinite(baseline_value.logprob)
                assert replay_topk[token_id].logprob == pytest.approx(baseline_value.logprob, abs=LOGPROB_ATOL)


def _check_replay(runner: VllmRunner, expected_borrowers: list[list[int]] | None = None) -> None:
    if expected_borrowers is not None:
        runner.model.collective_rpc("watch_shared_kv_cache")
    try:
        baseline = _generate(runner)
        replay = _generate(runner)
    finally:
        if expected_borrowers is not None:
            checked = runner.model.collective_rpc("finish_shared_kv_checks")
    if expected_borrowers is not None:
        assert sorted(checked) == sorted(expected_borrowers)
    _assert_replay_matches(baseline, replay)


@wait_until_npu_memory_free()
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "decode-graph"])
def test_mistral_large4_dummy_forward_and_logprob_replay(tmp_path, enforce_eager):
    model = tmp_path / "model"
    _write_model(model)
    graph_config: _GraphRunnerOptions = (
        {}
        if enforce_eager
        else {"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2]}}
    )
    with VllmRunner(
        str(model),
        load_format="dummy",
        config_format="mistral",
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MistralLarge4Worker",
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
        seed=0,
        **graph_config,
    ) as runner:
        assert runner.model.collective_rpc("check_mistral_large4_paths") == [True]
        if not enforce_eager:
            captured = runner.model.collective_rpc("decode_graphs_captured")
            assert captured and all(flag for flag, _ in captured), captured
        _check_replay(runner, [SHARING_LAYERS] if enforce_eager else None)
