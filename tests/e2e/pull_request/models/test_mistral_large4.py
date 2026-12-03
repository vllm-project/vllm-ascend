# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Run a reduced Mistral Large 4 model with dummy weights in eager and graph modes."""

import json
import math
from typing import Any, TypedDict
from unittest.mock import patch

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

    def init_worker_extension(self):
        from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

        from vllm_ascend.ops.rotary_embedding import refresh_cos_and_sin_cache_interleaved

        # Dummy weights bypass ML4's load_weights hook. Publish LeRoPE before
        # graph capture, which runs before the first collective RPC.
        load_weights = DummyModelLoader.load_weights

        def load_and_register(loader, model, model_config):
            load_weights(loader, model, model_config)
            rotary = model.model.rotary_emb
            refresh_cos_and_sin_cache_interleaved(rotary, rotary.cos_sin_cache)

        self.patches = pytest.MonkeyPatch()
        self.patches.setattr(DummyModelLoader, "load_weights", load_and_register)

    def destroy_worker_extension(self):
        self.patches.undo()

    def check_mistral_large4_paths(self) -> bool:
        from vllm_ascend.models.mistral_large4 import AscendMistralMLAAttention

        model = self.model_runner.model
        layers = model.model.layers
        attentions = [layer.self_attn for layer in layers]

        # Every attention module was switched, so none of them runs upstream's
        # CUDA-stream forward.
        assert all(isinstance(attn, AscendMistralMLAAttention) for attn in attentions)
        assert all(attn.indexer_stream is None for attn in attentions)
        assert all(attn.indexer_events == [] for attn in attentions)

        # The HIP-only decode runtime is never built.
        assert model.model.specialized_decode is None
        assert model.model.specialized_decode_config is None

        assert model.moe_layers
        for moe_layer in model.moe_layers:
            assert moe_layer.ascend_shared_experts.enable_block_fp8_swiglu_mx

        # The per-layer patterns survived the reduced config.
        assert [attn.spec.kv_source_layer for attn in attentions] == KV_SOURCE_LAYERS
        assert [attn.spec.use_rope for attn in attentions] == [not nope for nope in NOPE_FLAGS]
        assert [i for i, attn in enumerate(attentions) if attn.indexer is not None] == INDEXER_LAYERS

        # Borrowing layers hold no KV compression weights at all.
        for i in SHARING_LAYERS:
            assert not hasattr(attentions[i], "kv_a_proj_with_mqa")
        return True

    def watch_shared_kv_cache(self) -> None:
        layers = self.model_runner.model.model.layers
        self.shared_kv_checks = 0
        for index in SHARING_LAYERS:
            attention = layers[index].self_attn
            owner = layers[attention.spec.kv_source_layer].self_attn
            snapshots: list[tuple[torch.Tensor, ...]] = []

            def before(module, inputs, owner=owner, snapshots=snapshots):
                cache = owner.attn.kv_cache
                assert cache
                snapshots.append(tuple(tensor.clone() for tensor in cache))

            def after(module, inputs, output, owner=owner, snapshots=snapshots):
                for actual, expected in zip(owner.attn.kv_cache, snapshots.pop(), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                self.shared_kv_checks += 1

            attention.register_forward_pre_hook(before)
            attention.register_forward_hook(after)

    def shared_kv_cache_was_checked(self) -> bool:
        return self.shared_kv_checks >= len(SHARING_LAYERS)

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


FUSION_BATCH = 17


class MistralFusionWorker(MistralLarge4Worker):
    """Record device-side hits so capture or eager warmup alone cannot pass."""

    def init_worker_extension(self):
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops import rotary_embedding
        from vllm_ascend.ops.triton.mistral import indexer_q, mla_k_rope, mla_q

        self.fusion_hits = torch.zeros(3, device="npu", dtype=torch.int32)
        MistralLarge4Worker.init_worker_extension(self)
        indexer = DeviceOperator.mistral_indexer_query
        fused_indexer = indexer_q.fused_indexer_query
        key_rope = mla_k_rope.slice_k_rope
        native_rope = rotary_embedding.apply_mla_rope
        fused_query = mla_q.ssmax_split_rope

        def capturing(x):
            return x.shape[0] == FUSION_BATCH and torch.npu.is_current_stream_capturing()

        def check_indexer(query, weights, *args, **kwargs):
            if not capturing(query) or not kwargs["allow_fusion"]:
                return indexer(query, weights, *args, **kwargs)
            assert weights is not None and weights.shape == (FUSION_BATCH, 32)
            fused: tuple[torch.Tensor, torch.Tensor] | None = None

            def track_result(*inputs):
                nonlocal fused
                fused = fused_indexer(*inputs)
                return fused

            with patch.object(indexer_q, "fused_indexer_query", track_result):
                result = indexer(query, weights, *args, **kwargs)
            assert fused is not None and result[0] is fused[0] and result[1] is fused[1]
            self.fusion_hits[0].add_(1)
            return result

        def record_key(kv, cos, sin):
            result = key_rope(kv, cos, sin)
            if capturing(kv):
                self.fusion_hits[1].add_(1)
            return result

        def record_native_query(q, cos, sin):
            if capturing(q):
                self.fusion_hits[2].add_(1)
            return native_rope(q, cos, sin)

        def reject_fused_query(q, *args):
            assert not capturing(q)
            return fused_query(q, *args)

        self.patches.setattr(DeviceOperator, "mistral_indexer_query", staticmethod(check_indexer))
        self.patches.setattr(mla_k_rope, "slice_k_rope", record_key)
        self.patches.setattr(rotary_embedding, "apply_mla_rope", record_native_query)
        self.patches.setattr(mla_q, "ssmax_split_rope", reject_fused_query)

    def reset_fusion_hits(self):
        self.fusion_hits.zero_()

    def get_fusion_hits(self):
        return self.fusion_hits.tolist()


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


def _generate(runner: VllmRunner, offsets: tuple[int, ...] = PROMPT_OFFSETS) -> list[tuple[list[int], list[dict]]]:
    params = SamplingParams(
        temperature=0,
        max_tokens=OUTPUT_TOKENS,
        logprobs=NUM_LOGPROBS,
        ignore_eos=True,
        detokenize=False,
    )
    prompts = [
        {"prompt_token_ids": [(7 * i + offset) % VOCAB_SIZE for i in range(PROMPT_LENGTH)]} for offset in offsets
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
        if enforce_eager:
            runner.model.collective_rpc("watch_shared_kv_cache")
        baseline = _generate(runner)
        replay = _generate(runner)
        if enforce_eager:
            assert runner.model.collective_rpc("shared_kv_cache_was_checked") == [True]
    _assert_replay_matches(baseline, replay)


@wait_until_npu_memory_free()
def test_mistral_fp8_fusion_replay(tmp_path):
    model = tmp_path / "model"
    _write_model(model, {**CONFIG, "index_n_heads": 32})
    with VllmRunner(
        str(model),
        load_format="dummy",
        config_format="mistral",
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MistralFusionWorker",
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        attention_config={"indexer_kv_dtype": "fp8"},
        max_model_len=1024,
        max_num_seqs=FUSION_BATCH,
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
        seed=0,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, FUSION_BATCH - 1, FUSION_BATCH],
        },
    ) as runner:
        assert runner.model.collective_rpc("check_mistral_large4_paths") == [True]
        assert runner.model.collective_rpc("decode_graphs_captured")[0][0]
        runner.model.collective_rpc("reset_fusion_hits")
        outputs = _generate(runner, tuple(range(1, FUSION_BATCH + 1)))
        assert len(outputs) == FUSION_BATCH
        assert all(len(tokens) == OUTPUT_TOKENS for tokens, _ in outputs)
        indexer, key, native_query = runner.model.collective_rpc("get_fusion_hits")[0]
        assert indexer > 0 and key > 0 and native_query > 0, (indexer, key, native_query)
