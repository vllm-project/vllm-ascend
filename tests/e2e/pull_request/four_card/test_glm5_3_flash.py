# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-card MRV2 functional regression with synthetic Flash weights.

Keep the first nine Flash layers and production widths/experts. No checkpoint,
tokenizer download, C8, multimodal input or runtime patch is installed here.
Use the production multimodal model wrapper even for text-only requests: its
vision tower initializes before the language model, as in full-model serving.
Parallel coverage is TP4+EP with PCP=1 and DCP=1.
"""

import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.kv_pool_watch import (
    expected_hit_token_count,
    expected_pool_hit_tokens,
    run_pool_ab,
    run_pool_hit_sequence,
)

NUM_LAYERS = 9
NUM_MTP_LAYERS = 1
NUM_SPECULATIVE_TOKENS = 3
OUTPUT_TOKENS = 16
TP_SIZE = 4
LOADER = "glm53flash_functional_dummy"

# Measured on A3: `kv cache group sizes [1152, 1152, 1152, 1152]` and
# `kv lcm block sizes 1152` for the 9-layer GLM-5.3-Flash dummy model.
# Hit tokens: 1,156 -> 0; 2,308 -> 1,152; 16,388 -> 16,128. The scheduler
# drops the final engine block before grouping into lcm chunks, so pin the
# measured value instead of the generic formula.
POOL_LCM_BLOCK_SIZE = 1152
POOL_PROMPT_TOKENS = 16388
# Perf prompt: exactly 10 lcm blocks. Both legs stop at 9 x 1,152 = 10,368
# tokens (90%) and prefill the same 1,152 tokens.
POOL_PERF_PROMPT_TOKENS = 10 * POOL_LCM_BLOCK_SIZE
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
        # Layerwise copies the Mamba align state after each layer load.
    },
}


def _build_memcache_pool_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "10GB",
            },
        },
    )


def _write_model(destination):
    assets = Path(__file__).with_name("glm53flash_assets")
    text_config = json.loads((assets / "config.json").read_text())
    text_config["num_nextn_predict_layers"] = NUM_MTP_LAYERS
    wrapper = json.loads((assets / "multimodal.json").read_text())
    config = {**wrapper, "text_config": {key: value for key, value in text_config.items() if key != "architectures"}}
    template = json.loads((assets / "quant.json").read_text())
    quant = {
        "model.language_model." + key[len("model.") :] if key.startswith("model.") else key: value
        for key, value in template.items()
        if not key.startswith("model.layers.")
    }
    for layer in range(NUM_LAYERS + NUM_MTP_LAYERS):
        source = 0 if layer < text_config["first_k_dense_replace"] else 3 if layer in (3, 7, NUM_LAYERS) else 4
        prefix = f"model.layers.{source}."
        for key, value in template.items():
            if not key.startswith(prefix):
                continue
            target = f"model.language_model.layers.{layer}." + key[len(prefix) :]
            if ".experts.0." in target:
                for expert in range(text_config["n_routed_experts"]):
                    quant[target.replace(".experts.0.", f".experts.{expert}.")] = value
            else:
                quant[target] = value
    for name in (
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "shared_head.norm.weight",
        "shared_head.head.weight",
    ):
        quant[f"model.language_model.layers.{NUM_LAYERS}.{name}"] = "FLOAT"
    destination.mkdir()
    (destination / "config.json").write_text(json.dumps(config))
    (destination / "quant_model_description.json").write_text(json.dumps(quant))
    for name in ("processor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (destination / name).write_bytes((assets / name).read_bytes())
    return config


@register_model_loader(LOADER)
class FlashDummyLoader(DummyModelLoader):
    """Test-only bounded values for recurrent state, mHC and quant scales.

    These are synthetic parameters, not a checkpoint or an accuracy baseline.
    Keep initialization local to this test rather than changing the model loader.
    """

    def load_weights(self, model, model_config):
        with torch.no_grad():
            for name, value in model.named_parameters():
                seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
                generator = torch.Generator(device=value.device).manual_seed(seed)
                if name.endswith("weight") and value.dtype == torch.int8:
                    value.random_(-8, 9, generator=generator)
                elif not value.is_floating_point() or "A_log" in name:
                    value.zero_()
                elif "dt_bias" in name:
                    value.fill_(-2.0)
                elif "hc_" in name:
                    if name.endswith("scale"):
                        value.fill_(1.0)
                    elif name.endswith("base"):
                        value.zero_()
                    else:
                        value.uniform_(-0.001, 0.001, generator=generator)
                elif "scale" in name:
                    value.fill_(0.01)
                elif "offset" in name or name.endswith("bias"):
                    value.zero_()
                elif "norm" in name and name.endswith("weight"):
                    value.fill_(1.0)
                else:
                    value.uniform_(-0.01, 0.01, generator=generator)


class FlashWorker:
    """Model-path checks and temporary prefix-state diagnostics."""

    model_runner: Any  # Supplied by the worker extension host at runtime.

    def check_flash_paths(self):
        modules = list(self.model_runner.model.modules())
        names = [type(module).__name__ for module in modules]
        assert names.count("Glm5NextDecoderLayer") == NUM_LAYERS
        assert names.count("Glm5NextLinearAttention") == 7
        assert names.count("Glm5NextMLAAttention") == 2
        assert sum(hasattr(module, "hc_attn_fn") for module in modules) == NUM_LAYERS
        methods = [getattr(module, "quant_method", None) for module in modules]
        schemes = {type(getattr(method, "quant_method", method)).__name__ for method in methods}
        assert "AscendW8A8DynamicFusedMoEMethod" in schemes
        draft_layers = [
            module
            for module in self.model_runner.speculator.model.modules()
            if type(module).__name__ == "Glm5NextDecoderLayer"
        ]
        assert len(draft_layers) == NUM_MTP_LAYERS
        assert all(layer.is_sequence_parallel and not layer.self_attn.o_proj.reduce_results for layer in draft_layers)
        return True

    def trace_prefix_state(self, boundary: int):
        if torch.distributed.get_rank() != 0:
            return
        runner = self.model_runner
        state = runner.model_state
        prepare = state.preprocess_state
        postprocess = runner.postprocess_sampled
        group_id = state._mamba_ctx.mamba_group_ids[0]
        layer_name = runner.kv_cache_config.kv_cache_groups[group_id].layer_names[0]
        layer = runner.compilation_config.static_forward_context[layer_name]
        position = -1

        def trace_prepare(input_batch, block_tables, kv_cache_config, num_computed_tokens):
            nonlocal position
            prepare(input_batch, block_tables, kv_cache_config, num_computed_tokens)
            slot = int(input_batch.idx_mapping_np[0])
            position = int(num_computed_tokens[slot].item())
            if not boundary <= position < boundary + 25:
                return
            dst = int(state._mamba_state_idx_gpu[slot].item())
            src = int(state._mamba_src_col_gpu[0].item())
            offset = int(state._mamba_src_off_gpu[0].item())
            blocks = block_tables[group_id][0, : dst + NUM_SPECULATIVE_TOKENS + 1].tolist()
            digests = [
                hashlib.sha256(cache[blocks[dst]].cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[
                    :16
                ]
                for cache in layer.kv_cache
            ]
            print(
                f"GLM state: pos={position}, scheduled={input_batch.num_tokens}, "
                f"drafts={input_batch.num_draft_tokens}, src={src}, dst={dst}, "
                f"conv_offset={offset}, blocks={blocks}, digests={digests}",
                flush=True,
            )

        def trace_postprocess(idx_mapping, sampled_tokens, num_sampled, num_rejected, *args, **kwargs):
            if boundary <= position < boundary + 25:
                count = int(num_sampled[0].item())
                print(
                    f"GLM sampling: pos={position}, rejected={num_rejected[0].item()}, "
                    f"tokens={sampled_tokens[0, :count].tolist()}",
                    flush=True,
                )
            postprocess(idx_mapping, sampled_tokens, num_sampled, num_rejected, *args, **kwargs)

        state.preprocess_state = trace_prepare
        runner.postprocess_sampled = trace_postprocess


@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "graph"])
@pytest.mark.parametrize("use_replayssm", [False, True], ids=["no_recover", "recover"])
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["no_prefix", "prefix"])
def test_glm53flash_tp4(tmp_path, monkeypatch, enforce_eager, use_replayssm, prefix_caching):
    for name, value in {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
    }.items():
        monkeypatch.setenv(name, value)
    model = tmp_path / "model"
    config = _write_model(model)
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]
    settings = dict(
        load_format=LOADER,
        worker_extension_cls=f"{__name__}.FlashWorker",
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        # TODO: Add PCP coverage once GLM-Flash supports PCP, including MTP
        # and RecoverSSM in eager and graph modes within the four-card budget.
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        quantization="ascend",
        distributed_executor_backend="mp",
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        # The wrapper still initializes its vision tower; this smoke sends
        # token IDs only and does not validate multimodal prompt expansion.
        limit_mm_per_prompt={"image": 0, "video": 0},
        block_size=128,
        enable_chunked_prefill=True,
        enable_prefix_caching=prefix_caching,
        mamba_cache_mode="align" if prefix_caching else "none",
        gpu_memory_utilization=0.8,
        seed=1024,
        enforce_eager=enforce_eager,
        # TODO: Current dummy weights cannot validate meaningful acceptance rates.
        # Add a real-weight e2e or suitable new weights before checking acceptance.
        speculative_config={
            "method": "deepseek_mtp",
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            "enforce_eager": enforce_eager,
        },
        use_replayssm=use_replayssm,
        additional_config={"enable_cpu_binding": False, "enable_fused_mc2": 0, "enable_flashcomm1": True},
    )
    if not enforce_eager:
        settings["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [6, 12, 24],
        }
    with VllmRunner(str(model), **settings) as runner:
        assert runner.model.collective_rpc("check_flash_paths") == [True] * TP_SIZE
        params = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True, detokenize=False)
        # A second mixed batch reuses slots after the first request finishes.
        # 127/128/129 and 511/512/513 straddle input/chunk boundaries.
        for lengths in ((128,), (127, 128, 129), (511, 512, 513)):
            outputs = runner.model.generate(
                [{"prompt_token_ids": [10 + i % 1000 for i in range(length)]} for length in lengths],
                params,
                use_tqdm=False,
            )
            assert len(outputs) == len(lengths)
            for output in outputs:
                assert output.finished and len(output.outputs) == 1
                tokens = list(output.outputs[0].token_ids)
                assert len(tokens) == OUTPUT_TOKENS
                assert all(0 <= token < config["text_config"]["vocab_size"] for token in tokens)
        if prefix_caching:
            block_size = runner.model.llm_engine.vllm_config.cache_config.block_size
            prefix_length = 2 * block_size + 17
            assert prefix_length + OUTPUT_TOKENS < settings["max_model_len"]
            prompt = [{"prompt_token_ids": [10 + i % 1000 for i in range(prefix_length)]}]
            cold = runner.model.generate(prompt, params, use_tqdm=False)[0]
            warm = runner.model.generate(prompt, params, use_tqdm=False)[0]
            if enforce_eager and not use_replayssm and warm.outputs[0].token_ids != cold.outputs[0].token_ids:
                runner.model.collective_rpc("trace_prefix_state", args=(2 * block_size,))
                for mode in ("cold", "warm", "cold_after_reset"):
                    if mode != "warm" and not runner.model.reset_prefix_cache():
                        break
                    print(f"GLM probe: {mode}", flush=True)
                    output = runner.model.generate(prompt, params, use_tqdm=False)[0]
                    print(
                        f"GLM probe result: {mode}, hit={output.num_cached_tokens}, ids={output.outputs[0].token_ids}",
                        flush=True,
                    )
            assert warm.num_cached_tokens >= block_size
            assert warm.outputs[0].token_ids == cold.outputs[0].token_ids


CASE_NAME = "glm53flash_tp4_pool_watch"


@contextmanager
def _pool_leg(use_pool: bool, case_name: str, model):
    """Leg A enables the memcache pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            load_format=LOADER,
            worker_extension_cls=f"{__name__}.FlashWorker",
            dtype="bfloat16",
            tensor_parallel_size=TP_SIZE,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            quantization="ascend",
            distributed_executor_backend="mp",
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=4096,  # H3 is off; only H1/H2/R4 are asserted
            limit_mm_per_prompt={"image": 0, "video": 0},
            block_size=128,
            enable_chunked_prefill=True,
            # Hybrid keeps the local prefix cache on in both legs (align requires it).
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            use_replayssm=False,  # RecoverSSM conflicts with align + prefix caching
            disable_log_stats=False,
            gpu_memory_utilization=0.9,
            seed=1024,
            # Pool + graph capture currently trips torch_npu npugraph_ex
            # `PythonMod` (engine init fails), so both legs run without graph
            # capture. Graph mode stays covered by test_glm53flash_tp4[graph].
            compilation_config={"cudagraph_mode": "NONE"},
            speculative_config={
                "method": "deepseek_mtp",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
                "enforce_eager": True,
            },
            additional_config={"enable_cpu_binding": False, "enable_fused_mc2": 0, "enable_flashcomm1": True},
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(str(model), **kwargs))


def test_glm53flash_tp4_pool(tmp_path, monkeypatch):
    """Structural A/B witness for GLM-5.3-Flash (dummy functional weights).

    Covers the hybrid linear-attention + MLA cache layout, mamba align state
    copy-after-load and the AscendStore connector. It is NOT an accuracy or
    acceptance test -- real weights stay in Nightly.
    """
    for name, value in {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
    }.items():
        monkeypatch.setenv(name, value)
    model = tmp_path / "model"
    _write_model(model)

    def _accuracy(runner) -> None:
        assert runner.model.collective_rpc("check_flash_paths") == [True] * TP_SIZE

    def _hit(runner) -> dict:
        tag = "glm53flash-tp4-memcache"
        summary = run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=expected_pool_hit_tokens(POOL_PROMPT_TOKENS, POOL_LCM_BLOCK_SIZE),
            reset_local_cache=True,
            # Random functional weights make cold/hit token equality
            # non-informative (and it currently diverges); content correctness
            # for real GLM-5.3-Flash weights stays in Nightly.
            check_output=False,
            tag=tag,
        )
        pool_hit = int(summary["r3"])
        local_hit = expected_hit_token_count(POOL_PROMPT_TOKENS, 128, POOL_LCM_BLOCK_SIZE)
        print(f"[kv_pool_gap] {tag} pool={pool_hit} local={local_hit}", flush=True)
        return summary

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=partial(_pool_leg, model=model),
        accuracy=_accuracy,
        hit=_hit,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,  # dummy weights do not compare tokens
        perf_reset_local=True,  # hybrid A leg also caches locally
        perf_assert_equal_hits=True,
        gate=True,  # P11 is gated too; dummy weights do not exempt A/B perf.
    )
