# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-card W8A8 KDA regression with synthetic Flash weights.

The functional Flash smoke test serves a model whose KDA projections are all
floating point, so GLM packs q/k/v/b/f_a/g_a into a single ``in_proj_qkvbfg_a``
GEMM. A ModelSlim W8A8 export that adds ``*self_attn.{q,k,v}_proj`` to
``linear_quant`` (and keeps ``exclude: ['*gate']``) quantizes only the q/k/v
shards of that pack, which one quantization method cannot represent: vLLM has to
split it into a quantized q/k/v half and a floating-point b/f_a/g_a half.

This case serves that description. Weights stay synthetic (no checkpoint
download): the description drives scheme selection, per-channel scale creation,
the loader shard routing and the split layout, so this is a functional
regression, not an accuracy baseline. Parallel coverage is TP4+EP with PCP=1 and
DCP=1.
"""

import json
from typing import Any

import pytest
import torch
from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.four_card.test_glm5_3_flash import (
    LOADER,
    NUM_SPECULATIVE_TOKENS,
    OUTPUT_TOKENS,
    TP_SIZE,
    FlashWorker,
    _write_model,
)
from vllm_ascend.utils import vllm_version_is

# The seven Flash layers that carry KDA attention (the two sparse-MLA layers and
# the MTP draft layer do not).
KDA_LAYER_COUNT = 7
# Quantized by the export, exactly like the real W8A8 checkpoint.
KDA_QUANTIZED_PROJECTIONS = ("q_proj", "k_proj", "v_proj")
# Left in floating point by ``exclude: ['*gate']`` and the missing include
# entries. f_a keeps the checkpoint's ``forget_gate`` infix.
KDA_FLOAT_GATE_SUFFIXES = (
    "self_attn.b_proj.weight",
    "self_attn.g_a_proj.weight",
    "self_attn.forget_gate.f_a_proj.weight",
)
W8A8_SCHEME = "AscendW8A8DynamicLinearMethod"


def _write_kda_w8a8_model(destination):
    """Write the synthetic Flash model with a W8A8-quantized KDA input.

    Mirrors the ModelSlim export that quantizes the KDA q/k/v shards: each of
    them carries a per-channel weight scale and offset, while every KDA gate
    stays floating point.
    """
    config = _write_model(destination)
    quant_path = destination / "quant_model_description.json"
    quant = json.loads(quant_path.read_text())
    for projection in KDA_QUANTIZED_PROJECTIONS:
        weight_keys = [key for key in quant if key.endswith(f".self_attn.{projection}.weight")]
        assert weight_keys, f"the Flash recipe must describe the KDA {projection}"
        for key in weight_keys:
            assert quant[key] == "FLOAT", f"{key} must start as a floating-point export"
            quant[key] = "W8A8_DYNAMIC"
            quant[key.replace(".weight", ".weight_scale")] = "W8A8_DYNAMIC"
            quant[key.replace(".weight", ".weight_offset")] = "W8A8_DYNAMIC"
    gate_keys = [key for key in quant if key.endswith(KDA_FLOAT_GATE_SUFFIXES)]
    assert gate_keys, "the Flash recipe must describe the KDA gates in floating point"
    assert all(quant[key] == "FLOAT" for key in gate_keys), "the KDA gates must stay floating point"
    quant_path.write_text(json.dumps(quant))
    return config


class FlashKdaW8A8Worker(FlashWorker):
    """KDA mixed-projection checks layered on the Flash model-path checks."""

    model_runner: Any  # Supplied by the worker extension host at runtime.

    def _assert_split_layer(self, name, layer):
        assert layer.uses_mixed_projection, f"{name} kept the fused KDA projection"
        # q/k/v run on the W8A8 path, so the half is int8 with per-channel
        # scales. The scale count is one per quantized output row; the default
        # qkv_iproj_tensor_parallel_size shards it with TP.
        quantized = layer.in_proj_qkvbfg_a
        assert quantized.weight.dtype == torch.int8, f"{name} q/k/v half is not int8"
        assert quantized.weight_scale.numel() == 3 * layer.local_projection_size, name
        assert quantized.weight_offset.numel() == 3 * layer.local_projection_size, name
        scheme = type(getattr(quantized.quant_method, "quant_method", None)).__name__
        assert scheme == W8A8_SCHEME, f"{name} q/k/v half uses {scheme}"
        # The low-rank gates stay in the activation dtype, with b head-sharded
        # and the replicated f_a/g_a kept whole on every rank.
        gates = layer.in_proj_bfg_a
        assert gates is not None, name
        assert gates.weight.dtype == torch.bfloat16, f"{name} gate half is not bf16"
        assert gates.weight.shape[0] == layer.local_num_heads + 2 * layer.head_dim, name
        # The unquantized up-projections are untouched by the split.
        assert layer.f_b_proj.weight.dtype == torch.bfloat16, name
        assert layer.g_b_proj.weight.dtype == torch.bfloat16, name

    def check_kda_paths(self):
        assert self.check_flash_paths()
        kda_layers = [
            (name, module)
            for name, module in self.model_runner.model.named_modules()
            if hasattr(module, "uses_mixed_projection")
        ]
        assert len(kda_layers) == KDA_LAYER_COUNT, f"found {len(kda_layers)} KDA layers"
        for name, layer in kda_layers:
            self._assert_split_layer(name, layer)
        return True


@pytest.mark.parametrize("prefix_caching", [False, True], ids=["no_prefix", "prefix"])
def test_glm53flash_kda_w8a8_tp4(tmp_path, monkeypatch, prefix_caching):
    for name, value in {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
    }.items():
        monkeypatch.setenv(name, value)
    model = tmp_path / "model"
    config = _write_kda_w8a8_model(model)
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]
    settings = dict(
        load_format=LOADER,
        worker_extension_cls=f"{__name__}.FlashKdaW8A8Worker",
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        # TODO: Add PCP coverage once GLM-Flash supports PCP, including the
        # split KDA input projection under PCP head sharding.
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
        **({"mamba_cache_mode": "align" if prefix_caching else "none"} if vllm_version_is("0.34.0") else {}),
        gpu_memory_utilization=0.8,
        seed=1024,
        # Graph mode is the stricter target: the split adds a second GEMM inside
        # the KDA input projection, which must also be captured.
        enforce_eager=False,
        # The dummy weights carry no acceptance signal; this exercises the split
        # projection under speculative decoding, not draft acceptance.
        speculative_config={
            "method": "deepseek_mtp",
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            "enforce_eager": False,
        },
        additional_config={"enable_cpu_binding": False, "enable_fused_mc2": 0, "enable_flashcomm1": True},
    )
    settings["compilation_config"] = {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [6, 12, 24],
    }
    with VllmRunner(str(model), **settings) as runner:
        assert runner.model.collective_rpc("check_kda_paths") == [True] * TP_SIZE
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
            assert warm.num_cached_tokens >= block_size
            assert warm.outputs[0].token_ids == cold.outputs[0].token_ids
