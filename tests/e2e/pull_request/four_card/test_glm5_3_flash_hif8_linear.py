# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic Flash W8A8_HIF8 TP4+EP graph regression with a floating-point MTP draft.

Exercise all five decoder groups together for both activation recipes.
Numerical kernel comparisons live in the one-card tests.
"""

import hashlib
import json
from typing import Any

import pytest
import regex as re
import torch
from vllm import SamplingParams
from vllm.model_executor.model_loader import register_model_loader

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.four_card.test_glm5_3_flash import (
    NUM_LAYERS,
    NUM_SPECULATIVE_TOKENS,
    OUTPUT_TOKENS,
    TP_SIZE,
    FlashDummyLoader,
    FlashWorker,
    _write_model,
)

LOADER = "glm53flash_hif8_linear_dummy"
DST_TYPE_MAX = 16.0
# HiFloat8 codes 8..15 decode to +1.0 .. +1.875: the 4-bit "dot" field is 1, so
# the exponent is 0 and the low three bits are the mantissa. They avoid the
# zero codes (0, 128) and the saturating codes (111, 239), so the matmul sees
# well-conditioned weights instead of the all-zero fill the base loader would
# give a non-floating-point parameter.
HIF8_CODE_LO = 8
HIF8_CODE_HI = 16


def _write_hif8_linear_model(destination, quant_type):
    """Build a ModelSlim description for the shared nine-layer Flash fixture."""
    config = _write_model(destination)
    quant_path = destination / "quant_model_description.json"
    template = json.loads(quant_path.read_text())
    # The shared fixture already describes dense, shared and routed MLPs.
    # Keep the MTP draft floating point, without quantization parameters.
    draft = f"model.language_model.layers.{NUM_LAYERS}."
    quant = {}
    for key, value in template.items():
        if key.endswith(".weight_offset"):
            continue
        if key.startswith(draft):
            if not key.endswith(".weight_scale"):
                quant[key] = "FLOAT"
        else:
            quant[key] = quant_type if value == "W8A8_DYNAMIC" else value

    dsa = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj")
    kda = (
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "forget_gate.f_a_proj",
        "g_a_proj",
        "forget_gate.f_b_proj",
        "g_b_proj",
        "o_proj",
    )
    for i, layer_type in enumerate(config["text_config"]["layer_types"]):
        projections = dsa if layer_type == "deepseek_sparse_attention" else kda
        for leaf in projections:
            key = f"model.language_model.layers.{i}.self_attn.{leaf}.weight"
            assert quant[key] == "FLOAT"
            for suffix in ("", "_scale"):
                quant[key + suffix] = quant_type
    quant["hif8_dst_type_max"] = DST_TYPE_MAX
    quant_path.write_text(json.dumps(quant))
    return config


@register_model_loader(LOADER)
class FlashHif8LinearLoader(FlashDummyLoader):
    """Flash dummy weights, with valid HiFloat8 codes for the uint8 weights.

    The base loader zeroes every non-floating-point parameter, and an all-zero
    HiFloat8 weight decodes to +0.0, which would make the matmul output
    identically zero and the regression vacuous.
    """

    def load_weights(self, model, model_config):
        super().load_weights(model, model_config)
        with torch.no_grad():
            for name, value in model.named_parameters():
                if value.dtype != torch.uint8 or not name.endswith("weight"):
                    continue
                seed = int.from_bytes(hashlib.sha256(f"hif8:{name}".encode()).digest()[:8], "little")
                generator = torch.Generator(device=value.device).manual_seed(seed)
                # Alternate signs across input channels to avoid a positive bias.
                value.random_(HIF8_CODE_LO, HIF8_CODE_HI, generator=generator)
                value[..., 1::2].add_(128)


class FlashHif8LinearWorker(FlashWorker):
    """Check every HiF8 linear and routed layer on each worker."""

    model_runner: Any  # Supplied by the worker extension host at runtime.

    def check_hif8_linear_paths(self, expected_mode):
        prefix = "AscendW8A8HIF8Dynamic" if expected_mode == "dynamic_pertensor" else "AscendW8A8HIF8"
        moe_scheme = f"{prefix}FusedMoEMethod"
        linear_scheme = f"{prefix}LinearMethod"
        assert self.check_flash_paths(moe_scheme)
        expected = set()
        for i in range(NUM_LAYERS):
            leaves = (
                ("fused_qkv_a_proj", "q_b_proj", "o_proj")
                if i in (3, 7)
                else ("in_proj_qkvbfg_a", "f_b_proj", "g_b_proj", "o_proj")
            )
            expected.update((i, leaf) for leaf in (*leaves, "gate_up_proj", "down_proj"))
        assert len(expected) == 52
        experts = set(range(3, NUM_LAYERS))
        for name, module in self.model_runner.model.named_modules():
            method = getattr(module, "quant_method", None)
            scheme = getattr(method, "quant_method", method)
            kind = type(scheme).__name__
            if kind not in (linear_scheme, moe_scheme):
                continue
            assert scheme.act_quant_mode == expected_mode and scheme.dst_type_max == DST_TYPE_MAX
            match = re.search(r"layers\.(\d+)\.", name)
            assert match, name
            i = int(match[1])
            if kind == moe_scheme:
                if "w13_weight" not in module._parameters:
                    continue
                experts.remove(i)
                for weight, scale in (
                    (module.w13_weight, module.w13_weight_scale_fp32),
                    (module.w2_weight, module.w2_weight_scale),
                ):
                    assert weight.dtype == torch.uint8 and weight.ndim == 3 and weight.is_contiguous(), name
                    assert scale.shape == (weight.shape[0], weight.shape[2]) and scale.dtype == torch.float32, name
                    assert torch.isfinite(scale).all() and (scale > 0).all(), name
                continue
            leaf = name.split(".")[-1]
            expected.remove((i, leaf))
            if leaf in ("gate_up_proj", "down_proj"):
                assert ("shared_experts" in name) == (i >= 3), name
            weight, scale = module.weight, module.weight_scale
            assert weight.dtype == torch.uint8 and weight.ndim == 2, name
            assert scale.dtype == torch.float32 and scale.shape == (weight.shape[1],), name
            assert torch.isfinite(scale).all() and (scale > 0).all(), name
            assert (int(weight[0, 0].item()) & 0x7F) in range(HIF8_CODE_LO, HIF8_CODE_HI), name
        assert not expected and not experts, (expected, experts)
        for param in self.model_runner.speculator.model.parameters():
            assert param.dtype != torch.uint8
        return True


@pytest.mark.parametrize(
    "quant_type,act_quant_mode", [("W8A8_HIF8_CAST", "cast"), ("W8A8_HIF8_DYNAMIC", "dynamic_pertensor")]
)
def test_glm53flash_hif8_linear_tp4(tmp_path, monkeypatch, quant_type, act_quant_mode):
    for name, value in {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
    }.items():
        monkeypatch.setenv(name, value)
    model = tmp_path / "model"
    config = _write_hif8_linear_model(model, quant_type)
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]
    settings = dict(
        load_format=LOADER,
        worker_extension_cls=f"{__name__}.FlashHif8LinearWorker",
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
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
        enable_prefix_caching=False,
        gpu_memory_utilization=0.8,
        seed=1024,
        enforce_eager=False,
        # The dummy weights carry no acceptance signal; this exercises the HiF8
        # linear path under speculative decoding, not draft acceptance.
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
        assert runner.model.collective_rpc("check_hif8_linear_paths", args=(act_quant_mode,)) == [True] * TP_SIZE
        params = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True, detokenize=False)
        # 127/128/129 straddle the input and chunk boundaries.
        for lengths in ((128,), (127, 128, 129)):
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
