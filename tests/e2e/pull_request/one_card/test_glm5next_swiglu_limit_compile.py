# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accuracy regression for ascend_compilation_config.enable_swiglu_limit_compile.

Builds a small synthetic BF16 GLM-5Next model (no checkpoint download) with
swiglu_limit > 0, then checks that enabling the compiled clamped-SwiGLU path
keeps the output distribution consistent with the eager npu_swiglu baseline.
Synthetic weights cannot validate model quality; they only compare the two
execution paths on identical inputs.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

from tests.e2e.pull_request.utils import PROMPTS_SHORT, compare_logprobs

NUM_LAYERS = 4
LOADER = "glm5next_swiglu_limit_dummy"


def _write_model(destination):
    assets = Path(__file__).parent.parent / "four_card" / "glm53flash_assets"
    text_config = json.loads((assets / "config.json").read_text())
    original_layers = text_config["num_hidden_layers"]
    text_config["num_hidden_layers"] = NUM_LAYERS
    text_config["num_nextn_predict_layers"] = 0
    # Truncate every per-layer list (layer_types, mlp_layer_types, indexer_types).
    for key, value in text_config.items():
        if isinstance(value, list) and len(value) == original_layers:
            text_config[key] = value[:NUM_LAYERS]
    wrapper = json.loads((assets / "multimodal.json").read_text())
    config = {**wrapper, "text_config": {key: value for key, value in text_config.items() if key != "architectures"}}
    destination.mkdir()
    (destination / "config.json").write_text(json.dumps(config))
    for name in ("processor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (destination / name).write_bytes((assets / name).read_bytes())


@register_model_loader(LOADER)
class SwigluLimitDummyLoader(DummyModelLoader):
    """Bounded synthetic values for recurrent state and norms; no quantization."""

    def load_weights(self, model, model_config):
        with torch.no_grad():
            for name, value in model.named_parameters():
                seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
                generator = torch.Generator(device=value.device).manual_seed(seed)
                if not value.is_floating_point() or "A_log" in name:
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
                elif "offset" in name or name.endswith("bias"):
                    value.zero_()
                elif "norm" in name and name.endswith("weight"):
                    value.fill_(1.0)
                else:
                    value.uniform_(-0.01, 0.01, generator=generator)


class SwigluLimitWorker:
    """Importing this module inside the worker re-registers LOADER there."""

    model_runner: Any  # Supplied by the worker extension host at runtime.


def test_swiglu_limit_compile_accuracy(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model = tmp_path / "model"
    _write_model(model)
    compare_logprobs(
        runner_kwargs=dict(
            model_name=str(model),
            load_format=LOADER,
            worker_extension_cls=f"{__name__}.SwigluLimitWorker",
            dtype="bfloat16",
            max_model_len=4096,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
            additional_config={"ascend_compilation_config": {"enable_swiglu_limit_compile": True}},
        ),
        prompts=PROMPTS_SHORT,
    )
