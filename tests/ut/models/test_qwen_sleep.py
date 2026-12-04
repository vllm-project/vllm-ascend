# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module
from types import SimpleNamespace

import pytest

from vllm_ascend import models


@pytest.mark.parametrize(
    ("architecture", "family"),
    [("Qwen2ForCausalLM", "qwen2"), ("Qwen3ForCausalLM", "qwen3"), ("Qwen3MoeForCausalLM", "qwen3_moe")],
)
def test_sleep_offload_declared_by_registered_qwen_adapter(monkeypatch, architecture, family):
    upstream = models.ModelRegistry.models[architecture].load_model_cls()
    registry: dict[str, str] = {}
    monkeypatch.setattr(models.ModelRegistry, "register_model", registry.__setitem__)
    models.register_model()
    module, name = registry[architecture].split(":")
    adapter = getattr(import_module(module), name)
    config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=family))
    assert issubclass(adapter, upstream)
    assert adapter.supports_sleep_graph_offload(config)
    undeclared_adapter = type("OtherAdapter", (adapter,), {})
    assert hasattr(undeclared_adapter, "supports_sleep_graph_offload")
    assert not undeclared_adapter.supports_sleep_graph_offload(config)
    config.hf_text_config.model_type = "unvalidated_checkpoint"
    assert not adapter.supports_sleep_graph_offload(config)
