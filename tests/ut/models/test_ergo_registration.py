# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from vllm import ModelRegistry

from vllm_ascend.models import register_model
from vllm_ascend.utils import vllm_version_is


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="Ergo requires the verified vLLM main revision")
def test_ergo_registry_import(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    register_model()
    model_cls, arch = ModelRegistry.resolve_model_cls("ErgoForCausalLM", SimpleNamespace(model_impl="vllm"))
    assert arch == "ErgoForCausalLM"
    assert model_cls.__module__ == "vllm_ascend.models.ergo"
