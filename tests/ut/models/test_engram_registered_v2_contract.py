# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual registered wrapper rather than only its inner model."""

import importlib
import sys
from unittest.mock import Mock, patch

import pytest
import torch
from vllm import ModelRegistry

from vllm_ascend import models
from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
from vllm_ascend.worker.v2 import model_states


@pytest.fixture
def registered_wrapper():
    registry = {}
    with patch.object(
        ModelRegistry,
        "register_model",
        side_effect=lambda name, target: registry.update({name: target}),
    ):
        models.register_model()
    module, name = registry["DeepseekV41ForCausalLM"].split(":")
    cls = getattr(importlib.import_module(module), name)
    wrapper = object.__new__(cls)
    torch.nn.Module.__init__(wrapper)
    wrapper.language_model = Mock(token_lookback_depth=3)
    wrapper.language_model.get_model_state_cls.return_value = EngramModelState
    return wrapper


def test_registered_wrapper_exposes_v2_engram_hooks(registered_wrapper):
    assert registered_wrapper.get_model_state_cls() is EngramModelState
    assert registered_wrapper.token_lookback_depth == 3


def test_registry_to_runner_selects_engram_state(registered_wrapper, monkeypatch):
    config, encoder_cache, device = Mock(), Mock(), torch.device("cpu")
    # Engram must work even when the optional diffusion model is unavailable.
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.diffusion_gemma", None)
    with patch.object(model_states, "get_model_cls", return_value=type(registered_wrapper)):
        assert model_states.get_runner_model_state_cls(config) is model_states.ModelState
    registered_wrapper.language_model.get_model_state_cls.assert_not_called()

    with patch.object(EngramModelState, "__init__", return_value=None) as initialize:
        state = model_states.init_asecnd_model_state(config, registered_wrapper, encoder_cache, device)
    assert isinstance(state, EngramModelState)
    initialize.assert_called_once_with(config, registered_wrapper, encoder_cache, device)
    registered_wrapper.language_model.get_model_state_cls.assert_called_once_with()


def test_wrapper_forwards_history(registered_wrapper):
    ids = torch.arange(4)
    positions = torch.arange(4)
    history = torch.zeros((2, 3), dtype=torch.int32)
    registered_wrapper.forward(ids, positions, lookback_token_ids=history)
    registered_wrapper.language_model.assert_called_once_with(ids, positions, None, None, lookback_token_ids=history)


@pytest.mark.parametrize("enabled", [True, False])
def test_registered_wrapper_forwards_hixl_backend(registered_wrapper, enabled):
    backend = Mock() if enabled else None
    registered_wrapper.language_model.hixl_engram = backend
    assert registered_wrapper.hixl_engram is backend
