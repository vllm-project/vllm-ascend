# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

import vllm_ascend
from vllm_ascend.patch.platform import patch_agent_hint


def _vllm_config(enabled: bool):
    return SimpleNamespace(additional_config={"agent_hint_config": {"enabled": enabled}})


def test_agent_hint_patch_stays_unapplied_when_disabled(monkeypatch):
    apply_patch = MagicMock()
    monkeypatch.setattr(patch_agent_hint, "_apply_patch", apply_patch)

    patch_agent_hint.apply_agent_hint_patch(_vllm_config(False))

    apply_patch.assert_not_called()


def test_agent_hint_patch_is_applied_when_enabled(monkeypatch):
    apply_patch = MagicMock()
    monkeypatch.setattr(patch_agent_hint, "_apply_patch", apply_patch)

    patch_agent_hint.apply_agent_hint_patch(_vllm_config(True))

    apply_patch.assert_called_once_with()


def test_apply_patch_registers_backend_after_installing_patches(monkeypatch):
    calls = []
    monkeypatch.setattr(patch_agent_hint, "_PATCHED", False)
    patch_names = (
        "_install_agent_hint_module",
        "_patch_engine_types",
        "_patch_request",
        "_patch_block_pool",
        "_patch_kv_cache_manager",
        "_patch_scheduler",
        "_patch_output_processor",
        "_patch_async_llm",
        "_patch_engine_core",
        "_patch_input_processor",
        "_patch_online_renderer",
        "_patch_openai_protocol",
        "_patch_openai_chat_serving",
    )
    for name in patch_names:
        monkeypatch.setattr(patch_agent_hint, name, lambda name=name: calls.append(name))
    monkeypatch.setattr(vllm_ascend, "register_agent_hint", lambda: calls.append("register_agent_hint"))

    patch_agent_hint._apply_patch()

    assert calls[0] == "_install_agent_hint_module"
    assert calls[-1] == "register_agent_hint"


def _patched_chat_serving(monkeypatch):
    serving_module = ModuleType("vllm.entrypoints.openai.chat_completion.serving")

    class OpenAIServingChat:
        async def create_chat_completion(self, request, raw_request=None):
            return request.agent_hint

        async def chat_completion_full_generator(self, *args, **kwargs):
            return None

        def create_error_response(self, error):
            return error

    serving_module.OpenAIServingChat = OpenAIServingChat
    monkeypatch.setitem(sys.modules, serving_module.__name__, serving_module)
    patch_agent_hint._patch_openai_chat_serving()
    return OpenAIServingChat()


def test_chat_completion_reads_agent_hint_from_header_and_ignores_body(monkeypatch):
    serving = _patched_chat_serving(monkeypatch)
    request = SimpleNamespace(agent_hint={"session_id": "body-session"})
    raw_request = SimpleNamespace(
        headers={"agent-hint": json.dumps({"session_id": "header-session", "stage": "decode"})}
    )

    result = asyncio.run(serving.create_chat_completion(request, raw_request))

    assert result == {"session_id": "header-session", "stage": "decode"}


def test_chat_completion_clears_body_agent_hint_without_header(monkeypatch):
    serving = _patched_chat_serving(monkeypatch)
    request = SimpleNamespace(agent_hint={"session_id": "body-session"})

    result = asyncio.run(serving.create_chat_completion(request, SimpleNamespace(headers={})))

    assert result is None


@pytest.mark.parametrize("header_name", ["agent-hint", "agent_hint"])
def test_parse_agent_hint_header_supports_hyphen_and_underscore(header_name):
    raw_request = SimpleNamespace(headers={header_name: json.dumps({"session_id": "session-1"})})

    assert patch_agent_hint._parse_agent_hint_header(raw_request) == {"session_id": "session-1"}


def test_parse_agent_hint_header_rejects_invalid_json():
    raw_request = SimpleNamespace(headers={"agent-hint": "not-json"})

    with pytest.raises(ValueError, match="must contain a JSON object"):
        patch_agent_hint._parse_agent_hint_header(raw_request)
