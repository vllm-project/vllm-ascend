import runpy
from pathlib import Path

import pytest

from tools import aisbench


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, {}),
        ({"thinking": True}, {"chat_template_kwargs": {"thinking": True}}),
        (
            {"thinking": "true", "reasoning_effort": "low"},
            {"chat_template_kwargs": {"thinking": True}, "reasoning_effort": "low"},
        ),
        ({"thinking": False}, {"chat_template_kwargs": {"thinking": False}}),
        ({"thinking": "false"}, {"chat_template_kwargs": {"thinking": False}}),
        (
            {"seed": 0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0},
            {"seed": 0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0},
        ),
    ],
)
def test_request_config_generation_kwargs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options, expected):
    request_conf = tmp_path / "vllm_api_general_chat.py"
    request_conf.write_text(
        "model='test',\n"
        "host_port=8000,\n"
        "host_ip='localhost',\n"
        "max_out_len=1024,\n"
        "batch_size=1,\n"
        "trust_remote_code=True,\n"
        "generation_kwargs=dict(\n"
        "    temperature=0,\n"
        "    ignore_eos=False,\n"
        ")\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(aisbench, "REQUEST_CONF_DIR", str(tmp_path))
    runner = aisbench.AisbenchRunner.__new__(aisbench.AisbenchRunner)
    runner.__dict__.update(
        model="test-model",
        port=8001,
        host_ip="localhost",
        max_out_len=65536,
        batch_size=32,
        trust_remote_code=True,
        request_conf="vllm_api_general_chat",
        top_p=None,
        top_k=None,
        seed=None,
        min_p=None,
        presence_penalty=None,
        repetition_penalty=None,
        thinking=None,
        reasoning_effort=None,
        task_type="accuracy",
        temperature=None,
        no_pred=False,
    )

    runner.__dict__.update(options)
    runner._init_request_conf()

    config = runpy.run_path(str(tmp_path / "vllm_api_general_chat_custom.py"))
    assert config["generation_kwargs"] == {"temperature": 0.6, "ignore_eos": False, **expected}
