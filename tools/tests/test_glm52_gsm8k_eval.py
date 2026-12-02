# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# tools/tests shadows the repository's tests package during pytest collection.
_SCRIPT = Path(__file__).resolve().parents[2] / "tests/e2e/models/glm52_gsm8k_eval.py"
_spec = importlib.util.spec_from_file_location(_SCRIPT.stem, _SCRIPT)
assert _spec is not None and _spec.loader is not None
evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluator)


def _args(**overrides):
    values = {
        "model": "/models/GLM-5.2-w8a8c8",
        "port": 8123,
        "tp": 8,
        "dp": 2,
        "pp": 1,
        "pcp": 1,
        "dcp": 8,
        "max_model_len": 8192,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 8192,
        "kv_cache_bytes": 4 * 1024**3,
        "kv_cache_dtype": "auto",
        "indexer_kv_dtype": "bf16",
        "disable_mlapo": True,
        "num_fewshot": 5,
        "limit": 200,
        "num_concurrent": 8,
        "max_gen_toks": 512,
        "apply_chat_template": False,
        "output": "/results/glm52",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_server_command_records_exact_dcp_configuration():
    command = evaluator.server_command(_args())
    assert command[command.index("--tensor-parallel-size") + 1] == "8"
    assert command[command.index("--data-parallel-size") + 1] == "2"
    assert command[command.index("--decode-context-parallel-size") + 1] == "8"
    assert command[command.index("--kv-cache-dtype") + 1] == "auto"
    assert command[command.index("--attention_config.indexer_kv_dtype") + 1] == "bf16"
    assert json.loads(command[command.index("--additional-config") + 1]) == {
        "enable_fused_mc2": 0,
        "enable_mlapo": False,
    }


def test_eval_command_uses_fixed_gsm8k_protocol():
    command = evaluator.eval_command(_args())
    assert command[command.index("--tasks") + 1] == "gsm8k"
    assert command[command.index("--num_fewshot") + 1] == "5"
    assert command[command.index("--limit") + 1] == "200"
    model_args = command[command.index("--model_args") + 1]
    assert "num_concurrent=8" in model_args
    assert "tokenized_requests=False" in model_args
    assert "max_length=8192" in model_args


def test_metric_summary_reads_nested_lm_eval_result(tmp_path):
    result_dir = tmp_path / "glm52"
    result_dir.mkdir()
    result = {
        "results": {
            "gsm8k": {
                "exact_match,strict-match": 0.96,
                "exact_match_stderr,strict-match": 0.014,
                "exact_match,flexible-extract": 0.97,
                "exact_match_stderr,flexible-extract": 0.013,
            }
        }
    }
    (result_dir / "results_test.json").write_text(json.dumps(result))
    result_path, metrics = evaluator.metric_summary(tmp_path)
    assert result_path.name == "results_test.json"
    assert metrics == {
        "strict_match": 0.96,
        "flexible_extract": 0.97,
        "strict_match_stderr": 0.014,
        "flexible_extract_stderr": 0.013,
    }


def test_metric_summary_requires_result_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluator.metric_summary(tmp_path)


def test_report_write_failure_still_stops_owned_server(monkeypatch):
    process = MagicMock()
    process.pid = 12345
    process.poll.return_value = None
    output = MagicMock()
    output.write_text.side_effect = OSError("disk full")
    killpg = MagicMock()
    monkeypatch.setattr(evaluator.os, "killpg", killpg)

    with pytest.raises(OSError, match="disk full"):
        evaluator.persist_report_and_stop_server(output, {"completed": False}, process)

    output.write_text.assert_called_once()
    killpg.assert_called_once_with(process.pid, evaluator.signal.SIGTERM)
    process.wait.assert_called_once_with(timeout=30)
