# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launcher CLI and startup records need no vLLM, Torch, or device initialization."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

from tools import serve_vq2a8 as serve


@pytest.fixture
def server_assets(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"quantization_config": {"quant_method": "vq2a8", "format": "vq2_mixed_gs32_source", "format_version": 3}}
        )
    )
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    return ["--model", str(tmp_path)]


def test_defaults_preserve_disabled_prefix_cache_and_statistics(server_assets):
    command = serve.build_command(serve.parse_args(server_assets))
    assert "--no-async-scheduling" in command
    assert "--async-scheduling" not in command
    assert "--no-enable-prefix-caching" in command
    assert "--enable-prefix-caching" not in command
    assert "--disable-log-stats" in command
    assert "--enable-prompt-tokens-details" not in command
    assert command[command.index("--block-size") + 1] == "128"
    assert "--enable-auto-tool-choice" not in command


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("eager", [False, True])
def test_quantization_checks_are_opt_in_and_reach_worker_config(server_assets, enabled, eager):
    options = (["--enable-quantization-checks"] if enabled else []) + (["--enforce-eager"] if eager else [])
    command = serve.build_command(serve.parse_args(server_assets + options))
    additional = json.loads(command[command.index("--additional-config") + 1])
    assert additional.get("vq2a8", {}).get("enable_quantization_checks", False) is enabled
    assert "--enable-quantization-checks" not in command  # Launcher flag is encoded in JSON for vLLM.


def test_tau_agent_tool_calling_selects_deepseek_parser(server_assets):
    command = serve.build_command(serve.parse_args(server_assets + ["--enable-auto-tool-choice"]))
    assert "--enable-auto-tool-choice" in command
    assert command[command.index("--tool-call-parser") + 1] == "deepseek_v4"


@pytest.mark.parametrize("fraction", [None, "0.8", "1.0"])
def test_automatic_kv_sizing_does_not_emit_a_fixed_budget(server_assets, fraction):
    options = [] if fraction is None else ["--memory-fraction", fraction]
    command = serve.build_command(serve.parse_args(server_assets + options))
    assert "--kv-cache-memory-bytes" not in command
    assert float(command[command.index("--gpu-memory-utilization") + 1]) == (
        0.9 if fraction is None else float(fraction)
    )


@pytest.mark.parametrize("mib,ceiling", [(8192, 8), (16384, 16), (32768, 32)])
def test_explicit_kv_budget_remains_available(server_assets, mib, ceiling):
    command = serve.build_command(
        serve.parse_args(server_assets + ["--kv-cache-mib", str(mib), "--reserve-gib", str(ceiling)])
    )
    assert int(command[command.index("--kv-cache-memory-bytes") + 1]) == mib * 1024**2


@pytest.mark.parametrize("mib", ["0", "-1", "16385"])
def test_invalid_manual_kv_budget_is_rejected(server_assets, mib):
    with pytest.raises(ValueError, match="Positive KV cache allocation"):
        serve.build_command(serve.parse_args(server_assets + ["--kv-cache-mib", mib]))


@pytest.mark.parametrize("fraction", ["0", "-0.1", "1.1", "nan", "inf"])
def test_invalid_memory_fraction_is_rejected(server_assets, fraction):
    with pytest.raises(ValueError, match="memory_fraction must be finite"):
        serve.build_command(serve.parse_args(server_assets + ["--memory-fraction", fraction]))


@pytest.mark.parametrize("parallel_mode,tp_size,dp_size", [("tp-ep", 4, 1), ("dp-ep", 1, 4)])
@pytest.mark.parametrize("block_size", [32, 128])
def test_long_context_prefix_cache_options_reach_runtime(server_assets, parallel_mode, tp_size, dp_size, block_size):
    command = serve.build_command(
        serve.parse_args(
            server_assets
            + [
                "--parallel-mode",
                parallel_mode,
                "--ep-size",
                "4",
                "--max-model-len",
                "263168",
                "--max-num-batched-tokens",
                "2048",
                "--max-num-seqs",
                "16",
                "--enable-prefix-caching",
                "--enable-log-stats",
                "--enable-prompt-tokens-details",
                "--block-size",
                str(block_size),
            ]
        )
    )
    assert "--enable-prefix-caching" in command
    assert "--no-enable-prefix-caching" not in command
    assert "--enable-chunked-prefill" in command
    assert "--disable-log-stats" not in command
    assert "--enable-prompt-tokens-details" in command
    for option, expected in {
        "--block-size": block_size,
        "--max-num-batched-tokens": 2048,
        "--max-num-seqs": 16,
        "--max-model-len": 263168,
        "--tensor-parallel-size": tp_size,
        "--data-parallel-size": dp_size,
    }.items():
        assert command[command.index(option) + 1] == str(expected)
    compilation = json.loads(command[command.index("--compilation-config") + 1])
    assert compilation["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert compilation["cudagraph_capture_sizes"] == [1, 2, 4, 8, 16]
    additional = json.loads(command[command.index("--additional-config") + 1])
    assert "vq2a8" not in additional


def test_launcher_can_explicitly_disable_cache_and_statistics(server_assets):
    command = serve.build_command(
        serve.parse_args(
            server_assets + ["--no-enable-prefix-caching", "--no-enable-log-stats", "--no-enable-prompt-tokens-details"]
        )
    )
    assert "--no-enable-prefix-caching" in command
    assert "--enable-prefix-caching" not in command
    assert "--disable-log-stats" in command
    assert "--enable-prompt-tokens-details" not in command


@pytest.mark.parametrize("block_size", ["0", "16", "64", "256"])
def test_launcher_rejects_unexposed_kv_block_sizes(server_assets, block_size):
    with pytest.raises(SystemExit) as error:
        serve.parse_args(server_assets + ["--block-size", block_size])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "explicit_capacity,dsa_overlap,async_scheduling",
    [(False, False, False), (False, True, False), (True, False, True)],
)
def test_runtime_record_preserves_resolved_serving_capacity(
    server_assets, tmp_path, monkeypatch, explicit_capacity, dsa_overlap, async_scheduling
):
    arguments = server_assets + ["--runtime-record", str(tmp_path / "service-runtime.json")]
    if async_scheduling:
        arguments.append("--async-scheduling")
    if dsa_overlap:
        arguments.append("--dsa-overlap")
    if explicit_capacity:
        arguments += [
            "--parallel-mode",
            "dp-ep",
            "--ep-size",
            "4",
            "--max-model-len",
            "263168",
            "--max-num-seqs",
            "16",
            "--max-num-batched-tokens",
            "2048",
            "--enable-prefix-caching",
            "--enable-log-stats",
            "--enable-prompt-tokens-details",
            "--block-size",
            "32",
            "--kv-cache-mib",
            "16384",
            "--memory-fraction",
            "0.97",
        ]
    args = serve.parse_args(arguments)
    command = serve.build_command(args)
    monkeypatch.setattr(serve.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="rev\n"))
    bridge = {"abi_version": 4}
    record = serve.runtime_record(args, bridge, command)
    assert record["serving_config"] == {
        "enable_quantization_checks": False,
        "async_scheduling": async_scheduling,
        "multistream_dsv4_dsa_overlap": dsa_overlap,
        "max_model_len": 263168 if explicit_capacity else 128,
        "max_num_seqs": 16 if explicit_capacity else 1,
        "max_num_batched_tokens": 2048 if explicit_capacity else 128,
        "enable_chunked_prefill": explicit_capacity,
        "enable_prefix_caching": explicit_capacity,
        "enable_log_stats": explicit_capacity,
        "enable_prompt_tokens_details": explicit_capacity,
        "enable_auto_tool_choice": False,
        "block_size": 32 if explicit_capacity else 128,
        "kv_cache_memory_bytes": 16384 * 1024**2 if explicit_capacity else None,
        "gpu_memory_utilization": 0.97 if explicit_capacity else 0.9,
        "tensor_parallel_size": 1,
        "data_parallel_size": 4 if explicit_capacity else 1,
        "expert_parallel_size": 4 if explicit_capacity else 1,
        "moe_comm_method": "auto",
    }
    assert record["artifacts"] == bridge
    assert record["server_revision"] == "rev"
    assert record["device_execution_verified"] is False
    assert record["status"] == "preflight_passed"
    assert json.loads(args.runtime_record.read_text(encoding="utf-8")) == record


def test_runtime_environment_is_allowlisted_read_only_and_preserves_unset_values(server_assets, monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "AIV")
    monkeypatch.setenv("UNRELATED_API_TOKEN", "must-not-be-recorded")
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    before = dict(os.environ)
    args = serve.parse_args(server_assets)
    record = serve.runtime_record(args, {}, serve.build_command(args))
    environment = record["distributed_environment"]
    assert environment["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    assert environment["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert environment["HCCL_BUFFSIZE"] is None
    assert "UNRELATED_API_TOKEN" not in environment
    assert os.environ == before
    assert record["launcher_python"] == sys.executable


@pytest.mark.parametrize("filename", ["config.json", "model.safetensors.index.json"])
def test_runtime_record_hashes_original_checkpoint_metadata_bytes(server_assets, monkeypatch, filename):
    args = serve.parse_args(server_assets)
    command = serve.build_command(args)
    monkeypatch.setattr(serve.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="rev\n"))
    path = args.model / filename
    original = path.read_bytes()
    first = serve.runtime_record(args, {}, command)
    assert first["model_files_sha256"][filename] == hashlib.sha256(original).hexdigest()

    # Reformatting keeps the parsed configuration identical but must change its
    # artifact identity: the startup record certifies bytes, not normalized JSON.
    reformatted = b"\r\n  " + original + b" \r\n"
    path.write_bytes(reformatted)
    assert json.loads(reformatted) == json.loads(original)
    second = serve.runtime_record(args, {}, command)
    assert second["model_files_sha256"][filename] == hashlib.sha256(reformatted).hexdigest()
    assert second["model_files_sha256"][filename] != first["model_files_sha256"][filename]


def test_preflight_records_emitted_configuration_without_starting_server(server_assets, tmp_path, monkeypatch):
    record_path = tmp_path / "service-runtime.json"
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(serve, "check_native_dependencies", lambda: "stub-extension")
    monkeypatch.setattr(serve, "check_gs32_dependencies", lambda: {"extension": {"path": "_C.so"}})
    assert (
        serve.main(
            server_assets
            + [
                "--check-native-only",
                "--enable-prefix-caching",
                "--enable-log-stats",
                "--enable-prompt-tokens-details",
                "--max-model-len",
                "66560",
                "--runtime-record",
                str(record_path),
            ]
        )
        == 0
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["serving_config"]["max_model_len"] == 66560
    assert record["serving_config"]["max_num_batched_tokens"] == 128
    assert record["serving_config"]["enable_prefix_caching"]
    assert record["serving_config"]["enable_log_stats"]
    assert record["serving_config"]["enable_prompt_tokens_details"]
    assert record["device_execution_verified"] is False
