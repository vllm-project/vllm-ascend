import asyncio
import copy
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import openai
import psutil
import pytest
import requests
import vllm
from vllm.utils.network_utils import get_ip

from tests.e2e.common.glm53flash_comm_res import prepare_comm_resources
from tests.e2e.common.multi_node.utils import get_net_interface
from tests.e2e.common.prefix_cache_performance import run_apc_performance_round, validate_apc_performance_pair
from tests.e2e.common.prefix_cache_probe import (
    APCProbeClient,
    assert_same_output,
    cache_geometry,
    local_probe_workload,
    run_local_probe,
    set_prefix_caching,
)
from tests.e2e.common.single_node.kv_pool_runtime import (
    create_single_node_kv_pool_manager,
)
from tests.e2e.common.single_node.nightly_rounds import expand_test_rounds, preserve_round, round_id
from tests.e2e.common.single_node.single_node_config import (
    SingleNodeConfig,
    SingleNodeConfigLoader,
)
from tests.e2e.common.spec_decode import (
    extract_flag_value,
    get_speculative_config,
    get_speculative_num_tokens,
    make_chat_warmup_fn,
    parse_json_flag,
    select_acceptance_case,
)
from tests.e2e.conftest import (
    DisaggEpdProxy,
    DisaggPDProxy,
    RemoteEPDServer,
    RemoteOpenAIServer,
    RemotePDServer,
    _get_pd_server_required_devices,
)
from tests.e2e.nightly.scripts.result_postprocess import postprocess_benchmark_results
from tools.aisbench import run_aisbench_cases
from tools.profiling.capture import (
    ProfileSpec,
    ServeInstance,
    ServeManifest,
    configure_profiler_command,
    profile_root,
)
from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from tools.spec_decode_metrics import Baseline

logger = logging.getLogger(__name__)

configs = SingleNodeConfigLoader.from_yaml_cases()
TEST_ROUNDS = tuple(expand_test_rounds(configs))


def _get_epd_server_port(server_cmd: list[str]) -> int:
    """Return the HTTP port of one EPD server command for profiling endpoints."""
    if "--port" not in server_cmd:
        raise ValueError(f"EPD server command has no --port: {server_cmd}")
    return int(server_cmd[server_cmd.index("--port") + 1])


async def run_completion_test(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> None:
    client = server.get_async_client()
    batch = await client.completions.create(
        model=config.model,
        prompt=config.prompts,
        **config.api_keyword_args,
    )
    choices: list[openai.types.CompletionChoice] = batch.choices
    assert choices[0].text, "empty response"
    print(choices)


async def run_image_test(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> None:
    from tools.send_mm_request import send_image_request

    send_image_request(config, server)


async def run_chat_completion_test(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> None:
    from tools.send_request import resolve_prompt, send_v1_chat_completions

    prompts = config.prompts if config.prompts else ["Hello!"]
    expected = config.expected_response or {}

    max_model_len_str = extract_flag_value(_primary_server_cmd(config), "--max-model-len")
    max_model_len = int(max_model_len_str) if max_model_len_str else None

    if isinstance(config.api_keyword_args, list):
        api_args_list = config.api_keyword_args
        if len(api_args_list) != len(prompts):
            raise ValueError(f"""
            api_keyword_args list length ({len(api_args_list)})must match prompts length ({len(prompts)})""")
    else:
        api_args_list = [config.api_keyword_args] * len(prompts)

    if isinstance(expected.get("per_prompt"), list):
        expected_list = expected["per_prompt"]
    else:
        expected_list = [expected] * len(prompts)

    for prompt_raw, api_args, exp in zip(prompts, api_args_list, expected_list):
        prompt, actual_prompt_tokens = resolve_prompt(server, prompt_raw, use_chat=True)
        if actual_prompt_tokens is not None:
            exp = dict(exp) if exp else {}
            exp.setdefault("prompt_tokens", actual_prompt_tokens)
        send_v1_chat_completions(
            prompt,
            model=config.model,
            server=server,
            request_args=api_args,
            expected=exp,
            max_model_len=max_model_len,
        )


async def run_messages_test(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> None:
    url = f"http://{server.host}:{server.port}"
    prompts = config.prompts if config.prompts else ["Hello!"]

    if isinstance(config.api_keyword_args, list):
        api_args_list = config.api_keyword_args
        if len(api_args_list) != len(prompts):
            raise ValueError(f"""
            api_keyword_args list length ({len(api_args_list)})must match prompts length ({len(prompts)})""")
    else:
        api_args_list = [config.api_keyword_args] * len(prompts)

    for prompt, api_args in zip(prompts, api_args_list):
        max_tokens = api_args.get("max_tokens", 100) if isinstance(api_args, dict) else 100
        tools = api_args.get("tools") if isinstance(api_args, dict) else None
        stream = api_args.get("stream", False) if isinstance(api_args, dict) else False

        request_body = {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if tools:
            request_body["tools"] = tools
        if stream:
            request_body["stream"] = True

        if stream:
            with requests.post(
                f"{url}/v1/messages",
                headers={"Content-Type": "application/json"},
                json=request_body,
                stream=True,
            ) as response:
                assert response.status_code == 200, f"Streaming request failed for prompt '{prompt}': {response.text}"
                events = [line.decode("utf-8") for line in response.iter_lines() if line]
                assert len(events) > 0, f"No SSE events received for prompt '{prompt}'"
                assert any("message_start" in e for e in events), f"Missing 'message_start' event for prompt '{prompt}'"
                assert any("content_block_delta" in e for e in events), f"""Missing 'content_block_delta'
                event for prompt '{prompt}'"""
                assert any("message_stop" in e for e in events), f"Missing 'message_stop' event for prompt '{prompt}'"
                print(f"Messages API streaming test passed for prompt '{prompt}' (events={len(events)})")
        else:
            with requests.post(
                f"{url}/v1/messages",
                headers={"Content-Type": "application/json"},
                json=request_body,
            ) as response:
                assert response.status_code == 200, f"Request failed for prompt '{prompt}': {response.text}"
                data = response.json()
                assert data["type"] == "message", f"Expected type 'message', got {data.get('type')}"
                assert data["role"] == "assistant", f"Expected role 'assistant', got {data.get('role')}"
                assert "content" in data, "Response missing 'content' field"
                assert isinstance(data["content"], list), "Expected content to be a list"
                assert len(data["content"]) > 0, f"Expected non-empty content for prompt '{prompt}'"

            if tools:
                valid_blocks = [block for block in data["content"] if block.get("type") in ["text", "tool_use"]]
                assert len(valid_blocks) > 0, f"No text or tool_use content found for prompt '{prompt}'"
            else:
                text_content = [block for block in data["content"] if block.get("type") == "text"]
                assert len(text_content) > 0, f"No text content found for prompt '{prompt}'"
                actual_text = text_content[0].get("text", "")
                assert actual_text and actual_text.strip(), f"Empty text response for prompt '{prompt}'"

            print(f"Messages API test passed for prompt '{prompt}': {data}")


def run_benchmark_comparisons(config: SingleNodeConfig, results: Any) -> None:
    """General assertion engine for aisbench outcomes mapped directly from YAML."""

    comparisons = config.extra_config.get("benchmark_comparisons_args", [])

    if not comparisons:
        return

    # Valid task keys defined in benchmarks mapping
    valid_keys = [k for k, v in config.benchmarks.items() if v]

    metrics_cache = {}

    for comp in comparisons:
        metric = comp.get("metric", "TTFT")
        baseline_key = comp.get("baseline")
        target_key = comp.get("target")
        ratio = comp.get("ratio", 1.0)
        op = comp.get("operator", "<")

        if not baseline_key or not target_key:
            logger.warning("Invalid comparison config: missing baseline or target. %s", comp)
            continue

        if metric not in metrics_cache:
            if metric == "TTFT":
                from tools.aisbench import get_TTFT

                # map TTFT outputs directly to their corresponding benchmark test case names
                metrics_cache[metric] = dict(zip(valid_keys, get_TTFT(results)))
            else:
                logger.warning("Unsupported metric for comparison: %s", metric)
                continue

        metric_dict = metrics_cache[metric]
        baseline_val = metric_dict.get(baseline_key)
        target_val = metric_dict.get(target_key)

        if baseline_val is None or target_val is None:
            logger.warning("Missing data to compare %s and %s in metrics: %s", baseline_key, target_key, metric_dict)
            continue

        expected_threshold = baseline_val * ratio

        eval_str = f"metric {metric}: {target_key}({target_val}) {op} {baseline_key}({baseline_val}) * {ratio}"

        if op == "<":
            assert target_val < expected_threshold, f"Assertion Failed: {eval_str} [threshold: {expected_threshold}]"
        elif op == ">":
            assert target_val > expected_threshold, f"Assertion Failed: {eval_str} [threshold: {expected_threshold}]"
        elif op == "<=":
            assert target_val <= expected_threshold, f"Assertion Failed: {eval_str} [threshold: {expected_threshold}]"
        elif op == ">=":
            assert target_val >= expected_threshold, f"Assertion Failed: {eval_str} [threshold: {expected_threshold}]"
        else:
            logger.warning("Unsupported comparison operator: %s", op)
            continue

        print(f"✅ Comparison passed: {eval_str} [threshold: {expected_threshold}]")


async def run_check_rank0_process_count(
    config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy"
) -> None:
    proc = await asyncio.create_subprocess_exec(
        "npu-smi",
        "info",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    if proc.returncode == 0:
        logger.info("npu-smi info:\n%s", stdout_bytes.decode(errors="ignore"))
    else:
        logger.warning("npu-smi info failed: %s", stderr_bytes.decode(errors="ignore"))

    vllm_serve_procs = [
        p
        for p in psutil.process_iter(attrs=["pid", "cmdline"], ad_value=None)
        if p.info["cmdline"]
        and any("vllm" in arg for arg in p.info["cmdline"])
        and any("serve" in arg for arg in p.info["cmdline"])
    ]
    count = len(vllm_serve_procs)
    assert count == 1, (
        f"rank0 process count check failed: expected exactly 1 vllm serve process on rank0, found {count}"
    )


async def run_spec_decode_acceptance_test(
    config: SingleNodeConfig,
    server: "RemoteOpenAIServer | DisaggEpdProxy",
    spec_baseline: "Baseline | None" = None,
) -> None:
    from tools.spec_decode_metrics import Baseline, measure_acceptance_rate, validate_acceptance_rates

    num_speculative_tokens = _speculative_num_tokens(config)

    acceptance_cfg = config.extra_config.get("acceptance_rate", {})
    baseline_val = acceptance_cfg.get("baseline")
    tolerance = acceptance_cfg.get("tolerance", 0.05)

    if baseline_val is None:
        logger.warning("acceptance_rate.baseline not set in config, skipping validation")
        return

    if spec_baseline is None:
        spec_baseline = Baseline(0, [])

    _, all_rates = measure_acceptance_rate(_spec_metrics_servers(config, server), num_speculative_tokens, spec_baseline)
    validate_acceptance_rates(all_rates, baseline_val, float(tolerance))


async def run_prefix_cache_test(config: SingleNodeConfig, server: RemoteOpenAIServer) -> None:
    from tests.e2e.common.prefix_cache import run_single_node_prefix_cache_test

    run_single_node_prefix_cache_test(config, server)


TEST_HANDLERS: dict[str, Callable[..., Awaitable[None]]] = {
    "completion": run_completion_test,
    "image": run_image_test,
    "chat_completion": run_chat_completion_test,
    "messages": run_messages_test,
    "check_rank0_process_count": run_check_rank0_process_count,
    "spec_decode_acceptance": run_spec_decode_acceptance_test,
    "prefix_cache": run_prefix_cache_test,
}


async def _dispatch_tests(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> None:
    """Dispatches requested tests defined in yaml."""
    for test_name in config.test_content:
        if test_name in ("benchmark_comparisons", "spec_decode_acceptance"):
            continue

        handler = TEST_HANDLERS.get(test_name)
        if handler:
            await handler(config, server)
        else:
            logger.warning("No handler registered for test content type: %s", test_name)


def _make_warmup_fn(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> Callable[[], None]:
    """Build a warmup request that initializes spec-decode counters before sampling."""
    return make_chat_warmup_fn(server.url_for("v1", "chat", "completions"), config.model)


def _acceptance_benchmark_key(config: SingleNodeConfig, benchmark_keys: list[str]) -> str | None:
    """Return the accuracy benchmark that owns the acceptance sampling window."""
    acceptance_cfg = config.extra_config.get("acceptance_rate", {}) or {}
    cases = [(key, config.benchmarks[key]) for key in benchmark_keys]
    bound_index = select_acceptance_case(cases, acceptance_cfg.get("benchmark"))
    return benchmark_keys[bound_index] if bound_index is not None else None


def _run_benchmarks_with_acceptance_window(
    config: SingleNodeConfig,
    server: "RemoteOpenAIServer | DisaggEpdProxy",
    port: int,
    benchmark_keys: list[str],
    bound_key: str,
) -> None:
    """Sample draft counters around one accuracy benchmark and validate every position."""
    from tools.spec_decode_metrics import capture_baseline, measure_acceptance_rate, validate_acceptance_rates

    acceptance_cfg = config.extra_config.get("acceptance_rate", {}) or {}
    baseline_val = acceptance_cfg.get("baseline")
    tolerance = float(acceptance_cfg.get("tolerance", 0.05))
    if baseline_val is None:
        logger.warning("acceptance_rate.baseline not set in config, skipping validation")
        _run_benchmarks(config, port)
        return

    num_speculative_tokens = _speculative_num_tokens(config)
    metrics_servers = _spec_metrics_servers(config, server)

    bound_index = benchmark_keys.index(bound_key)
    before_keys = benchmark_keys[:bound_index]
    after_keys = benchmark_keys[bound_index + 1 :]

    results_by_key: dict[str, Any] = {}
    errors: list[Exception] = []

    def run_group(keys: list[str]) -> None:
        if not keys:
            return
        try:
            results = _run_aisbench_group(config, port, keys)
        except Exception as e:
            errors.append(e)
            logger.error("Benchmark group %s failed: %s", keys, e)
            results = ["" for _ in keys]
        for key, result in zip(keys, results):
            results_by_key[key] = result

    run_group(before_keys)

    spec_baseline = None
    try:
        spec_baseline = capture_baseline(metrics_servers, num_speculative_tokens, _make_warmup_fn(config, server))
    except Exception as e:
        errors.append(e)
        logger.error("Failed to capture spec decode baseline: %s", e)

    # The accuracy workload always runs so accuracy evidence is never dropped by a counter failure.
    run_group([bound_key])

    if spec_baseline is not None:
        try:
            _, all_rates = measure_acceptance_rate(metrics_servers, num_speculative_tokens, spec_baseline)
            validate_acceptance_rates(all_rates, baseline_val, tolerance)
        except Exception as e:
            errors.append(e)
            logger.error("Spec decode acceptance rate validation failed: %s", e)

    # Remaining benchmarks still run after an acceptance failure so nightly evidence is preserved.
    run_group(after_keys)

    _finalize_benchmarks(config, benchmark_keys, [results_by_key.get(key, "") for key in benchmark_keys])

    if errors:
        raise errors[0]


async def _run_benchmarks_and_spec_decode(
    config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy", port: int
) -> None:
    """Run benchmarks, binding acceptance sampling to the configured accuracy workload."""
    benchmark_keys = [key for key, value in config.benchmarks.items() if value]
    acceptance_enabled = "spec_decode_acceptance" in config.test_content
    bound_key = _acceptance_benchmark_key(config, benchmark_keys) if acceptance_enabled and benchmark_keys else None

    if acceptance_enabled and bound_key:
        _run_benchmarks_with_acceptance_window(config, server, port, benchmark_keys, bound_key)
        return

    spec_baseline = None
    if acceptance_enabled:
        from tools.spec_decode_metrics import capture_baseline

        num_spec_tokens = _speculative_num_tokens(config)
        spec_baseline = capture_baseline(
            _spec_metrics_servers(config, server), num_spec_tokens, _make_warmup_fn(config, server)
        )

    _run_benchmarks(config, port)

    if acceptance_enabled:
        await run_spec_decode_acceptance_test(config, server, spec_baseline)


def _primary_server_cmd(config: SingleNodeConfig) -> list[str]:
    """Return a representative serve cmd for feature/dtype extraction.

    PD/EPD service modes keep per-instance commands; fall back to the first
    instance so shared flags (--max-model-len, --quantization, ...) can still
    be introspected.
    """
    if config.server_cmd:
        return config.server_cmd
    if config.pd_server_cmds:
        return config.pd_server_cmds[0]
    if config.epd_server_cmds:
        return config.epd_server_cmds[0]
    return []


def _has_valid_comm_res_dir(cmd: list[str]) -> bool:
    extra = parse_json_flag(cmd, "--kv-transfer-config").get("kv_connector_extra_config")
    if not isinstance(extra, dict):
        return False
    comm_path = extra.get("ascend_local_comm_res_path")
    if not isinstance(comm_path, str) or not comm_path:
        return False
    comm_dir = Path(comm_path)
    return comm_dir.is_dir() and any(comm_dir.glob("ub_endpoint_npu_*.json"))


def _inject_comm_res_path(cmd: list[str], comm_res_path: str) -> list[str]:
    updated = list(cmd)
    for index, arg in enumerate(updated):
        raw_json: str | None = None
        value_index: int | None = None
        if arg in ("--kv-transfer-config", "--kv_transfer_config") and index + 1 < len(updated):
            raw_json = updated[index + 1]
            value_index = index + 1
        elif arg.startswith(("--kv-transfer-config=", "--kv_transfer_config=")):
            raw_json = arg.split("=", 1)[1]
            value_index = index
        if raw_json is None or value_index is None:
            continue
        payload = json.loads(raw_json)
        if not isinstance(payload, dict):
            continue
        extra = payload.setdefault("kv_connector_extra_config", {})
        if isinstance(extra, dict):
            extra["ascend_local_comm_res_path"] = comm_res_path
            encoded = json.dumps(payload, separators=(",", ":"))
            if value_index == index:
                updated[index] = f"{arg.split('=', 1)[0]}={encoded}"
            else:
                updated[value_index] = encoded
    return updated


def _prepare_a5_single_node_pd_comm_resources(
    pd_server_cmds: list[list[str]],
    env_dict: dict[str, str],
    pd_server_envs: list[dict[str, str]],
    stack: ExitStack,
) -> list[list[str]]:
    """Pre-discover reciprocal UB CTP endpoints on A5 before RemotePDServer isolates P/D devices."""
    if not is_950() or len(pd_server_cmds) < 2:
        return pd_server_cmds
    uses_mooncake = any(
        str(parse_json_flag(cmd, "--kv-transfer-config").get("kv_connector", "")).startswith("Mooncake")
        for cmd in pd_server_cmds
    )
    if not uses_mooncake or all(_has_valid_comm_res_dir(cmd) for cmd in pd_server_cmds):
        return pd_server_cmds

    total_devices = sum(_get_pd_server_required_devices(cmd) for cmd in pd_server_cmds)
    if total_devices < 2:
        return pd_server_cmds

    merged_env: dict[str, str] = {**os.environ, **env_dict}
    for per_env in pd_server_envs:
        for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG", "ASCEND_LOCAL_COMM_RES"):
            if key in per_env and key not in env_dict:
                merged_env[key] = per_env[key]
    if any(merged_env.get(key) for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG")):
        return pd_server_cmds
    raw_local_res = merged_env.get("ASCEND_LOCAL_COMM_RES", "")
    if raw_local_res:
        try:
            parsed_local_res = json.loads(raw_local_res)
        except json.JSONDecodeError:
            return pd_server_cmds
        if parsed_local_res not in ({}, {"version": "1.3"}):
            return pd_server_cmds

    first_instance_env = pd_server_envs[0] if pd_server_envs else {}
    host_ip = (
        env_dict.get("VLLM_HOST_IP")
        or first_instance_env.get("VLLM_HOST_IP")
        or os.environ.get("VLLM_HOST_IP")
        or env_dict.get("HCCL_IF_IP")
        or first_instance_env.get("HCCL_IF_IP")
        or os.environ.get("HCCL_IF_IP")
        or get_ip()
    )
    env_dict.setdefault("VLLM_HOST_IP", host_ip)
    env_dict.setdefault("HCCL_IF_IP", host_ip)

    discovery_env: dict[str, str] = {
        **first_instance_env,
        **env_dict,
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "VLLM_HOST_IP": host_ip,
        "HCCL_IF_IP": host_ip,
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
    }
    try:
        interface = get_net_interface(host_ip)
    except RuntimeError:
        interface = ""
    if interface:
        for iface_key in ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
            discovery_env.setdefault(iface_key, interface)

    temp_dir = stack.enter_context(
        tempfile.TemporaryDirectory(prefix="single-node-pd-hixl-", dir=os.environ.get("RUNNER_TEMP"))
    )
    comm_resources = prepare_comm_resources(Path(temp_dir) / "discovery", discovery_env, device_count=total_devices)
    return [_inject_comm_res_path(cmd, str(comm_resources)) for cmd in pd_server_cmds]


def _pd_ports_by_role(pd_server_cmds: list[list[str]]) -> tuple[list[int], list[int]]:
    """Split PD instance ports into (prefiller_ports, decoder_ports) by kv_role."""
    prefiller_ports: list[int] = []
    decoder_ports: list[int] = []
    for cmd in pd_server_cmds:
        port = extract_flag_value(cmd, "--port")
        if port is None:
            raise ValueError(f"PD server cmd must specify --port: {cmd}")
        kv_config = parse_json_flag(cmd, "--kv-transfer-config")
        role = kv_config.get("kv_role")
        if role == "kv_producer":
            prefiller_ports.append(int(port))
        elif role == "kv_consumer":
            decoder_ports.append(int(port))
        else:
            raise ValueError(f"PD server cmd must set kv_role to 'kv_producer'/'kv_consumer', got {role!r}")
    if not prefiller_ports:
        raise ValueError("PD service mode requires at least one kv_producer instance")
    if not decoder_ports:
        raise ValueError("PD service mode requires at least one kv_consumer instance")
    return prefiller_ports, decoder_ports


def _decode_server_cmd(config: SingleNodeConfig) -> list[str]:
    """Return the decode-side command, which owns the draft position count."""
    for cmd in config.pd_server_cmds:
        if parse_json_flag(cmd, "--kv-transfer-config").get("kv_role") == "kv_consumer":
            return cmd
    return _primary_server_cmd(config)


def _speculative_num_tokens(config: SingleNodeConfig) -> int:
    """Return the draft position count derived from the decode-side configuration."""
    return get_speculative_num_tokens(_decode_server_cmd(config))


def _spec_metrics_servers(config: SingleNodeConfig, server: "RemoteOpenAIServer | DisaggEpdProxy") -> list:
    """Return the metrics endpoints that report draft counters for routed requests."""
    from tools.spec_decode_metrics import MetricsEndpoint

    if config.service_mode == "pd":
        _, decoder_ports = _pd_ports_by_role(config.pd_server_cmds)
        return [MetricsEndpoint(server.host, port) for port in decoder_ports]
    return [server]


def _extract_hardware(runner: str) -> str:
    """Derive hardware label (e.g. 'A2', 'A3') from runner name."""
    runner_lower = runner.lower()
    for label in ("a3", "a2"):
        if label in runner_lower:
            return label.upper()
    return runner


_PORT_ENV_KEYS = {"SERVER_PORT", "ENCODE_PORT", "PD_PORT", "PROXY_PORT", "PREFILL_PORT", "DECODE_PORT"}

_FEATURE_ENVS: dict[str, str] = {
    "VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE": "topk_optimize",
}

_FEATURE_CONFIGS: dict[str, str] = {
    "enable_fused_mc2": "fused_mc2",
    "enable_mlapo": "mlapo",
}

_PERF_METRIC_RENAME: dict[str, str] = {
    "Benchmark Duration": "Benchmark_Duration(BD)",
    "Prefill Token Throughput": "Prefill_Token_Throughput(PTT)",
    "Input Token Throughput": "Input_Token_Throughput(ITT)",
    "Output Token Throughput": "Output_Token_Throughput(OTT)",
    "Total Token Throughput": "Total_Token_Throughput(TTT)",
}


def _extract_dtype(config: SingleNodeConfig) -> str:
    """Determine weight dtype: w8a8 if model name contains 'w8a8' and --quantization ascend is set, else bf16."""
    server_cmd: list[str] = _primary_server_cmd(config)
    has_w8a8 = "w8a8" in config.model.lower()
    has_quant_ascend = extract_flag_value(server_cmd, "--quantization") == "ascend"
    return "w8a8" if (has_w8a8 and has_quant_ascend) else "bf16"


def _extract_features(server_cmd: list[str] | str, envs: dict[str, Any]) -> list[str]:
    """Extract enabled feature names from server_cmd and environment variables."""
    if isinstance(server_cmd, str):
        try:
            cmd_list = shlex.split(server_cmd)
        except ValueError:
            cmd_list = server_cmd.split()
    else:
        cmd_list = list(server_cmd)

    features: list[str] = []

    # Features from --additional-config JSON
    additional = parse_json_flag(cmd_list, "--additional-config") or parse_json_flag(cmd_list, "--additional_config")
    for config_key, feature_name in _FEATURE_CONFIGS.items():
        if additional.get(config_key):
            features.append(feature_name)
    if additional.get("weight_nz_mode", 0) != 0:
        features.append("weight_nz_layout")
    tc = additional.get("torchair_graph_config") or {}
    if isinstance(tc, dict) and tc.get("enabled"):
        features.append("torchair_graph")
    asc = additional.get("ascend_scheduler_config") or {}
    if isinstance(asc, dict) and asc.get("enabled"):
        features.append("ascend_scheduler")

    # Features from --compilation-config JSON
    compilation = parse_json_flag(cmd_list, "--compilation-config")
    if compilation.get("cudagraph_mode"):
        features.append("aclgraph")

    # Features from --speculative-config JSON
    speculative = get_speculative_config(cmd_list)
    if speculative:
        features.append(speculative.get("method", "speculative"))

    # Features from direct flags
    if "--enable-expert-parallel" in cmd_list:
        features.append("expert_parallel")

    # Features from environment variables
    for env_key, feature_name in _FEATURE_ENVS.items():
        val = str(envs.get(env_key, "0"))
        if val not in ("0", "", "false", "False"):
            features.append(feature_name)

    return features


def _build_serve_cmd(config: SingleNodeConfig) -> dict[str, str]:
    """Record one launch command per process in the benchmark report."""
    if config.service_mode == "epd":
        commands = {f"epd_{i}": shlex.join(["vllm", "serve", *cmd]) for i, cmd in enumerate(config.epd_server_cmds)}
        commands["proxy"] = shlex.join([sys.executable, str(DisaggEpdProxy.script), *config.epd_proxy_args])
        return commands
    if config.service_mode == "pd":
        return {f"pd_{i}": f"vllm serve {' '.join(cmd)}".strip() for i, cmd in enumerate(config.pd_server_cmds)}
    args = " ".join(config.server_cmd)
    return {"mix": f"vllm serve {config.model} {args}".strip()}


def _filter_environment(envs: dict[str, Any]) -> dict[str, Any]:
    """Return env vars with internal port keys removed."""
    return {k: v for k, v in envs.items() if k not in _PORT_ENV_KEYS}


def _task_passed(case_config: dict[str, Any], result: Any) -> bool:
    """Return True if a single benchmark result meets its baseline/threshold."""
    if result == "":
        return False
    case_type = case_config.get("case_type")
    baseline = case_config.get("baseline")
    threshold = case_config.get("threshold")
    if baseline is None or threshold is None:
        return True
    if case_type == "accuracy" and isinstance(result, (int, float)):
        return abs(float(result) - float(baseline)) <= float(threshold)
    if case_type == "performance" and isinstance(result, list) and len(result) == 2:
        _, result_json = result
        throughput_str = result_json.get("Output Token Throughput", {}).get("total", "")
        try:
            throughput_val = float(throughput_str.replace("token/s", "").strip())
            return throughput_val >= float(threshold) * float(baseline)
        except (ValueError, AttributeError):
            return False
    if case_type == "spec_decode" and isinstance(result, list):
        if not isinstance(baseline, list) or len(result) != len(baseline):
            return False
        tolerance = float(threshold)
        return all(float(actual) >= float(golden) * (1 - tolerance) for actual, golden in zip(result, baseline))
    return True


def _build_task_entry(case_key: str, case_config: dict[str, Any], result: Any) -> dict[str, Any]:
    """Build a single task dict in the required format."""
    dataset_path = case_config.get("dataset_path", "")
    dataset_conf = case_config.get("dataset_conf", "")
    if dataset_path:
        task_name = dataset_path.split("/", 1)[-1]
    elif dataset_conf:
        task_name = dataset_conf.split("/")[0]
    else:
        task_name = case_key
    case_type = case_config.get("case_type", "unknown")
    metrics: dict[str, float] = {}

    if result == "":
        # benchmark run failed — no metrics available
        pass
    elif case_type == "accuracy" and isinstance(result, (int, float)):
        metrics["accuracy"] = round(float(result), 4)
    elif case_type == "performance" and isinstance(result, list) and len(result) == 2:
        _, result_json = result
        for metric_name, metric_data in result_json.items():
            if not isinstance(metric_data, dict):
                continue
            total_str = metric_data.get("total", "")
            try:
                value = float(total_str.replace("token/s", "").replace("ms", "").replace("s", "").strip())
                metrics[_PERF_METRIC_RENAME.get(metric_name, metric_name)] = round(value, 4)
            except (ValueError, AttributeError):
                pass
    elif case_type == "spec_decode" and isinstance(result, list):
        metrics.update(
            {f"acceptance_rate_pos_{position}": round(float(rate), 4) for position, rate in enumerate(result)}
        )

    test_input_keys = ("num_prompts", "max_out_len", "batch_size", "request_rate")
    test_input = {k: case_config[k] for k in test_input_keys if k in case_config}

    target: dict[str, Any] = {}
    if case_config.get("baseline") is not None:
        target["baseline"] = case_config["baseline"]
    if case_config.get("threshold") is not None:
        target["threshold"] = case_config["threshold"]

    entry: dict[str, Any] = {"name": task_name, "metrics": metrics, "test_input": test_input}
    if target:
        entry["target"] = target
    entry["pass_fail"] = "pass" if _task_passed(case_config, result) else "fail"
    return entry


def _all_passed(case_configs: list[dict[str, Any]], results: list[Any]) -> bool:
    """Return True only when every benchmark result meets its baseline/threshold."""
    return all(_task_passed(cfg, res) for cfg, res in zip(case_configs, results))


def _save_benchmark_results_json(config: SingleNodeConfig, benchmark_keys: list[str], results: list[Any]) -> None:
    """Serialize acc & perf benchmark results to a JSON file under benchmark_results/."""
    runner = os.environ.get("VLLM_CI_RUNNER", "")
    case_configs = [config.benchmarks[k] for k in benchmark_keys]

    tasks = [
        _build_task_entry(key, case_cfg, result) for key, case_cfg, result in zip(benchmark_keys, case_configs, results)
    ]

    passed = _all_passed(case_configs, results)

    output: dict[str, Any] = {
        "model_name": config.model,
        "hardware": _extract_hardware(runner),
        "dtype": _extract_dtype(config),
        "feature": _extract_features(_primary_server_cmd(config), config.envs),
        "vllm_version": vllm.__version__,
        "vllm_ascend_version": os.environ.get("VLLM_ASCEND_VERSION", ""),
        "tasks": tasks,
        "serve_cmd": _build_serve_cmd(config),
        "environment": _filter_environment(config.envs),
        "pass_fail": "pass" if passed else "fail",
    }

    os.makedirs("benchmark_results", exist_ok=True)
    job_name = os.environ.get("BENCHMARK_JOB_NAME") or config.name
    safe_name = job_name.replace("/", "_").replace(" ", "_")
    output_path = os.path.join("benchmark_results", f"{safe_name}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Benchmark results saved to %s", output_path)
    print(f"Benchmark results saved to {output_path}")

    postprocess_benchmark_results(
        list(zip(benchmark_keys, case_configs, results)),
        job_name=job_name,
    )


def _run_aisbench_group(config: SingleNodeConfig, port: int, benchmark_keys: list[str]) -> list[Any]:
    """Run a subset of configured AISBench cases and return their results."""
    aisbench_cases = [
        {**config.benchmarks[k], "benchmark_name": k, "benchmark_artifact_name": f"{config.name}__{k}"}
        for k in benchmark_keys
    ]
    if not aisbench_cases:
        return []
    return run_aisbench_cases(
        model=config.model,
        port=port,
        aisbench_cases=aisbench_cases,
    )


def _finalize_benchmarks(config: SingleNodeConfig, benchmark_keys: list[str], results: list[Any]) -> None:
    """Persist benchmark results and run benchmark-dependent comparisons."""
    _save_benchmark_results_json(config, benchmark_keys, results)

    if "benchmark_comparisons" not in config.test_content:
        return
    failed_keys = [key for key, result in zip(benchmark_keys, results) if result == ""]
    if failed_keys:
        logger.warning("Skipping benchmark comparisons; missing results for: %s", failed_keys)
        return
    run_benchmark_comparisons(config, results)


def _run_benchmarks(config: SingleNodeConfig, port: int) -> None:
    """Run Aisbench benchmarks and process benchmark-dependent custom assertions."""
    benchmark_keys = [k for k, v in config.benchmarks.items() if v]
    if not benchmark_keys:
        return

    result = _run_aisbench_group(config, port, benchmark_keys)
    _finalize_benchmarks(config, benchmark_keys, result)


@pytest.mark.asyncio
@pytest.mark.parametrize("config,round_number,round_count", TEST_ROUNDS, ids=[round_id(item) for item in TEST_ROUNDS])
async def test_single_node(config: SingleNodeConfig, round_number: int, round_count: int) -> None:
    with preserve_round(config, round_number, round_count, Path.cwd()):
        await _run_single_node(config)


def _openai_server(config: SingleNodeConfig, server_cmd: list[str], extra_envs: dict[str, str]) -> RemoteOpenAIServer:
    return RemoteOpenAIServer(
        model=config.model,
        vllm_serve_args=server_cmd,
        server_port=config.server_port,
        env_dict={**config.envs, **extra_envs},
        auto_port=False,
    )


async def _run_apc_pair(config: SingleNodeConfig) -> None:
    assert "--enable-chunked-prefill" in config.server_cmd and "--no-enable-chunked-prefill" not in config.server_cmd, (
        "The paired APC case requires chunked prefill on both arms"
    )
    max_model_len = extract_flag_value(config.server_cmd, "--max-model-len")
    chunk_limit = extract_flag_value(config.server_cmd, "--max-num-batched-tokens")
    assert max_model_len and chunk_limit, "The paired APC case needs explicit model and prefill token limits"

    output_dir = Path("outputs") / "prefix_cache" / config.name
    performance_options = config.extra_config.get("apc_performance_args")
    performance_results = {}
    function_results = {}
    workload = None

    # Resolve actual block geometry on the ON arm. Run these exact token IDs
    # against the subsequently launched APC OFF reference.
    for enabled in (True, False):
        server_cmd = set_prefix_caching(config.server_cmd, enabled)
        with _openai_server(config, server_cmd, {}) as server:
            with requests.Session() as session:
                geometry = cache_geometry(server, session)
                assert geometry.enabled == enabled, f"Expected APC enabled={enabled}, found {geometry}"
                logger.info("Paired APC arm effective cache geometry: %s", geometry)
                if enabled:
                    client = APCProbeClient(server, config.model, session)
                    workload = local_probe_workload(
                        client, geometry, max_model_len=int(max_model_len), chunk_limit=int(chunk_limit)
                    )

            if performance_options is not None:
                arm_options = {**performance_options, "apc_enabled": enabled}
                if enabled:
                    prefix_tokens = performance_options["prefix_tokens"]
                    expected_warm_cache_min = prefix_tokens // geometry.hit_unit * geometry.hit_unit
                    assert expected_warm_cache_min > 0, (
                        f"APC performance prefix {prefix_tokens} cannot cover one hit unit: {geometry}"
                    )
                    arm_options["expected_warm_cache_min"] = expected_warm_cache_min
                performance_results[enabled] = await run_apc_performance_round(
                    arm_options,
                    model=config.model,
                    server_url=server.url_root,
                    tokenize_url=server.url_root,
                    local_metrics_urls=[server.url_root],
                    output_dir=output_dir,
                )
            assert workload is not None
            function_results[enabled] = run_local_probe(
                server, config.model, workload, enabled=enabled, output_dir=output_dir
            )

    for name, candidate in function_results[True].items():
        try:
            assert_same_output(candidate, function_results[False][name])
        except AssertionError as exc:
            raise AssertionError(f"{name}: {exc}") from exc
    if performance_options is not None:
        validate_apc_performance_pair(
            performance_results[False], performance_results[True], performance_options, output_dir=output_dir
        )


async def _run_single_node(config: SingleNodeConfig) -> None:
    # TODO: remove this part after the transformers version upgraded
    if config.special_dependencies:
        for k, v in config.special_dependencies.items():
            command = [
                sys.executable,
                "-m",
                "pip",
                "install",
                f"{k}=={v}",
            ]
            subprocess.call(command)
    if "prefix_cache_pair" in config.test_content:
        await _run_apc_pair(config)
        return

    kv_pool_manager = create_single_node_kv_pool_manager(config.kv_pool, config.name)
    if config.service_mode == "epd":
        # Keep the command template intact across profiling and repeat runs.
        config = copy.copy(config)
        spec = ProfileSpec.from_env()
        if spec.enabled:
            # The proxy has no model worker and no profiling endpoint.
            root = profile_root()
            instances = tuple(
                ServeInstance.from_endpoint(
                    f"serve-{index}",
                    f"http://127.0.0.1:{_get_epd_server_port(server_cmd)}",
                    root=root,
                )
                for index, server_cmd in enumerate(config.epd_server_cmds)
            )
            ServeManifest(instances).write(root / "serve_manifest.json")
            config.epd_server_cmds = [
                configure_profiler_command(server_cmd, instance, spec)
                for server_cmd, instance in zip(config.epd_server_cmds, instances, strict=True)
            ]
        with (
            kv_pool_manager,
            config.epd_server_commands() as epd_server_cmds,
            RemoteEPDServer(
                vllm_serve_args=epd_server_cmds,
                env_dict={**config.envs, **kv_pool_manager.server_envs},
            ) as servers,
            DisaggEpdProxy(proxy_args=config.epd_proxy_args, env_dict=config.envs) as proxy,
        ):
            config.epd_server_cmds = servers.vllm_serve_args_list
            await _dispatch_tests(config, proxy)
            await _run_benchmarks_and_spec_decode(config, proxy, proxy.port)
        return

    if config.service_mode == "pd":
        if ProfileSpec.from_env().enabled:
            logger.warning("Profiling is not supported for the single-node PD service mode")
            (profile_root() / "serve_manifest.json").unlink(missing_ok=True)
        prefiller_ports, decoder_ports = _pd_ports_by_role(config.pd_server_cmds)
        pd_env_dict = {**config.envs, **kv_pool_manager.server_envs}
        with ExitStack() as pd_stack:
            pd_stack.enter_context(kv_pool_manager)
            pd_cmds = _prepare_a5_single_node_pd_comm_resources(
                config.pd_server_cmds,
                pd_env_dict,
                config.pd_server_envs,
                pd_stack,
            )
            pd_stack.enter_context(
                RemotePDServer(
                    vllm_serve_args=pd_cmds,
                    env_dict=pd_env_dict,
                    env_dicts=config.pd_server_envs or None,
                    # Cold static-kernel compilation on A5 can exceed the default 2800s.
                    max_wait_seconds=5400 if config.name == "Qwen4-35B-A3B-W4A8C8-A5-PD" else None,
                )
            )
            proxy = pd_stack.enter_context(
                DisaggPDProxy(
                    port=config.proxy_port,
                    prefiller_ports=prefiller_ports,
                    decoder_ports=decoder_ports,
                    env_dict=config.envs,
                )
            )
            await _dispatch_tests(config, proxy)
            await _run_benchmarks_and_spec_decode(config, proxy, proxy.port)
        return

    # Standard OpenAI service mode
    spec = ProfileSpec.from_env()
    if spec.enabled:
        root = profile_root()
        instance = ServeInstance.from_endpoint("serve-0", f"http://127.0.0.1:{config.server_port}", root=root)
        ServeManifest((instance,)).write(root / "serve_manifest.json")
        config.server_cmd = configure_profiler_command(config.server_cmd, instance, spec)
    with (
        kv_pool_manager,
        _openai_server(config, config.server_cmd, kv_pool_manager.server_envs) as server,
    ):
        errors = []
        try:
            await _dispatch_tests(config, server)
        except Exception as e:
            errors.append(e)
            logger.error("dispatch_tests failed: %s", e)
        await _run_benchmarks_and_spec_decode(config, server, config.server_port)
        if errors:
            raise errors[0]
