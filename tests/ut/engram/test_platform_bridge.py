# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Parser bridge for the unified ``--engram-config`` entry point.

These tests build a plain :mod:`argparse` parser with the same option shapes
vLLM uses and call the bridge directly, so they need neither vLLM internals nor
NPU hardware.
"""

import argparse
import json
import sys
import types
from typing import Any

import pytest


def _build_parser() -> argparse.ArgumentParser:
    """Mirror the vLLM option shapes for the two interacting options."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--engram-config", type=json.loads, default=None)
    parser.add_argument("--additional-config", type=json.loads, default={})
    return parser


@pytest.fixture()
def engram_config():
    return pytest.importorskip("vllm_ascend.engram.config")


@pytest.mark.parametrize("backend", ["a3", "a2"])
def test_ascend_keys_move_into_shared_engram(engram_config, monkeypatch, backend):
    monkeypatch.setattr(engram_config, "detected_backend", lambda: backend)
    parser = _build_parser()
    engram_config.install_engram_config_bridge(parser)

    args = parser.parse_args(
        [
            "--engram-config",
            json.dumps({"cpu_offload": True, "endpoints": ["10.0.0.1:29500"]}),
        ]
    )

    shared = args.additional_config["shared_engram"]
    assert shared["backend"] == backend
    assert shared["endpoints"] == ["10.0.0.1:29500"]
    # Upstream EngramConfig forbids unknown keys, so Ascend keys must be stripped.
    assert args.engram_config == {"cpu_offload": True}


def test_single_endpoint_alias_is_normalized(engram_config, monkeypatch):
    monkeypatch.setattr(engram_config, "detected_backend", lambda: "a3")
    parser = _build_parser()
    engram_config.install_engram_config_bridge(parser)

    args = parser.parse_args(
        [
            "--engram-config",
            json.dumps({"cpu_offload": True, "endpoint": "10.0.0.1:29500"}),
        ]
    )

    shared = args.additional_config["shared_engram"]
    assert shared["backend"] == "a3"
    assert shared["endpoints"] == ["10.0.0.1:29500"]
    assert "endpoint" not in shared


def test_upstream_only_config_passes_through(engram_config, monkeypatch):
    monkeypatch.setattr(engram_config, "detected_backend", lambda: "a3")
    parser = _build_parser()
    engram_config.install_engram_config_bridge(parser)

    upstream = {"cpu_offload": True, "dp_shared_memory": True}
    args = parser.parse_args(["--engram-config", json.dumps(upstream)])

    assert args.engram_config == upstream
    assert "shared_engram" not in args.additional_config


def test_legacy_additional_config_keeps_working(engram_config, monkeypatch):
    monkeypatch.setattr(engram_config, "detected_backend", lambda: "a3")
    parser = _build_parser()
    engram_config.install_engram_config_bridge(parser)

    args = parser.parse_args(
        [
            "--engram-config",
            json.dumps({"cpu_offload": True}),
            "--additional-config",
            json.dumps(
                {
                    "other_key": 1,
                    "shared_engram": {"backend": "a3", "endpoints": ["owner:29500"]},
                }
            ),
        ]
    )

    shared = args.additional_config["shared_engram"]
    assert shared["backend"] == "a3"
    assert shared["endpoints"] == ["owner:29500"]
    assert args.additional_config["other_key"] == 1
    assert args.engram_config == {"cpu_offload": True}


def test_install_is_idempotent(engram_config, monkeypatch):
    monkeypatch.setattr(engram_config, "detected_backend", lambda: "a3")
    parser = _build_parser()

    engram_config.install_engram_config_bridge(parser)
    engram_config.install_engram_config_bridge(parser)

    args = parser.parse_args(
        [
            "--engram-config",
            json.dumps({"cpu_offload": True, "endpoints": ["owner:29500"]}),
        ]
    )

    shared = args.additional_config["shared_engram"]
    assert shared["backend"] == "a3"
    # A second wrap must not append the endpoint twice.
    assert shared["endpoints"] == ["owner:29500"]


def test_platform_parser_hook_installs_bridge(monkeypatch):
    """The NPU platform hook must route the parser through the bridge."""

    pytest.importorskip("vllm")
    platform_module = pytest.importorskip("vllm_ascend.platform")

    calls: list[object] = []
    fake_plan: Any = types.ModuleType("vllm_ascend.engram.config")
    fake_plan.install_engram_config_bridge = calls.append
    fake_package = types.ModuleType("vllm_ascend.engram")
    fake_package.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm_ascend.engram", fake_package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.engram.config", fake_plan)

    # Keep the hook test on CPU: replace the eager side-effect imports with
    # inert stand-ins and skip the device-id wrapper.
    monkeypatch.setattr("vllm_ascend.utils.adapt_patch", lambda **kwargs: None)
    monkeypatch.setattr(platform_module, "_install_device_id_narrowing", lambda parser: None)
    monkeypatch.setattr(platform_module, "_config_deprecated_logging", lambda: None)

    fake_core: Any = types.ModuleType("vllm_ascend.core")
    fake_core.kv_cache_dtype_handlers = types.ModuleType("vllm_ascend.core.kv_cache_dtype_handlers")
    monkeypatch.setitem(sys.modules, "vllm_ascend.core", fake_core)

    fake_quantization = types.ModuleType("vllm_ascend.quantization")
    for name in (
        "AscendCompressedTensorsConfig",
        "AscendFp8Config",
        "AscendModelOptMxFp8Config",
        "AscendModelSlimConfig",
    ):
        setattr(fake_quantization, name, object)
    monkeypatch.setitem(sys.modules, "vllm_ascend.quantization", fake_quantization)
    monkeypatch.setattr(
        platform_module,
        "get_current_hardware_profile",
        lambda: types.SimpleNamespace(quantization_backend_family=platform_module.QuantizationBackendFamily.STANDARD),
    )

    parser = _build_parser()
    platform_module.NPUPlatform.pre_register_and_update(parser)

    assert calls == [parser]


def test_bridge_with_flexible_parser_subcommand(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    import vllm_ascend.engram.config as engram_config

    monkeypatch.setattr(engram_config, "detected_backend", lambda: "a3")
    parser = FlexibleArgumentParser()
    subcommands = parser.add_subparsers(dest="command")
    serve = subcommands.add_parser("serve")
    serve.add_argument("--engram-config", type=json.loads)
    serve.add_argument("--additional-config", type=json.loads, default={})
    engram_config.install_engram_config_bridge(serve)

    args = parser.parse_args(
        ["serve", "--engram-config", json.dumps({"cpu_offload": True, "endpoints": ["owner:29500"]})]
    )

    assert args.engram_config == {"cpu_offload": True}
    assert args.additional_config["shared_engram"] == {"endpoints": ["owner:29500"], "backend": "a3"}
