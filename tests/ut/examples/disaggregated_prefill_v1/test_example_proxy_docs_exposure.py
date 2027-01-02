# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Regression tests for https://github.com/vllm-project/vllm-ascend/issues/26520.

The example proxies expose internal management endpoints (e.g.
``/instances/add`` or ``/start_profile``). FastAPI's default interactive docs
(``/docs``, ``/redoc``, ``/openapi.json``) publish the full route list, so the
examples must keep them disabled by default and only serve them when the
operator explicitly passes ``--enable-docs``.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[4]
EXAMPLES = REPO_ROOT / "examples"

DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


def _load_example(module_name: str, path: Path) -> ModuleType:
    """Import an example script by path without requiring package __init__ files."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def pd_proxy(monkeypatch):
    """The main P/D load balance proxy, importable without CLI args."""
    monkeypatch.setattr(sys, "argv", ["load_balance_proxy_server_example.py", "--workers", "1"])
    return _load_example(
        "lb_proxy_docs_under_test",
        EXAMPLES / "disaggregated_prefill_v1" / "load_balance_proxy_server_example.py",
    )


def _stub_vllm_deps(monkeypatch):
    """Stub the vllm/vllm_ascend imports of the layerwise examples on CPU."""
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: MagicMock()
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    protocol = ModuleType("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol")
    protocol.BATCH_KV_TRANSFER_PARAMS = "batch_kv_transfer_params"
    for name in (
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.kv_transfer",
        "vllm_ascend.distributed.kv_transfer.kv_p2p",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol", protocol)


def test_pd_proxy_docs_disabled_by_default(pd_proxy):
    app = pd_proxy.create_app()
    with TestClient(app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 404, path
        # Regular routes keep working.
        assert client.get("/healthcheck").status_code == 200


def test_pd_proxy_docs_enabled_by_flag(pd_proxy, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["load_balance_proxy_server_example.py", "--workers", "1", "--enable-docs"],
    )
    pd_proxy.global_args = None  # force re-parsing with the new argv
    app = pd_proxy.create_app()
    with TestClient(app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 200, path
        schema = client.get("/openapi.json").json()
        assert "/instances/add" in schema["paths"]


def test_pd_proxy_module_import_creates_docs_free_app(pd_proxy):
    # Importing the module (as uvicorn workers and tests do) must not expose docs.
    with TestClient(pd_proxy.app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 404, path


def test_layerwise_proxy_docs_disabled_by_default(monkeypatch):
    _stub_vllm_deps(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["proxy"])
    proxy = _load_example(
        "lb_proxy_layerwise_docs_under_test",
        EXAMPLES / "disaggregated_prefill_v1" / "load_balance_proxy_layerwise_server_example.py",
    )
    proxy.global_args = proxy.parse_args()
    with TestClient(proxy.app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 404, path


def test_layerwise_proxy_parse_args_enable_docs(monkeypatch):
    _stub_vllm_deps(monkeypatch)
    proxy = _load_example(
        "lb_proxy_layerwise_args_under_test",
        EXAMPLES / "disaggregated_prefill_v1" / "load_balance_proxy_layerwise_server_example.py",
    )
    monkeypatch.setattr(sys, "argv", ["proxy", "--enable-docs"])
    args = proxy.parse_args()
    assert args.enable_docs is True
    monkeypatch.setattr(sys, "argv", ["proxy"])
    assert proxy.parse_args().enable_docs is False


def test_epd_proxy_docs_disabled_by_default():
    proxy = _load_example(
        "disagg_epd_proxy_docs_under_test",
        EXAMPLES / "disaggregated_encoder" / "disagg_epd_proxy.py",
    )
    client = TestClient(proxy.app)
    for path in DOCS_PATHS:
        assert client.get(path).status_code == 404, path


def test_hybrid_proxy_docs_disabled_by_default(monkeypatch):
    # hybrid_proxy_server imports its sibling algorithm module by bare name.
    monkeypatch.syspath_prepend(str(EXAMPLES / "dynamic_bucket_load_balancer"))
    monkeypatch.setattr(sys, "argv", ["proxy"])
    proxy = _load_example(
        "hybrid_proxy_docs_under_test",
        EXAMPLES / "dynamic_bucket_load_balancer" / "hybrid_proxy_server.py",
    )
    proxy.global_args = proxy.parse_args()
    with TestClient(proxy.app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 404, path


def test_epd_layerwise_proxy_docs_disabled_by_default(monkeypatch):
    _stub_vllm_deps(monkeypatch)
    pytest.importorskip("PIL")
    monkeypatch.setattr(sys, "argv", ["proxy"])
    proxy = _load_example(
        "epd_layerwise_docs_under_test",
        EXAMPLES / "epd_disaggregated" / "epd_load_balance_proxy_layerwise_server_example.py",
    )
    proxy.global_args = proxy.parse_args()
    with TestClient(proxy.app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 404, path


def test_rfork_planner_docs_disabled_by_default():
    planner = _load_example("rfork_planner_docs_under_test", EXAMPLES / "rfork" / "rfork_planner.py")
    app = planner.create_app(planner.Settings())
    with TestClient(app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 404, path
        assert client.get("/healthz").status_code == 200


def test_rfork_planner_docs_enabled_by_settings_and_flag():
    planner = _load_example("rfork_planner_docs_flag_under_test", EXAMPLES / "rfork" / "rfork_planner.py")
    app = planner.create_app(planner.Settings(enable_docs=True))
    with TestClient(app) as client:
        for path in DOCS_PATHS:
            assert client.get(path).status_code == 200, path
    parser = planner._build_arg_parser()
    assert parser.parse_args(["--enable-docs"]).enable_docs is True
    assert parser.parse_args([]).enable_docs is False
