# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from vllm_ascend.ascend_config import AscendConfig, EngramOffloadConfig, SharedEngramConfig, normalize_engram_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("explicit", [None, False, True])
def test_engram_overlap_hardware_default_and_explicit_override(monkeypatch, device, explicit):
    monkeypatch.setattr("vllm_ascend.ascend_config.get_current_hardware_profile", lambda: get_hardware_profile(device))
    kwargs = {} if explicit is None else {"multistream_engram_overlap": explicit}
    config = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), **kwargs)
    expected = device == AscendDeviceType.A5 if explicit is None else explicit
    assert config.multistream_engram_overlap is expected


@pytest.mark.parametrize("endpoint", ["missing-port", "host:0", "host:65536", ":1234"])
def test_remote_engram_rejects_invalid_endpoint(endpoint):
    with pytest.raises(ValueError, match="host:port"):
        SharedEngramConfig(backend="a2", endpoints=[endpoint])


def test_remote_engram_is_opt_in():
    config = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    assert config.shared_engram is None
    assert SharedEngramConfig(backend="a2", endpoints=["127.0.0.1:29500"]).capacity == 65536


@pytest.mark.parametrize("backend", ["a2", "a3", "a5"])
def test_shared_engram_config_accepts_backend(backend):
    config = AscendConfig(
        shared_engram={"backend": backend, "endpoints": ["owner:29500"]},
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    assert config.shared_engram is not None
    assert config.shared_engram.backend == backend
    assert config.shared_engram.endpoints == ["owner:29500"]


def test_shared_engram_config_rejects_unavailable_backend():
    with pytest.raises(ValueError):
        TypeAdapter(SharedEngramConfig).validate_python({"backend": "unknown", "endpoints": ["owner:29500"]})


def test_a3_rejects_rdma_options():
    with pytest.raises(ValueError, match="A3 does not accept"):
        SharedEngramConfig(backend="a3", endpoints=["owner:29500"], capacity=72000)


def test_a3_config_round_trips_after_serialization():
    config = SharedEngramConfig(backend="a3", endpoints=["owner:29500"])
    assert SharedEngramConfig(**asdict(config)) == config


def test_local_uva_uses_unified_config(monkeypatch):
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_device_type", lambda: AscendDeviceType.A5)
    pool = {"endpoints": ["/run/engram/owner.sock"], "timeout_seconds": 45}
    options = {"cpu_offload": True, "dp_shared_memory": True, "standalone_pool": pool}
    vc = SimpleNamespace(additional_config={"engram_config": options}, engram_config=None)
    normalize_engram_config(vc)
    config = SharedEngramConfig(**vc.additional_config["shared_engram"])
    assert config.backend == "a5" and config.is_local_uva and config.timeout_seconds == 45
    assert SharedEngramConfig(**asdict(config)) == config
    assert not SharedEngramConfig(backend="a5", endpoint="127.0.0.1:29500").is_local_uva


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "a2"},
        {"backend": "a3"},
        {"generation": "v1"},
        {"timeout": 30},
        {"endpoints": ["/owner.sock", "host:29500"]},
        {"endpoints": ["/a", "/b"]},
        {"endpoints": ["/" + "x" * 107]},
        {"endpoints": ["/tmp/../owner.sock"]},
        {"endpoints": ["/tmp/"]},
        {"endpoints": ["/tmp/owner:123"]},
        {"endpoints": ["/tmp/owner\0"]},
        {"library_path": "hixl.so"},
        {"capacity": 128},
        {"listen_port": 1000},
        {"local_comm_res": "ub.json"},
        {"timeout_seconds": 0},
    ],
)
def test_local_uva_rejects_incompatible_options(options):
    values = {"backend": "a5", "endpoints": ["/run/engram/owner.sock"]}
    with pytest.raises(ValueError):
        TypeAdapter(SharedEngramConfig).validate_python(values | options)


@pytest.mark.parametrize("capacity", [65536, 72000, 262144])
def test_remote_engram_accepts_supported_capacity(capacity):
    assert SharedEngramConfig(backend="a2", endpoints=["host:29500"], capacity=capacity).capacity == capacity


@pytest.mark.parametrize("capacity", [0, 262145])
def test_remote_engram_rejects_unsupported_capacity(capacity):
    with pytest.raises(ValueError, match="capacity"):
        SharedEngramConfig(backend="a2", endpoints=["host:29500"], capacity=capacity)


@pytest.mark.parametrize("port", [0, 65536])
def test_remote_engram_rejects_invalid_listen_port(port):
    with pytest.raises(ValueError, match="listen_port"):
        SharedEngramConfig(backend="a2", endpoints=["host:29500"], listen_port=port)


def test_remote_engram_rejects_conflicting_hixl_options():
    with pytest.raises(ValueError, match="mutually exclusive"):
        SharedEngramConfig(backend="a2", endpoints=["host:29500"], listen_port=26666, local_comm_res="ub.json")


def test_shared_reader_rejects_immediate_shutdown(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.ascend_config.get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    config = AscendConfig(
        shared_engram=SharedEngramConfig(backend="a2", endpoints=["127.0.0.1:29500"]),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    with pytest.raises(ValueError, match="shutdown-timeout"):
        config.derive_and_validate(SimpleNamespace(shutdown_timeout=0))


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("mode", [None, "embedded_pool", "standalone_pool"])
@pytest.mark.parametrize("endpoints", [["owner:29500"], ["owner:29500", "owner:29501"]])
def test_unified_engram_input_reuses_existing_configs(monkeypatch, device, mode, endpoints):
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_device_type", lambda: device)
    pool = (
        {"store_url": "tcp://store:8500", "world_size": 16, "contribute": False}
        if mode == "embedded_pool"
        else {"endpoints": endpoints, "timeout_seconds": 300}
    )
    engram_options: dict[str, object] = {"cpu_offload": True}
    if mode is not None:
        engram_options[mode] = pool
    additional = {"engram_config": engram_options, "multistream_engram_overlap": False}
    original = deepcopy(additional)
    vc = SimpleNamespace(additional_config=additional, engram_config=None)
    normalize_engram_config(vc)
    assert additional == original
    assert vc.engram_config.cpu_offload
    assert vc.additional_config.get("multistream_engram_overlap") is False
    assert "engram_config" not in vc.additional_config
    if mode is None:
        assert "shared_engram" not in vc.additional_config
    else:
        kind = EngramOffloadConfig if mode == "embedded_pool" else SharedEngramConfig
        parsed = kind(**vc.additional_config["shared_engram"])
        if mode == "standalone_pool":
            assert parsed.backend == device.name.lower()
            assert parsed.endpoints == endpoints and parsed.timeout_seconds == 300
    resolved = deepcopy(vc.additional_config)
    normalize_engram_config(vc)
    assert vc.additional_config == resolved


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_unified_engram_is_resolved_before_upstream_defaults(cpu_offload):
    from vllm.config import VllmConfig

    import vllm_ascend.patch.platform.patch_engram_config  # noqa: F401

    vc = SimpleNamespace(
        additional_config={"engram_config": {"cpu_offload": cpu_offload}},
        engram_config=None,
        speculative_config=None,
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM", hf_text_config=SimpleNamespace(engram_layer_ids=[1])
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1, prefill_context_parallel_size=1, enable_elastic_ep=False, use_ubatching=False
        ),
    )
    VllmConfig._resolve_and_verify_engram_config(vc)
    assert vc.engram_config.cpu_offload is cpu_offload
    assert not vc.engram_config.dp_shared_memory
    assert "shared_engram" not in vc.additional_config


@pytest.mark.parametrize(
    "options,message",
    [
        ({"unknown": True}, "unexpected_keyword_argument"),
        ({"embedded_pool": {}}, "Field required"),
        ({"standalone_pool": {"endpoints": []}}, "must not be empty"),
        ({"standalone_pool": {"endpoints": ["owner:0"]}}, "host:port"),
        ({"standalone_pool": {"endpoints": ["owner:1"], "timeout_seconds": 0}}, "must be positive"),
    ],
)
def test_unified_engram_rejects_invalid_inputs(options, message):
    vc = SimpleNamespace(additional_config={"engram_config": options}, engram_config=None)
    with pytest.raises(ValueError, match=message):
        normalize_engram_config(vc)


@pytest.mark.parametrize("override", [False, True])
def test_unified_engram_preserves_upstream_options(override):
    from vllm.config.engram import EngramConfig

    upstream = EngramConfig(cpu_offload=False, embedding_across_dp=True)
    options = {"cpu_offload": True} if override else {}
    vc = SimpleNamespace(additional_config={"engram_config": options}, engram_config=upstream)
    normalize_engram_config(vc)
    assert vc.engram_config.cpu_offload is override
    assert vc.engram_config.embedding_across_dp
    assert upstream.cpu_offload is False


def test_unified_engram_keeps_existing_pool():
    pool = {"backend": "a3", "endpoint": "owner:29500"}
    vc = SimpleNamespace(
        additional_config={"engram_config": {"cpu_offload": True}, "shared_engram": pool}, engram_config=None
    )
    normalize_engram_config(vc)
    assert vc.additional_config["shared_engram"] == pool


@pytest.mark.parametrize("mode", ["embedded_pool", "standalone_pool"])
def test_unified_engram_does_not_restrict_storage_options(monkeypatch, mode):
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_device_type", lambda: AscendDeviceType.A2)
    pool = (
        {"store_url": "tcp://store:8500", "world_size": 2, "contribute": True}
        if mode == "embedded_pool"
        else {"endpoints": ["owner:29500"]}
    )
    vc = SimpleNamespace(additional_config={"engram_config": {"cpu_offload": False, mode: pool}}, engram_config=None)
    normalize_engram_config(vc)
    assert vc.engram_config.cpu_offload is False
    assert "shared_engram" in vc.additional_config


@pytest.mark.parametrize(
    "pools",
    [
        {"embedded_pool": {}, "standalone_pool": {}},
        {"embedded_pool": {}},
        {"standalone_pool": {}},
    ],
)
def test_unified_engram_rejects_multiple_pools(pools):
    additional = {"engram_config": pools}
    if len(pools) == 1:
        additional["shared_engram"] = {"backend": "a3", "endpoint": "owner:29500"}
    vc = SimpleNamespace(additional_config=additional, engram_config=None)
    with pytest.raises(ValueError, match="only one shared pool"):
        normalize_engram_config(vc)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("a5", False, "requires Ascend A5"),
        ("model_config.architecture", "Other", "DeepSeek"),
        ("engram_config.cpu_offload", False, "cpu_offload"),
        ("engram_config.dp_shared_memory", False, "dp_shared_memory"),
        ("parallel_config.tensor_parallel_size", 2, "TP1/PP1"),
        ("parallel_config.pipeline_parallel_size", 2, "TP1/PP1"),
        ("model_config.enable_sleep_mode", True, "sleep mode"),
        ("load_config.model_loader_extra_config", None, "model_loader_extra_config to be a dict"),
        ("load_config.model_loader_extra_config", "null", "model_loader_extra_config to be a dict"),
        ("load_config.model_loader_extra_config", {"enable_multithread_load": True}, "lazy"),
        ("load_config.load_format", "dummy", "lazy"),
        ("load_config.safetensors_load_strategy", "eager", "lazy"),
    ],
)
def test_local_owner_rejects_incompatible_runtime(monkeypatch, field, value, error):
    monkeypatch.setattr(
        "vllm_ascend.ascend_config.get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr("vllm_ascend.ascend_config.is_950", lambda: field != "a5")
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "120")
    config = AscendConfig(
        shared_engram=SharedEngramConfig(backend="a5", endpoints=["/run/engram/owner.sock"]),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    vc = SimpleNamespace(
        shutdown_timeout=120,
        speculative_config=None,
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
            enable_sleep_mode=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        engram_config=SimpleNamespace(cpu_offload=True, dp_shared_memory=True),
        load_config=SimpleNamespace(load_format="auto", safetensors_load_strategy=None, model_loader_extra_config={}),
    )
    if field != "a5":
        section, name = field.split(".")
        setattr(getattr(vc, section), name, value)
    with pytest.raises(ValueError, match=error):
        config.derive_and_validate(vc)
