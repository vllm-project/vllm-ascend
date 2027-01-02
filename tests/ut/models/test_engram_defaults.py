# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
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


@pytest.mark.parametrize(
    ("device", "cpu", "shared", "dtypes", "pool", "sleep", "tp", "pcp", "dp", "same_node", "wheel_ok", "expected"),
    [
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, False, 1, 1, 8, True, True, True),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, False, 1, 1, 8, True, False, False),
        (AscendDeviceType.A2, True, True, ("fp8", "fp8"), False, False, 1, 1, 8, True, True, False),
        (AscendDeviceType.A5, False, True, ("fp8", "fp8"), False, False, 1, 1, 8, True, True, False),
        (AscendDeviceType.A5, True, False, ("fp8", "fp8"), False, False, 1, 1, 8, True, True, False),
        (AscendDeviceType.A5, True, True, ("bf16", "bf16"), False, False, 1, 1, 8, True, True, False),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), True, False, 1, 1, 8, True, True, False),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, True, 1, 1, 8, True, True, False),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, False, 2, 1, 8, True, True, False),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, False, 1, 2, 8, True, True, False),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, False, 1, 1, 1, True, True, False),
        (AscendDeviceType.A5, True, True, ("fp8", "fp8"), False, False, 1, 1, 8, False, True, False),
    ],
)
def test_deep_ep_engram_host_offload_auto_selection(
    monkeypatch, device, cpu, shared, dtypes, pool, sleep, tp, pcp, dp, same_node, wheel_ok, expected
):
    import torch

    from vllm_ascend.models.deepseek_v41.engram import edp_buffer

    dtype_map = {"fp8": torch.float8_e4m3fn, "bf16": torch.bfloat16}
    group = SimpleNamespace(world_size=dp, device_group=object(), cpu_group=object()) if dp > 1 else None
    monkeypatch.setattr(edp_buffer, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(edp_buffer, "get_engram_dp_group", lambda: group)
    monkeypatch.setattr(edp_buffer, "in_the_same_node_as", lambda _group: [same_node] * max(dp, 1))
    monkeypatch.setattr(edp_buffer, "deep_ep_host_storage_supported", lambda: wheel_ok)
    monkeypatch.setattr(edp_buffer, "_engram_group_has_clos", lambda _: True)

    def probe(device_group):
        assert group is not None
        assert expected and device_group is group.device_group
        return 1, dp

    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(get_physical_domain_size=probe))
    vc = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=sleep),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, prefill_context_parallel_size=pcp, data_parallel_size=dp
        ),
    )
    assert (
        edp_buffer.should_use_deep_ep_host_offload(
            vc,
            cpu_offload=cpu,
            dp_shared_memory=shared,
            storage_dtypes=tuple(dtype_map[d] for d in dtypes),
            has_shared_pool=pool,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("supports_l0_mesh", "domain", "expected"),
    [
        (None, (1, 2), False),
        (False, (1, 2), False),
        (True, (1, 2), True),
        (True, (2, 1), False),
    ],
)
def test_deep_ep_host_offload_l0_mesh_support(monkeypatch, supports_l0_mesh, domain, expected):
    import torch

    from vllm_ascend.models.deepseek_v41.engram import edp_buffer

    group = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object())
    monkeypatch.setattr(edp_buffer, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(edp_buffer, "get_engram_dp_group", lambda: group)
    monkeypatch.setattr(edp_buffer, "in_the_same_node_as", lambda _group: [True, True])
    clos_checked = []

    def fake_has_clos(_group):
        clos_checked.append(True)
        return False

    monkeypatch.setattr(edp_buffer, "_engram_group_has_clos", fake_has_clos)
    engram_buffer = SimpleNamespace(SUPPORTS_CPU_RDMA_STORAGE=True)
    if supports_l0_mesh is not None:
        engram_buffer.SUPPORTS_L0_MESH = supports_l0_mesh
    deep_ep = SimpleNamespace(
        EngramBuffer=engram_buffer,
        get_physical_domain_size=lambda _dg: domain,
    )
    monkeypatch.setitem(sys.modules, "deep_ep", deep_ep)
    vc = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=2),
    )
    assert (
        edp_buffer.should_use_deep_ep_host_offload(
            vc,
            cpu_offload=True,
            dp_shared_memory=True,
            storage_dtypes=(torch.float8_e4m3fn,),
            has_shared_pool=False,
        )
        is expected
    )
    assert bool(clos_checked) is (not bool(supports_l0_mesh))


@pytest.mark.parametrize(
    ("topology", "expected"),
    [
        ("clos", True),
        ("single_rank_entry", True),
        ("multi_domain", False),
        ("missing", False),
        ("non_clos", False),
        ("unmatched_device", "Cannot identify physical device 7"),
        ("mixed", "disagree"),
        ("device_error", "TopoAddrInfoGet failed"),
        ("peer_error", "rank 1 probe failed: device"),
        ("timeout", "timed out"),
    ],
)
def test_deep_ep_host_topology(monkeypatch, topology, expected):
    import torch

    from vllm_ascend.models.deepseek_v41.engram import edp_buffer

    group = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object())
    clos: dict[str, object] = {"net_layer": "1", "net_type": "CLOS"}
    mesh = {"net_layer": 0, "net_type": "TOPO_FILE_DESC"}

    def read():
        if topology == "device_error":
            raise RuntimeError("TopoAddrInfoGet failed")
        if topology == "single_rank_entry":
            return 3, {"rank_list": [{"level_list": [mesh, clos]}]}
        levels = [mesh] if topology in ("mixed", "missing") else [mesh, clos]
        if topology == "non_clos":
            levels = [mesh, {"net_layer": 1, "net_type": "TOPO_FILE_DESC"}]
        physical = 7 if topology == "unmatched_device" else 3
        ranks = [{"device_id": 0, "level_list": [clos]}, {"device_id": "3", "level_list": levels}]
        return physical, {"rank_list": ranks}

    def gather(reports, status, **kwargs):
        assert kwargs["group"] is group.cpu_group
        if topology == "timeout":
            raise RuntimeError("ProcessGroup allgather timed out")
        peer = {"mixed": "clos", "peer_error": "probe failed: device"}.get(topology, status)
        reports[:] = [status, peer]

    def probe(device_group):
        assert device_group is group.device_group
        assert topology in ("clos", "single_rank_entry", "multi_domain"), "must not enter the native probe without CLOS"
        return (2, 1) if topology == "multi_domain" else (1, 2)

    monkeypatch.setattr(edp_buffer, "_read_engram_topology", read)
    monkeypatch.setattr(edp_buffer.dist, "all_gather_object", gather)
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(get_physical_domain_size=probe))
    monkeypatch.setattr(edp_buffer, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(edp_buffer, "get_engram_dp_group", lambda: group)
    monkeypatch.setattr(edp_buffer, "in_the_same_node_as", lambda _: [True, True])
    monkeypatch.setattr(edp_buffer, "deep_ep_host_storage_supported", lambda: True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=2),
    )

    def select():
        return edp_buffer.should_use_deep_ep_host_offload(
            config,
            cpu_offload=True,
            dp_shared_memory=True,
            storage_dtypes=(torch.float8_e4m3fn,),
            has_shared_pool=False,
        )

    if isinstance(expected, str):
        with pytest.raises(RuntimeError, match=expected):
            select()
    else:
        assert select() is expected


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("missing", False),
        ("flag_true", True),
        ("flag_false", False),
        ("hbm_only", False),
        ("legacy_no_kwarg", False),
        ("probe_supported", True),
    ],
)
def test_deep_ep_host_storage_probe(monkeypatch, mode, expected):
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import deep_ep_host_storage_supported

    if mode == "missing":
        monkeypatch.setitem(sys.modules, "deep_ep", None)
    else:
        buffer_cls: type
        if mode in ("flag_true", "flag_false"):

            class FlaggedBuffer:
                SUPPORTS_CPU_RDMA_STORAGE = mode == "flag_true"

            buffer_cls = FlaggedBuffer
        elif mode == "legacy_no_kwarg":

            class LegacyBuffer:
                def __init__(self, group, num_gpu_bytes, num_rdma_storage_bytes, num_allocated_qps, qp_depth):
                    pass

            buffer_cls = LegacyBuffer
        else:

            class ProbeBuffer:
                def __init__(
                    self,
                    group,
                    num_gpu_bytes,
                    num_rdma_storage_bytes,
                    use_cpu_rdma_storage,
                    num_allocated_qps,
                    qp_depth,
                ):
                    if mode == "hbm_only" and use_cpu_rdma_storage:
                        raise NotImplementedError
                    assert num_gpu_bytes > 0

            buffer_cls = ProbeBuffer

        monkeypatch.setitem(
            sys.modules, "deep_ep", SimpleNamespace(EngramBuffer=buffer_cls, get_physical_domain_size=lambda _: (1, 8))
        )

    assert deep_ep_host_storage_supported() is expected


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
        ({"host_encoding": "int6"}, "pair79"),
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


def test_pair79_unified_config_is_opt_in():
    vc = SimpleNamespace(
        additional_config={"engram_config": {"cpu_offload": True, "host_encoding": "pair79"}},
        engram_config=None,
    )
    normalize_engram_config(vc)
    assert vc.engram_config.cpu_offload
    assert vc.additional_config == {"engram_host_encoding": "pair79"}

    # Do not silently enable compression when the caller explicitly requested plain.
    vc.additional_config["engram_config"] = {"host_encoding": "plain"}
    with pytest.raises(ValueError, match="host_encoding"):
        normalize_engram_config(vc)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("chip", "Atlas A3"),
        ("hbm", "cpu_offload"),
        ("pool", "without a pool"),
        ("sleep", "sleep mode"),
        ("dummy", "indexed safetensors"),
        ("transfer", "weight transfer"),
    ],
)
def test_pair79_rejects_incompatible_storage_before_loading(monkeypatch, case, reason):
    from vllm.config.engram import EngramConfig
    from vllm.config.weight_transfer import WeightTransferConfig

    device = AscendDeviceType.A5 if case == "chip" else AscendDeviceType.A3
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_device_type", lambda: device)
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
            enable_sleep_mode=case == "sleep",
        ),
        speculative_config=None,
        engram_config=EngramConfig(cpu_offload=case != "hbm"),
        weight_transfer_config=WeightTransferConfig(backend="ipc") if case == "transfer" else None,
        load_config=SimpleNamespace(load_format="dummy" if case == "dummy" else "auto"),
    )
    config = AscendConfig(
        engram_host_encoding="pair79",
        shared_engram={"backend": "a3", "endpoints": ["owner:29500"]} if case == "pool" else None,
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    with pytest.raises(ValueError, match=reason):
        config.derive_and_validate(vc)
