# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json

import pytest

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.engram.config import (
    AscendEngramOptions,
    detected_backend,
    install_engram_config_bridge,
    merge_shared_engram,
    split_engram_options,
)


def test_endpoint_alias_is_normalized():
    options = AscendEngramOptions(endpoint="owner:29500")
    assert options.endpoints == ["owner:29500"]


def test_endpoint_and_endpoints_are_mutually_exclusive():
    with pytest.raises(ValueError, match="only one of"):
        AscendEngramOptions(endpoint="owner:29500", endpoints=["other:29500"])


def test_legacy_endpoint_must_be_a_string():
    with pytest.raises(ValueError, match="single host:port string"):
        AscendEngramOptions(endpoint=["owner:29500"])


@pytest.mark.parametrize("endpoint", ["missing-port", "host:0", "host:65536", "host:not-a-port", ":1234"])
def test_invalid_endpoint_is_rejected(endpoint):
    with pytest.raises(ValueError, match="host:port"):
        AscendEngramOptions(endpoints=[endpoint])


def test_duplicate_endpoints_are_rejected():
    with pytest.raises(ValueError, match="distinct"):
        AscendEngramOptions(endpoints=["owner:29500", "owner:29500"])


def test_empty_endpoints_are_valid_for_local_mode():
    assert AscendEngramOptions().endpoints == []


@pytest.mark.parametrize("capacity", [0, 262145])
def test_capacity_out_of_range_is_rejected(capacity):
    with pytest.raises(ValueError, match="capacity"):
        AscendEngramOptions(endpoints=["owner:29500"], capacity=capacity)


@pytest.mark.parametrize("port", [0, 65536])
def test_listen_port_out_of_range_is_rejected(port):
    with pytest.raises(ValueError, match="listen_port"):
        AscendEngramOptions(endpoints=["owner:29500"], listen_port=port)


def test_listen_port_and_local_comm_res_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        AscendEngramOptions(endpoints=["owner:29500"], listen_port=60000, local_comm_res="eth0")


def test_split_mixed_upstream_and_extension_keys():
    upstream, options = split_engram_options(
        json.dumps({"cpu_offload": True, "endpoint": "owner:29500", "capacity": 72000})
    )
    assert upstream == {"cpu_offload": True}
    assert options is not None
    assert options.endpoints == ["owner:29500"]
    assert options.capacity == 72000


def test_split_extension_only_keys():
    upstream, options = split_engram_options(json.dumps({"endpoints": ["owner:29500"]}))
    assert upstream == {}
    assert options is not None
    assert options.endpoints == ["owner:29500"]


def test_split_preserves_unknown_upstream_keys():
    upstream, options = split_engram_options(json.dumps({"cpu_offload": True, "unknown_key": 7, "listen_port": 60000}))
    assert upstream == {"cpu_offload": True, "unknown_key": 7}
    assert options is not None
    assert options.listen_port == 60000


def test_split_without_extension_keys_returns_no_options():
    data = {"cpu_offload": True}
    upstream, options = split_engram_options(json.dumps(data))
    assert upstream == data
    assert options is None


def test_split_invalid_json_raises():
    with pytest.raises(json.JSONDecodeError):
        split_engram_options("{not json")


def test_split_rejects_non_object_json():
    with pytest.raises(ValueError, match="JSON object"):
        split_engram_options("[1, 2]")


def test_merge_shared_engram_values():
    additional = {"other": 1}
    merged = merge_shared_engram(
        additional,
        AscendEngramOptions(endpoints=["owner:29500"], capacity=72000),
        backend="a2",
    )
    assert merged == {
        "other": 1,
        "shared_engram": {"endpoints": ["owner:29500"], "capacity": 72000, "backend": "a2"},
    }
    assert additional == {"other": 1}


def test_merge_shared_engram_accepts_identical_existing_values():
    existing = {"shared_engram": {"endpoints": ["owner:29500"], "backend": "a2"}}
    merged = merge_shared_engram(
        existing,
        AscendEngramOptions(endpoints=["owner:29500"]),
        backend="a2",
    )
    assert merged["shared_engram"]["endpoints"] == ["owner:29500"]


def test_merge_shared_engram_rejects_differing_value():
    with pytest.raises(ValueError, match="capacity conflict"):
        merge_shared_engram(
            {"shared_engram": {"endpoints": ["owner:29500"], "capacity": 72000}},
            AscendEngramOptions(endpoints=["owner:29500"], capacity=65536),
            backend="a2",
        )


def test_merge_shared_engram_normalizes_legacy_endpoint():
    merged = merge_shared_engram(
        {"shared_engram": {"endpoint": "owner:29500"}},
        AscendEngramOptions(endpoints=["owner:29500"]),
        backend="a3",
    )
    assert merged["shared_engram"] == {"endpoints": ["owner:29500"], "backend": "a3"}
    assert "endpoint" not in merged["shared_engram"]


def test_merge_shared_engram_rejects_conflicting_legacy_endpoint():
    with pytest.raises(ValueError, match="endpoint/endpoints conflict"):
        merge_shared_engram(
            {"shared_engram": {"endpoint": "owner-a:29500"}},
            AscendEngramOptions(endpoints=["owner-b:29500"]),
            backend="a3",
        )


def test_merge_shared_engram_rejects_backend_conflict():
    with pytest.raises(ValueError, match="backend conflict"):
        merge_shared_engram(
            {"shared_engram": {"endpoints": ["owner:29500"], "backend": "a2"}},
            AscendEngramOptions(endpoints=["owner:29500"]),
            backend="a3",
        )


def test_merge_shared_engram_empty_endpoints_keeps_local_storage():
    additional = {"other": 1}
    assert merge_shared_engram(additional, AscendEngramOptions(), backend=None) == additional


def test_merge_shared_engram_rejects_explicit_empty_endpoints_with_legacy_owner():
    with pytest.raises(ValueError, match="endpoints=\\[\\] conflicts"):
        merge_shared_engram(
            {"shared_engram": {"endpoints": ["owner:29500"]}},
            AscendEngramOptions(endpoints=[], endpoints_provided=True),
            backend=None,
        )


def test_merge_shared_engram_rejects_explicit_empty_endpoints_with_legacy_endpoint_alias():
    with pytest.raises(ValueError, match="endpoints=\\[\\] conflicts"):
        merge_shared_engram(
            {"shared_engram": {"endpoint": "owner:29500"}},
            AscendEngramOptions(endpoints=[], endpoints_provided=True),
            backend=None,
        )


def test_merge_shared_engram_keeps_legacy_owner_when_endpoints_omitted():
    legacy = {"shared_engram": {"endpoints": ["owner:29500"], "backend": "a3"}}
    assert merge_shared_engram(legacy, AscendEngramOptions(), backend=None) == legacy


def test_merge_shared_engram_rejects_remote_fields_without_endpoints():
    with pytest.raises(ValueError, match="at least one endpoint"):
        merge_shared_engram(None, AscendEngramOptions(capacity=72000), backend=None)


@pytest.mark.parametrize(
    ("device", "expected"),
    [(AscendDeviceType.A2, "a2"), (AscendDeviceType.A3, "a3"), (AscendDeviceType.A5, "a5")],
)
def test_detected_backend_maps_device(monkeypatch, device, expected):
    import vllm_ascend.device.device_config as device_config

    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: device)
    assert detected_backend() == expected


def test_detected_backend_rejects_unsupported_device(monkeypatch):
    import vllm_ascend.device.device_config as device_config

    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType._310P)
    with pytest.raises(ValueError, match="A2/A3/A5"):
        detected_backend()


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engram-config", type=json.loads)
    parser.add_argument("--additional-config", type=json.loads, default={})
    return parser


@pytest.mark.parametrize("engram_first", [True, False])
def test_bridge_merges_owner_options(monkeypatch, engram_first):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: "a3")
    parser = _make_parser()
    install_engram_config_bridge(parser)
    engram = ["--engram-config", json.dumps({"cpu_offload": True, "endpoint": "owner:29500"})]
    additional = ["--additional-config", json.dumps({"other": 1})]
    argv = engram + additional if engram_first else additional + engram

    args = parser.parse_args(argv)

    assert args.engram_config == {"cpu_offload": True}
    assert args.additional_config == {
        "other": 1,
        "shared_engram": {"endpoints": ["owner:29500"], "backend": "a3"},
    }


def test_bridge_accepts_equals_form(monkeypatch):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: "a2")
    parser = _make_parser()
    install_engram_config_bridge(parser)

    args = parser.parse_args([f"--engram-config={json.dumps({'endpoints': ['owner:29500']})}"])

    assert args.engram_config == {}
    assert args.additional_config["shared_engram"] == {"endpoints": ["owner:29500"], "backend": "a2"}


def test_bridge_extension_only_input(monkeypatch):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: "a2")
    parser = _make_parser()
    install_engram_config_bridge(parser)

    args = parser.parse_args(["--engram-config", json.dumps({"capacity": 72000, "endpoint": "owner:29500"})])

    assert args.engram_config == {}
    assert args.additional_config["shared_engram"]["capacity"] == 72000


def test_bridge_rejects_explicit_empty_endpoints_with_legacy_owner(monkeypatch):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: pytest.fail("detection must not run"))
    parser = _make_parser()
    install_engram_config_bridge(parser)

    with pytest.raises(ValueError, match="endpoints=\\[\\] conflicts"):
        parser.parse_args(
            [
                "--engram-config",
                json.dumps({"cpu_offload": True, "endpoints": []}),
                "--additional-config",
                json.dumps({"shared_engram": {"endpoints": ["owner:29500"]}}),
            ]
        )


def test_bridge_empty_endpoints_keeps_local_storage(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.engram.config.detected_backend", lambda: pytest.fail("local mode must not detect a backend")
    )
    parser = _make_parser()
    install_engram_config_bridge(parser)

    args = parser.parse_args(["--engram-config", json.dumps({"cpu_offload": False, "endpoints": []})])

    assert args.engram_config == {"cpu_offload": False}
    assert args.additional_config == {}


def test_bridge_rejects_endpoints_without_cpu_offload(monkeypatch):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: "a3")
    parser = _make_parser()
    install_engram_config_bridge(parser)

    with pytest.raises(ValueError, match="cpu_offload=true"):
        parser.parse_args(["--engram-config", json.dumps({"cpu_offload": False, "endpoints": ["owner:29500"]})])


def test_bridge_last_engram_config_wins(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.engram.config.detected_backend", lambda: pytest.fail("last config has no owner options")
    )
    parser = _make_parser()
    install_engram_config_bridge(parser)

    args = parser.parse_args(
        [
            "--engram-config",
            json.dumps({"cpu_offload": True, "endpoints": ["owner:29500"]}),
            "--engram-config",
            json.dumps({"cpu_offload": True}),
        ]
    )

    assert args.engram_config == {"cpu_offload": True}
    assert args.additional_config == {}


def test_bridge_passes_through_without_extension_keys(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.engram.config.detected_backend",
        lambda: pytest.fail("backend must not be detected without owner options"),
    )
    parser = _make_parser()
    install_engram_config_bridge(parser)

    args = parser.parse_args(["--engram-config", json.dumps({"cpu_offload": True})])

    assert args.engram_config == {"cpu_offload": True}
    assert args.additional_config == {}


def test_bridge_leaves_invalid_json_to_argparse(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.engram.config.detected_backend", lambda: pytest.fail("must not run on invalid JSON")
    )
    parser = _make_parser()
    install_engram_config_bridge(parser)

    # argparse converts the json.loads error into its normal usage error path.
    with pytest.raises(SystemExit):
        parser.parse_args(["--engram-config", "{not json"])


def test_bridge_leaves_non_object_json_untouched(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.engram.config.detected_backend", lambda: pytest.fail("no owner options are present")
    )
    parser = _make_parser()
    install_engram_config_bridge(parser)

    args = parser.parse_args(["--engram-config", "[1, 2]"])

    assert args.engram_config == [1, 2]
    assert args.additional_config == {}


def test_bridge_preserves_parse_known_args_shape(monkeypatch):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: "a3")
    parser = _make_parser()
    install_engram_config_bridge(parser)

    known, extra = parser.parse_known_args(
        ["--engram-config", json.dumps({"endpoint": "owner:29500"}), "--unrecognized", "value"]
    )

    assert extra == ["--unrecognized", "value"]
    assert known.additional_config["shared_engram"]["backend"] == "a3"


def test_bridge_is_idempotent(monkeypatch):
    monkeypatch.setattr("vllm_ascend.engram.config.detected_backend", lambda: "a2")
    parser = _make_parser()
    install_engram_config_bridge(parser)
    install_engram_config_bridge(parser)

    args = parser.parse_args(["--engram-config", json.dumps({"endpoint": "owner:29500"})])

    assert args.additional_config["shared_engram"] == {"endpoints": ["owner:29500"], "backend": "a2"}
