# SPDX-License-Identifier: Apache-2.0
import gzip
import json
from pathlib import Path

import pytest

from tests.e2e.common.single_node import hixl_comm_resources as hixl

DEVICES = [6, 2, 7, 0, 3, 5, 1, 4]


@pytest.mark.parametrize("missing", [False, True], ids=["full-mesh", "missing-reverse"])
def test_prepare_hixl_pd_commands(tmp_path, monkeypatch, missing):
    mask = ",".join(map(str, DEVICES))
    environment = {
        "ASCEND_RT_VISIBLE_DEVICES": mask,
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    }
    for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG"):
        monkeypatch.delenv(key, raising=False)

    def fake_probe(command, *, env, **kwargs):
        output = Path(command[-4])
        physical = DEVICES[int(command[-3])]
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == mask
        assert command[-1] == "8"
        (output / "probe.json").write_text(json.dumps({"physical": physical}))
        log = Path(env["ASCEND_PROCESS_LOG_PATH"]) / "endpoints.log.gz"
        with gzip.open(log, "wt") as stream:
            peers = [peer for peer in DEVICES if peer != physical]
            if missing and physical == DEVICES[4]:
                peers.remove(DEVICES[0])
            for index, peer in enumerate(peers):
                stream.write(
                    f"LogEndpointList:  [{index}] protocol=ub_ctp, comm_id=e{physical}, placement=device, "
                    f"plane=0, dst_eid=e{peer}, net_instance_id=mesh0\n"
                )

    monkeypatch.setattr(hixl.subprocess, "run", fake_probe)
    configs = [
        {"kv_connector": "MooncakeConnectorV2", "kv_role": role, "kv_connector_extra_config": {"tp_size": 1}}
        for role in ("kv_producer", "kv_consumer")
    ]
    commands = [["--kv-transfer-config", json.dumps(cfg)] for cfg in configs]
    if missing:
        with pytest.raises(ValueError, match=f"{DEVICES[0]}<->{DEVICES[4]}"):
            hixl.prepare_hixl_pd_commands(commands, environment, tmp_path)
    else:
        updated = hixl.prepare_hixl_pd_commands(commands, environment, tmp_path)

    (root,) = tmp_path.iterdir()
    resources = root / "resources"
    counts = json.loads((root / "discovery.json").read_text())["pairs"]
    assert len(counts) == 16
    if missing:
        assert sum(count == 0 for count in counts.values()) == 1
        assert not resources.exists()
        return

    assert set(counts.values()) == {1}
    assert {p.name for p in resources.iterdir()} == {f"ub_endpoint_npu_{npu}.json" for npu in DEVICES}
    for npu in DEVICES:
        resource = json.loads((resources / f"ub_endpoint_npu_{npu}.json").read_text())
        assert resource["net_instance_id"] == "mesh0"
        assert {e["comm_id"] for e in resource["endpoint_list"]} == {f"e{npu}"}
    for original, new, cfg in zip(commands, updated, configs):
        assert json.loads(original[1]) == cfg
        injected = json.loads(new[1])
        assert injected["kv_connector_extra_config"].pop("ascend_local_comm_res_path") == str(resources)
        assert injected == cfg


@pytest.mark.parametrize("mask", ["0,1,2,3", "0,1,2,3,4,5,6,6"])
def test_invalid_probe_allocation(tmp_path, mask):
    environment = {
        "ASCEND_RT_VISIBLE_DEVICES": mask,
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "ASCEND_GLOBAL_RESOURCE_CONFIG": "",
        "MC_ASCEND_GLOBAL_RESOURCE_CONFIG": "",
    }
    with pytest.raises(ValueError, match="eight distinct NPU IDs"):
        hixl.prepare_comm_resources(tmp_path, environment)
    assert not list(tmp_path.iterdir())
