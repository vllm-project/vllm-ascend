# SPDX-License-Identifier: Apache-2.0
"""Exercise the single-node PD preflight with synthetic HIXL probe output."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common import hixl_comm_res as hixl

CASE = Path(__file__).resolve().parents[2] / "SIT/cases/models/configs/DeepSeek/DeepSeek_V4_Flash_A5.yaml"


class TestHixlPDResources(unittest.TestCase):
    def setUp(self):
        case = yaml.safe_load(CASE.read_text(encoding="utf-8"))["test_cases"][0]
        self.commands = case["pd_server_cmds"]
        self.env = case["envs"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        devices = patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "7,6,5,4,3,2,1,0,8"}, clear=True)
        devices.start()
        self.addCleanup(devices.stop)
        self.reverse_edge = None

    def probe(self, command, *, env, **kwargs):
        output = Path(command[-4])
        index = int(command[-3])
        self.assertEqual(command[-1], "8")
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "7,6,5,4,3,2,1,0")
        self.assertNotIn("ASCEND_GLOBAL_RESOURCE_CONFIG", env)
        self.assertEqual(env["TEST_MF_TRANSPORT_FULL_MESH"], "1")
        physical = 7 - index
        (output / "probe.json").write_text(json.dumps({"physical": physical}))
        # Only the 16 cross-role pairs exist. The plane_pg_0 entry has no peer.
        peers = range(4) if index < 4 else range(4, 8)
        lines = [
            f"LogEndpointList:  [{i}] protocol=ub_ctp, comm_id=e{physical}, placement=device, "
            f"plane=, dst_eid=e{peer}, net_instance_id=mesh"
            for i, peer in enumerate(peers)
        ]
        if physical == 0 and self.reverse_edge:
            lines[-1] = lines[-1].replace(*self.reverse_edge)
        lines.append(
            "LogEndpointList:  [4] protocol=ub_ctp, comm_id=pg0, placement=device, "
            "plane=plane_pg_0, dst_eid=, net_instance_id=mesh"
        )
        (Path(env["ASCEND_PROCESS_LOG_PATH"]) / "probe.log").write_text("\n".join(lines))
        return Mock(**{"wait.return_value": 0})

    def test_both_roles_use_physical_files_with_only_direct_endpoints(self):
        original = json.dumps([self.commands, self.env])
        with patch.object(hixl.subprocess, "Popen", side_effect=self.probe) as probe:
            prepared = hixl.prepare_hixl_pd_commands(self.commands, self.env, [4, 4], self.root)
        self.assertEqual(probe.call_count, 8)
        self.assertEqual(json.dumps([self.commands, self.env]), original)
        paths = set()
        for cmd, source in zip(prepared, self.commands):
            index = cmd.index("--kv-transfer-config") + 1
            config = json.loads(cmd[index])
            paths.add(Path(config["kv_connector_extra_config"].pop("ascend_local_comm_res_path")))
            self.assertEqual(config, json.loads(source[index]))
        self.assertEqual(len(paths), 1)
        resources = paths.pop()
        self.assertEqual(len(list(resources.glob("*.json"))), 8)
        for device in range(8):
            data = json.loads((resources / f"ub_endpoint_npu_{device}.json").read_text())
            peers = range(4, 8) if device < 4 else range(4)
            self.assertEqual({e["dst_eid"] for e in data["endpoint_list"]}, {f"e{p}" for p in peers})
            self.assertTrue(all(e["comm_id"] == f"e{device}" for e in data["endpoint_list"]))

    def test_missing_reverse_edge_reports_physical_pair_before_serving(self):
        for change in (
            ("dst_eid=e7", "dst_eid="),
            ("plane=", "plane=other"),
            ("net_instance_id=mesh", "net_instance_id=x"),
        ):
            self.reverse_edge = change
            with (
                self.subTest(change=change),
                patch.object(hixl.subprocess, "Popen", side_effect=self.probe),
                self.assertRaisesRegex(ValueError, r"physical NPU pairs \[\(7, 0\)\]"),
            ):
                hixl.prepare_hixl_pd_commands(self.commands, self.env, [4, 4], self.root)
        self.assertFalse(list(self.root.rglob("ub_endpoint_npu_*.json")))

    def test_invalid_allocations_never_probe(self):
        with patch.object(hixl.subprocess, "Popen") as probe:
            for mask in ("0,1,2,3", "0,1,2,3,4,5,6,6"):
                with (
                    self.subTest(mask=mask),
                    patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=mask),
                    self.assertRaisesRegex(ValueError, "8 distinct NPU IDs"),
                ):
                    hixl.prepare_hixl_pd_commands(self.commands, self.env, [4, 4], self.root)
            probe.assert_not_called()

    def test_explicit_resources_are_not_overwritten(self):
        cmd = self.commands[1]
        index = cmd.index("--kv-transfer-config") + 1
        config = json.loads(cmd[index])
        config["kv_connector_extra_config"]["ascend_local_comm_res_path"] = "/existing"
        cmd[index] = json.dumps(config)
        with (
            patch.object(hixl, "run_probe") as probe,
            self.assertRaisesRegex(ValueError, "explicit ascend_local_comm_res_path"),
        ):
            hixl.prepare_hixl_pd_commands(self.commands, self.env, [4, 4], self.root)
        probe.assert_not_called()

    def test_glm_default_still_requires_pairs_within_each_half(self):
        def probe(root, index, assigned, environment):
            self.assertEqual(assigned, ("7", "6", "5", "4"))
            endpoints = [
                {"comm_id": str(index), "dst_eid": str(peer), "plane": "", "net_instance_id": "mesh"}
                for peer in range(4)
                if index != peer and {index, peer} != {0, 1}
            ]
            return {"physical": int(assigned[index]), "endpoints": endpoints}

        with (
            patch.object(hixl, "run_probe", side_effect=probe),
            self.assertRaisesRegex(ValueError, r"physical NPU pairs \[\(7, 6\)\]"),
        ):
            hixl.prepare_comm_resources(self.root / "glm", {"ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}'})
