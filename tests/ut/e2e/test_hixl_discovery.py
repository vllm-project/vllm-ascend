# SPDX-License-Identifier: Apache-2.0
"""Exercise HIXL table generation without loading a device runtime."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common import glm53flash_comm_res as hixl


class TestHixlDiscovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "discovery"
        path = Path(__file__).parents[2] / "SIT/cases/models/configs/DeepSeek/DeepSeek_V4_Flash_A5.yaml"
        (self.case,) = yaml.safe_load(path.read_text())["test_cases"]
        self.devices = [9, 7, 3, 1, 8, 6, 4, 2]
        self.mask = ",".join(map(str, self.devices))
        self.broken = None
        env = patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": self.mask + ",10"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        probe = patch.object(hixl.subprocess, "Popen", self.probe)
        probe.start()
        self.addCleanup(probe.stop)

    def probe(self, command, *, env, **kwargs):
        output, index, _, count = command[-4:]
        assigned = self.devices[: int(count)]
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], ",".join(map(str, assigned)))
        if len(assigned) == 8:
            self.assertEqual(env["ASCEND_GLOBAL_RESOURCE_CONFIG"], self.case["envs"]["ASCEND_GLOBAL_RESOURCE_CONFIG"])
        card = assigned[int(index)]
        (Path(output) / "probe.json").write_text(json.dumps({"physical": card}))
        endpoints = []
        for peer in assigned:
            if peer != card:
                dst = "unmatched" if (card, peer) == self.broken else f"{peer}-{card}"
                endpoints.append((f"{card}-{peer}", "", dst))
        endpoints.append((f"switch-{card}", "plane_pg_0", ""))
        lines = [
            f"LogEndpointList:  [{i}] protocol=ub_ctp, comm_id={eid}, placement=device, "
            f"plane={plane}, dst_eid={dst}, net_instance_id=pod"
            for i, (eid, plane, dst) in enumerate(endpoints)
        ]
        (Path(env["ASCEND_PROCESS_LOG_PATH"]) / "hixl.log").write_text("\n".join(lines))
        return Mock(wait=Mock(return_value=0))

    def test_pd_tables_preserve_plane_and_inject_both_roles(self):
        commands = self.case["pd_server_cmds"]
        original = [cmd.copy() for cmd in commands]
        prepared = hixl.prepare_pd_commands(self.root, commands, self.case["envs"], 8)
        self.assertEqual(commands, original)
        tables = self.root / "resources"
        for before, after in zip(original, prepared):
            index = before.index("--kv-transfer-config") + 1
            expected = json.loads(before[index])
            expected["kv_connector_extra_config"]["ascend_local_comm_res_path"] = str(tables)
            self.assertEqual(json.loads(after[index]), expected)
        for card in self.devices:
            data = json.loads((tables / f"ub_endpoint_npu_{card}.json").read_text())
            direct = [ep["dst_eid"] for ep in data["endpoint_list"] if "dst_eid" in ep]
            self.assertCountEqual(direct, [f"{peer}-{card}" for peer in self.devices if peer != card])
            self.assertEqual(data["endpoint_list"][-1]["plane"], "plane_pg_0")
            self.assertEqual(data["net_instance_id"], "pod")

    def test_switch_plane_cannot_replace_a_missing_reverse_link(self):
        self.broken = (8, 9)
        with self.assertRaisesRegex(ValueError, r"physical NPU pairs .*\(9, 8\)"):
            hixl.prepare_pd_commands(self.root, self.case["pd_server_cmds"], self.case["envs"], 8)
        self.assertFalse((self.root / "resources").exists())

    def test_refuse_partial_or_duplicate_visibility(self):
        for mask in ("0,1,2,3", "0,1,2,3,4,5,6,6"):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "8 distinct"):
                hixl.comm_resource_signature({"ASCEND_RT_VISIBLE_DEVICES": mask}, 8)

    def test_glm_default_keeps_only_four_device_mesh(self):
        env = {"ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}', "VLLM_HOST_IP": "127.0.0.1"}
        tables = hixl.prepare_comm_resources(self.root, env)
        self.assertEqual(len(list(tables.glob("*.json"))), 4)
        data = json.loads((tables / "ub_endpoint_npu_9.json").read_text())
        self.assertEqual([ep["dst_eid"] for ep in data["endpoint_list"]], ["7-9", "3-9", "1-9"])
