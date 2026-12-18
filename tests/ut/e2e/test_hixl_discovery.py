# SPDX-License-Identifier: Apache-2.0
"""Exercise HIXL table generation without loading a device runtime."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common import glm53flash_comm_res as hixl


def _eid(card, peer):
    return f"{card:016x}{peer:016x}"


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
        self.tool = Path(tmp.name) / "hixl_tool"
        self.case["envs"]["PATH"] = tmp.name
        env = patch.dict(
            os.environ,
            {
                "ASCEND_RT_VISIBLE_DEVICES": self.mask + ",10",
                "HCCL_INTRA_ROCE_ENABLE": "0",
                "MC_ASCEND_GLOBAL_RESOURCE_CONFIG": "",
                "MC_ASCEND_LOCAL_COMM_RES": "",
                "ASCEND_GLOBAL_RESOURCE_CONFIG": "",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        probe = patch.object(hixl.subprocess, "Popen", self.probe)
        probe.start()
        self.addCleanup(probe.stop)

    def probe(self, command, *, env, **kwargs):
        output, index, _, count = command[-4:]
        assigned = self.devices[: int(count)]
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], ",".join(map(str, assigned)))
        self.assertEqual(env["ASCEND_SLOG_PRINT_TO_STDOUT"], "0")
        if len(assigned) == 8:
            self.assertEqual(env["ASCEND_GLOBAL_RESOURCE_CONFIG"], self.case["envs"]["ASCEND_GLOBAL_RESOURCE_CONFIG"])
        card = assigned[int(index)]
        (Path(output) / "probe.json").write_text(json.dumps({"physical": card}))
        endpoints = []
        for peer in assigned:
            if peer != card:
                dst = "f" * 32 if (card, peer) == self.broken else _eid(peer, card)
                endpoints.append((_eid(card, peer), "", dst))
        endpoints.append((_eid(card, card), "plane_pg_0", ""))
        lines = [
            f"LogEndpointList:  [{i}] protocol=ub_ctp, comm_id={eid}, placement=device, "
            f"plane={plane}, dst_eid={dst}, net_instance_id=pod"
            for i, (eid, plane, dst) in enumerate(endpoints)
        ]
        (Path(env["ASCEND_PROCESS_LOG_PATH"]) / "hixl.log").write_text("\n".join(lines))
        return Mock(wait=Mock(return_value=0))

    def tool_output(self, command, *, env, check, **kwargs):
        self.assertTrue(check)
        self.assertEqual(command[:2], [str(self.tool), "local_comm_res"])
        self.assertNotIn("--device_id", command)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], self.mask)
        self.assertEqual(command[command.index("--protocol_desc") + 1], "ub_ctp:device")
        self.assertEqual(
            json.loads(command[command.index("--comm_resource_config") + 1]), {"link_priority": "PEER2PEER"}
        )
        directory = Path(command[command.index("--output") + 1])
        # Device ordinals, the visible mask and host physical IDs can all differ.
        for ordinal, card in enumerate(self.devices):
            eps = []
            for peer in self.devices:
                ep = {"protocol": "ub_ctp", "placement": "device", "comm_id": _eid(card, peer)}
                if peer == card:
                    ep["plane"] = "plane_pg_0"
                else:
                    ep["dst_eid"] = _eid(peer, card)
                    ep["net_instance_id"] = "pod"
                eps.append(ep)
            data = {"version": "1.3", "net_instance_id": "pod", "endpoint_list": eps}
            (directory / f"local_comm_res_{ordinal}_{card + 16}.json").write_text(json.dumps(data, indent=2))

    def test_tool_maps_physical_files_without_rewriting_json(self):
        self.tool.touch(mode=0o755)
        with patch.object(hixl.subprocess, "run", side_effect=self.tool_output) as run:
            prepared = hixl.prepare_pd_commands(self.root, self.case["pd_server_cmds"], self.case["envs"], 8)
        self.assertEqual(run.call_count, 1)
        for cmd in prepared:
            cfg = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            self.assertEqual(
                cfg["kv_connector_extra_config"]["ascend_local_comm_res_path"], str(self.root / "resources")
            )
        for ordinal, card in enumerate(self.devices):
            source = self.root / "tool" / f"local_comm_res_{ordinal}_{card + 16}.json"
            target = self.root / "resources" / f"ub_endpoint_npu_{card + 16}.json"
            self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_tool_failure_never_falls_back_to_probes(self):
        self.tool.touch(mode=0o755)
        for error in (subprocess.CalledProcessError(1, "hixl_tool"), subprocess.TimeoutExpired("hixl_tool", 1)):
            root = self.root / type(error).__name__
            with self.subTest(error=error), patch.object(hixl.subprocess, "run", side_effect=error):
                with self.assertRaises(type(error)):
                    hixl.prepare_pd_commands(root, self.case["pd_server_cmds"], self.case["envs"], 8)
                self.assertFalse((root / "resources").exists())

    def test_reject_incompatible_runner_before_probing(self):
        self.tool.touch(mode=0o644)
        for roce, error in [("0", PermissionError), ("1", ValueError)]:
            env = {**self.case["envs"], "HCCL_INTRA_ROCE_ENABLE": roce}
            with self.subTest(roce=roce), self.assertRaises(error):
                hixl.prepare_pd_commands(self.root / roce, self.case["pd_server_cmds"], env, 8)

    def test_reject_bad_tool_output_before_serving(self):
        self.tool.touch(mode=0o755)

        def generate(command, **kwargs):
            self.tool_output(command, **kwargs)
            file = Path(command[command.index("--output") + 1]) / "local_comm_res_0_25.json"
            if fault == "incomplete":
                file.unlink()
            elif fault == "duplicate physical":
                file.rename(file.with_name("local_comm_res_0_23.json"))
            elif fault == "malformed":
                file.write_text("{")
            else:
                table = json.loads(file.read_text())
                if fault == "network":
                    table["net_instance_id"] = "different"
                else:
                    table["endpoint_list"][0]["comm_id"] = "xyz" if fault == "invalid" else _eid(7, 7)
                file.write_text(json.dumps(table))

        for fault, message in [
            ("incomplete", "ordinals"),
            ("duplicate physical", "Duplicate physical"),
            ("malformed", "Invalid hixl_tool JSON"),
            ("network", "net_instance_id"),
            ("invalid", "Invalid comm_id"),
            ("duplicate EID", "Duplicate comm_id"),
        ]:
            root = self.root / fault
            with self.subTest(fault=fault), patch.object(hixl.subprocess, "run", side_effect=generate):
                with self.assertRaisesRegex(ValueError, message):
                    hixl.prepare_pd_commands(root, self.case["pd_server_cmds"], self.case["envs"], 8)
                self.assertFalse((root / "resources").exists())

    def test_pd_tables_preserve_plane_and_inject_both_roles(self):
        commands = self.case["pd_server_cmds"]
        original = [cmd.copy() for cmd in commands]
        env = {**self.case["envs"], "ASCEND_SLOG_PRINT_TO_STDOUT": "1"}
        prepared = hixl.prepare_pd_commands(self.root, commands, env, 8)
        self.assertEqual(env["ASCEND_SLOG_PRINT_TO_STDOUT"], "1")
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
            self.assertCountEqual(direct, [_eid(peer, card) for peer in self.devices if peer != card])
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
        self.tool.touch(mode=0o755)
        env = {"ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}', "VLLM_HOST_IP": "127.0.0.1"}
        env["PATH"] = str(self.tool.parent)
        tables = hixl.prepare_comm_resources(self.root, env)
        self.assertEqual(len(list(tables.glob("*.json"))), 4)
        data = json.loads((tables / "ub_endpoint_npu_9.json").read_text())
        self.assertEqual([ep["dst_eid"] for ep in data["endpoint_list"]], [_eid(peer, 9) for peer in (7, 3, 1)])
