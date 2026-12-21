# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek A5 nightly's CLI contract without an NPU runtime."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from tests.e2e.common.single_node.pd_hixl_tool import prepare_pd_commands


class TestHixlTool(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tool = Path(tmp.name) / "hixl_tool"
        self.tool.touch(mode=0o755)
        self.output = Path(tmp.name) / "tables"
        config = Path(__file__).parents[2] / "SIT/cases/models/configs/DeepSeek/DeepSeek_V4_Flash_A5.yaml"
        (case,) = yaml.safe_load(config.read_text())["test_cases"]
        self.commands = case["pd_server_cmds"]
        self.env = {**case["envs"], "PATH": tmp.name}
        self.mask = "9,7,3,1,8,6,4,2"
        inherited = patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": self.mask + ",10"}, clear=True)
        inherited.start()
        self.addCleanup(inherited.stop)
        self.originals = {}

    def generate(self, command, *, env, check, **kwargs):
        self.assertTrue(check)
        self.assertEqual(command[:2], [str(self.tool), "local_comm_res"])
        self.assertNotIn("--device_id", command)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], self.mask)
        self.assertNotIn("ASCEND_LOCAL_COMM_RES", env)
        self.assertEqual(command[command.index("--protocol_desc") + 1], "ub_ctp:device")
        self.assertEqual(
            json.loads(command[command.index("--comm_resource_config") + 1]), {"link_priority": "PEER2PEER"}
        )
        directory = Path(command[command.index("--output") + 1])
        # Device ordinals, visible indices and physical IDs can all differ.
        for ordinal, physical in enumerate([25, 23, 19, 17, 24, 22, 20, 18]):
            endpoints = []
            for peer in range(8):
                ep = {"protocol": "ub_ctp", "placement": "device", "comm_id": f"{ordinal:016x}{peer:016x}"}
                if peer == ordinal:
                    ep["plane"] = "plane_pg_0"
                else:
                    ep["dst_eid"] = f"{peer:016x}{ordinal:016x}"
                endpoints.append(ep)
            table = {"version": "1.3", "net_instance_id": "pod", "endpoint_list": endpoints}
            self.originals[physical] = json.dumps(table, indent=2).encode()
            (directory / f"local_comm_res_{ordinal}_{physical}.json").write_bytes(self.originals[physical])

    def test_both_roles_use_unmodified_physical_tables(self):
        original = [cmd.copy() for cmd in self.commands]
        with patch("subprocess.run", side_effect=self.generate) as run:
            prepared = prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.commands, original)
        self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], self.mask + ",10")
        for cmd, before in zip(prepared, original, strict=True):
            index = cmd.index("--kv-transfer-config") + 1
            expected = json.loads(before[index])
            expected["kv_connector_extra_config"]["ascend_local_comm_res_path"] = str(self.output)
            self.assertEqual(json.loads(cmd[index]), expected)
        for physical, content in self.originals.items():
            self.assertEqual((self.output / f"ub_endpoint_npu_{physical}.json").read_bytes(), content)

    def test_missing_tool_stops_before_launch(self):
        self.tool.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "hixl_tool"):
            prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertFalse(self.output.exists())

    def test_tool_errors_propagate(self):
        for error in (subprocess.CalledProcessError(1, "hixl_tool"), subprocess.TimeoutExpired("hixl_tool", 1)):
            with self.subTest(error=error), patch("subprocess.run", side_effect=error), self.assertRaises(type(error)):
                prepare_pd_commands(self.output / type(error).__name__, self.commands, self.env, 8)

    def test_invalid_allocation(self):
        for mask in ("0,1,2,3", "0,1,2,3,4,5,6,6"):
            env = {**self.env, "ASCEND_RT_VISIBLE_DEVICES": mask}
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "distinct visible"):
                prepare_pd_commands(self.output, self.commands, env, 8)

    def test_incomplete_or_invalid_output_is_not_published(self):
        def corrupt(command, **kwargs):
            self.generate(command, **kwargs)
            path = output / "local_comm_res_0_25.json"
            if fault == "missing":
                path.unlink()
            elif fault == "duplicate":
                path.rename(output / "local_comm_res_0_23.json")
            elif fault == "malformed":
                path.write_text("{")
            else:
                data = json.loads(path.read_text())
                # Remove one P-to-D link but retain the switch plane.
                del data["endpoint_list"][4]
                path.write_text(json.dumps(data))

        for fault, message in [
            ("missing", "ordinals"),
            ("duplicate", "physical NPU"),
            ("malformed", "Invalid hixl_tool JSON"),
            ("link", "Missing reciprocal"),
        ]:
            output = self.output / fault
            with self.subTest(fault=fault), patch("subprocess.run", side_effect=corrupt):
                with self.assertRaisesRegex(ValueError, message):
                    prepare_pd_commands(output, self.commands, self.env, 8)
                self.assertFalse(list(output.glob("ub_endpoint_npu_*.json")))
