# SPDX-License-Identifier: Apache-2.0
"""Check both DeepSeek A5 PD table generation paths without an NPU runtime."""

import gzip
import json
import os
import signal
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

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
        self.physical_ids = [25, 23, 19, 17, 24, 22, 20, 18]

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
        for ordinal, physical in enumerate(self.physical_ids):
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

    def probe(self, args, *, env, start_new_session):
        self.assertTrue(start_new_session)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], self.mask)
        self.assertEqual(env["ASCEND_SLOG_PRINT_TO_STDOUT"], "0")
        self.assertEqual(json.loads(env["ASCEND_LOCAL_COMM_RES"]), {"version": "1.3"})
        self.assertEqual(env["ASCEND_GLOBAL_RESOURCE_CONFIG"], self.env["ASCEND_GLOBAL_RESOURCE_CONFIG"])
        ordinal = int(args[-3])
        state = Path(args[-1])
        state.write_text(str(self.physical_ids[ordinal]))
        lines = ["LogEndpointList: [EndpointGenerator] parsed or generated endpoint list, count:8"]
        for peer in range(8):
            dst = "" if peer == ordinal else f"{peer:016x}{ordinal:016x}"
            plane = "plane_pg_0" if peer == ordinal else ""
            lines.append(
                f"LogEndpointList:  [{peer}] protocol=ub_ctp, comm_id={ordinal:016x}{peer:016x}, "
                f"placement=device, plane={plane}, dst_eid={dst}, net_instance_id=pod"
            )
        logs = Path(env["ASCEND_PROCESS_LOG_PATH"])
        (logs / "a.log").write_text("\n".join(lines[:4]))
        (logs / "b.log.gz").write_bytes(gzip.compress("\n".join(lines[4:]).encode()))
        child = Mock()
        child.wait.return_value = 0
        return child

    def test_absent_tool_probes_all_devices_and_retries_only_initialization(self):
        self.tool.unlink()
        self.env.update(ASCEND_MODULE_LOG_LEVEL="GE=2:HCCL=1", ASCEND_SLOG_PRINT_TO_STDOUT="1")
        original = self.env.copy()
        attempts = []

        def timeout_once(args, **kwargs):
            self.assertEqual(kwargs["env"]["ASCEND_MODULE_LOG_LEVEL"], "HCCL=1:GE=0")
            child = self.probe(args, **kwargs)
            ordinal = int(args[-3])
            attempts.append(ordinal)
            if attempts == [0]:
                Path(args[-1]).write_text("initializing")
                child.pid = 12345
                child.wait.side_effect = [subprocess.TimeoutExpired(args, 180), -9]
            return child

        with patch("subprocess.Popen", side_effect=timeout_once), patch("os.killpg") as kill:
            prepared = prepare_pd_commands(self.output, self.commands, self.env, 8)
        kill.assert_called_once_with(12345, signal.SIGKILL)
        self.assertEqual(attempts, [0, *range(8)])
        self.assertEqual(self.env, original)
        for cmd in prepared:
            config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            self.assertEqual(config["kv_connector_extra_config"]["ascend_local_comm_res_path"], str(self.output))
        for ordinal, physical in enumerate(self.physical_ids):
            table = json.loads((self.output / f"ub_endpoint_npu_{physical}.json").read_text())
            self.assertEqual(table["endpoint_list"][ordinal]["plane"], "plane_pg_0")
            self.assertEqual(sum("dst_eid" in ep for ep in table["endpoint_list"]), 7)

    def test_incomplete_probe_log_is_rejected(self):
        self.tool.unlink()

        def incomplete(args, **kwargs):
            child = self.probe(args, **kwargs)
            (Path(kwargs["env"]["ASCEND_PROCESS_LOG_PATH"]) / "a.log").unlink()
            return child

        with patch("subprocess.Popen", side_effect=incomplete), self.assertRaisesRegex(ValueError, "Incomplete"):
            prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertFalse(list(self.output.glob("ub_endpoint_npu_*.json")))

    def test_probe_timeout_is_bounded_and_only_retries_initialization(self):
        self.tool.unlink()

        def hang(args, **kwargs):
            if phase:
                Path(args[-1]).write_text(phase)
            child = Mock(pid=12345)
            child.wait.side_effect = [subprocess.TimeoutExpired(args, 180), -9]
            return child

        for phase, attempts in [("", 1), ("initializing", 2), ("25", 1)]:
            with (
                self.subTest(phase=phase),
                patch("subprocess.Popen", side_effect=hang) as launch,
                patch("os.killpg") as kill,
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    prepare_pd_commands(self.output / (phase or "startup"), self.commands, self.env, 8)
                self.assertEqual(launch.call_count, attempts)
                self.assertEqual(kill.call_count, attempts)

    def test_non_executable_tool_is_not_an_absent_tool(self):
        self.tool.chmod(0o644)
        with self.assertRaisesRegex(PermissionError, "hixl_tool"):
            prepare_pd_commands(self.output, self.commands, self.env, 8)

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
            ("malformed", "Invalid LocalCommRes JSON"),
            ("link", "Missing reciprocal"),
        ]:
            output = self.output / fault
            with self.subTest(fault=fault), patch("subprocess.run", side_effect=corrupt):
                with self.assertRaisesRegex(ValueError, message):
                    prepare_pd_commands(output, self.commands, self.env, 8)
                self.assertFalse(list(output.glob("ub_endpoint_npu_*.json")))
