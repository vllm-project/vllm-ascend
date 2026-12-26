# SPDX-License-Identifier: Apache-2.0
"""Check the DeepSeek A5 nightly's CLI and probe fallback without an NPU runtime."""

import gzip
import io
import json
import os
import platform
import signal
import subprocess
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

from tests.e2e.common.single_node import hixl_diagnostics, pd_hixl_tool
from tests.e2e.common.single_node.pd_hixl_tool import prepare_pd_commands


class TestHixlTool(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tool = Path(tmp.name) / "hixl_tool"
        self.tool.touch(mode=0o755)
        self.detector = Path(tmp.name) / "usr/bin/systemd-detect-virt"
        self.detector.parent.mkdir(parents=True)
        self.detector.touch(mode=0o755)
        detector = patch.object(pd_hixl_tool, "SYSTEMD_DETECT_VIRT", str(self.detector))
        detector.start()
        self.addCleanup(detector.stop)
        self.output = Path(tmp.name) / "tables"
        config = Path(__file__).parents[2] / "SIT/cases/models/configs/DeepSeek/DeepSeek_V4_Flash_A5_PD.yaml"
        (case,) = yaml.safe_load(config.read_text())["test_cases"]
        self.commands = case["pd_server_cmds"]
        self.env = {**case["envs"], "PATH": tmp.name}
        self.mask = "9,7,3,1,8,6,4,2"
        inherited = patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": self.mask + ",10"}, clear=True)
        inherited.start()
        self.addCleanup(inherited.stop)
        self.physical_ids = [25, 23, 19, 17, 24, 22, 20, 18]
        self.originals = {}

    def generate(self, command, *, env, directory, timeout):
        self.assertEqual(timeout, 180 * 8)
        self.assertEqual(command[:2], [str(self.tool), "local_comm_res"])
        self.assertNotIn("--device_id", command)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], self.mask)
        self.assertNotIn("ASCEND_LOCAL_COMM_RES", env)
        self.assertEqual(command[command.index("--protocol_desc") + 1], "ub_ctp:device")
        self.assertEqual(
            json.loads(command[command.index("--comm_resource_config") + 1]), {"link_priority": "PEER2PEER"}
        )
        self.assertEqual(directory, Path(command[command.index("--output") + 1]))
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
        with (
            patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=self.generate) as run,
            patch.object(pd_hixl_tool, "generate_probe_tables") as probes,
        ):
            prepared = prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertEqual(run.call_count, 1)
        probes.assert_not_called()
        self.assertEqual(self.commands, original)
        self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], self.mask + ",10")
        for cmd, before in zip(prepared, original, strict=True):
            index = cmd.index("--kv-transfer-config") + 1
            expected = json.loads(before[index])
            expected["kv_connector_extra_config"]["ascend_local_comm_res_path"] = str(self.output)
            self.assertEqual(json.loads(cmd[index]), expected)
        for physical, content in self.originals.items():
            self.assertEqual((self.output / f"ub_endpoint_npu_{physical}.json").read_bytes(), content)

    def _without_cli(self, version="9.3.0.P253"):
        self.tool.unlink()
        for name in ("pkg-config", "unzip"):
            (self.output.parent / name).touch(mode=0o755)
        home = self.output.parent / "toolkit"
        info = home / f"{platform.machine()}-linux/ascend_toolkit_install.info"
        info.parent.mkdir(parents=True)
        info.write_text(f"package_name=Ascend-cann-toolkit\nversion={version}\narch=aarch64\n")
        self.env.update(ASCEND_HOME_PATH=str(home), LD_LIBRARY_PATH="/original")

    def _simulate_build(self, command, *, env, cwd=None, fault=None, **kwargs):
        if command[0] == "git":
            if command[1] == "fetch":
                self.assertIn("https://gitcode.com/cann/hixl.git", command)
                self.assertRegex(command[-1], r"^[a-f0-9]{40}$")
                if fault == "fetch":
                    raise subprocess.CalledProcessError(128, command)
            return
        if command[0] == "apt-get":
            self.assertTrue(kwargs["check"])
            if command[1] == "install":
                if fault == "install":
                    raise subprocess.CalledProcessError(100, command)
                if fault == "unavailable":
                    return
                for name in ("pkg-config", "unzip"):
                    if name in command:
                        (Path(env["PATH"]) / name).touch(mode=0o755)
                if "systemd" in command:
                    self.detector.touch()
                    self.detector.chmod(0o755)
            return
        if command[0] == "bash":
            self.assertEqual(command, ["bash", "build.sh", "--examples"])
            if fault == "build":
                raise subprocess.TimeoutExpired(command, 1800)
            self.tool = cwd / "build/scripts/tools/hixl_tool/hixl_tool"
            self.tool.parent.mkdir(parents=True)
            self.tool.touch(mode=0o755)
            if fault != "library":
                lib = cwd / "build/src/hixl/libcann_hixl.so"
                lib.parent.mkdir(parents=True)
                lib.touch()
            return

        self.assertEqual(command[0], str(self.tool))
        library_path = env["LD_LIBRARY_PATH"].split(os.pathsep)
        self.assertTrue((Path(library_path[0]) / "libcann_hixl.so").is_file())
        self.assertEqual(library_path[-1], "/original")
        if command[1:] == ["local_comm_res", "--help"]:
            usage = (
                "failed to initialize" if fault == "help" else "Usage: hixl_tool local_comm_res --comm_resource_config"
            )
            return subprocess.CompletedProcess(command, 1, stdout=usage)
        self.generate(command, env=env, **kwargs)

    def test_installs_only_missing_tools_before_build(self):
        self._without_cli()
        for missing in ([], ["pkg-config"], ["unzip"], ["systemd"], ["pkg-config", "unzip", "systemd"]):
            with (
                self.subTest(missing=missing),
                patch("subprocess.run", side_effect=self._simulate_build) as run,
                patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=self.generate),
            ):
                for name in missing:
                    path = self.detector if name == "systemd" else self.output.parent / name
                    path.unlink()
                output = self.output / ("-".join(missing) or "ready")
                prepare_pd_commands(output, self.commands, self.env, 8)
                commands = [call.args[0] for call in run.call_args_list if call.args[0][0] in ("apt-get", "bash")]
                expected = []
                if missing:
                    expected = [
                        ["apt-get", "update"],
                        ["apt-get", "install", "-y", "--no-install-recommends", *missing],
                    ]
                self.assertEqual(commands, [*expected, ["bash", "build.sh", "--examples"]])

    def test_preinstalled_cli_requires_executable_at_dcmi_path(self):
        # A copy on PATH cannot satisfy DCMI's absolute execvp target.
        (self.output.parent / "systemd-detect-virt").touch(mode=0o755)
        self.detector.chmod(0o644)
        with (
            patch("subprocess.run", side_effect=self._simulate_build) as run,
            patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=self.generate),
        ):
            prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertTrue(os.access(self.detector, os.X_OK))
        self.assertEqual(run.call_args.args[0], ["apt-get", "install", "-y", "--no-install-recommends", "systemd"])

    def test_missing_cli_builds_matching_pair_and_keeps_serving_env(self):
        self._without_cli()
        original = self.env.copy()
        with (
            patch("subprocess.run", side_effect=self._simulate_build),
            patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=self._simulate_build),
        ):
            prepared = prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertEqual(self.env, original)
        self.assertNotIn("LD_LIBRARY_PATH", os.environ)
        self.assertFalse(self.tool.exists())
        self.assertEqual(len(list(self.output.glob("ub_endpoint_npu_*.json"))), 8)
        for cmd in prepared:
            config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            self.assertEqual(config["kv_connector_extra_config"]["ascend_local_comm_res_path"], str(self.output))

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

    def test_unsupported_toolkit_probes_all_devices_and_retries_only_initialization(self):
        self._without_cli(version="9.2.0")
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
        self._without_cli(version="9.2.0")

        def incomplete(args, **kwargs):
            child = self.probe(args, **kwargs)
            (Path(kwargs["env"]["ASCEND_PROCESS_LOG_PATH"]) / "a.log").unlink()
            return child

        with patch("subprocess.Popen", side_effect=incomplete), self.assertRaisesRegex(ValueError, "Incomplete"):
            prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertFalse(self.output.exists())

    def test_probe_timeout_is_bounded_and_only_retries_initialization(self):
        self._without_cli(version="9.2.0")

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

    def test_failed_setup_uses_probes_with_original_library_path(self):
        self._without_cli()
        for fault in ("fetch", "build", "library", "help", "install", "unavailable"):
            if fault in ("install", "unavailable"):
                (self.output.parent / "pkg-config").unlink(missing_ok=True)
            output = self.output / fault
            with (
                self.subTest(fault=fault),
                patch("subprocess.run", side_effect=partial(self._simulate_build, fault=fault)),
                patch.object(pd_hixl_tool, "run_hixl_tool") as cli,
                patch("subprocess.Popen", side_effect=self.probe) as probes,
            ):
                prepare_pd_commands(output, self.commands, self.env, 8)
                cli.assert_not_called()
                self.assertEqual(probes.call_count, 8)
                for call in probes.call_args_list:
                    self.assertEqual(call.kwargs["env"]["LD_LIBRARY_PATH"], "/original")
                self.assertEqual(len(list(output.glob("ub_endpoint_npu_*.json"))), 8)

    def test_failed_cli_discards_partial_output_and_probes_all_devices(self):
        def corrupt(command, **kwargs):
            directory = kwargs["directory"]
            (directory / "cli-only").touch()
            if fault == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if fault == "exit":
                raise subprocess.CalledProcessError(1, command)
            self.generate(command, **kwargs)
            path = directory / "local_comm_res_0_25.json"
            if fault == "missing":
                path.unlink()
            elif fault == "duplicate":
                path.rename(directory / "local_comm_res_0_23.json")
            elif fault == "malformed":
                path.write_text("{")
            else:
                data = json.loads(path.read_text())
                del data["endpoint_list"][4]
                path.write_text(json.dumps(data))

        for fault in ("timeout", "exit", "missing", "duplicate", "malformed", "link"):
            output = self.output / fault
            with (
                self.subTest(fault=fault),
                patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=corrupt) as cli,
                patch("subprocess.Popen", side_effect=self.probe) as probes,
            ):
                prepare_pd_commands(output, self.commands, self.env, 8)
                cli.assert_called_once()
                self.assertEqual(probes.call_count, 8)
                self.assertFalse((output / "cli-only").exists())
                self.assertEqual(len(list(output.glob("ub_endpoint_npu_*.json"))), 8)

    def test_invalid_probe_mesh_is_not_published(self):
        def incomplete(directory, env, device_count):
            (directory / "local_comm_res_0_25.json").write_text("{}")

        with (
            patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=OSError),
            patch.object(pd_hixl_tool, "generate_probe_tables", side_effect=incomplete),
            self.assertRaisesRegex(ValueError, "version 1.3"),
        ):
            prepare_pd_commands(self.output, self.commands, self.env, 8)
        self.assertFalse(self.output.exists())

    def test_cancellation_does_not_start_probes(self):
        with (
            patch.object(pd_hixl_tool, "run_hixl_tool", side_effect=KeyboardInterrupt),
            patch.object(pd_hixl_tool, "generate_probe_tables") as probes,
            self.assertRaises(KeyboardInterrupt),
        ):
            prepare_pd_commands(self.output, self.commands, self.env, 8)
        probes.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_cli_diagnostics_are_scoped_to_the_child(self):
        self.env["ASCEND_MODULE_LOG_LEVEL"] = "ACL=1:GE=2"
        original = self.env.copy()
        logs = self.output.parent / "plogs"
        stdbuf = self.output.parent / "stdbuf"
        stdbuf.touch(mode=0o755)
        with (
            patch.object(hixl_diagnostics, "mkdtemp", return_value=str(logs)),
            patch("subprocess.run", side_effect=FileNotFoundError),
            patch("subprocess.Popen") as spawn,
        ):
            child = spawn.return_value.__enter__.return_value
            child.wait.return_value = 0
            child.poll.return_value = 0
            hixl_diagnostics.run_hixl_tool([str(self.tool)], directory=self.output, env=self.env, timeout=10)
        self.assertEqual(self.env, original)
        self.assertEqual(spawn.call_args.args[0], [str(stdbuf), "-oL", "-eL", str(self.tool)])
        env = spawn.call_args.kwargs["env"]
        self.assertEqual(env["ASCEND_MODULE_LOG_LEVEL"], "ACL=1:GE=0")
        self.assertEqual(env["ASCEND_SLOG_PRINT_TO_STDOUT"], "0")
        self.assertEqual(env["ASCEND_PROCESS_LOG_PATH"], str(logs))
        child.kill.assert_not_called()

    def test_container_probe_uses_dcmi_path_and_keeps_cgroup_private(self):
        proc = self.output.parent / "proc"
        (proc / "self").mkdir(parents=True)
        command = ["/usr/bin/systemd-detect-virt", "-c"]
        for cgroup, marker in (("docker/abc", True), ("Docker-abc.scope", True), ("kubepods/abc", False)):
            (proc / "self/cgroup").write_text(f"0::/{cgroup}\n")
            with (
                self.subTest(cgroup=cgroup),
                patch.object(hixl_diagnostics, "_PROC", proc),
                patch("subprocess.run", return_value=subprocess.CompletedProcess(command, 1)) as run,
                redirect_stdout(io.StringIO()) as log,
            ):
                hixl_diagnostics._log_container(self.env)
                self.assertIn(f"docker_marker={marker}", log.getvalue())
                self.assertNotIn(cgroup, log.getvalue())
                self.assertIn("systemd-detect-virt exit=1", log.getvalue())
                run.assert_called_once_with(command, env=self.env, timeout=10)

    def test_timeout_follows_children_of_worker_threads_before_debugging(self):
        proc = self.output.parent / "proc"
        for pid, tid, wait, children in [
            (10, 10, "do_wait", ""),
            (10, 11, "do_wait", "20 21"),
            (20, 20, "futex", "30"),
        ]:
            task = proc / str(pid) / "task" / str(tid)
            task.mkdir(parents=True)
            (task / "comm").write_text("hixl_tool\n")
            (task / "wchan").write_text(wait)
            (task / "children").write_text(children)
        (proc / "20/task/20/stack").write_text("futex_wait\n")
        # Both missing tasks and an unavailable debugger must leave the snapshot intact.
        with (
            patch.object(hixl_diagnostics, "_PROC", proc),
            patch("subprocess.run", side_effect=FileNotFoundError) as run,
            redirect_stdout(io.StringIO()) as log,
        ):
            hixl_diagnostics._log_timeout(10, self.env)
        self.assertIn("pid=10 tid=11 name=hixl_tool wchan=do_wait children=[20 21]", log.getvalue())
        self.assertIn("pid=20 tid=20 name=hixl_tool wchan=futex children=[30]", log.getvalue())
        self.assertIn("tid=20 kernel stack: futex_wait", log.getvalue())
        self.assertIn("Cannot list tasks for pid=21", log.getvalue())
        self.assertIn("Cannot list tasks for pid=30", log.getvalue())
        self.assertIn("attach 20", run.call_args.args[0])
        self.assertNotIn("attach 21", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0].count("thread apply all bt 20"), 2)

    def test_cli_reports_errors_and_stops_timed_out_process_group(self):
        for error in (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            directory = self.output / error.__name__
            directory.mkdir(parents=True)
            partial_table = directory / "local_comm_res_0_25.json"
            partial_table.touch()
            with (
                self.subTest(error=error),
                patch.object(hixl_diagnostics, "mkdtemp", side_effect=PermissionError),
                patch("subprocess.run", side_effect=FileNotFoundError) as diagnostics,
                patch("subprocess.Popen") as spawn,
                patch("os.killpg") as kill,
                redirect_stdout(io.StringIO()) as log,
            ):
                child = spawn.return_value.__enter__.return_value
                child.pid = 12345
                if error is subprocess.TimeoutExpired:
                    child.wait.side_effect = subprocess.TimeoutExpired("hixl_tool", 10)
                    child.poll.return_value = None
                else:
                    child.wait.return_value = child.poll.return_value = 1
                with self.assertRaises(error):
                    hixl_diagnostics.run_hixl_tool([str(self.tool)], directory=directory, env=self.env, timeout=10)
                self.assertIn(partial_table.name, log.getvalue())
                self.assertEqual(spawn.call_args.kwargs["env"]["ASCEND_SLOG_PRINT_TO_STDOUT"], "1")
                if error is subprocess.TimeoutExpired:
                    self.assertTrue(any(str(child.pid) in call.args[0] for call in diagnostics.call_args_list))
                    self.assertTrue(spawn.call_args.kwargs["start_new_session"])
                    kill.assert_called_once_with(child.pid, signal.SIGKILL)
                else:
                    kill.assert_not_called()

    def test_invalid_allocation(self):
        for mask in ("0,1,2,3", "0,1,2,3,4,5,6,6"):
            env = {**self.env, "ASCEND_RT_VISIBLE_DEVICES": mask}
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "distinct visible"):
                prepare_pd_commands(self.output, self.commands, env, 8)
