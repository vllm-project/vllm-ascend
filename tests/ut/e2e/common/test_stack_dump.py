# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for `tests.e2e.common.stack_dump`."""

import io
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from tests.e2e.common import stack_dump


def _only_py_spy(tool: str) -> str | None:
    """Pretend that only `py-spy` is installed."""
    return "/opt/py-spy" if tool == "py-spy" else None


def _dump_output(targets, **kwargs) -> str:
    output = io.StringIO()
    with redirect_stdout(output):
        stack_dump.dump_stacks(targets, **kwargs)
    return output.getvalue()


class DumpStacksTest(unittest.TestCase):
    @patch("tests.e2e.common.stack_dump.subprocess.run")
    @patch("tests.e2e.common.stack_dump.shutil.which", side_effect=lambda tool: f"/opt/{tool}")
    def test_each_tool_covers_every_target_before_the_next_tool_starts(self, which, run) -> None:
        def attach(command, **_):
            if command[0] == "/opt/py-spy":
                return subprocess.CompletedProcess(command, 0, "python frames", "")
            # A failed attach keeps the reason of the tool, for example a missing ptrace permission.
            return subprocess.CompletedProcess(command, 1, "", "ptrace: Operation not permitted")

        run.side_effect = attach

        output = _dump_output([(11, "dp0 Worker"), (12, "dp1 EngineCore")])

        headers = [line for line in output.splitlines() if line.startswith("[stack_dump] pid=")]
        self.assertEqual(
            headers,
            [
                "[stack_dump] pid=11 dp0 Worker [py-spy]",
                "[stack_dump] pid=12 dp1 EngineCore [py-spy]",
                "[stack_dump] pid=11 dp0 Worker [gdb]",
                "[stack_dump] pid=12 dp1 EngineCore [gdb]",
            ],
        )
        self.assertEqual(output.count("python frames"), 2)
        self.assertIn("<gdb exited with code 1>\nptrace: Operation not permitted", output)
        # Every tool is pointed at the process named in its header.
        self.assertEqual(run.call_args_list[0].args[0], ["/opt/py-spy", "dump", "--pid", "11"])
        self.assertEqual(run.call_args_list[2].args[0][:3], ["/opt/gdb", "-p", "11"])

    @patch("tests.e2e.common.stack_dump.subprocess.run")
    @patch("tests.e2e.common.stack_dump.shutil.which", side_effect=_only_py_spy)
    def test_each_tool_outcome_is_reported_as_such(self, which, run) -> None:
        failed = "<py-spy exited with code 1>\nattach failed"
        cases = [
            ((None, subprocess.CompletedProcess([], 0, "python frames", "")), "python frames"),
            ((None, subprocess.CompletedProcess([], 1, "", "attach failed")), failed),
            ((subprocess.TimeoutExpired([], 120), None), "<py-spy did not finish within 120s>"),
        ]
        for (error, result), expected in cases:
            with self.subTest(expected=expected):
                run.side_effect, run.return_value = error, result

                output = _dump_output([(11, "dp0 Worker")])

                self.assertIn(expected, output)
                self.assertEqual(output.count("<py-spy"), expected.count("<py-spy"))

    @patch("tests.e2e.common.stack_dump.subprocess.run")
    @patch("tests.e2e.common.stack_dump.shutil.which", return_value=None)
    def test_without_an_installed_tool_the_dump_says_so_and_runs_nothing(self, which, run) -> None:
        output = _dump_output([(11, "dp0 Worker")])

        self.assertIn("no stack dump tool is installed (py-spy, gdb)", output)
        run.assert_not_called()

    @patch("tests.e2e.common.stack_dump.time")
    @patch("tests.e2e.common.stack_dump.subprocess.run")
    @patch("tests.e2e.common.stack_dump.shutil.which", side_effect=lambda tool: f"/opt/{tool}")
    def test_the_time_budget_applies_to_each_tool_on_its_own(self, which, run, clock) -> None:
        run.return_value = subprocess.CompletedProcess([], 0, "frames", "")
        # The deadline, then one reading per target and tool.
        clock.monotonic.side_effect = [0.0, 0.0, 0.0, 0.0, 61.0]

        output = _dump_output([(11, "dp0 Worker"), (12, "dp1 Worker")], total_timeout=60.0)

        # A slow tool must not keep the fast one from reaching every process.
        self.assertIn("[stack_dump] pid=12 dp1 Worker [py-spy]", output)
        self.assertIn("[stack_dump] pid=11 dp0 Worker [gdb]", output)
        self.assertNotIn("[stack_dump] pid=12 dp1 Worker [gdb]", output)
        self.assertIn("60s budget exhausted; skipping gdb for the remaining 1", output)


class ProcessTreeTargetsTest(unittest.TestCase):
    @patch("tests.e2e.common.stack_dump.psutil.Process")
    def test_the_root_comes_first_followed_by_every_descendant(self, process) -> None:
        root, engine, worker = Mock(pid=11), Mock(pid=12), Mock(pid=13)
        root.name.return_value = "SpawnProcess-1"
        engine.name.return_value = "EngineCore_DP0"
        worker.name.return_value = "Worker_DP0_EP0"
        root.children.return_value = [engine, worker]
        process.return_value = root

        targets = stack_dump.process_tree_targets(11, "dp0")

        self.assertEqual(
            targets,
            [(11, "dp0 SpawnProcess-1"), (12, "dp0 EngineCore_DP0"), (13, "dp0 Worker_DP0_EP0")],
        )
        # The model worker is a grandchild of the DP worker process.
        root.children.assert_called_once_with(recursive=True)

    @patch("tests.e2e.common.stack_dump.psutil.Process")
    def test_a_worker_that_already_exited_is_skipped(self, process) -> None:
        process.side_effect = stack_dump.psutil.NoSuchProcess(11)

        self.assertEqual(stack_dump.process_tree_targets(11, "dp0"), [])

    @patch("tests.e2e.common.stack_dump.psutil.Process")
    def test_a_descendant_that_exits_while_being_listed_is_left_out(self, process) -> None:
        root, exited, alive = Mock(pid=11), Mock(pid=12), Mock(pid=13)
        root.name.return_value = "SpawnProcess-1"
        alive.name.return_value = "EngineCore_DP0"
        exited.name.side_effect = stack_dump.psutil.NoSuchProcess(12)
        root.children.return_value = [exited, alive]
        process.return_value = root

        self.assertEqual(
            stack_dump.process_tree_targets(11, "dp0"),
            [(11, "dp0 SpawnProcess-1"), (13, "dp0 EngineCore_DP0")],
        )


if __name__ == "__main__":
    unittest.main()
