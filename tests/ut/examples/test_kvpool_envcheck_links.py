"""CPU-only checks of the KV Pool link diagnostics."""

import unittest
from typing import Any, ClassVar
from unittest.mock import MagicMock, call, patch

from examples.kvpool_envcheck import kvpool_envcheck as checker


class LinkTests(unittest.TestCase):
    rules: ClassVar[dict[str, dict[str, Any]]]

    @classmethod
    def setUpClass(cls):
        cls.rules = {rule["id"]: rule for rule in checker.load_catalog(checker.DEFAULT_CATALOG)["rules"]}

    def test_roce_packets_and_static_failure(self):
        discovery = "| NPU   Name | Health |\n| 1     910B4-1 | OK |\n| 2     910B4-1 | OK |"
        for link_up in (True, False):
            states = [
                {
                    "npu_id": i,
                    "ip": f"10.0.0.{i}",
                    "mtu": 8192,
                    "netmask": "255.255.255.0",
                    "ok": i == 1 or link_up,
                    "failures": [] if i == 1 or link_up else ["Link=DOWN"],
                }
                for i in (1, 2)
            ]
            with (
                self.subTest(link_up=link_up),
                patch.object(checker, "find_hccn_tool", return_value="/driver/hccn_tool"),
                patch.object(checker, "run_cmd", return_value=(0, discovery, "")),
                patch.object(checker, "probe_roce_npu_state", side_effect=states),
                patch.object(checker, "read_roce_error_counters", return_value={"rc": 0, "counters": {}}) as counters,
                patch.object(checker, "run_roce_ping", return_value={"ok": True}) as ping,
            ):
                probe = checker.probe_roce_diagnostics(
                    "A2",
                    "memcache",
                    self.rules["ROCE-001"]["parameters"],
                    {**self.rules["ROCE-002"]["parameters"], "timeout_seconds": 9},
                )
                self.assertEqual(probe["link"]["ok"], link_up)
                self.assertEqual(probe["local"]["executed"], link_up)
                if link_up:
                    self.assertTrue(probe["local"]["ok"])
                    self.assertCountEqual(
                        ping.call_args_list,
                        [
                            call("/driver/hccn_tool", 1, 2, "10.0.0.2", 8160, 9, 0.0),
                            call("/driver/hccn_tool", 2, 1, "10.0.0.1", 8160, 9, 0.0),
                        ],
                    )
                else:
                    ping.assert_not_called()
                    counters.assert_not_called()
                    record = checker.evaluate_roce_local(self.rules["ROCE-002"], {"roce_diagnostics": probe})
                    self.assertEqual(record["status"], "NOT_EXECUTED")
                    self.assertFalse(record["blocking"])

    def test_hccs_probe_passes_static_and_protects_busy_devices(self):
        npu_output = """\
| NPU   Name                | Health        | Power(W) |
| Chip  Phy-ID              | Bus-Id        | AICore(%) |
| 0     Ascend910           | OK            | 100.0 |
| 0     0                   | 0000:01:00.0  | 0 |
| 0     Ascend910           | OK            | - |
| 1     1                   | 0000:02:00.0  | 0 |
| 1     Ascend910           | OK            | 100.0 |
| 0     2                   | 0000:03:00.0  | 0 |
| 1     Ascend910           | OK            | - |
| 1     3                   | 0000:04:00.0  | 0 |
| NPU     Chip              | Process id    | Process name       | Process memory(MB) |
| 0       0                 | 1234          | python3            | 1024               |
"""
        topo_output = """\
          Phy-ID0 Phy-ID1 Phy-ID2 Phy-ID3
Phy-ID0  X       SIO     HCCS_SW HCCS_SW
Phy-ID1  SIO     X       HCCS_SW HCCS_SW
Phy-ID2  HCCS_SW HCCS_SW X       SIO
Phy-ID3  HCCS_SW HCCS_SW SIO     X
"""
        state = """hccs health status : OK
hccs lane mode : [4]
hccs link lane list : [1111]
hccs link speed : [224]
hccs retry count : [3]
hccs error count : [0]
hccs first error lane : NA"""
        outputs = [npu_output, state, state, state, state, topo_output]
        with (
            patch.object(checker, "run_cmd", side_effect=[(0, output, "") for output in outputs]),
            patch.object(checker, "run_hccs_collective") as collective,
        ):
            probe = checker.probe_hccs_diagnostics(
                "A3", "memcache", self.rules["HCCS-001"]["parameters"], self.rules["HCCS-002"]["parameters"]
            )
        self.assertTrue(probe["static"]["ok"])
        self.assertEqual(probe["static"]["topology_relation_counts"], {"SIO": 4, "HCCS_SW": 8})
        collective.assert_not_called()
        self.assertEqual(probe["dynamic"]["failure_kind"], "devices_busy")
        record = checker.evaluate_hccs_dynamic(self.rules["HCCS-002"], {"hccs_diagnostics": probe})
        self.assertEqual(record["status"], "NOT_EXECUTED")
        self.assertEqual(checker.result_exit_code([record]), 20)

    def test_hccs_dynamic_static_failure_is_not_duplicate_blocker(self):
        probe = {
            "static": {"ok": False, "failure_kind": "link", "device_pairs": [], "error": "link failed"},
            "dynamic": {"ok": False, "executed": False, "failure_kind": "static_check_failed", "error": "not run"},
        }
        static = checker.evaluate_hccs_static(self.rules["HCCS-001"], {"hccs_diagnostics": probe})
        dynamic = checker.evaluate_hccs_dynamic(self.rules["HCCS-002"], {"hccs_diagnostics": probe})
        self.assertEqual(static["status"], "BLOCK")
        self.assertEqual(dynamic["status"], "NOT_EXECUTED")
        self.assertFalse(dynamic["blocking"])
        self.assertEqual(checker.build_summary([static, dynamic], 20)["blocking_count"], 1)

    def test_hccs_probe_runs_dynamic_test_only_after_static_pass_and_idle(self):
        npu_output = """\
| NPU   Name                | Health        | Power(W) |
| Chip  Phy-ID              | Bus-Id        | AICore(%) |
| 0     Ascend910           | OK            | 100.0 |
| 0     0                   | 0000:01:00.0  | 0 |
| 0     Ascend910           | OK            | - |
| 1     1                   | 0000:02:00.0  | 0 |
| NPU     Chip              | Process id    | Process name       | Process memory(MB) |
| No running processes found in NPU 0 |
"""
        topo_output = """\
          Phy-ID0 Phy-ID1
Phy-ID0  X       SIO
Phy-ID1  SIO     X
"""
        before = [{"npu_id": 0, "chip_id": chip, "retry_count": [5], "error_count": [1]} for chip in (0, 1)]
        for new_retries, status in ((0, "PASS"), (1, "BLOCK")):
            after = [{**before[0], "retry_count": [5 + new_retries]}, before[1]]
            with (
                self.subTest(new_retries=new_retries),
                patch.object(checker, "run_cmd", side_effect=[(0, npu_output, ""), (0, topo_output, "")]),
                patch.object(checker, "query_hccs_states", side_effect=[(before, [], False), (after, [], False)]),
                patch.object(checker, "run_hccs_collective", return_value={"ok": True, "rc": 0}) as collective,
            ):
                probe = checker.probe_hccs_diagnostics(
                    "A3", "mooncake", self.rules["HCCS-001"]["parameters"], self.rules["HCCS-002"]["parameters"]
                )
                collective.assert_called_once()
                self.assertTrue(probe["static"]["ok"])
                self.assertEqual(probe["dynamic"]["error_counters"]["deltas"]["0:0"]["retry_count"], [new_retries])
                record = checker.evaluate_hccs_dynamic(self.rules["HCCS-002"], {"hccs_diagnostics": probe})
                self.assertEqual(record["status"], status)

    def test_hccs_interrupt_terminates_test_process_group(self):
        process = MagicMock()
        process.pid = 4321
        process.communicate.side_effect = [KeyboardInterrupt(), ("", "")]
        with (
            patch.object(checker.subprocess, "Popen", return_value=process),
            patch.object(checker.os, "killpg") as kill_mock,
            self.assertRaises(KeyboardInterrupt),
        ):
            checker.run_hccs_collective(checker.ROOT / "artifacts/hccs_test_a3.py", 2, 1024, 1, 10)
        kill_mock.assert_called_once_with(4321, checker.signal.SIGTERM)

    def test_roce_counter_delta_belongs_to_dynamic_data_path(self):
        probe = {
            "hardware": "A2",
            "backend": "memcache",
            "available_npu_ids": [0, 1],
            "npu_states": [],
            "link": {"ok": True, "failure_kind": None, "error": None},
            "local": {
                "ok": False,
                "executed": True,
                "failure_kind": "data_path",
                "packet_size": 8160,
                "direction_count": 2,
                "directions": [],
                "error_counters": {"before": {}, "after": {}, "deltas": {"0": {"mac_rx_fcs_err_pkt_num": 1}}},
                "error": "NPU 0 mac_rx_fcs_err_pkt_num increased by 1",
            },
        }
        link = checker.evaluate_roce_link(self.rules["ROCE-001"], {"roce_diagnostics": probe})
        local = checker.evaluate_roce_local(self.rules["ROCE-002"], {"roce_diagnostics": probe})
        self.assertEqual(link["status"], "PASS")
        self.assertNotIn("error_counters", link["evidence"])
        self.assertEqual(local["status"], "BLOCK")
        self.assertEqual(local["evidence"]["error_counters"]["deltas"]["0"]["mac_rx_fcs_err_pkt_num"], 1)
        self.assertIn("new error counters=1", local["detail"])

    def test_roce_near_mtu_ping_distinguishes_command_and_network_failures(self):
        for rc, output, failure in (
            (0, "device 1 PING 10.30.126.23\n3 packets transmitted, 3 received, 0.00% packet loss", None),
            (4, "[ hccn_tool -i devid -ping ] needs the following parameters:", "command"),
            (0, "3 packets transmitted, 2 received, 33.33% packet loss", "connectivity"),
        ):
            with (
                self.subTest(output=output),
                patch.object(checker, "run_cmd", return_value=(rc, output, "")) as command,
            ):
                result = checker.run_roce_ping("/driver/hccn_tool", 1, 2, "10.30.126.23", 8160)
                self.assertEqual(result["ok"], failure is None)
                self.assertEqual(result["failure_kind"], failure)
                command.assert_called_once_with(
                    ["/driver/hccn_tool", "-i", "1", "-ping", "-g", "address", "10.30.126.23", "pkt", "8160"],
                    timeout=15,
                )
