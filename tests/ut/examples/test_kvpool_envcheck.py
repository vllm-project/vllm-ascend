"""Behavioral tests for the standalone KV Pool environment checker."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock, patch

from examples.kvpool_envcheck import kvpool_envcheck as checker


class EnvcheckTests(unittest.TestCase):
    catalog: ClassVar[dict[str, Any]]
    rules: ClassVar[dict[str, dict[str, Any]]]

    @classmethod
    def setUpClass(cls):
        cls.catalog = checker.load_catalog(checker.DEFAULT_CATALOG)
        cls.rules = {rule["id"]: rule for rule in cls.catalog["rules"]}

    def test_hardware_identification(self):
        for name, dies, expected in (
            ("910B4-1", 1, "A2"),
            ("Ascend910", 2, "A3"),
            ("Ascend910", 1, None),
            ("950DT", 1, "A5"),
            ("950PR", 1, "A5"),
            ("Ascend310P", 1, None),
        ):
            rows = ["| NPU   Name | Health |"]
            for chip in range(dies):
                rows.extend([f"| 0     {name} | OK |", f"| {chip}     {chip} | 0000:01:00.0 | 0 |"])
            with (
                self.subTest(name=name, dies=dies),
                patch.object(checker, "run_cmd", return_value=(0, "\n".join(rows), "")),
            ):
                self.assertEqual(checker.probe_hardware(self.catalog["hardware_identification"])["model"], expected)

    def test_catalog_routes_feature_and_link_rules(self):
        def ids(hardware, backend, link, mode="single-node", ssd=False):
            return {
                r["id"]
                for r in self.rules.values()
                if checker.applies(r, hardware, backend, link, mode) and checker.feature_applies(r, ssd)
            }

        normal = ids("A3", "memcache", "hccs")
        self.assertTrue({"DEP-MEMCACHE-001", "DEP-MEMCACHE-002", "HCCS-001", "HCCS-002"} <= normal)
        self.assertTrue(normal.isdisjoint({"LINGQU-001", "ROCE-001", "KERNEL-001", "SSD-001"}))
        self.assertEqual(ids("A3", "memcache", "hccs", ssd=True), normal | {"SSD-001"})
        self.assertTrue({"LINGQU-001", "KERNEL-001"} <= ids("A3", "memcache", "hccs", "multi-node"))
        a5 = ids("A5", "yuanrong", "ub", "multi-node")
        self.assertTrue({"DEP-YUANRONG-001", "YUANRONG-MEM-001", "A5-UB-001", "A5-PING-001"} <= a5)
        self.assertTrue(a5.isdisjoint({"A5-SECVERIFY-001", "A5-HUGEPAGE-001", "SSD-001"}))

    def test_a2_memcache_catalog_routes_and_ssd_feature(self):
        def ids(mode="single-node", ssd=False):
            return {
                rule["id"]
                for rule in self.rules.values()
                if checker.applies(rule, "A2", "memcache", "roce", mode) and checker.feature_applies(rule, ssd)
            }

        expected = {
            "CANN-001",
            "DEP-MEMCACHE-001",
            "DEP-MEMCACHE-002",
            "DOCKER-001",
            "HDK-001",
            "MEM-001",
            "ROCE-001",
            "ROCE-002",
        }
        self.assertEqual(ids(), expected)
        self.assertEqual(ids(ssd=True), expected | {"SSD-001"})
        self.assertEqual(ids(mode="multi-node"), expected)
        self.assertEqual(ids(mode="multi-node", ssd=True), expected | {"SSD-001"})
        self.assertTrue(expected.isdisjoint({"HCCS-001", "HCCS-002", "LINGQU-001", "KERNEL-001"}))
        self.assertTrue(
            expected.isdisjoint({rule_id for rule_id in self.rules if rule_id.startswith(("A5-", "YUANRONG-"))})
        )

    def test_a2_memcache_hdk_requirement(self):
        for version, status in (("25.4.9", "BLOCK"), ("25.5", "PASS"), (None, "BLOCK")):
            with self.subTest(version=version):
                probe = {"hardware": "A2", "backend": "memcache", "version": version}
                result = checker.evaluate_hdk_requirement(self.rules["HDK-001"], {"hdk": probe})
                self.assertEqual(result["status"], status)
                self.assertEqual(result["evidence"]["minimum_version"], "25.5.0")

    def test_a2_memcache_static_hugepage_evaluation(self):
        cases = [
            (
                "pass",
                {"HugePages_Total": "16", "HugePages_Free": "12", "HugePages_Rsvd": "2", "Hugepagesize": "2048 kB"},
                "PASS",
                "capacity",
                False,
            ),
            (
                "shortage",
                {"HugePages_Total": "16", "HugePages_Free": "4", "HugePages_Rsvd": "2", "Hugepagesize": "2048 kB"},
                "BLOCK",
                "capacity",
                True,
            ),
            (
                "wrong-page-size",
                {"HugePages_Total": "16", "HugePages_Free": "12", "HugePages_Rsvd": "2", "Hugepagesize": "1048576 kB"},
                "BLOCK",
                "capability",
                False,
            ),
        ]
        for name, meminfo, expected_status, failure_kind, has_shortage in cases:
            with self.subTest(case=name), patch.object(checker, "read_proc_meminfo", return_value=meminfo):
                probe = checker.probe_a2_static_hugepages(16)
                result = checker.evaluate_memory_scan(self.rules["MEM-001"], {"memory_scan": probe})
            self.assertEqual(result["status"], expected_status)
            self.assertEqual(probe["failure_kind"], None if expected_status == "PASS" else failure_kind)
            self.assertIn("Method=2MB static huge pages", result["detail"])
            if has_shortage:
                self.assertIn("shortage 12MB", result["remediation"]["description"])
                self.assertIn("HugePages", result["remediation"]["description"])
            elif expected_status == "PASS":
                self.assertEqual(
                    result["remediation"]["description"], self.rules["MEM-001"]["remediation"]["description"]
                )
            else:
                self.assertIn("Hugepagesize=2048kB", result["remediation"]["description"])

    def test_versions_at_minimum_and_without_evidence(self):
        for rule_id, probe_name, field, below, minimum in (
            ("CANN-001", "hdk", "cann_version", "9.0.9", "9.1.0"),
            ("DEP-MOONCAKE-002", "glibc", "version", "2.34", "2.35"),
        ):
            for value, status in ((below, "BLOCK"), (minimum, "PASS"), (None, "BLOCK")):
                with self.subTest(rule=rule_id, value=value):
                    result = checker.evaluate_version(self.rules[rule_id], {probe_name: {field: value}})
                    self.assertEqual(result["status"], status)
        for hardware, backend, below, minimum in (
            ("A2", "mooncake", "25.4.9", "25.5"),
            ("A3", "yuanrong", "25.4.9", "25.5"),
            ("A5", "memcache", "25.5.9", "25.6"),
        ):
            for value, status in ((below, "BLOCK"), (minimum, "PASS"), (None, "BLOCK")):
                with self.subTest(hardware=hardware, backend=backend, hdk=value):
                    probe = {"hardware": hardware, "backend": backend, "version": value}
                    result = checker.evaluate_hdk_requirement(self.rules["HDK-001"], {"hdk": probe})
                    self.assertEqual(result["status"], status)

    def test_backend_package_versions(self):
        for rule_id, package, below, minimum in (
            ("DEP-MEMCACHE-001", "memfabric-hybrid", "1.2.9", "1.3.0"),
            ("DEP-MEMCACHE-002", "memcache-hybrid", "1.3.0rc1", "1.3.0"),
            ("DEP-MOONCAKE-001", "mooncake-transfer-engine-npu", "0.3.11", "0.3.11.post1"),
        ):
            for value, status in ((None, "BLOCK"), (below, "BLOCK"), (minimum, "PASS")):
                with self.subTest(package=package, value=value):
                    probes = {
                        "package_versions": {"versions": {package: value}},
                        "hdk": {
                            "hardware": "A2",
                            "backend": "mooncake" if rule_id == "DEP-MOONCAKE-001" else "memcache",
                            "version": "25.5",
                        },
                    }
                    self.assertEqual(checker.evaluate_package_version(self.rules[rule_id], probes)["status"], status)

    def test_hugepage_capacity_and_optional_yuanrong_hugetlb(self):
        for free, reserved, size, expected in (
            (8, 4, 2048, True),
            (8, 5, 2048, False),
            (8, 9, 2048, False),
            (9, 0, 2048, False),
            (8, None, 2048, False),
            (8, 0, 1048576, False),
        ):
            meminfo = {"HugePages_Total": "8", "HugePages_Free": str(free), "Hugepagesize": f"{size} kB"}
            if reserved is not None:
                meminfo["HugePages_Rsvd"] = str(reserved)
            with self.subTest(meminfo=meminfo), patch.object(checker, "read_proc_meminfo", return_value=meminfo):
                a2 = checker.probe_a2_static_hugepages(8)
                yr = checker.probe_yuanrong_memory_capacity(8)
                self.assertEqual(a2["ok"], expected)
                self.assertEqual(yr["ok"], expected)
                result = checker.evaluate_yuanrong_memory(self.rules["YUANRONG-MEM-001"], {"yuanrong_memory": yr})
                self.assertEqual(result["status"], "PASS" if expected else "WARN")
                self.assertFalse(result["blocking"])
                if not expected:
                    self.assertIn("--enable_huge_tlb", result["remediation"]["description"])

    def test_a5_signature_verification(self):
        for mode, errors, status in ((0, [], "PASS"), (1, [], "BLOCK"), (0, ["query failed"], "MANUAL_REQUIRED")):
            with self.subTest(mode=mode, errors=errors):
                evidence = {"states": [{"npu_id": 0, "enable": True, "mode": mode}], "errors": errors}
                result = checker.evaluate_a5_secverify(self.rules["A5-SECVERIFY-001"], {"a5_secverify": evidence})
                self.assertEqual(result["status"], status)

    def test_hccn_discovery_skips_directories_and_non_executables(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidates = [root / name / "driver/tools/hccn_tool" for name in ("directory", "disabled", "enabled")]
            candidates[0].mkdir(parents=True)
            for path, mode in zip(candidates[1:], (0o644, 0o755)):
                path.parent.mkdir(parents=True)
                path.touch(mode=mode)
                path.chmod(mode)
            # Redirect the default path too, so a host driver cannot satisfy the probe.
            original_find = checker._find_executable

            def find_in_temp(default, relatives):
                return original_find(root / "missing", relatives)

            with (
                patch.object(checker.shutil, "which", return_value=None),
                patch.object(checker, "_find_executable", side_effect=find_in_temp),
                patch.object(checker, "_candidate_roots", return_value=[p.parents[2] for p in candidates]),
            ):
                self.assertEqual(checker.find_hccn_tool(), str(candidates[2]))
                candidates[2].unlink()
                self.assertIsNone(checker.find_hccn_tool())

    def test_yuanrong_runtime_diagnostics(self):
        for import_rc, dscli, status in ((0, "/bin/dscli", "PASS"), (1, "/bin/dscli", "BLOCK"), (0, None, "BLOCK")):
            with (
                self.subTest(import_rc=import_rc, dscli=dscli),
                patch.object(checker.importlib.metadata, "version", return_value="1.0"),
                patch.object(checker.shutil, "which", return_value=dscli),
                patch.object(
                    checker,
                    "run_cmd",
                    side_effect=[(import_rc, "startup message", "ImportError: missing yr"), (0, "1.0", "")],
                ),
            ):
                probe = checker.probe_yuanrong_runtime()
                record = checker.evaluate_yuanrong_runtime(self.rules["DEP-YUANRONG-001"], {"yuanrong_runtime": probe})
                self.assertEqual(record["status"], status)
                if import_rc:
                    self.assertEqual(probe["import_output"], "ImportError: missing yr")

    def test_yuanrong_runtime_requires_placement_policy(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, PYTHONPATH=temp),
            patch.object(checker.importlib.metadata, "version", return_value="1.0"),
            # Use Python's --version as a working dscli stand-in.
            patch.object(checker.shutil, "which", return_value=sys.executable),
        ):
            sdk = Path(temp) / "yr" / "datasystem"
            sdk.mkdir(parents=True)
            (sdk.parent / "__init__.py").touch()
            (sdk / "__init__.py").touch()
            (sdk / "hetero_client.py").write_text("HeteroClient = object\n")
            (sdk / "object_client.py").write_text("WriteMode = object\n")
            rule = self.rules["DEP-YUANRONG-001"]
            for policy, status in (("", "BLOCK"), ("DataPlacementPolicy = object\n", "PASS")):
                with self.subTest(status=status):
                    (sdk / "kv_client.py").write_text("ExistenceOpt = SetParam = object\n" + policy)
                    probe = checker.probe_yuanrong_runtime()
                    record = checker.evaluate_yuanrong_runtime(rule, {"yuanrong_runtime": probe})
                    self.assertEqual(record["status"], status)
                    if not policy:
                        self.assertIn("DataPlacementPolicy", record["detail"])

    def test_ssd_device_safety(self):
        with tempfile.NamedTemporaryFile() as disk:
            path = Path(disk.name)
            child = {"type": "part", "path": str(path) + "1", "pkname": path.name}
            for backend in ("memcache", "mooncake"):
                for fields, ok, count in (
                    ({}, True, 0),
                    ({"children": [None, child]}, False, 1),
                    ({"mountpoints": ["/data"]}, False, 0),
                    ({"fstype": "ext4"}, False, 0),
                ):
                    device = {"path": str(path), "type": "disk", **fields}
                    with (
                        self.subTest(backend=backend, fields=fields),
                        patch.object(Path, "is_block_device", return_value=True),
                        patch.object(checker, "run_cmd", return_value=(0, json.dumps({"blockdevices": [device]}), "")),
                    ):
                        probe = checker.probe_ssd_storage(str(path), backend)
                        self.assertEqual((probe["ok"], probe["partition_count"]), (ok, count))
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(checker.probe_ssd_storage(directory, "mooncake")["ok"])
            self.assertFalse(checker.probe_ssd_storage(directory, "memcache")["ok"])

    def test_cli_default_is_read_only_with_a_repairable_warning(self):
        args = [
            "--hardware",
            "A5",
            "--backend",
            "memcache",
            "--link-type",
            "ub",
            "--deployment-mode",
            "multi-node",
            "--managed-memory-mb",
            "8",
        ]
        residual = {"node": 0, "page_size_kb": 2048, "configured_pages": 1}
        docker = dict.fromkeys(self.rules["A5-DOCKER-001"]["parameters"]["required_all"], True)
        evidence = {
            "a5_memory": {"ok": True, "available_memory_mb": 128},
            "a5_hugepages": {"evidence_complete": True, "residual_entries": [residual]},
            "hdk": {"hardware": "A5", "backend": "memcache", "version": "25.6", "cann_version": "9.1.0"},
            "a5_docker_prereqs": {**docker, "hccn_conf": True},
            "a5_secverify": {"states": [{"npu_id": 0, "enable": True, "mode": 0}]},
            "a5_ub": {"static": {"ok": True}, "urma": {"ok": True}, "peer_ping": {"requested": False}},
            "package_versions": {"versions": {"memfabric-hybrid": "1.3.0", "memcache-hybrid": "1.3.0"}},
        }
        probes = {key: Mock(return_value=value) for key, value in evidence.items()}
        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()),
            patch.object(checker, "is_docker_runtime", return_value=True),
            patch.object(checker, "probe_hardware", return_value={"model": "A5", "sources": []}),
            patch.dict(
                checker.PROBES,
                {**dict.fromkeys(checker.PROBES, Mock(side_effect=AssertionError("Unexpected probe"))), **probes},
            ),
            patch.object(checker, "execute_fix") as fix,
        ):
            self.assertEqual(checker.main([*args, "--output-dir", directory]), 10)
            fix.assert_not_called()
            for probe in probes.values():
                probe.assert_called_once()
            (result_path,) = Path(directory).glob("*.result.json")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            statuses = {row["id"]: row["status"] for row in result["check_results"]}
            self.assertEqual(statuses["A5-HUGEPAGE-001"], "WARN")
            self.assertEqual(statuses["A5-PING-001"], "NOT_EXECUTED")
            self.assertEqual(statuses["A5-URMA-001"], "PASS")
            self.assertEqual(result["repair"]["actions"], [])
            report = result_path.with_suffix("").with_suffix(".report.txt")
            self.assertIn(result["run_id"], report.read_text(encoding="utf-8"))

    def test_a3_scan_falls_back_and_repair_requires_root(self):
        primary = {"rc": 0, "total_available_mb": 4}
        fallback = {"rc": 0, "total_available_mb": 8}
        with patch.object(checker, "run_memory_scan", side_effect=[primary, fallback]) as scan:
            probe = checker.probe_a3_memory_scan(16)
        self.assertEqual([args.args[1] for args in scan.call_args_list], [1024, 2])
        self.assertEqual(probe["failure_kind"], "capacity")
        record = checker.evaluate_memory_scan(self.rules["MEM-001"], {"memory_scan": probe})
        context = checker.CheckContext("A3", "memcache", 16)
        for uid, status in ((1000, "FAILED"), (0, "SUCCESS")):
            with (
                self.subTest(uid=uid),
                patch.object(checker.os, "geteuid", return_value=uid),
                patch.object(checker, "run_cmd", return_value=(0, "", "")) as sync,
                patch.object(checker, "Path", autospec=True) as path,
                patch.object(
                    checker, "probe_memory_capacity", return_value={**probe, "ok": True, "available_memory_mb": 16}
                ) as rescan,
            ):
                records, actions = checker.execute_fix(self.catalog, context, [record])
                self.assertEqual(actions[0]["status"], status)
                if uid:
                    self.assertEqual(records, [record])
                    sync.assert_not_called()
                    path.assert_not_called()
                    rescan.assert_not_called()
                else:
                    self.assertEqual(records[0]["status"], "PASS")
                    sync.assert_called_once_with(["sync"], timeout=60)
                    path.assert_called_once_with("/proc/sys/vm/drop_caches")
                    path.return_value.write_text.assert_called_once_with("3\n", encoding="ascii")
                    rescan.assert_called_once_with("A3", 16)

    def test_a5_ub_topology_and_optional_peer(self):
        port = "| 0 | 0 | 400 | UB | UP | copper |"
        rules = [self.rules[key] for key in ("A5-UB-001", "A5-PING-001")]
        for relation, peer, ping, static_status, peer_status in (
            ("UB", None, None, "PASS", "NOT_EXECUTED"),
            ("ETH", None, None, "BLOCK", "NOT_EXECUTED"),
            ("UB", "::2", (0, "1 packet transmitted, 1 received, 0% packet loss", ""), "PASS", "PASS"),
            ("UB", "::2", (0, "1 packet transmitted, 0 received, 100% packet loss", ""), "PASS", "BLOCK"),
            ("UB", "::2", (1, "1 packet transmitted, 1 received, 0% packet loss", ""), "PASS", "BLOCK"),
            ("UB", "::2", (0, "no statistics", ""), "PASS", "BLOCK"),
        ):
            outputs = [
                "0 0 0 0 NPU\n1 0 1 0 NPU",
                f"NPU0 NPU1\nNPU0 X UB\nNPU1 {relation} X",
                port,
                port,
                "0 udma0 UB eid0 ::1 ACTIVE",
            ]
            replies = [(0, output, "") for output in outputs]
            if ping:
                replies.append(ping)
            context = checker.CheckContext("A5", "memcache", 8, link_type="ub", peer_eid=peer)
            with (
                self.subTest(relation=relation, peer=peer, ping=ping),
                patch.object(checker, "find_hccn_tool", return_value="/bin/hccn_tool"),
                patch.object(checker.shutil, "which", side_effect=lambda name: f"/bin/{name}"),
                patch.object(checker, "run_cmd", side_effect=replies),
            ):
                probes = {"a5_ub": checker.probe_a5_ub(context, rules)}
                self.assertEqual(checker.evaluate_a5_ub_static(rules[0], probes)["status"], static_status)
                record = checker.evaluate_a5_peer_ping(rules[1], probes)
                self.assertEqual(record["status"], peer_status)
                self.assertEqual(checker.result_exit_code([record]), 20 if peer_status == "BLOCK" else 0)

    def test_cli_rejects_invalid_scenarios_before_probing(self):
        for hardware, backend, link, extra in (
            ("A2", "memcache", "hccs", []),
            ("A3", "yuanrong", "roce", ["--ssd-offload"]),
            ("A5", "mooncake", "ub", ["--peer-eid", "peer"]),
            ("A2", "memcache", "roce", ["--ssd-path", "/dev/test"]),
        ):
            args = [
                "--hardware",
                hardware,
                "--backend",
                backend,
                "--link-type",
                link,
                "--managed-memory-mb",
                "16",
                "--deployment-mode",
                "single-node",
                *extra,
            ]
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                patch.object(checker, "is_docker_runtime", return_value=True),
                patch.object(checker, "probe_hardware") as detect,
                patch.object(checker, "collect_check_results") as collect,
            ):
                self.assertEqual(checker.main(args), 2)
                detect.assert_not_called()
                collect.assert_not_called()

    def test_a5_required_container_mounts(self):
        rule = self.rules["A5-DOCKER-001"]
        mounted = {key: True for key in rule["parameters"]["required_all"]}
        for missing in ("ummu_device", "uburma_device", "route_conf", "hccl_rootinfo", "urma_admin"):
            with self.subTest(missing=missing):
                probe = {**mounted, "hccn_conf": True, missing: False}
                result = checker.evaluate_docker_prereqs(rule, {"a5_docker_prereqs": probe})
                self.assertEqual(result["status"], "BLOCK")
                self.assertIn(missing, result["evidence"]["missing_required_all"])

    def test_kernel_version_for_a3_multinode_memcache(self):
        for mode, value, expected in (
            ("single-node", "5.10.0", "NOT_APPLICABLE"),
            ("multi-node", None, "BLOCK"),
            ("multi-node", "6.5.9", "BLOCK"),
            ("multi-node", "6.6.0", "PASS"),
        ):
            with self.subTest(mode=mode, kernel=value):
                result = checker.evaluate_kernel_requirement(
                    self.rules["KERNEL-001"], {"kernel": {"deployment_mode": mode, "value": value}}
                )
                self.assertEqual(result["status"], expected)
