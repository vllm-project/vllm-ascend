# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for single-node Flash PD endpoint discovery."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.e2e.common.glm53flash_comm_res import read_endpoints


def endpoint(index, comm_id, dst_eid, plane=""):
    return (
        f"LogEndpointList:  [{index}] protocol=ub_ctp, comm_id={comm_id}, placement=device, "
        f"plane={plane}, dst_eid={dst_eid}, net_instance_id=superpod_0\n"
    )


class TestFlashPDEndpoints(unittest.TestCase):
    def read_log(self, text):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "probe.log").write_text(text, encoding="utf-8")
            return read_endpoints(root)

    def test_mesh_with_switch_plane_endpoint(self):
        for plane in ("plane_pg_0", "plane_pg_1"):
            with self.subTest(plane=plane):
                mixed = endpoint(0, "a", "b") + endpoint(1, "pg", "", plane) + endpoint(2, "c", "d")
                pairs = [(entry["comm_id"], entry["dst_eid"]) for entry in self.read_log(mixed)]
                self.assertEqual(pairs, [("a", "b"), ("c", "d")])

    def test_reject_incomplete_discovery(self):
        switch_plane = endpoint(0, "pg", "", "plane_pg_0")
        for log in (
            switch_plane,
            endpoint(0, "a", "b") + endpoint(1, "c", ""),
            endpoint(0, "a", "b") + endpoint(1, "c", "", "unknown"),
            switch_plane + endpoint(2, "a", "b"),
            switch_plane + endpoint(0, "a", "b"),
        ):
            with self.subTest(log=log), self.assertRaises(AssertionError):
                self.read_log(log)
