# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Regression tests for the ``req_id`` path sanitization added by #25236.

Client-controlled request ids (e.g. the OpenAI ``X-Request-Id`` header) must
never create directories or files outside the configured ``dump_root`` /
``report_dir``. These tests pin the single-component sanitization contract
and the root-containment guarantee without importing the NPU-bound runtime
guard package.
"""

import hashlib
import unittest
from pathlib import Path

from vllm_ascend.observability.runtime_guard.safe_paths import (
    safe_filename,
    safe_req_segment,
    safe_subdir,
)


class TestSafeReqSegment(unittest.TestCase):
    def test_empty_and_dot_only_values_map_to_unknown(self):
        for raw in ("", None, "   ", "\x00", "...", "..", "."):
            with self.subTest(raw=raw):
                self.assertEqual(safe_req_segment(raw), "unknown")

    def test_separator_only_values_become_underscore_runs(self):
        for raw in ("/", "//", "\\", "/\\/"):
            with self.subTest(raw=raw):
                segment = safe_req_segment(raw)
                self.assertTrue(all(c == "_" for c in segment))

    def test_separators_are_collapsed_into_single_component(self):
        self.assertEqual(safe_req_segment("chatcmpl-x/y/z"), "chatcmpl-x_y_z")
        # Windows separators and mixed separators cannot split the segment.
        self.assertEqual(safe_req_segment("a\\b\\c"), "a_b_c")
        self.assertEqual(safe_req_segment("a/b\\c"), "a_b_c")
        segment = safe_req_segment("../..")
        self.assertNotIn("/", segment)
        self.assertNotIn("\\", segment)
        self.assertNotEqual(segment, "..")

    def test_parent_segments_cannot_survive_as_components(self):
        # ``..`` only escapes as a full component; the sanitizer strips it.
        for raw in ("..", "...", "....", ".", "a..b"):
            with self.subTest(raw=raw):
                segment = safe_req_segment(raw)
                self.assertNotIn(segment, ("..", "."))
                resolved = Path("/root") / segment
                self.assertIn(Path("/root").resolve(), list(resolved.parents) + [resolved])
        # The classic traversal payload is flattened into one dotted token.
        self.assertEqual(safe_req_segment("../../etc/passwd"), "_.._etc_passwd")

    def test_windows_device_names_are_defused(self):
        for raw in ("CON", "con.log", "COM1", "LPT9", "AUX.txt"):
            with self.subTest(raw=raw):
                segment = safe_req_segment(raw)
                head = segment.split(".", 1)[0].upper()
                self.assertNotIn(head, ("CON", "PRN", "AUX", "NUL", "COM1", "LPT9"))

    def test_disallowed_bytes_are_replaced(self):
        # Control bytes and Windows-illegal filename characters fold to ``_``.
        self.assertEqual(safe_req_segment("a\x01b"), "a_b")
        self.assertEqual(safe_req_segment("a\x7fb"), "a_b")
        for raw, expect in (
            ("a|b?c", "a_b_c"),
            ("a<b", "a_b"),
            ("a>b", "a_b"),
            ('a"b', "a_b"),
            ("a:b", "a_b"),
            ("a*b", "a_b"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(safe_req_segment(raw), expect)
        # CJK ids survive untouched (valid Windows path characters).
        self.assertEqual(safe_req_segment("请求-001"), "请求-001")

    def test_long_ids_keep_prefix_and_digest_tail(self):
        long_id = "chatcmpl-" + "x" * 200
        segment = safe_req_segment(long_id)
        self.assertLessEqual(len(segment), 120)
        # The digest tail is derived from the raw value, so two ids sharing a
        # long prefix still resolve to different directories.
        other = "chatcmpl-" + "x" * 199 + "y"
        self.assertNotEqual(safe_req_segment(long_id), safe_req_segment(other))
        # The digest is stable across calls and ends the segment.
        self.assertEqual(safe_req_segment(long_id), segment)
        digest = hashlib.sha256(long_id.encode("utf-8")).hexdigest()[:40]
        self.assertTrue(segment.endswith(digest))

    def test_segment_is_never_empty_and_never_starts_with_dot(self):
        for raw in ("", "...", ".../x", "....", "a", "a/b", "..\\..", "c" * 500):
            with self.subTest(raw=raw):
                segment = safe_req_segment(raw)
                self.assertTrue(segment)
                self.assertFalse(segment.startswith("."))
                self.assertFalse(segment.endswith("."))
                self.assertNotIn("/", segment)
                self.assertNotIn("\\", segment)
                self.assertNotIn("\x00", segment)


class TestSafeSubdir(unittest.TestCase):
    def test_resolves_inside_root_with_clean_id(self):
        result = safe_subdir("/tmp/dump", "nan_loss", "chatcmpl-abc", "wave_3")
        base = Path("/tmp/dump").resolve()
        self.assertIn(base, list(result.parents) + [result])
        self.assertEqual(result.name, "wave_3")
        self.assertEqual(result.parent.name, "chatcmpl-abc")
        self.assertEqual(result.parent.parent.name, "nan_loss")

    def test_traversal_id_stays_inside_root(self):
        root = "/tmp/dump"
        result = safe_subdir(root, "nan_loss", "../../etc")
        base = Path(root).resolve()
        self.assertIn(base, list(result.parents) + [result])
        # The payload id becomes a single dotted token under the root.
        self.assertEqual(result.name, "_.._etc")
        self.assertNotEqual(result, Path("/etc").resolve())

    def test_dot_only_component_becomes_underscore(self):
        root = Path("/tmp/dump")
        result = safe_subdir(root, "unknown", "../..")
        # ``../..`` sanitizes to ``_``; the chain still stays inside the root.
        self.assertEqual(result, (root / "unknown" / "_").resolve())

    def test_relative_root_uses_cwd_for_containment(self):
        result = safe_subdir("dump_root", "t", "a/b")
        base = (Path.cwd() / "dump_root").resolve()
        self.assertIn(base, list(result.parents) + [result])
        self.assertEqual(result.name, "a_b")


class TestSafeFilename(unittest.TestCase):
    def test_name_is_sanitized_and_stays_inside_root(self):
        root = Path("/tmp/report/nan_loss")
        result = safe_filename(root, "chatcmpl-a/b", suffix="_pid1.json")
        self.assertEqual(result.name, "chatcmpl-a_b_pid1.json")
        self.assertIn(root.resolve(), list(result.parents) + [result])

    def test_traversal_name_does_not_escape(self):
        root = Path("/tmp/report")
        result = safe_filename(root, "..")
        self.assertEqual(result.name, "unknown")
        self.assertIn(root.resolve(), list(result.parents) + [result])

    def test_empty_name_maps_to_unknown(self):
        result = safe_filename("/tmp/report", "")
        self.assertEqual(result.name, "unknown")
        self.assertIn(Path("/tmp/report").resolve(), list(result.parents) + [result])


class TestReportFilenameContract(unittest.TestCase):
    """Pin the report.py filename pattern that #25236 made fail on ``/``.

    The old code built ``f"report_{stamp}_{req_id}_pid<pid>.json"``; with a
    ``/`` in ``req_id`` that string became a subdirectory path and the open
    raised ``FileNotFoundError``. The sanitized segment keeps the report a
    single file directly under the incident directory.
    """

    def test_report_name_with_traversal_req_id_stays_a_single_file(self):
        stamp = "20260101_000000_000"
        req_id = "../../etc/passwd"
        report_path = Path("/tmp/report/nan_loss") / f"report_{stamp}_{safe_req_segment(req_id)}_pid1.json"
        self.assertEqual(report_path.parent.name, "nan_loss")
        self.assertEqual(report_path.suffix, ".json")


if __name__ == "__main__":
    unittest.main()
