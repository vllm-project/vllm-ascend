"""Standalone link-check regression tests; no live network or accelerator imports."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import check_md_links as checker


class LinkCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def report(self, entries):
        report = {key: {} for key in ("success_map", "error_map", "timeout_map", "excluded_map", "redirect_map")}
        report["detailed_stats"] = True
        for category, url, code in entries:
            status = {"text": str(code), "code": code} if code else {"text": "Timeout"}
            report[category].setdefault("targets.html", []).append({"url": url, "status": status})
        return report

    def test_rendered_links(self):
        text = """[link](https://example.com/a#fragment)
![image](https://example.com/image)
[ref][id]
[id]: https://example.com/reference

`https://example.com/code`
```html
<a href="https://example.com/fenced">code</a>
```
<!-- <a href="https://example.com/comment">comment</a> -->
<a href="https://example.com/html?a=1&amp;b=2">html</a>
"""
        self.assertEqual(
            checker.extract_urls(text),
            {
                "https://example.com/a",
                "https://example.com/image",
                "https://example.com/reference",
                "https://example.com/html?a=1&b=2",
            },
        )

    def test_sources_and_zh_exclusion(self):
        for name in ("docs/source/a.md", "docs/source/b.md", "docs/source/zh/c.md"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("[a](https://example.com/a)")
        links = checker.collect_links([str(self.root)], checker.Settings())
        self.assertEqual(len(links["https://example.com/a"]), 2)

    def test_exclusions(self):
        urls = [
            "https://deepwiki.com/a",
            "https://www.image-net.org/download.php",
            "http://localhost/a",
            "http://192.168.1.1/a",
            "https://example.com/${name}",
        ]
        self.assertTrue(all(link.status == "skipped" for link in checker.classify({url: ["a.md"] for url in urls})))
        for url in ("https://sub.deepwiki.com/a", "https://www.image-net.org/other"):
            self.assertEqual(checker.classify({url: ["a.md"]})[0].status, "pending")
        profile = "https://github.com/person"
        self.assertEqual(checker.classify({profile: ["docs/source/community/contributors.md"]})[0].status, "skipped")
        self.assertEqual(
            checker.classify({profile: ["docs/source/community/contributors.md", "other.md"]})[0].status, "pending"
        )

    def test_reference_matching(self):
        base = "https://github.com/vllm-project/vllm-ascend/"
        for path in ("pull/1", "issues/1/"):
            self.assertEqual(checker.reference_number(base + path), 1)
        for url in (
            base + "pull/1/files",
            base + "pull/1?x=1",
            base + "pull/１",
            base.replace("vllm-project", "other") + "pull/1",
            base + "commit/1",
        ):
            self.assertIsNone(checker.reference_number(url))
        self.assertEqual(checker.classify({base + "pull/0": ["a.md"]})[0].status, "invalid_reference")

    def test_prepare_and_html(self):
        path = self.root / "a.md"
        path.write_text(
            "[a](https://github.com/vllm-project/vllm-ascend/pull/10)\n"
            "[b](https://github.com/vllm-project/vllm-ascend/issues/11)\n"
            "[c](https://example.com/?a=1&b=2)"
        )
        with patch.object(checker, "reference_baseline", return_value=10) as api:
            self.assertEqual(checker.prepare([str(path)], None, self.root), 0)
        api.assert_called_once()
        prepared = json.loads((self.root / "output.json").read_text())
        targets = {link["url"] for link in prepared["links"] if link["status"] == "pending"}
        self.assertEqual(len(targets), 2)
        parser = checker.LinkParser()
        parser.feed((self.root / "targets.html").read_text())
        self.assertEqual(parser.urls, targets)
        self.assertIn("&amp;", (self.root / "targets.html").read_text())

    def test_api_failure_and_empty(self):
        path = self.root / "a.md"
        path.write_text("[a](https://github.com/vllm-project/vllm-ascend/pull/1)")
        with patch.object(checker, "reference_baseline", side_effect=ValueError("bad API")):
            self.assertEqual(checker.prepare([str(path)], None, self.root), 1)
        self.assertEqual(checker.check_results(self.root, "", "skipped"), 1)
        path.write_text("no links")
        with patch.object(checker, "reference_baseline") as api:
            self.assertEqual(checker.prepare([str(path)], None, self.root), 0)
            api.assert_not_called()
        self.assertEqual(checker.check_results(self.root, "", "skipped"), 0)

    def test_api_schema(self):
        for data in ([], {}, [{"number": True}], [{"number": 0}], [{"number": "1"}]):
            with (
                patch.object(checker.httpx, "get", return_value=Mock(json=Mock(return_value=data))),
                self.assertRaises(ValueError),
            ):
                checker.reference_baseline()

    def test_merge_policy(self):
        cases = [
            ("success_map", 200, "passed"),
            ("error_map", 404, "broken"),
            ("error_map", 429, "warning"),
            ("error_map", 403, "unverified"),
            ("error_map", 503, "unverified"),
            ("timeout_map", None, "unverified"),
            ("excluded_map", None, "unverified"),
        ]
        for category, code, expected in cases:
            with self.subTest(category=category, code=code):
                link = checker.Link("https://example.com/a", ["a.md"])
                checker.merge_results([link], self.report([(category, link.url, code)]))
                self.assertEqual(link.status, expected)
        for code, expected in ((429, "unverified"), (404, "invalid_reference")):
            link = checker.Link("https://example.com/a", ["a.md"], verify_reference=True)
            checker.merge_results([link], self.report([("error_map", link.url, code)]))
            self.assertEqual(link.status, expected)

    def test_missing_results_and_detail(self):
        link = checker.Link("https://example.com/a", ["a.md"])
        checker.merge_results([link], self.report([]))
        self.assertEqual(link.status, "unverified")
        with self.assertRaises(ValueError):
            checker.merge_results([], {"detailed_stats": False})

    def test_encoded_paths_keep_distinct_results(self):
        links = [checker.Link(f"https://example.com/{path}", ["a.md"]) for path in ("a/b", "a%2Fb", "a%3Fb")]
        report = self.report(
            [
                ("success_map", links[0].url, 200),
                ("error_map", links[1].url, 404),
                ("success_map", links[2].url, 200),
            ]
        )
        checker.merge_results(links, report)
        self.assertEqual([link.status for link in links], ["passed", "broken", "passed"])

    def test_redirect_exclusion(self):
        link = checker.Link("https://example.com/a", ["a.md"])
        report = self.report([("error_map", link.url, 403)])
        report["redirect_map"] = {
            "targets.html": [{"origin": link.url, "redirects": [{"url": "https://deepwiki.com/page", "code": 302}]}]
        }
        checker.merge_results([link], report)
        self.assertEqual(link.status, "skipped")

    def test_missing_report_and_tool_failure(self):
        path = self.root / "a.md"
        path.write_text("[a](https://example.com/a)")
        checker.prepare([str(path)], None, self.root)
        self.assertEqual(checker.check_results(self.root, "", "failure"), 1)
        for code, outcome, expected in (("1", "failure", 1), ("0", "success", 0)):
            checker.prepare([str(path)], None, self.root)
            checker.write_json(self.root / "lychee.json", self.report([("success_map", "https://example.com/a", 200)]))
            self.assertEqual(checker.check_results(self.root, code, outcome), expected)

    def test_report_without_summary(self):
        path = self.root / "a.md"
        path.write_text("no links")
        with patch("builtins.print") as output:
            checker.prepare([str(path)], None, self.root)
            checker.check_results(self.root, "", "skipped")
            output.assert_not_called()
        self.assertEqual({p.name for p in self.root.iterdir()}, {"a.md", "targets.html", "output.json"})

    def test_real_lychee_fixture(self):
        # Captured from v0.24.2 against a local HTTP server; ports/paths normalized.
        report = json.loads((Path(__file__).parent / "fixtures/lychee-v0.24.2.json").read_text())
        base = "http://127.0.0.1:8000"
        paths = ["/", "/missing", "/gone", "/limited", "/restricted", "/server", "/redirect", ""]
        links = [checker.Link(base + path, ["fixture.md"]) for path in paths]
        checker.merge_results(links, report)
        self.assertEqual(
            [link.status for link in links],
            ["passed", "broken", "broken", "warning", "unverified", "unverified", "broken", "passed"],
        )

    def test_only_trusted_and_invalid_references(self):
        path = self.root / "a.md"
        path.write_text("[a](https://github.com/vllm-project/vllm-ascend/pull/1)")
        with patch.object(checker, "reference_baseline", return_value=1):
            checker.prepare([str(path)], None, self.root)
        self.assertEqual(checker.check_results(self.root, "", "skipped"), 0)
        path.write_text("[a](https://github.com/vllm-project/vllm-ascend/pull/0)")
        with patch.object(checker, "reference_baseline") as api:
            checker.prepare([str(path)], None, self.root)
            api.assert_not_called()
        self.assertEqual(checker.check_results(self.root, "", "skipped"), 1)

    def test_files_from_deleted_and_malformed_report(self):
        listing = self.root / "files.json"
        listing.write_text(json.dumps([str(self.root / "deleted.md")]))
        self.assertEqual(checker.prepare([], listing, self.root), 0)
        self.assertEqual(checker.check_results(self.root, "", "skipped"), 0)
        path = self.root / "a.md"
        path.write_text("[a](https://example.com/a)")
        checker.prepare([str(path)], None, self.root)
        (self.root / "lychee.json").write_text("invalid JSON")
        self.assertEqual(checker.check_results(self.root, "0", "success"), 1)


if __name__ == "__main__":
    unittest.main()
