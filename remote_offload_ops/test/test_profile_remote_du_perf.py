"""验证 perf 命令、路径转义和失败传播；不需要本地 Linux PMU。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ProfileRemoteDuPerfTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="du perf ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = Path(__file__).with_name("profile_remote_du_perf.sh").resolve()
        self.capture = self.root / "capture file.bin"
        self.capture.touch()
        self.fake = self.root / "fake perf"
        self.fake.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["PERF_TEST_CALLS"], "a") as f:
    f.write(json.dumps(args) + "\\n")
if args[0] == "record":
    Path(args[args.index("-o") + 1]).touch()
print("mock perf " + args[0])
sys.exit(7 if os.environ.get("PERF_TEST_FAIL") == args[0] else 0)
''')
        self.fake.chmod(0o755)
        self.env = dict(os.environ, CLASSIFY_CAPTURE=str(self.capture),
                        CLASSIFY_PERF_BINARY=str(self.fake), CLASSIFY_PERF_BIN=str(self.fake),
                        CLASSIFY_PERF_DIR=str(self.root / "output"),
                        PERF_TEST_CALLS=str(self.root / "calls.jsonl"))

    def run_script(self, *args):
        print("REPRODUCE_COMMAND: bash test/profile_remote_du_perf.sh (mock perf)", flush=True)
        return subprocess.run(["bash", str(self.script), *args], env=self.env,
                              text=True, capture_output=True, timeout=15)

    def calls(self):
        return [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]

    def test_record_and_reports(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([c[0] for c in calls], ["record", "report", "report", "annotate"])
        record = calls[0]
        self.assertEqual(record[record.index("--capture") + 1], str(self.capture))
        self.assertEqual(record[record.index("--trials") + 1], "200")
        self.assertEqual(record[record.index("--classify-algorithm") + 1], "pairwise")
        self.assertIn("--sample-cpu", record)
        for call in calls[1:]:
            self.assertEqual(call[call.index("-C") + 1], "4")
        self.assertIn("CLASSIFY_PERF_OK", result.stdout)
        self.assertEqual(result.stdout.count("REPRODUCE_COMMAND:"), 4)
        for name in ("report.txt", "source_report.txt", "annotate.txt"):
            self.assertIn("mock perf", (self.root / "output" / name).read_text())

    def test_report_only_with_symbol(self):
        symbol = "sorted_du::State::Prepare<false, (Classifier)2, (Prefetch)2>(int const*)"
        self.env["CLASSIFY_PERF_SYMBOL"] = symbol
        self.capture.unlink()
        result = self.run_script("--report-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([c[0] for c in calls], ["report", "report", "annotate"])
        self.assertEqual(calls[-1][calls[-1].index("--symbol") + 1], symbol)

    def test_record_failure_stops_reports(self):
        self.env["PERF_TEST_FAIL"] = "record"
        result = self.run_script()
        self.assertEqual(result.returncode, 7)
        self.assertEqual(len(self.calls()), 1)
        self.assertNotIn("CLASSIFY_PERF_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
