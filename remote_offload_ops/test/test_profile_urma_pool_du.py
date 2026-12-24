import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import profile_urma_pool_du as profile


class PoolPerfTest(unittest.TestCase):
    def test_select_live_workers_not_poll(self):
        text = """CPU_PLACEMENT role=du worker=0 tid=10 requested=4
CPU_PLACEMENT role=du worker=1 tid=11 requested=6
CPU_PLACEMENT role=poll worker=0 tid=12 requested=2
CPU_PLACEMENT role=du worker=0 tid=20 requested=4
CPU_PLACEMENT role=du worker=1 tid=21 requested=6"""
        self.assertEqual(profile.select_workers(text, {12, 20, 21}), {0: 20, 1: 21})
        self.assertEqual(profile.select_workers(text, {20, 21}, [1]), {1: 21})
        with self.assertRaises(ValueError):
            profile.select_workers(text, {20, 21}, [15])

    def test_report_only_does_not_attach(self):
        with tempfile.TemporaryDirectory(prefix="pool-perf-") as tmp:
            root = Path(tmp)
            (root/"target.json").write_text(json.dumps(dict(workers={"0": 123, "15": 456})))
            with patch("sys.argv", ["profile", "--report-only", "--output", tmp]), patch.object(profile, "run") as run:
                profile.main()
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual([cmd[1] for cmd in commands], ["report", "report", "annotate"])
            self.assertIn("123,456", commands[0])
            self.assertIn("pid,dso,srcline,symbol", commands[1])


if __name__ == "__main__":
    unittest.main()
