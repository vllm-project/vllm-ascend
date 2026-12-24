"""不依赖 NPU/URMA 的 Pool 并发及真实格式重放回归。"""
import csv
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import run_remote_du_classify_ab as classify_ab


class RemoteDuReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = shutil.which("c++")
        if not cls.compiler:
            raise unittest.SkipTest("需要 C++17 编译器")
        cls.tmp = tempfile.TemporaryDirectory(prefix="remote-du-")
        cls.root = Path(cls.tmp.name)
        source = Path(__file__).resolve().parent
        for name in ("remote_du_replay", "test_remote_du_parallel", "test_remote_du_clean", "test_du_reply_write"):
            cls.run_command([cls.compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread",
                             str(source / f"{name}.cpp"), "-o", str(cls.root / name)])
        cls.fixture = cls.root / "fixture.bin"
        cls.run_command([str(cls.root / "test_remote_du_parallel"), str(cls.fixture)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def run_command(cmd, check=True):
        print("REPRODUCE_COMMAND: " + shlex.join(cmd), flush=True)
        return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              check=check, timeout=120)

    def test_parallel_payload_and_algorithm_equivalence(self):
        result = self.run_command([str(self.root / "test_remote_du_parallel")])
        self.assertIn("passed=1", result.stdout)

    def test_clean_production_payload_and_state(self):
        result = self.run_command([str(self.root / "test_remote_du_clean")])
        self.assertIn("REMOTE_DU_CLEAN_TEST passed=1", result.stdout)
        self.assertIn("residency_lookup=flat prefetch_locality=2 merge_sibling=1", result.stdout)
        self.assertIn("reply_chain=tail_signaled commit=miss_only", result.stdout)

    def test_reply_chain_flags_and_addresses(self):
        result = self.run_command([str(self.root / "test_du_reply_write")])
        self.assertIn("DU_REPLY_WRITE_TEST passed=1", result.stdout)

    def test_commit_does_not_rebuild_sorted_residency(self):
        source = (Path(__file__).resolve().parent.parent / "host_offload/sorted_du.h").read_text()
        for removed in ("residents_", "residentCount_", "next_"):
            self.assertNotIn(removed,source)
        commit = source.split("void CommitIndexUpdate",1)[1].split("const Entry* misses",1)[0]
        self.assertIn("tokenSlots_[victim]=-1",commit)
        self.assertIn("tokenSlots_[entry.token]=entry.slot",commit)
        self.assertIn("std::fill(marks_.begin()",commit)
        self.assertIn("committed_=generation",commit)

    def test_production_has_no_experimental_paths(self):
        root = Path(__file__).resolve().parent.parent
        for name in ("host_offload/sorted_du.h", "host_offload/remote_du_session.h",
                     "test/urma_mock_pool/build.sh", "test/urma_mock_pool/urma_mock_pool.cpp"):
            source = (root / name).read_text()
            for removed in ("DU_FLAT_LOOKUP", "DU_INDEX_PREFETCH", "DU_PRECOMPUTE_SLOTS",
                            "DU_NEXT_LAYER_PREFETCH", "PrecomputeSlots", "SaveUnion", "WarmTokens",
                            "UnionHistory", "mergeSibling"):
                self.assertNotIn(removed, source, (name, removed))
        source = (root / "host_offload/sorted_du.h").read_text()
        self.assertIn("__builtin_prefetch(index+token,0,2)", source)

    def test_classify_timing_includes_helper_wait(self):
        source = (Path(__file__).resolve().parent.parent / "host_offload/remote_du_session.h").read_text()
        timed = source.split("if constexpr (TimeClassify) {", 1)[1].split("else ClassifyUnion", 1)[0]
        self.assertLess(timed.index("Clock::now()"), timed.index("ClassifyUnion"))
        self.assertLess(timed.index("ClassifyUnion"), timed.rindex("Clock::now()"))
        classify = source.split("void ClassifyUnion(", 1)[1].split("template<bool TimeClassify>", 1)[0]
        self.assertLess(classify.index("sibling.Submit"), classify.index("MergeQueries"))
        self.assertLess(classify.index("MergeQueries"), classify.index("sibling.Wait"))
        self.assertLess(classify.index("sibling.Wait"), classify.index("ClassifyMerged"))

    def test_production_only_has_optional_classify_timing(self):
        root = Path(__file__).resolve().parent.parent
        for name in ("sorted_du.h", "remote_du_session.h", "remote_du_pump.h"):
            source = (root / "host_offload" / name).read_text()
            for forbidden in ("ClassifyClock",
                              "ClassifyOptions", "Prefetch", "optimized_", "copyTopk",
                              "Sample sample", "Profile profile", "std::printf"):
                self.assertNotIn(forbidden, source, (name, forbidden))
            if name == "remote_du_session.h":
                self.assertEqual(source.count("Clock::now()"), 2)
                self.assertIn("if constexpr (TimeClassify)", source)
                self.assertIn("else Worker<false>(w)", source)
            else:
                self.assertNotIn("chrono::", source)
        pool = (root / "test/urma_mock_pool/urma_mock_pool.cpp").read_text()
        poll = pool.split("void PollRemoteDu(", 1)[1].split("// 正常停止/重连", 1)[0]
        for forbidden in ("Clock::", "chrono::", "REMOTE_DU_PROFILE", "CaptureFrame", "std::printf"):
            self.assertNotIn(forbidden, poll)

    def test_replay_shapes_and_warmup(self):
        for requests, layers, workers, concurrency in ((1, 1, 1, 1), (1, 4, 1, 1),
                                                       (32, 4, 1, 1), (32, 4, 16, 1), (32, 4, 32, 2)):
            with self.subTest(workers=workers, requests=requests, layers=layers):
                output = self.root / "rows.csv"
                cmd = [str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                       "--requests", str(requests), "--layers", str(layers), "--workers", str(workers),
                       "--concurrency", str(concurrency), "--warmup-steps", "1", "--trials", "1",
                       "--csv", str(output), "--optimized", "--copy-topk", "--commit-detail"]
                result = self.run_command(cmd)
                self.assertIn("REMOTE_DU_REPLAY_OK", result.stdout)
                with output.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 3 * requests * layers)
                self.assertEqual({int(r["step"]) for r in rows}, {1, 2, 3})
                self.assertTrue(all(None not in r for r in rows))
                self.assertNotIn("command", rows[0])

    def test_duplicate_cpu_rejected(self):
        result = self.run_command([str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                                   "--workers", "2", "--cpus", "0,0"], check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate worker CPU", result.stdout)

    def test_classify_w1_matrix(self):
        target = self.root / "classify"
        result = self.run_command([
            sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
            "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
            "--trials", "1", "--output", str(target)])
        self.assertIn("CLASSIFY_AB_PERFORMANCE_SUMMARY", result.stdout)
        with (target / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["status"] == "ok" and r["workers"] == "1" for r in rows))
        self.assertNotIn("command", rows[0])
        for row in rows:
            with (target / f"{row['case']}.csv").open() as stream:
                samples = list(csv.DictReader(stream))
            self.assertEqual(len(samples), 384)
            self.assertEqual({r["classify_algorithm"] for r in samples}, {row["algorithm"]})
            self.assertTrue(all(r["optimized"] == "0" for r in samples))
            self.assertTrue(all(r["classify_detail"] == "0" and float(r["classify_parts_us"]) == 0 for r in samples))

    def test_main_cpu_requires_worker_cpu(self):
        result = self.run_command([str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                                   "--main-cpu", "0"], check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires explicit --cpus", result.stdout)

    def test_classify_c2_w32_finalists(self):
        target = self.root / "classify_c2"
        result = self.run_command([
            sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
            "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
            "--workers", "32", "--concurrency", "2", "--suite", "finalists",
            "--trials", "1", "--output", str(target)])
        self.assertIn("CLASSIFY_AB_PERFORMANCE_SUMMARY", result.stdout)
        with (target / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["case"] for r in rows],
                         ["baseline_none", "pairwise_none", "pairwise_marks", "baseline_repeat"])
        for row in rows:
            self.assertEqual((row["status"], row["workers"], row["concurrency"]), ("ok", "32", "2"))
            self.assertIn("group_classify_max_p95_us", row)
            self.assertIn("g1_classify_max_p50_us", row)
            self.assertIn("paired_group_classify_max_delta_p50_us", row)
            with (target / f"{row['case']}.csv").open() as stream:
                samples = list(csv.DictReader(stream))
            self.assertEqual(len(samples), 384)
            self.assertEqual({r["workers"] for r in samples}, {"32"})
            self.assertEqual({r["concurrency"] for r in samples}, {"2"})

    def test_group_metrics_do_not_weight_by_request_count(self):
        rows = [dict(trial="0", step="1", layer="0", group=group,
                     classify_us=str(value), prepare_us=str(value + 1),
                     group_wall_us="200", step_wall_us="500")
                for group, value in (("0", 90), ("0", 100), ("1", 20))]
        metrics, maxima = classify_ab.group_metrics(rows)
        self.assertEqual(sorted(maxima.values()), [20, 100])
        self.assertEqual(metrics["group_classify_max_p50_us"], 20)
        self.assertEqual(metrics["group_prepare_max_p50_us"], 21)
        self.assertEqual(metrics["g0_classify_max_p50_us"], 100)
        self.assertEqual(metrics["step_wall_p50_us"], 500)

    def test_classify_register_candidates(self):
        for workers, concurrency in ((1, 1), (32, 2)):
            with self.subTest(workers=workers):
                target = self.root / f"registers_w{workers}"
                result = self.run_command([
                    sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
                    "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                    "--workers", str(workers), "--concurrency", str(concurrency), "--suite", "registers",
                    "--trials", "1", "--output", str(target)])
                self.assertEqual(result.returncode, 0)
                with (target / "summary.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["case"] for r in rows], ["pairwise_marks", "pairwise_local_marks",
                                                            "pairwise_heads_marks", "pairwise_repeat"])
                self.assertEqual(float(rows[0]["paired_classify_delta_p50_us"]), 0)
                for row in rows:
                    self.assertEqual(row["reference_case"], "pairwise_marks")
                    self.assertEqual((row["status"], row["prefetch"]), ("ok", "marks"))
                    with (target / f"{row['case']}.csv").open() as stream:
                        samples = list(csv.DictReader(stream))
                    self.assertEqual(len(samples), 384)
                    self.assertEqual({r["classify_algorithm"] for r in samples}, {row["algorithm"]})
                    self.assertEqual({r["workers"] for r in samples}, {str(workers)})

    def test_classify_affinity_count_rejected(self):
        result = self.run_command([
            sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
            "--capture", str(self.fixture), "--workers", "32", "--concurrency", "2",
            "--cpus", "2,4"], check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--cpus 数量必须等于 --workers", result.stdout)

    def test_classify_layout_candidates(self):
        for workers, concurrency in ((1, 1), (32, 2)):
            target = self.root / f"layout_w{workers}"
            cmd = [sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
                   "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                   "--workers", str(workers), "--concurrency", str(concurrency), "--suite", "layout",
                   "--trials", "1", "--output", str(target), "--classify-detail"]
            if workers == 1:
                cmd += ["--commit-detail"]
            self.run_command(cmd)
            with (target / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["case"] for r in rows], ["pairwise_marks", "pairwise_none",
                "pairwise_rank_none", "pairwise_rank_marks", "pairwise_soa_none", "pairwise_soa_marks", "pairwise_repeat"])
            for row in rows:
                self.assertEqual((row["status"], row["reference_case"]), ("ok", "pairwise_marks"))
                self.assertEqual(row["commit_detail"], str(int(workers == 1)))
                self.assertEqual(row["classify_detail"], "1")
                for field in ("allocate_p50_us", "group_allocate_max_p95_us", "group_commit_max_p95_us"):
                    self.assertGreaterEqual(float(row[field]), 0)
                self.assertEqual("finalize_p50_us" in row, workers == 1)
                with (target / f"{row['case']}.csv").open() as stream:
                    samples = list(csv.DictReader(stream))
                self.assertEqual(len(samples), 384)
                self.assertEqual({r["classify_algorithm"] for r in samples}, {row["algorithm"]})
                self.assertTrue(all(r["optimized"] == "0" for r in samples))
                self.check_classify_phases(samples)
                if workers == 1:
                    self.assertTrue(any(float(r["finalize_us"]) > 0 for r in samples))
                    self.assertTrue(all(float(r["commit_us"]) >= sum(float(r[f"{f}_us"])
                        for f in ("compact_merge", "owners_update", "finalize")) - 0.002 for r in samples))

    def check_classify_phases(self, samples):
        for r in samples:
            self.assertEqual(r["classify_detail"], "1")
            self.assertEqual(float(r["classify_residual_us"]), 0)
            self.assertAlmostEqual(float(r["classify_parts_us"]), float(r["classify_us"]), places=6)
            self.assertAlmostEqual(sum(float(r[f"{f}_us"]) for f in
                ("marks_clear", "merge01", "merge23", "resident_match")), float(r["classify_us"]), places=6)
            self.assertAlmostEqual(float(r["merge_pairs_us"]), float(r["merge01_us"])+float(r["merge23_us"]), places=6)
            if r["classify_algorithm"] in ("baseline", "unrolled"):
                self.assertEqual(float(r["merge_pairs_us"]), 0)

    def test_classify_detail_finalists(self):
        target = self.root / "classify_phases"
        self.run_command([sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
            "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
            "--suite", "finalists", "--classify-detail", "--trials", "1", "--output", str(target)])
        with (target / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertAlmostEqual(sum(float(row[f"{f}_share_pct"]) for f in
                ("marks_clear", "merge_pairs", "resident_match")), 100, delta=0.002)
            self.assertEqual(float(row["classify_residual_max_us"]), 0)
            with (target / f"{row['case']}.csv").open() as stream:
                self.check_classify_phases(list(csv.DictReader(stream)))

    def test_classify_validation_candidates(self):
        for workers, concurrency in ((1, 1), (32, 2)):
            target = self.root / f"validation_w{workers}"
            self.run_command([
                sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
                "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                "--workers", str(workers), "--concurrency", str(concurrency), "--suite", "validation",
                "--classify-detail", "--trials", "1", "--output", str(target)])
            with (target / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["case"] for r in rows], ["pairwise_none", "pairwise_unchecked_none",
                "pairwise_marks", "pairwise_unchecked_marks", "pairwise_repeat"])
            for row in rows:
                self.assertEqual((row["status"], row["reference_case"]), ("ok", "pairwise_none"))
                with (target / f"{row['case']}.csv").open() as stream:
                    samples = list(csv.DictReader(stream))
                self.assertEqual(len(samples), 384)
                self.assertEqual({r["classify_algorithm"] for r in samples}, {row["algorithm"]})
                self.check_classify_phases(samples)

    def test_unchecked_rejects_invalid_capture_before_measurement(self):
        invalid = self.root / "invalid_topk.bin"
        output = self.root / "invalid_topk.csv"
        self.run_command([str(self.root / "test_remote_du_parallel"), str(invalid), "--invalid-topk"])
        for algorithm in ("pairwise_unchecked", "pairwise_merge_sentinel", "pairwise_sentinel"):
            result = self.run_command([str(self.root / "remote_du_replay"), "--capture", str(invalid),
                "--classify-algorithm", algorithm, "--csv", str(output)], check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("capture state/generation mismatch", result.stdout)
            self.assertNotIn("REMOTE_DU_REPLAY_OK", result.stdout)
            self.assertFalse(output.exists())

    def test_classify_sentinel_candidates(self):
        for workers, concurrency in ((1, 1), (32, 2)):
            target = self.root / f"sentinel_w{workers}"
            self.run_command([
                sys.executable, str(Path(__file__).with_name("run_remote_du_classify_ab.py")),
                "--binary", str(self.root / "remote_du_replay"), "--capture", str(self.fixture),
                "--workers", str(workers), "--concurrency", str(concurrency), "--suite", "sentinel",
                "--classify-detail", "--commit-detail", "--trials", "1", "--output", str(target)])
            with (target / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["case"] for r in rows], [f"{a}_{p}" for p in ("none", "marks")
                for a in ("pairwise_unchecked", "pairwise_merge_sentinel", "pairwise_sentinel")]
                + ["pairwise_unchecked_repeat"])
            for row in rows:
                self.assertEqual((row["status"], row["reference_case"]), ("ok", "pairwise_unchecked_none"))
                self.assertGreaterEqual(float(row["finalize_p50_us"]), 0)
                with (target / f"{row['case']}.csv").open() as stream:
                    samples = list(csv.DictReader(stream))
                self.assertEqual(len(samples), 384)
                self.assertEqual({r["classify_algorithm"] for r in samples}, {row["algorithm"]})
                self.check_classify_phases(samples)

    def test_truncated_fixture_rejected(self):
        truncated = self.root / "truncated.bin"
        truncated.write_bytes(self.fixture.read_bytes()[:-100])
        result = self.run_command([str(self.root / "remote_du_replay"), "--capture", str(truncated)], check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("truncated", result.stdout)


if __name__ == "__main__":
    unittest.main()
