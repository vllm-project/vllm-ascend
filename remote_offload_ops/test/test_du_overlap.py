"""组级区间重叠及 C++ 记录器回归；无需 NPU/URMA。"""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from analyze_du_overlap import (
    COMMAND_FIELDS, FIELDS, RATE_SPECS, SEQUENCE_FIELDS, STAGES, TRAFFIC, analyze, analyze_commands,
    command_summary, complete_total, infer_network_groups, label_command_kinds, payload_kinds_from_config,
    port_balance, print_command_summary, print_sequence_balance, sequence_balance,
)


def row(generation, group, seen, accepted, post, cqe, session=1, layer=0):
    return dict(session=str(session), generation=str(generation), layer=str(layer), group=str(group),
                first_seen_us=str(seen), accepted_us=str(accepted), completion_post_us=str(post),
                completion_cqe_us=str(cqe))


class OverlapTest(unittest.TestCase):
    def test_sequence_cv_does_not_cancel_alternating_slow_ports(self):
        commands, summaries = [], []
        for source, delays in (("a", (1000, 100)), ("b", (100, 1000))):
            raw = [row(layer+1, 0, 0, 10, 50, 10+delay, layer=layer)
                   for layer, delay in enumerate(delays)]
            rows, _, _ = analyze_commands(raw)
            label_command_kinds(rows, du_layers=set())
            for r in rows:
                r["source"] = source
            summaries.append((source, command_summary(rows)))
            commands.extend(rows)
        self.assertEqual(port_balance(summaries)["reply_p95_us"]["cv_pct"], 0)
        sequences = sequence_balance(commands, ["a", "b"], dict(a=1, b=1), 8)
        reply = [r for r in sequences if r["metric"] == "reply_us"]
        self.assertEqual(len(reply), 2)
        self.assertEqual([r["max_source"] for r in reply], ["a", "b"])
        for r in reply:
            self.assertEqual(r["forward_epoch"], 0)
            self.assertEqual(r["complete"], 1)
            self.assertAlmostEqual(r["cv_pct"], 100*450/550)
            self.assertEqual(r["spread"], 900)
            self.assertEqual(r["max_minus_mean"], 450)
            self.assertIsNone(r["completion_skew_us"])
        output = io.StringIO()
        with redirect_stdout(output):
            print_sequence_balance(sequences)
        line = next(line for line in output.getvalue().splitlines()
                    if "metric=reply_us statistic=cv_pct" in line)
        self.assertIn("cohorts=2 complete=2 incomplete=0 samples=2 mean=81.818", line)
        self.assertIn("max=81.818", line)

    def test_sequence_missing_step_does_not_shift_later_matches(self):
        commands = []
        for source, epochs in (("a", (0, 1, 2)), ("b", (0, 2))):
            raw = [row(epoch*8+4, 0, epoch*1000, epoch*1000+10,
                       epoch*1000+50, epoch*1000+110, layer=3) for epoch in epochs]
            self.assertEqual(infer_network_groups(raw, 8), 1)
            rows, skipped, _ = analyze_commands(raw, warmup_steps=1)
            self.assertEqual(skipped, 1)
            label_command_kinds(rows, du_layers=set())
            for r in rows:
                r["source"] = source
            commands.extend(rows)
        sequences = sequence_balance(commands, ["a", "b"], dict(a=1, b=1), 8)
        reply = [r for r in sequences if r["metric"] == "reply_us"]
        self.assertEqual([r["forward_epoch"] for r in reply], [1, 2])
        self.assertEqual([r["complete"] for r in reply], [0, 1])
        self.assertEqual(reply[0]["missing_sources"], "b")
        self.assertEqual(reply[1]["cv_pct"], 0)
        output = io.StringIO()
        with redirect_stdout(output):
            print_sequence_balance(sequences)
        self.assertIn("statistic=cv_pct cohorts=2 complete=1 incomplete=1 samples=1 mean=0.000", output.getvalue())

    def test_sequence_merges_groups_by_span_and_separates_completion_skew(self):
        commands = []
        for source, session, starts, ends, means in (
                ("a", 10**18, (0, 50), (110, 210), (20, 40)),
                ("b", 10**18+100000, (20, 70), (130, 210), (10, 20))):
            raw = []
            for group in (0, 1):
                r = row(7+group, group, starts[group], starts[group]+10, ends[group]-10, ends[group],
                        session=session, layer=3)
                r.update(requests=str((16, 4)[group]), io_count=str((1000, 500)[group]),
                         payload_bytes=str((1000, 500)[group]*656), classify_union_mean_us=str(means[group]),
                         classify_union_max_us=str(means[group]+5))
                raw.append(r)
            self.assertEqual(infer_network_groups(raw, 8), 2)
            rows, _, _ = analyze_commands(raw)
            label_command_kinds(rows, du_layers={3})
            for r in rows:
                r["source"] = source
            commands.extend(rows)
        sequences = sequence_balance(commands, ["a", "b"], dict(a=2, b=2), 8, same_host_clock=True)
        reply = next(r for r in sequences if r["metric"] == "reply_us")
        self.assertEqual((reply["min"], reply["max"]), (180, 200))
        self.assertEqual(reply["max_source"], "a")
        self.assertEqual(reply["last_completion_source"], "b")
        self.assertEqual(reply["arrival_skew_us"], 120)
        self.assertEqual(reply["completion_skew_us"], 100)
        self.assertEqual(reply["max_source_io_count"], 1500)
        self.assertAlmostEqual(reply["max_source_payload_reply_GBps"], 1500*656/200000)
        means = next(r for r in sequences if r["metric"] == "classify_union_mean_us")
        self.assertEqual(means["max"], 24)
        self.assertEqual(means["min"], 12)
        # 一组缺失不能把该端口的另一组伪装成整层完成。
        incomplete = sequence_balance(commands[1:], ["a", "b"], dict(a=2, b=2), 8)
        reply = next(r for r in incomplete if r["metric"] == "reply_us")
        self.assertEqual((reply["observed_ports"], reply["complete"], reply["missing_sources"]), (1, 0, "a"))

    def test_sequence_metric_coverage_and_empty_port(self):
        commands = []
        for source in ("a", "b"):
            rows, _, _ = analyze_commands([row(4, 0, 0, 10, 50, 100, layer=3)])
            label_command_kinds(rows, du_layers={3})
            rows[0]["source"] = source
            rows[0]["classify_union_mean_us"] = 0
            if source == "a":
                rows[0].update(io_count=100, payload_bytes=65600, payload_reply_GBps=65600/90000)
            commands.extend(rows)
        sequences = sequence_balance(commands, ["a", "b"], dict(a=1, b=1), 8)
        io_count = next(r for r in sequences if r["metric"] == "io_count")
        self.assertEqual((io_count["valid_ports"], io_count["complete"], io_count["missing_sources"]), (1, 0, "b"))
        classify = next(r for r in sequences if r["metric"] == "classify_union_mean_us")
        self.assertEqual((classify["complete"], classify["spread"]), (1, 0))
        self.assertIsNone(classify["cv_pct"])
        missing = sequence_balance(commands, ["a", "b", "empty"], dict(a=1, b=1, empty=None), 8)
        self.assertTrue(all(not r["complete"] and "empty" in r["missing_sources"] for r in missing))

    def test_generation_layout_validation_and_ambiguity(self):
        self.assertEqual(infer_network_groups([row(4, 0, 0, 1, 2, 3, layer=3)], 5), 1)
        self.assertEqual(infer_network_groups([row(7, 0, 0, 1, 2, 3, layer=3)], 5), 2)
        ambiguous = [row(1, 0, 0, 1, 2, 3)]
        with self.assertRaisesRegex(ValueError, "无法唯一推断"):
            infer_network_groups(ambiguous, 5)
        self.assertEqual(infer_network_groups(ambiguous, 5, forced=1), 1)
        self.assertIsNone(infer_network_groups([], 5))
        self.assertEqual(infer_network_groups([], 5, forced=2), 2)
        for invalid in ([row(5, 0, 0, 1, 2, 3, layer=3)],
                        [row(1, 0, 0, 1, 2, 3), row(1, 0, 0, 1, 2, 3, session=2)],
                        [row(0, 0, 0, 1, 2, 3)], [row(6, 0, 0, 1, 2, 3, layer=5)]):
            with self.subTest(rows=invalid), self.assertRaises(ValueError):
                infer_network_groups(invalid, 5)

    def test_sequence_cli_reports_mean_max_and_saves_each_epoch_layer(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-sequence-") as tmp:
            root, sources = Path(tmp), []
            for source, delays in (("a", (1000, 100)), ("b", (100, 1000))):
                raw = []
                for epoch in (0, 1, 2):
                    for layer, delay in zip((3, 4), delays):
                        r = row(epoch*8+layer+1, 0, epoch*10000, epoch*10000+10,
                                epoch*10000+50, epoch*10000+10+delay, layer=layer)
                        r.update(io_count="1000", payload_bytes="656000", classify_union_max_us="20")
                        raw.append(r)
                path = root/f"{source}.csv"
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(raw[0]))
                    writer.writeheader()
                    writer.writerows(raw)
                sources.append(path)
            config, output = root/"config.json", root/"commands.csv"
            config.write_text(json.dumps(dict(indexer_types=["full", "full", "full", "shared", "shared"])))
            p = subprocess.run([sys.executable, str(script), *(str(path) for path in sources),
                                "--per-command", "--model-config", str(config), "--sequence-balance",
                                "--output", str(output)], check=True, capture_output=True, text=True, timeout=30)
            self.assertIn("assumption=one_run_common_forward_epoch", p.stdout)
            self.assertIn("KVGET_SEQUENCE_SAVED", p.stdout)
            for kind in ("DU_AND_GATHER", "GATHER_ONLY"):
                line = next(line for line in p.stdout.splitlines() if
                            line.startswith(f"KVGET_SEQUENCE_BALANCE kind={kind} metric=reply_us statistic=cv_pct "))
                self.assertIn("complete=2 incomplete=0 samples=2 mean=81.818", line)
                self.assertIn("max=81.818", line)
            with (root/"commands_sequence.csv").open(newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, list(SEQUENCE_FIELDS))
                sequences = list(reader)
            self.assertEqual({r["forward_epoch"] for r in sequences}, {"1", "2"})
            self.assertEqual({r["layer"] for r in sequences}, {"3", "4"})
            self.assertTrue(all(r["arrival_skew_us"] == "" for r in sequences))

    def test_sequence_cli_alignment_gates_and_output_protection(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-sequence-") as tmp:
            root = Path(tmp)
            sources = [root/"a.csv", root/"b.csv"]
            for source in sources:
                raw = row(4, 0, 0, 10, 50, 110, layer=3)
                with source.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(raw))
                    writer.writeheader()
                    writer.writerow(raw)
            output, config = root/"commands.csv", root/"config.json"
            config.write_text(json.dumps(dict(indexer_types=["full", "full", "full", "shared", "shared"])))
            protected = {path: path.read_bytes() for path in [*sources, config]}
            invalid = (["--per-command", "--sequence-balance"],
                       ["--per-command", "--sequence-balance", "--num-layers", "0"],
                       ["--per-command", "--num-layers", "5"],
                       ["--per-command", "--sequence-balance", "--num-layers", "4", "--model-config", str(config)],
                       ["--per-command", "--sequence-balance", "--num-layers", "5", "--network-groups", "2"],
                       ["--per-command", "--sequence-balance", "--model-config", str(config), "--sequence-output", str(config)],
                       ["--per-command", "--sequence-balance", "--num-layers", "5", "--sequence-output", str(output)],
                       ["--per-command", "--sequence-balance", "--num-layers", "5", "--sequence-output", str(sources[0])])
            for extra in invalid:
                with self.subTest(extra=extra):
                    p = subprocess.run([sys.executable, str(script), *(str(path) for path in sources),
                                        "--output", str(output), *extra], capture_output=True, text=True, timeout=30)
                    self.assertEqual(p.returncode, 2, p.stderr)
                    self.assertFalse(output.exists())
                    for path, content in protected.items():
                        self.assertEqual(path.read_bytes(), content)

    def test_payload_layer_kinds_follow_full_shared_topology(self):
        config = dict(num_hidden_layers=9,
                      indexer_types=["full", "full", "full", "shared", "shared",
                                     "shared", "full", "shared", "shared"])
        expected = {3: "DU_AND_GATHER", 4: "GATHER_ONLY", 5: "GATHER_ONLY",
                    7: "DU_AND_GATHER", 8: "GATHER_ONLY"}
        self.assertEqual(payload_kinds_from_config(config), expected)
        self.assertEqual(payload_kinds_from_config({"text_config": config}), expected)
        self.assertEqual(payload_kinds_from_config({"indexer_types": ["full"]}), {})
        commands, _, _ = analyze_commands([row(layer+1, 0, 0, 1, 40, 50, layer=layer)
                                           for layer in (2, 3, 4, 7, 20)])
        # 零值或缺失不能反过来覆盖显式拓扑。
        commands[1]["classify_union_mean_us"] = 0
        commands[2]["classify_union_mean_us"] = 10
        label_command_kinds(commands, layer_kinds=expected)
        self.assertEqual([r["command_kind"] for r in commands],
                         ["UNKNOWN", "DU_AND_GATHER", "GATHER_ONLY", "DU_AND_GATHER", "UNKNOWN"])

    def test_unknown_kinds_and_explicit_du_layers(self):
        commands, _, _ = analyze_commands([row(1, 0, 0, 1, 40, 50, layer=3),
                                           row(2, 0, 0, 1, 40, 50, layer=4)])
        commands[0]["classify_union_mean_us"] = 100
        commands[1]["classify_union_mean_us"] = 0
        label_command_kinds(commands)
        self.assertEqual([r["command_kind"] for r in commands], ["UNKNOWN", "UNKNOWN"])
        label_command_kinds(commands, du_layers={3})
        self.assertEqual([r["command_kind"] for r in commands], ["DU_AND_GATHER", "GATHER_ONLY"])
        with self.assertRaises(ValueError):
            label_command_kinds(commands, du_layers={3}, layer_kinds={})

    def test_invalid_model_layer_topology(self):
        for config in ([], {}, {"text_config": []}, {"indexer_types": []},
                       {"indexer_types": "full"}, {"indexer_types": ["full", "bad"]},
                       {"indexer_types": ["shared"]},
                       {"indexer_types": ["full"], "num_hidden_layers": 2},
                       {"indexer_types": ["full"], "num_hidden_layers": True}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                payload_kinds_from_config(config)

    def test_bandwidth_kvops_and_weighted_mean(self):
        a, b = row(1, 0, 0, 20, 80, 120), row(9, 0, 200, 200, 350, 400)
        a.update(payload_bytes="656000", io_count="1000")
        b.update(payload_bytes="2624000", io_count="4000")
        commands, _, _ = analyze_commands([b, a])
        self.assertAlmostEqual(commands[0]["payload_reply_GBps"], 6.56)
        self.assertAlmostEqual(commands[0]["payload_total_GBps"], 656000/120000)
        self.assertEqual(commands[0]["kv_reply_Mops"], 10)
        self.assertAlmostEqual(commands[0]["kv_total_Mops"], 1000/120)
        for command in commands:
            self.assertEqual(sum(command[key] for key in STAGES), command["reply_us"])
            self.assertEqual(sum(command[key] for key in STAGES)+command["queue_us"], command["total_us"])
            self.assertAlmostEqual(command["payload_reply_GBps"], command["kv_reply_Mops"]*.656)
        summary = command_summary(commands)
        self.assertEqual(summary["traffic"]["payload_bytes"], dict(samples=2, total=3280000))
        self.assertAlmostEqual(summary["rates"]["payload_reply_GBps"]["mean"], 9.84)
        self.assertAlmostEqual(summary["rates"]["payload_reply_GBps"]["p50"], 9.84)
        self.assertAlmostEqual(summary["rates"]["payload_reply_GBps"]["service_weighted"], 3280000/300000)
        self.assertEqual(summary["rates"]["kv_reply_Mops"]["mean"], 15)
        self.assertAlmostEqual(summary["rates"]["kv_reply_Mops"]["service_weighted"], 5000/300)

    def test_zero_miss_zero_duration_and_missing_counts(self):
        zero, instant = row(1, 0, 0, 0, 50, 100), row(9, 0, 20, 20, 20, 20)
        queued, legacy = row(17, 0, 0, 10, 10, 10), row(25, 0, 0, 0, 10, 100)
        zero.update(payload_bytes="0", io_count="0")
        instant.update(payload_bytes="656", io_count="1")
        queued.update(payload_bytes="656", io_count="1")
        commands, _, _ = analyze_commands([zero, instant, queued, legacy])
        self.assertEqual(commands[0]["payload_reply_GBps"], 0)
        self.assertEqual(commands[0]["kv_reply_Mops"], 0)
        self.assertTrue(all(commands[1][key] is None for key in RATE_SPECS))
        self.assertIsNone(commands[2]["payload_reply_GBps"])
        self.assertAlmostEqual(commands[2]["payload_total_GBps"], .0656)
        self.assertTrue(all(commands[3][key] is None for key in RATE_SPECS))
        summary = command_summary(commands)
        self.assertEqual(summary["zero_payload_commands"], 1)
        rate = summary["rates"]["payload_reply_GBps"]
        self.assertEqual((rate["samples"], rate["unknown_commands"], rate["zero_duration_commands"]), (1, 1, 2))
        self.assertEqual(rate["service_weighted"], 0)
        self.assertIsNone(complete_total(summary, "payload_bytes"))
        self.assertEqual(summary["traffic"]["payload_bytes"], dict(samples=3, total=1312))

    def test_quantity_coverage_is_independent(self):
        payload, tokens = row(1, 0, 0, 0, 50, 100), row(9, 0, 0, 0, 100, 200)
        payload["payload_bytes"] = "1000000"
        tokens["io_count"] = "4000"
        commands, _, _ = analyze_commands([payload, tokens])
        self.assertEqual(commands[0]["payload_reply_GBps"], 10)
        self.assertIsNone(commands[0]["kv_reply_Mops"])
        self.assertIsNone(commands[1]["payload_reply_GBps"])
        self.assertEqual(commands[1]["kv_reply_Mops"], 20)
        summary = command_summary(commands)
        self.assertEqual(summary["rates"]["payload_reply_GBps"]["service_weighted"], 10)
        self.assertEqual(summary["rates"]["kv_reply_Mops"]["service_weighted"], 20)

    def test_classify_positive_samples_and_details(self):
        a, b, c = [row(g, 0, 0, 1, 80, 100) for g in (1, 9, 17)]
        a.update(classify_union_mean_us="12.5", classify_union_max_us="20",
                 classify_main_merge_mean_us="6", index_load_mean_us="3")
        b.update(classify_union_mean_us="0", classify_union_max_us="0")
        commands, _, _ = analyze_commands([a, b, c])
        summary = command_summary(commands)
        stats = summary["classify"]["classify_union_mean_us"]
        self.assertEqual((stats["recorded"], stats["zero"], stats["missing"]), (2, 1, 1))
        self.assertEqual(stats["positive"]["samples"], 1)
        self.assertEqual(stats["positive"]["p50"], 12.5)
        self.assertEqual(stats["positive"]["p95"], 12.5)
        self.assertEqual(commands[0]["classify_main_merge_mean_us"], 6)
        self.assertIsNone(commands[1]["classify_main_merge_mean_us"])
        self.assertEqual(summary["latency"]["index_load_mean_us"]["p50"], 3)
        output = io.StringIO()
        with redirect_stdout(output):
            print_command_summary(commands, "port")
        self.assertIn("recorded=2 missing=1 zero=1 positive=1 positive_mean=12.500", output.getvalue())

    def test_port_balance_equal_unequal_and_distinct_sources(self):
        def summary(count):
            raw = row(1, 0, 0, 0, 50, 100)
            raw.update(payload_bytes=str(count*656), io_count=str(count))
            return command_summary(analyze_commands([raw])[0])
        a, b = summary(1000), summary(2000)
        equal = port_balance([("a/overlap-19090.csv", a), ("b/overlap-19090.csv", a)])
        self.assertEqual(equal["payload_reply_GBps"]["cv_pct"], 0)
        self.assertEqual(equal["payload_reply_GBps"]["max_over_mean"], 1)
        self.assertEqual(equal["payload_reply_GBps"]["valid_ports"], 2)
        unequal = port_balance([("a", a), ("b", b)])
        for key in ("io_count_total", "payload_bytes_total", "payload_reply_GBps", "kv_reply_Mops"):
            self.assertAlmostEqual(unequal[key]["cv_pct"], 100/3)
            self.assertAlmostEqual(unequal[key]["max_over_mean"], 4/3)
            self.assertEqual(unequal[key]["min_source"], "a")
            self.assertEqual(unequal[key]["max_source"], "b")

    def test_port_balance_empty_unknown_zero_and_single(self):
        empty = command_summary([])
        legacy = command_summary(analyze_commands([row(1, 0, 0, 0, 50, 100)])[0])
        result = port_balance([("empty", empty), ("legacy", legacy)])
        self.assertEqual(result["commands"]["cv_pct"], 100)
        self.assertEqual(result["payload_bytes_total"]["valid_ports"], 1)
        self.assertEqual(result["payload_bytes_total"]["missing_ports"], 1)
        self.assertIsNone(result["payload_bytes_total"]["cv_pct"])
        self.assertIsNone(result["payload_reply_GBps"]["mean"])
        for summaries in ([('one', legacy)], [('a', empty), ('b', empty)]):
            self.assertIsNone(port_balance(summaries)["commands"]["cv_pct"])
            self.assertIsNone(port_balance(summaries)["commands"]["max_over_mean"])
        raw = row(1, 0, 0, 0, 50, 100)
        raw.update(io_count="0", payload_bytes="0")
        zero = command_summary(analyze_commands([raw])[0])
        balanced_zero = port_balance([("a", zero), ("b", zero)])["payload_reply_GBps"]
        self.assertEqual(balanced_zero["valid_ports"], 2)
        self.assertEqual(balanced_zero["mean"], 0)
        self.assertIsNone(balanced_zero["cv_pct"])

    def test_port_balance_has_independent_gather_reply_and_du_metrics(self):
        commands, _, _ = analyze_commands([row(1, 0, 0, 100, 150, 200),
                                           row(2, 0, 0, 50, 150, 250)])
        for command, classify in zip(commands, (20, 40)):
            command.update(classify_union_mean_us=classify, classify_union_max_us=classify*2)
        result = port_balance([(str(i), command_summary([command]))
                               for i, command in enumerate(commands)])
        self.assertEqual(result["reply_p95_us"]["mean"], 150)
        self.assertEqual(result["total_p95_us"]["mean"], 225)
        self.assertEqual(result["classify_union_mean_p50_us"]["mean"], 30)
        self.assertEqual(result["classify_union_max_p95_us"]["mean"], 60)

    def test_invalid_measurements(self):
        for key, value in (("payload_bytes", "-1"), ("io_count", "-1"),
                           ("classify_union_max_us", "nan"), ("classify_main_merge_mean_us", "inf"),
                           ("index_load_mean_us", "-1")):
            with self.subTest(key=key):
                raw = row(1, 0, 0, 0, 50, 100)
                raw[key] = value
                with self.assertRaises(ValueError):
                    analyze_commands([raw])

    def test_per_command_cli_multifile_warmup_and_empty_port(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-cli-") as tmp:
            root = Path(tmp)
            sources = []
            for name, count in (("a", 1000), ("b", 2000), ("empty", None)):
                directory = root/name
                directory.mkdir()
                source = directory/"overlap-19090.csv"
                raw = [row(g, 0, 0, 20, 80, 120) for g in (1, 9)] if count is not None else []
                for r in raw:
                    r.update(payload_bytes=str(count*656), io_count=str(count),
                             classify_union_mean_us="12.5", classify_main_merge_mean_us="6")
                fields = list(dict.fromkeys([*row(1, 0, 0, 0, 0, 0), *TRAFFIC,
                                             "classify_union_mean_us", "classify_main_merge_mean_us"]))
                with source.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(raw)
                sources.append(source)
            output = root/"commands.csv"
            p = subprocess.run([sys.executable, str(script), *(str(path) for path in sources),
                                "--per-command", "--print-all", "--warmup-steps", "1", "--output", str(output)],
                               check=True, capture_output=True, text=True, timeout=30)
            self.assertIn("KVGET_LATENCY source=ALL commands=2", p.stdout)
            self.assertIn("warmup_skipped=2 incomplete=0", p.stdout)
            self.assertIn("KVGET_PORT_SERVICE_TABLE", p.stdout)
            self.assertIn("KVGET_PORT_LATENCY_TABLE", p.stdout)
            self.assertIn("KVGET_PORT_BALANCE metric=payload_reply_GBps valid_ports=2 missing_ports=1", p.stdout)
            self.assertEqual(p.stdout.count("KVGET_COMMAND "), 2)
            self.assertNotIn("KVGET_SLOW ", p.stdout)
            with output.open(newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, list(COMMAND_FIELDS))
                commands = list(reader)
            self.assertEqual(len(commands), 2)
            self.assertEqual({r["source"] for r in commands}, {str(path) for path in sources[:2]})
            self.assertTrue(all(r["generation"] == "9" for r in commands))
            self.assertTrue(all(r["classify_main_merge_mean_us"] == "6.000" for r in commands))
            self.assertTrue(all(r["accepted_to_final_post_us"] == "60.000" for r in commands))
            self.assertEqual(commands[0]["payload_reply_GBps"], "6.560")
            self.assertEqual(commands[0]["kv_reply_Mops"], "10.000")
            self.assertTrue(all(r["metadata_bytes"] == "" for r in commands))

    def test_per_command_cli_keeps_all_csv_rows_but_caps_terminal(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-cli-") as tmp:
            source, output = Path(tmp)/"overlap.csv", Path(tmp)/"commands.csv"
            raw = [row(g, 0, 0, 0, 10, 100+g) for g in range(1, 13)]
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(raw[0]))
                writer.writeheader()
                writer.writerows(raw)
            p = subprocess.run([sys.executable, str(script), str(source), "--per-command", "--warmup-steps", "0",
                                "--output", str(output)],
                               check=True, capture_output=True, text=True, timeout=30)
            self.assertEqual(p.stdout.count("KVGET_SLOW "), 10)
            self.assertIn("commands=12 warmup_skipped=0 incomplete=0", p.stdout)
            self.assertIn("metric=payload_reply_GBps samples=0 mean=NA", p.stdout)
            with output.open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 12)

    def test_cli_splits_kinds_after_per_source_session_layer_group_warmup(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-cli-") as tmp:
            root, sources = Path(tmp), []
            # 两端口、两连接、两层、两network group各自剔除首轮，不用generation==1猜step。
            for port in (19090, 19091):
                raw = []
                for session in (1, 2):
                    for layer in (3, 4):
                        for group in (0, 1):
                            for generation in (5+group, 13+group):
                                r = row(generation, group, 0, 100, 150, 200, session=session, layer=layer)
                                r.update(io_count="1000", payload_bytes="656000",
                                         classify_union_mean_us="20" if layer == 3 else "0")
                                raw.append(r)
                source = root/f"overlap-{port}.csv"
                with source.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(raw[0]))
                    writer.writeheader()
                    writer.writerows(reversed(raw))
                sources.append(source)
            output = root/"commands.csv"
            p = subprocess.run([sys.executable, str(script), *(str(path) for path in sources),
                                "--per-command", "--du-layers", "3,7", "--output", str(output)],
                               check=True, capture_output=True, text=True, timeout=30)
            self.assertIn("source=du_layers warmup_steps=1", p.stdout)
            self.assertIn("commands=16 warmup_skipped=16 incomplete=0", p.stdout)
            self.assertIn("KVGET_LATENCY source=ALL commands=8 kind=DU_AND_GATHER", p.stdout)
            self.assertIn("KVGET_LATENCY source=ALL commands=8 kind=GATHER_ONLY", p.stdout)
            self.assertIn("positive_p50=20.000 positive_p95=20.000 positive_p99=20.000 positive_max=20.000 "
                          "kind=DU_AND_GATHER", p.stdout)
            for kind in ("DU_AND_GATHER", "GATHER_ONLY"):
                self.assertIn(f"NOT_machine_throughput kind={kind}", p.stdout)
                balance = next(line for line in p.stdout.splitlines()
                               if line.startswith("KVGET_PORT_BALANCE metric=payload_reply_GBps ")
                               and line.endswith(f"kind={kind}"))
                self.assertIn("valid_ports=2 missing_ports=0 mean=6.560 cv_pct=0.000", balance)
            with output.open(newline="") as f:
                commands = list(csv.DictReader(f))
            self.assertEqual(len(commands), 16)
            self.assertEqual({r["generation"] for r in commands}, {"13", "14"})
            self.assertEqual({r["command_kind"] for r in commands}, {"DU_AND_GATHER", "GATHER_ONLY"})

    def test_cli_model_topology_keeps_unexpected_layers_unknown(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-cli-") as tmp:
            root = Path(tmp)
            source, output, config = root/"overlap.csv", root/"commands.csv", root/"config.json"
            raw = [row(layer+1, 0, 0, 100, 150, 200, layer=layer) for layer in (2, 3, 4)]
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(raw[0]))
                writer.writeheader()
                writer.writerows(raw)
            with config.open("w") as f:
                json.dump({"text_config": {"num_hidden_layers": 5,
                          "indexer_types": ["full", "full", "full", "shared", "shared"]}}, f)
            p = subprocess.run([sys.executable, str(script), str(source), "--per-command", "--warmup-steps", "0",
                                "--model-config", str(config), "--output", str(output)],
                               check=True, capture_output=True, text=True, timeout=30)
            self.assertIn("source=model_config warmup_steps=0", p.stdout)
            for kind in ("DU_AND_GATHER", "GATHER_ONLY", "UNKNOWN"):
                self.assertIn(f"KVGET_LATENCY source=ALL commands=1 kind={kind}", p.stdout)
            self.assertIn("存在模型shared拓扑之外的layer", p.stdout)
            with output.open(newline="") as f:
                self.assertEqual([r["command_kind"] for r in csv.DictReader(f)],
                                 ["UNKNOWN", "DU_AND_GATHER", "GATHER_ONLY"])

    def test_cli_rejects_invalid_kind_configuration_without_writing(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-cli-") as tmp:
            root = Path(tmp)
            source, output, config = root/"overlap.csv", root/"commands.csv", root/"config.json"
            with source.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=list(row(1, 0, 0, 1, 2, 3))).writeheader()
            content = '{"indexer_types": ["full", "shared"]}'
            config.write_text(content)
            for extra in (["--du-layers", "1"], ["--model-config", str(config)],
                          ["--per-command", "--du-layers", "-1"],
                          ["--per-command", "--du-layers", "1,1"],
                          ["--per-command", "--du-layers", "1,"],
                          ["--per-command", "--model-config", str(config), "--du-layers", "1"],
                          ["--per-command", "--model-config", str(config), "--output", str(config)]):
                with self.subTest(extra=extra):
                    p = subprocess.run([sys.executable, str(script), str(source), "--output", str(output), *extra],
                                       capture_output=True, text=True, timeout=30)
                    self.assertEqual(p.returncode, 2, p.stderr)
                    self.assertFalse(output.exists())
                    self.assertEqual(config.read_text(), content)

    def test_overlap_cli_retains_original_pair_schema(self):
        script = Path(__file__).with_name("analyze_du_overlap.py")
        with tempfile.TemporaryDirectory(prefix="du-overlap-cli-") as tmp:
            source, output = Path(tmp)/"overlap.csv", Path(tmp)/"pairs.csv"
            raw = [row(1, 0, 0, 10, 100, 110), row(2, 1, 20, 30, 120, 130)]
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(raw[0]))
                writer.writeheader()
                writer.writerows(raw)
            p = subprocess.run([sys.executable, str(script), str(source), "--output", str(output)],
                               check=True, capture_output=True, text=True, timeout=30)
            self.assertIn("DU_OVERLAP pairs=1", p.stdout)
            self.assertNotIn("KVGET_PORT", p.stdout)
            with output.open(newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, list(FIELDS))
                self.assertEqual(next(reader)["overlap_us"], "80.000")

    def test_per_command_without_g1(self):
        rows, skipped, incomplete = analyze_commands([
            row(9, 0, 200, 230, 300, 330), row(1, 0, 0, 10, 100, 110),
            row(17, 0, 400, 410, "", "")])
        self.assertEqual((skipped, incomplete), (0, 1))
        self.assertEqual([r["generation"] for r in rows], [1, 9])
        self.assertEqual((rows[1]["queue_us"], rows[1]["reply_us"], rows[1]["total_us"]), (30, 100, 130))
        self.assertTrue(all(r["queue_us"] + r["reply_us"] == r["total_us"] for r in rows))
        self.assertTrue(all(r[key] is None for r in rows for key in TRAFFIC))
        missing = row(17, 0, 400, 410, "", "")
        missing["completion_cqe_us"] = None
        self.assertEqual(analyze_commands([missing])[2], 1)

    def test_traffic_counts_zero_miss_and_summary(self):
        a, b = row(1, 0, 0, 10, 100, 110), row(2, 1, 20, 30, 120, 130)
        a.update(requests="16", io_count="1600", payload_bytes="1049600", metadata_bytes="65536",
                 completion_bytes="8", reply_bytes="1115144", write_wqes="3")
        b.update(requests="4", io_count="0", payload_bytes="0", metadata_bytes="512",
                 completion_bytes="8", reply_bytes="520", write_wqes="2")
        commands, _, _ = analyze_commands([a, b, row(9, 0, 200, 210, 220, 230)])
        by_generation = {r["generation"]: r for r in commands}
        self.assertEqual(by_generation[1]["io_count"], 1600)
        self.assertEqual(by_generation[2]["payload_bytes"], 0)
        self.assertIsNone(by_generation[9]["payload_bytes"])
        pairs, _, _ = analyze([a, b])
        self.assertEqual(pairs[0]["g0_reply_bytes"], 1115144)
        self.assertEqual(pairs[0]["g1_write_wqes"], 2)
        output = io.StringIO()
        with redirect_stdout(output):
            print_command_summary(commands, "test")
        for value in ("counted_commands=2", "unknown_commands=1", "io_count_total=1600",
                      "reply_bytes_total=1115664", "write_wqes_total=5"):
            self.assertIn(value, output.getvalue())

    def test_per_command_warmup_and_invalid(self):
        source = [row(1, 0, 0, 10, 100, 110), row(9, 0, 200, 230, 300, 330),
                  row(2, 1, 0, 20, 100, 110), row(3, 0, 0, 20, 100, 110, layer=1),
                  row(1, 0, 0, 20, 100, 110, session=2)]
        rows, skipped, incomplete = analyze_commands(source, warmup_steps=1)
        self.assertEqual((skipped, incomplete), (4, 0))
        self.assertEqual([r["generation"] for r in rows], [9])
        for invalid in ([source[0]]*2, [row(1, 0, 0, 5, 2, 3)], [row(1, 0, 0, 1, 2, "nan")]):
            with self.assertRaises(ValueError):
                analyze_commands(invalid)

    def test_detail_preserved_and_old_csv_compatible(self):
        a,b=row(1,0,0,1,100,110),row(2,1,1,2,101,111)
        a.update(classify_main_merge_mean_us="12.5",classify_sibling_wait_max_us="2000")
        result,_,_=analyze([a,b])
        self.assertEqual(result[0]["g0_classify_main_merge_mean_us"],12.5)
        self.assertEqual(result[0]["g0_classify_sibling_wait_max_us"],2000)
        self.assertIsNone(result[0]["g1_sibling_merge_mean_us"])

    def test_overlap_and_out_of_order(self):
        result, skipped, incomplete = analyze([
            row(2, 1, 20, 30, 120, 130), row(1, 0, 0, 10, 100, 110)])
        self.assertEqual((skipped, incomplete), (0, 0))
        self.assertEqual(result[0]["overlap_us"], 80)
        self.assertEqual(result[0]["overlap_pct"], 80)
        self.assertEqual(result[0]["pair_span_us"], 120)
        self.assertEqual(result[0]["post_overlap_us"], 70)
        self.assertEqual(result[0]["g1_queue_us"], 10)

    def test_serial_and_queue(self):
        result, _, _ = analyze([row(1, 0, 0, 10, 100, 110), row(2, 1, 20, 120, 200, 210)])
        self.assertEqual(result[0]["overlap_us"], 0)
        self.assertEqual(result[0]["idle_gap_us"], 10)
        self.assertEqual(result[0]["g1_queue_us"], 100)
        self.assertEqual(result[0]["g1_seen_before_g0_post"], 1)
        self.assertEqual(result[0]["g1_started_before_g0_cqe"], 0)

    def test_containment_and_pairing(self):
        rows = [row(1, 0, 0, 1, 190, 200), row(2, 1, 10, 20, 90, 100)]
        rows += [row(3, 0, 0, 1, 3, 4, layer=1), row(4, 1, 1, 2, 4, 5, layer=1)]
        rows += [row(9, 0, 201, 202, 290, 300), row(10, 1, 210, 211, 295, 310)]
        result, _, _ = analyze(rows)
        self.assertEqual(result[0]["overlap_pct"], 100)
        result, skipped, _ = analyze(rows, warmup_steps=1)
        self.assertEqual(skipped, 2)
        self.assertEqual([r["g0_generation"] for r in result], [9])
        # 不跨连接配对。
        _, _, incomplete = analyze([row(1, 0, 0, 1, 2, 3), row(2, 1, 0, 1, 2, 3, session=2)])
        self.assertEqual(incomplete, 2)

    def test_incomplete_duplicate_and_bad_time(self):
        self.assertEqual(analyze([row(1, 0, 0, 1, "", "")])[2], 1)
        with self.assertRaises(ValueError):
            analyze([row(1, 0, 0, 1, 2, 3)]*2)
        with self.assertRaises(ValueError):
            analyze([row(1, 0, 0, 1, 2, 3), row(2, 1, 0, 5, 2, 3)])

    def test_cpp_recorder(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("需要 C++17 编译器")
        source = Path(__file__).with_name("test_du_overlap_trace.cpp")
        with tempfile.TemporaryDirectory(prefix="du-overlap-") as tmp:
            binary, output = Path(tmp)/"trace", Path(tmp)/"trace.csv"
            subprocess.run([compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                            str(source), "-o", str(binary)], check=True, timeout=60)
            subprocess.run([str(binary), str(output)], check=True, timeout=30)
            with output.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({r["session"] for r in rows}), 2)
            result, _, incomplete = analyze(rows)
            self.assertEqual(len(result), 2)
            self.assertEqual(incomplete, 1)
            self.assertGreater(result[0]["overlap_us"], 0)
            self.assertEqual(result[0]["g0_classify_union_mean_us"], 1.5)
            self.assertEqual(result[0]["g1_classify_union_max_us"], 3)
            self.assertIsNone(result[1]["g0_classify_union_mean_us"])
            commands, _, incomplete = analyze_commands(rows)
            self.assertEqual(incomplete, 2)
            by_generation = {r["generation"]: r for r in commands}
            self.assertEqual(by_generation[1]["requests"], 16)
            self.assertEqual(by_generation[1]["io_count"], 1600)
            self.assertEqual(by_generation[1]["reply_bytes"], 1600*656+65536+8)
            self.assertEqual(by_generation[2]["requests"], 4)
            self.assertEqual(by_generation[9]["payload_bytes"], 0)
            self.assertEqual(by_generation[9]["write_wqes"], 2)
            self.assertEqual(result[0]["g1_io_count"], 400)
            self.assertTrue(all(rows[4][key] == "" for key in TRAFFIC))


if __name__ == "__main__":
    unittest.main()
