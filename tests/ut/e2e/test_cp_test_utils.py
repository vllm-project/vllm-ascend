# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.common.cp_test_utils import (
    CPTopologyProbe,
    _CPSchedulingStats,
    _CPWorkload,
    check_cp_accuracy,
    check_cp_prefix_cache,
    check_cp_scheduling_and_cache,
    check_cp_spec_decode,
    check_cp_topology,
    cp_workload_runner_kwargs,
    expected_cp_groups,
    get_cp_counter,
)
from tests.e2e.common.mooncake_pd import (
    MooncakePDCluster,
    _MooncakeReadTracker,
    check_mooncake_pd_transfer,
    start_mooncake_pd,
)
from tests.ut.base import TestBase


def _record_step(stats, prefill, decode, *, start=0, mode="NONE", padding=0, **flags):
    step = SimpleNamespace(
        num_ctx_requests=int(prefill > 0),
        num_ctx_tokens=prefill,
        num_generation_tokens=decode,
        scheduled_workload=SimpleNamespace(sum_prefill_kv_tokens=start),
    )
    graph = SimpleNamespace(runtime_mode=mode, num_unpadded_tokens=prefill + decode, num_paddings=padding, **flags)
    stats.record(SimpleNamespace(iteration_records=[step], cudagraph_stats=graph), None)


class TestCPTestUtils(TestBase):
    def _workload_runner(self):
        def encode(text, *, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return list(text.encode())

        runner = Mock()
        runner.model.get_tokenizer.return_value.encode.side_effect = encode
        runner.model.get_metrics.return_value = {}
        return runner

    def test_topology_groups_and_probe_deduplicate_layer_wrappers(self):
        self.assertEqual(
            [g["dcp"] for g in expected_cp_groups(2, 2, 2)],
            [[0, 2], [1, 3], [0, 2], [1, 3]],
        )
        self.assertEqual(
            [g["dcp"] for g in expected_cp_groups(2, 2, 4)],
            [[0, 1, 2, 3]] * 4,
        )
        self.assertEqual(
            [g["dcp"] for g in expected_cp_groups(4, 1, 2)],
            [[0, 1], [0, 1], [2, 3], [2, 3]],
        )

        shared_impl = SimpleNamespace(dcp_group=SimpleNamespace(ranks=[0, 2]), dcp_q_replicate_enabled=False)
        other_impl = SimpleNamespace(dcp_group=SimpleNamespace(ranks=[0, 2]))
        probe = CPTopologyProbe()
        probe.model_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                compilation_config=SimpleNamespace(
                    static_forward_context={
                        "layer.0": SimpleNamespace(impl=shared_impl),
                        "layer.0.attn": SimpleNamespace(impl=shared_impl),
                        "layer.1.attn": SimpleNamespace(impl=other_impl),
                    }
                ),
                parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=128),
            )
        )
        self.assertEqual(probe.get_attention_impls(), [shared_impl, other_impl])
        self.assertEqual(probe.get_attention_impls(required_attr="dcp_q_replicate_enabled"), [shared_impl])

        # Both MLA layers must participate, even when one loses its group.
        probe._dcp_impl_attr = "dcp_q_replicate_enabled"
        other_impl.dcp_q_replicate_enabled = False
        with patch.multiple(
            "vllm.distributed",
            get_tp_group=lambda: SimpleNamespace(ranks=[0, 1]),
            get_pcp_group=lambda: SimpleNamespace(ranks=[0, 2]),
            get_dcp_group=lambda: SimpleNamespace(ranks=[0, 2]),
        ):
            self.assertEqual(probe.get_cp_topology()["dcp"], [0, 2])
            del other_impl.dcp_group
            with self.assertRaisesRegex(AssertionError, "dcp_group"):
                probe.get_cp_topology()
            # Non-DCPImplMixin backends (e.g. DSA-V4.1, QSA) resolve get_dcp_group() dynamically.
            del shared_impl.dcp_group
            probe._dcp_impl_attr = None
            self.assertEqual(probe.get_cp_topology()["dcp"], [0, 2])

        runner = Mock()
        runner.model.collective_rpc.return_value = [
            {**groups, "interleave": 128} for groups in expected_cp_groups(2, 2, 2)
        ]
        check_cp_topology(runner, tp_size=2, pcp_size=2, dcp_size=2, interleave=128)
        runner.model.collective_rpc.return_value[1]["dcp"] = [0, 1]
        with self.assertRaisesRegex(AssertionError, "CP topology mismatch"):
            check_cp_topology(runner, tp_size=2, pcp_size=2, dcp_size=2, interleave=128)

    def test_counter_sums_same_name_across_engines(self):
        runner = Mock()
        hits = "vllm:prefix_cache_hits"
        runner.model.get_metrics.return_value = [
            Counter(hits, {"engine": "0"}, 256),
            Counter(hits, {"engine": "1"}, 128),
            Counter("vllm:prefix_cache_queries", {}, 512),
        ]
        self.assertEqual(get_cp_counter(runner, hits), 384)

    def test_prefix_uses_completion_ids_without_shortening_generation(self):
        runner = Mock()
        runner.generate_greedy_logprobs.return_value = [([11, 12, 13], "full completion", None)]
        tokenizer = runner.model.get_tokenizer.return_value
        tokenizer.decode.return_value = " two tokens"
        check_cp_accuracy(runner, prompts=["A"], max_tokens=32, output_prefix_tokens=2, expected=[["A two tokens"]])
        runner.generate_greedy_logprobs.assert_called_once_with(["A"], 32, num_logprobs=None)
        tokenizer.decode.assert_called_once_with([11, 12], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def test_match_whole_batches_in_order(self):
        runner = Mock()
        generate = runner.generate_greedy_logprobs
        prompts = ["A", "B"]
        goldens = [("A x", "B y"), ("A z", "B w")]
        z, w = ([1], " z", None), ([2], " w ", None)
        generate.return_value = [z, w]
        cold = check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)
        self.assertEqual(cold, goldens[1])
        check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=[cold])

        for outputs in ([], [z], [z, w, w]):
            with self.subTest(outputs=outputs), self.assertRaises(ValueError):
                generate.return_value = outputs
                check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)
        for outputs, reason in [
            ([([], " z", None), w], "No tokens"),
            ([([1], "", None), w], "Empty completion"),
            ([([1], " x", None), w], "Expected one of"),
            ([w, z], "Expected one of"),
            ([([1], "  z", None), w], "Expected one of"),
        ]:
            with self.subTest(outputs=outputs), self.assertRaisesRegex(AssertionError, reason):
                generate.return_value = outputs
                check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)

    def test_spec_decode_and_prefix_cache_enforce_draft_and_virtual_block_deltas(self):
        runner = Mock()
        runner.generate_greedy_logprobs.return_value = [([1], " ok", None)]

        def metrics(drafts, accepted):
            return [
                Counter("vllm:spec_decode_num_drafts", {}, drafts),
                Vector("vllm:spec_decode_num_accepted_tokens_per_pos", {}, accepted),
            ]

        def check_rates(before, after):
            runner.model.get_metrics.side_effect = [before, after]
            check_cp_spec_decode(
                runner,
                prompts=["P"],
                max_tokens=8,
                expected=[["P ok"]],
                num_speculative_tokens=2,
                min_acceptance_rates=[0.52, 0.20],
                acceptance_tolerance=0.03,
            )

        check_rates([Counter("vllm:spec_decode_num_drafts", {}, 0)], metrics(10, [5, 2]))
        with self.assertRaisesRegex(AssertionError, "below minimum"):
            check_rates([], metrics(10, [4, 2]))
        # Prior requests must neither hide a failed position nor dilute a passing one.
        with self.assertRaisesRegex(AssertionError, "position 1 .*below minimum"):
            check_rates(metrics(100, [100, 50]), metrics(110, [105, 50]))
        check_rates(metrics(100, [0, 0]), metrics(110, [5, 2]))

        runner.model.get_metrics.side_effect = None
        runner.model.get_metrics.return_value = [Counter("vllm:spec_decode_num_drafts", {}, 10)]
        with self.assertRaisesRegex(AssertionError, "No speculative drafts"):
            check_cp_spec_decode(runner, prompts=["P"], max_tokens=8, expected=[["P ok"]], num_speculative_tokens=2)

        # Prompt of exact block length (256) leaves 1 token for compute (0 hits); 257 hits 256 tokens.
        runner.generate_greedy_logprobs.return_value = [([1], " a", None), ([2], " b", None)]
        runner.model.get_tokenizer.return_value.encode.side_effect = lambda p: [1] * int(p)
        runner.model.get_metrics.side_effect = [
            [Counter("vllm:prefix_cache_hits", {}, 100)],
            [Counter("vllm:prefix_cache_hits", {}, 356)],
        ]
        check_cp_prefix_cache(
            runner,
            prompts=["256", "257"],
            max_tokens=8,
            expected=[["256 a", "257 b"]],
            virtual_block_size=256,
        )

    def test_mixed_step_and_padded_decode_are_independent(self):
        stats = _CPSchedulingStats(max_short=64, long_tokens=2085)

        _record_step(stats, 3, 0, mode="PIECEWISE", padding=1)
        _record_step(stats, 0, 3, mode="FULL")
        _record_step(stats, 64, 1)
        _record_step(stats, 37, 2, start=2048)
        self.assertTrue(stats.piecewise)
        self.assertFalse(stats.mixed)
        self.assertFalse(stats.padded_decode)
        _record_step(stats, 510, 2)
        _record_step(stats, 0, 3, mode="FULL", padding=1)
        self.assertTrue(stats.mixed)
        self.assertTrue(stats.padded_decode)

    def test_speculative_padding_and_runner_kwargs_scale_with_decode_query_len(self):
        kwargs = cp_workload_runner_kwargs("FULL_AND_PIECEWISE", decode_query_len=4)
        self.assertEqual(kwargs["compilation_config"]["cudagraph_capture_sizes"], [4, 8, 16, 256, 512])
        runner = self._workload_runner()
        self.assertEqual(_CPWorkload(runner, 512, decode_query_len=4).sampling.max_tokens, 32)

        stats = _CPSchedulingStats(max_short=64, long_tokens=2085, decode_query_len=4)
        for tokens, is_decode, expected in [(3, True, False), (12, False, False), (12, True, True)]:
            with self.subTest(tokens=tokens, is_decode=is_decode):
                _record_step(stats, 0, tokens, mode="FULL", padding=4, is_decode=is_decode)
                self.assertEqual(stats.padded_decode, expected)

    def test_missing_mixed_step_stops_before_boundary_batch(self):
        runner = self._workload_runner()
        loggers = runner.model.llm_engine.logger_manager.stat_loggers = []

        def generate(inputs, sampling, **kwargs):
            self.assertTrue(loggers)
            self.assertEqual([len(p["prompt_token_ids"]) for p in inputs], [23, 64, 2085])
            output = SimpleNamespace(token_ids=[1] * sampling.max_tokens)
            return [
                SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], num_cached_tokens=0, outputs=[output])
                for p in inputs
            ]

        runner.model.generate.side_effect = generate
        with self.assertRaisesRegex(AssertionError, "No iteration"):
            check_cp_scheduling_and_cache(runner, virtual_block_size=512, use_pool=False, piecewise=False)
        runner.model.generate.assert_called_once()
        self.assertFalse(loggers)

    def test_short_cache_tails_use_independent_cold_references(self):
        runner = self._workload_runner()
        workload = _CPWorkload(runner, virtual_block_size=512)
        self.assertNotEqual(workload.long[:512], workload.unrelated[:512])
        cache = set()
        observed = []
        corrupt_tail = False

        def generate(inputs, sampling, **kwargs):
            (request,) = inputs
            ids = request["prompt_token_ids"]
            key = (request["cache_salt"], tuple(ids[:2048]))
            cached = 2048 if key in cache else 0
            cache.add(key)
            if len(ids) in (2049, 2050):
                observed.append((len(ids), cached))
            output = SimpleNamespace(token_ids=ids[-sampling.max_tokens :])
            if corrupt_tail and cached and len(ids) == 2050:
                output.token_ids[-1] += 1
            return [SimpleNamespace(prompt_token_ids=ids, num_cached_tokens=cached, outputs=[output])]

        runner.model.generate.side_effect = generate
        workload.check_cache_reuse(use_pool=False)
        self.assertCountEqual(observed, [(2049, 0), (2049, 2048), (2050, 0), (2050, 2048)])

        cache.clear()
        corrupt_tail = True
        with self.assertRaisesRegex(AssertionError, "APC mismatch at 2050"):
            workload.check_cache_reuse(use_pool=False)

        # Small virtual blocks (e.g. GQA block_size=16) must not hit short/medium prefixes on cold paths.
        small_runner = self._workload_runner()
        loggers: list[Any] = []
        small_runner.model.llm_engine.logger_manager.stat_loggers = loggers
        block_cache: set[tuple[str, tuple[int, ...]]] = set()

        def generate_block16(inputs, sampling, **kwargs):
            for logger in loggers:
                _record_step(logger, 510, 2)
                _record_step(logger, 0, 3, mode="FULL", padding=1)
            results = []
            for req in inputs:
                ids = req["prompt_token_ids"]
                salt = req["cache_salt"]
                cached = 0
                for end in range(16, len(ids), 16):
                    if (salt, tuple(ids[:end])) not in block_cache:
                        break
                    cached = end
                for end in range(16, len(ids) + 1, 16):
                    block_cache.add((salt, tuple(ids[:end])))
                output = SimpleNamespace(token_ids=ids[-sampling.max_tokens :])
                results.append(SimpleNamespace(prompt_token_ids=ids, num_cached_tokens=cached, outputs=[output]))
            return results

        small_runner.model.generate.side_effect = generate_block16
        check_cp_scheduling_and_cache(small_runner, virtual_block_size=16, use_pool=False, piecewise=False)

    @patch("tests.e2e.common.mooncake_pd._mooncake_server")
    def test_pd_ports_follow_worker_counts_after_a_gap(self, launch):
        # The first HTTP port is busy. Its replacement is free on loopback but busy for KV.
        def available_port(start, end, host):
            if (host, start) in {("127.0.0.1", 26775), ("127.0.0.2", 26776)}:
                return start + 1
            return start

        with (
            patch.dict("os.environ", VLLM_HOST_IP="127.0.0.2"),
            patch("tests.e2e.common.mooncake_pd.get_available_port", side_effect=available_port),
            start_mooncake_pd(
                model="test",
                prefill={"tp_size": 1, "pcp_size": 1, "dcp_size": 1},
                decode={"tp_size": 2, "pcp_size": 1, "dcp_size": 2},
                model_args=["--enable-prefix-caching"],
                interleave=128,
                kv_connector_extra_config={"use_layerwise": True},
            ) as cluster,
        ):
            self.assertEqual(cluster.p_url, "http://127.0.0.1:26782")
            self.assertEqual(cluster.d_url, "http://127.0.0.1:26783")
            commands, reads = launch.call_args.args
            self.assertIs(cluster.reads, reads)
            self.assertEqual((reads.tp_size, reads.dcp_size, reads.interleave), (2, 2, 128))
            for cmd, role, port in zip(commands, ("kv_producer", "kv_consumer"), (26777, 26779), strict=True):
                self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
                config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
                self.assertEqual((config["kv_role"], config["kv_port"]), (role, port))
                self.assertEqual(config["kv_connector_extra_config"], {"use_layerwise": True})
                self.assertIn("--enable-prefix-caching", cmd)

    def test_pd_transfer_distinguishes_remote_kv_from_local_hits_and_recomputation(self):
        reads = _MooncakeReadTracker(dcp_size=2, interleave=128)

        def read(req, rank, size=4096, tracker=reads):
            tracker.record(
                f"KV cache transfer for requests ['{req}-0-1234abcd'] took 0.33 ms "
                f"(27 ranges, {size} bytes). local_ip 127.0.0.1 local_device_id {rank} remote_session_id peer"
            )

        def counts(local, remote, computed):
            return {"local_cache_hit": local, "external_kv_transfer": remote, "local_compute": computed}

        direct = counts(0, 0, 421)
        cold = counts(0, 420, 422)
        warm = counts(256, 584, 423)
        read("cmpl-short", 0)
        self.assertEqual(reads.check_transfer("cmpl-short", direct, counts(0, 4, 422), 5, warm=False, timeout=0), 4096)
        read("cmpl-short-extra", 0)
        read("cmpl-short-extra", 1)
        with self.assertRaisesRegex(AssertionError, "Unexpected Mooncake READ ranks"):
            reads.check_transfer("cmpl-short-extra", direct, counts(0, 4, 422), 5, warm=False, timeout=0)
        read("cmpl-cold", 0, size=8192)
        read("cmpl-warm", 1, size=4096)
        read("cmpl-cold", 1, size=0)
        with self.assertRaisesRegex(AssertionError, "Missing Mooncake READ"):
            reads.check_transfer("cmpl-cold", direct, cold, 421, warm=False, timeout=0)
        read("cmpl-cold", 1, size=8192)
        self.assertEqual(reads.check_transfer("cmpl-cold", direct, cold, 421, warm=False, timeout=0), 16384)
        read("cmpl-warm", 0, size=4096)
        self.assertEqual(reads.check_transfer("cmpl-warm", cold, warm, 421, warm=True, timeout=0), 8192)
        for after in (counts(256, 164, 422), counts(0, 419, 423), counts(0, 0, 842), counts(0, 10, 422)):
            with self.subTest(after=after), self.assertRaises(AssertionError):
                reads.check_transfer("cmpl-cold", direct, after, 421, warm=False, timeout=0)
        with self.assertRaises(AssertionError):
            reads.check_transfer("cmpl-cold", direct, cold, 421, warm=True, timeout=0)

        # Multi-TP groups (e.g. TP4 DCP2) require every TP rank owning the shard to pull.
        tp4_reads = _MooncakeReadTracker(dcp_size=2, interleave=128, tp_size=4)
        read("cmpl-tp4", 0, tracker=tp4_reads)
        with self.assertRaisesRegex(AssertionError, "Missing Mooncake READ"):
            tp4_reads.check_transfer("cmpl-tp4", direct, counts(0, 4, 422), 5, warm=False, timeout=0)
        read("cmpl-tp4", 2, tracker=tp4_reads)
        tp4_reads.check_transfer("cmpl-tp4", direct, counts(0, 4, 422), 5, warm=False, timeout=0)

        reads.record("KV cache transfer for requests ['cmpl-other-0'] changed format")
        with self.assertRaisesRegex(AssertionError, "changed format"):
            reads.check_transfer("cmpl-other", direct, cold, 421, warm=False, timeout=0)

    @patch("tests.e2e.common.mooncake_pd.requests.post")
    @patch("tests.e2e.common.mooncake_pd.requests.get")
    def test_check_mooncake_pd_transfer_verifies_end_to_end_http_and_metrics_flow(self, mock_get, mock_post):
        reads = _MooncakeReadTracker(dcp_size=2, interleave=128)
        for req, ranks, size in [
            ("cmpl-cold0", (0,), 4096),
            ("cmpl-cold1", (0, 1), 8192),
            ("cmpl-warm1", (0, 1), 4096),
        ]:
            for rank in ranks:
                reads.record(
                    f"KV cache transfer for requests ['{req}-0'] took 0.2 ms "
                    f"(4 ranges, {size} bytes). local_ip 127.0.0.1 local_device_id {rank} remote_session_id peer"
                )

        def prom(local, remote, compute):
            text = (
                f'vllm:prompt_tokens_by_source_total{{source="local_cache_hit"}} {local}.0\n'
                f'vllm:prompt_tokens_by_source_total{{source="external_kv_transfer"}} {remote}.0\n'
                f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {compute}.0\n'
            )
            return SimpleNamespace(ok=True, status_code=200, text=text, raise_for_status=lambda: None)

        def reply(payload):
            return SimpleNamespace(ok=True, status_code=200, text="", json=lambda: payload)

        cluster = MooncakePDCluster("test", "http://p", "http://d", reads)
        salts: list[str] = []

        def run_flow() -> None:
            salts.clear()
            p_gets = iter([prom(0, 0, 426), prom(384, 0, 463)])
            d_gets = iter([prom(0, 0, 10), prom(0, 0, 30), prom(0, 4, 31), prom(0, 424, 32), prom(256, 588, 33)])
            mock_get.side_effect = lambda url, **_: next(p_gets if url.startswith("http://p/") else d_gets)
            params = {"do_remote_prefill": True, "remote_block_ids": [[1, 2]]}
            post_payloads = iter(
                [
                    {"choices": [{"text": " Paris"}]},
                    {"choices": [{"text": " r0"}], "usage": {"completion_tokens": 16}},
                    {"choices": [{"text": " r1"}], "usage": {"completion_tokens": 16}},
                    {"usage": {"prompt_tokens": 5}, "kv_transfer_params": params},
                    {"id": "cmpl-cold0", "choices": [{"text": " r0"}], "usage": {"completion_tokens": 16}},
                    {"usage": {"prompt_tokens": 421}, "kv_transfer_params": params},
                    {"id": "cmpl-cold1", "choices": [{"text": " r1"}], "usage": {"completion_tokens": 16}},
                    {"usage": {"prompt_tokens": 421}, "kv_transfer_params": params},
                    {"id": "cmpl-warm1", "choices": [{"text": " r1"}], "usage": {"completion_tokens": 16}},
                ]
            )

            def fake_post(url, *, json, timeout):
                if "kv_transfer_params" not in json:
                    salts.append(json.get("cache_salt"))
                elif url.startswith("http://d/"):
                    self.assertEqual(json["kv_transfer_params"], params)
                    self.assertNotIn("cache_salt", json)
                return reply(next(post_payloads))

            mock_post.side_effect = fake_post
            check_mooncake_pd_transfer(
                cluster,
                golden_prompts=["France:"],
                expected=["France: Paris"],
                transfer_prompts=["short", "long"],
                max_tokens=16,
            )

        run_flow()
        self.assertEqual(salts, ["golden", "reference", "reference"])

        # Re-pulling already cached blocks on the warm request must fail the byte-reduction check.
        reads.record(
            "KV cache transfer for requests ['cmpl-warm1-0'] took 0.2 ms "
            "(4 ranges, 8192 bytes). local_ip 127.0.0.1 local_device_id 0 remote_session_id peer"
        )
        with self.assertRaisesRegex(AssertionError, "did not reduce READ bytes"):
            run_flow()
