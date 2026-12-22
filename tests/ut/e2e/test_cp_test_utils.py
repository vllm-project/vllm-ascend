# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

from tests.e2e.common.cp_test_utils import (
    MooncakeReadTracker,
    _CPSchedulingStats,
    _CPWorkload,
    check_cp_accuracy,
    check_cp_scheduling_and_cache,
)
from tests.ut.base import TestBase


def _scheduler_stats(prefill, decode, start=0, graph=None):
    step = SimpleNamespace(
        num_ctx_requests=int(prefill > 0),
        num_ctx_tokens=prefill,
        num_generation_tokens=decode,
        scheduled_workload=SimpleNamespace(sum_prefill_kv_tokens=start),
    )
    return SimpleNamespace(iteration_records=[step], cudagraph_stats=graph)


class TestCPTestUtils(TestBase):
    def _workload_runner(self):
        def encode(text, *, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return list(text.encode())

        runner = Mock()
        runner.model.get_tokenizer.return_value.encode.side_effect = encode
        runner.model.get_metrics.return_value = {}
        return runner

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
        generate.return_value = [([1], " z", None), ([2], " w ", None)]
        reference = check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected="capture")
        self.assertEqual(reference, goldens[1])
        check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)
        check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=[reference])

        for first, second in [(" x", " w"), (" w", " z"), ("  z", " w")]:
            with self.subTest(first=first, second=second), self.assertRaises(AssertionError):
                generate.return_value = [([1], first, None), ([2], second, None)]
                check_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)

    def test_capture_requires_one_nonempty_generation_per_prompt(self):
        runner = Mock()
        token = ([1], "x", None)
        for outputs, error in [
            ([], ValueError),
            ([token, token], ValueError),
            ([([], "", None)], AssertionError),
            ([([2], "", None)], AssertionError),
        ]:
            with self.subTest(outputs=outputs), self.assertRaises(error):
                runner.generate_greedy_logprobs.return_value = outputs
                check_cp_accuracy(runner, prompts=["A"], max_tokens=16, expected="capture")

    def test_mixed_step_and_padded_decode_are_independent(self):
        stats = _CPSchedulingStats(max_short=64, long_tokens=2085)

        def record(prefill, decode, mode, padding, start=0):
            graph = SimpleNamespace(runtime_mode=mode, num_unpadded_tokens=3, num_paddings=padding)
            stats.record(_scheduler_stats(prefill, decode, start, graph), None)

        record(512, 0, "PIECEWISE", 1)
        record(0, 3, "FULL", 0)
        record(64, 1, "NONE", 0)
        record(37, 2, "NONE", 0, start=2048)
        self.assertTrue(stats.piecewise)
        self.assertFalse(stats.mixed)
        self.assertFalse(stats.padded_decode)
        record(510, 2, "NONE", 0)
        record(0, 3, "FULL", 1)
        self.assertTrue(stats.mixed)
        self.assertTrue(stats.padded_decode)

    def test_speculative_padding_requires_three_full_decode_queries(self):
        stats = _CPSchedulingStats(max_short=64, long_tokens=2085, decode_query_len=4)
        for tokens, is_decode, expected in [(3, True, False), (12, False, False), (12, True, True)]:
            with self.subTest(tokens=tokens, is_decode=is_decode):
                graph = SimpleNamespace(
                    runtime_mode="FULL", num_unpadded_tokens=tokens, num_paddings=4, is_decode=is_decode
                )
                stats.record(_scheduler_stats(0, tokens, graph=graph), None)
                self.assertEqual(stats.padded_decode, expected)

    def test_boundary_batch_cannot_supply_missing_mixed_step(self):
        runner = self._workload_runner()
        loggers = runner.model.llm_engine.logger_manager.stat_loggers = []

        def generate(inputs, sampling, **kwargs):
            # Only the boundary batch mixes prefill and decode.
            mixed = len(inputs[0]["prompt_token_ids"]) == 511
            for logger in loggers:
                logger.record(_scheduler_stats(510, 2 if mixed else 0), None)
            return [
                SimpleNamespace(
                    prompt_token_ids=p["prompt_token_ids"],
                    num_cached_tokens=0,
                    outputs=[SimpleNamespace(token_ids=[1] * sampling.max_tokens)],
                )
                for p in inputs
            ]

        runner.model.generate.side_effect = generate
        with self.assertRaisesRegex(AssertionError, "No iteration"):
            check_cp_scheduling_and_cache(runner, virtual_block_size=512, use_pool=False, piecewise=False)
        self.assertFalse(loggers)

    def test_short_cache_tails_use_independent_cold_references(self):
        runner = self._workload_runner()
        workload = _CPWorkload(runner, virtual_block_size=512)
        self.assertEqual([len(p) for p in (workload.short, workload.medium, workload.long)], [23, 64, 2085])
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
        reference = workload._generate(workload.long)
        workload.check_cache_reuse(reference, use_pool=False)
        self.assertCountEqual(observed, [(2049, 0), (2049, 2048), (2050, 0), (2050, 2048)])

        cache.clear()
        corrupt_tail = True
        reference = workload._generate(workload.long)
        with self.assertRaisesRegex(AssertionError, "APC mismatch at 2050"):
            workload.check_cache_reuse(reference, use_pool=False)

    def test_pd_transfer_distinguishes_remote_kv_from_local_hits_and_recomputation(self):
        reads = MooncakeReadTracker(dcp_size=2, interleave=128)

        def read(req, rank, size=4096):
            reads.record(
                f"KV cache transfer for requests ['{req}-0-1234abcd'] took 0.33 ms "
                f"(27 ranges, {size} bytes). local_ip 127.0.0.1 local_device_id {rank} remote_session_id peer"
            )

        def counts(local, remote, computed):
            return {"local_cache_hit": local, "external_kv_transfer": remote, "local_compute": computed}

        direct = counts(0, 0, 421)
        cold = counts(0, 420, 422)
        warm = counts(256, 584, 423)
        read("cmpl-short", 0)
        reads.check_transfer("cmpl-short", direct, counts(0, 4, 422), 5, warm=False, timeout=0)
        read("cmpl-cold", 0)
        read("cmpl-warm", 1)
        read("cmpl-cold", 1, size=0)
        with self.assertRaisesRegex(AssertionError, "Missing Mooncake READ"):
            reads.check_transfer("cmpl-cold", direct, cold, 421, warm=False, timeout=0)
        read("cmpl-cold", 1)
        reads.check_transfer("cmpl-cold", direct, cold, 421, warm=False, timeout=0)
        read("cmpl-warm", 0)
        reads.check_transfer("cmpl-warm", cold, warm, 421, warm=True, timeout=0)
        for after in (counts(256, 164, 422), counts(0, 419, 423), counts(0, 0, 842), counts(0, 10, 422)):
            with self.subTest(after=after), self.assertRaises(AssertionError):
                reads.check_transfer("cmpl-cold", direct, after, 421, warm=False, timeout=0)
        with self.assertRaises(AssertionError):
            reads.check_transfer("cmpl-cold", direct, cold, 421, warm=True, timeout=0)

        reads.record("KV cache transfer for requests ['cmpl-other-0'] changed format")
        with self.assertRaisesRegex(AssertionError, "changed format"):
            reads.check_transfer("cmpl-other", direct, cold, 421, warm=False, timeout=0)
