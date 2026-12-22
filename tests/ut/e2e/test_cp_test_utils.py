# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

from tests.e2e.common.cp_test_utils import MooncakeReads, _WorkloadStats, run_cp_accuracy, run_cp_workload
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
    def test_prefix_uses_completion_ids_without_shortening_generation(self):
        runner = Mock()
        runner.generate_greedy_logprobs.return_value = [([11, 12, 13], "full completion", None)]
        tokenizer = runner.model.get_tokenizer.return_value
        tokenizer.decode.return_value = " two tokens"
        run_cp_accuracy(runner, prompts=["A"], max_tokens=32, output_prefix_tokens=2, expected=[["A two tokens"]])
        runner.generate_greedy_logprobs.assert_called_once_with(["A"], 32, num_logprobs=None)
        tokenizer.decode.assert_called_once_with([11, 12], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def test_match_whole_batches_in_order(self):
        runner = Mock()
        generate = runner.generate_greedy_logprobs
        prompts = ["A", "B"]
        goldens = [("A x", "B y"), ("A z", "B w")]
        generate.return_value = [([1], " z", None), ([2], " w ", None)]
        reference = run_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected="capture")
        self.assertEqual(reference, goldens[1])
        run_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)
        run_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=[reference])

        for first, second in [(" x", " w"), (" w", " z"), ("  z", " w")]:
            with self.subTest(first=first, second=second), self.assertRaises(AssertionError):
                generate.return_value = [([1], first, None), ([2], second, None)]
                run_cp_accuracy(runner, prompts=prompts, max_tokens=16, expected=goldens)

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
                run_cp_accuracy(runner, prompts=["A"], max_tokens=16, expected="capture")

    def test_mixed_step_and_padded_decode_are_independent(self):
        stats = _WorkloadStats(max_short=64, long_tokens=2085)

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

    def test_boundary_batch_cannot_supply_missing_mixed_step(self):
        runner = Mock()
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
            run_cp_workload(runner, virtual_block_size=512, use_pool=False, piecewise=False)
        self.assertFalse(loggers)

    def test_pd_transfer_distinguishes_remote_kv_from_local_hits_and_recomputation(self):
        reads = MooncakeReads(dcp_size=2, interleave=128)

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
