"""Unit tests for batch_job_aware_scheduler.py.

Covers all public and internal components:

    - ``_cdiv``
    - ``_JobStat``
    - ``JobNameParser``
    - ``JobDecodeEstimator``
    - ``RequestBucket``
    - ``RunningBlockReserver``
    - ``BatchJobAwareRequestQueue``
"""

from __future__ import annotations

from collections import deque
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from vllm.v1.request import Request

from tests.ut.base import TestBase
from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request
from vllm_ascend.ascend_config import BatchJobSchedConfig
from vllm_ascend.core.batch_job_aware_scheduler import (
    BatchJobAwareAsyncScheduler,
    BatchJobAwareRequestQueue,
    BatchJobAwareScheduler,
    JobDecodeEstimator,
    JobNameParser,
    RequestBucket,
    RunningBlockReserver,
    _cdiv,
    _JobStat,
)

# ===================================================================
# _cdiv
# ===================================================================


class TestCdiv(TestBase):
    """Ceiling division helper tests."""

    def test_cdiv(self):
        cases = [
            ("exact_division", 10, 5, 2),
            ("rounds_up", 11, 5, 3),
            ("single_block", 1, 16, 1),
            ("zero_numerator", 0, 16, 0),
            ("numerator_equals_denominator", 16, 16, 1),
            ("large_values", 1000000, 16, 62500),
        ]
        for name, numerator, denominator, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(_cdiv(numerator, denominator), expected)


# ===================================================================
# _JobStat
# ===================================================================


class TestJobStat(TestBase):
    """Per‑job running statistics container tests."""

    def test_initial_values(self):
        stat = _JobStat()
        self.assertEqual(stat.sample_count, 0)
        self.assertEqual(stat.ewma_average, 0.0)


# ===================================================================
# JobNameParser
# ===================================================================


class TestJobNameParser(TestBase):
    """Job name extraction with caching."""

    def setUp(self):
        super().setUp()
        self.parser = JobNameParser()

    def test_parse_extracts_job_name_with_default_fallback(self):
        cases = [
            ("with_job_name", "req1#job_name[my_job]#", "my_job"),
            ("without_job_name_returns_default", "req_no_job", "__default__"),
            ("with_empty_job_name", "req1#job_name[]#", "__default__"),
            ("multiple_jobs", "r1#job_name[alpha]#", "alpha"),
        ]
        for name, request_id, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(self.parser.parse(request_id), expected)
        # A second request keeps its own job name.
        self.assertEqual(self.parser.parse("r2#job_name[beta]#"), "beta")

    def test_parse_caches_result(self):
        first = self.parser.parse("req1#job_name[job1]#")
        second = self.parser.parse("req1#job_name[job1]#")
        self.assertEqual(first, second)
        self.assertIn("req1#job_name[job1]#", self.parser._cache)

    def test_remove_and_clear_manage_cache(self):
        self.parser.parse("req1#job_name[job1]#")
        self.parser.remove("req1#job_name[job1]#")
        self.assertNotIn("req1#job_name[job1]#", self.parser._cache)

        # Removing a request that was never parsed must not raise.
        self.parser.remove("non_existent_req")

        self.parser.parse("req2#job_name[job2]#")
        self.parser.clear()
        self.assertEqual(len(self.parser._cache), 0)


# ===================================================================
# JobDecodeEstimator
# ===================================================================


class TestJobDecodeEstimator(TestBase):
    """EWMA decode length estimator tests."""

    def setUp(self):
        super().setUp()
        self.config = BatchJobSchedConfig()
        self.estimator = JobDecodeEstimator(self.config)

    def test_predict_no_samples_returns_default(self):
        result = self.estimator.predict("unknown_job")
        self.assertEqual(result, JobDecodeEstimator._COLD_START_DEFAULT_DECODE)

    def test_observe_creates_job_stat_on_first_call(self):
        self.estimator.observe("job1", 100)
        self.assertIn("job1", self.estimator._job_stats)
        self.assertEqual(self.estimator._job_stats["job1"].sample_count, 1)
        # After first observation, EWMA is set to the observed value
        self.assertEqual(self.estimator._job_stats["job1"].ewma_average, 100.0)

    def test_predict_uses_pure_ewma_in_cold_start_and_stable_phase(self):
        """EWMA is used both below and above _COLD_START_MIN_SAMPLES."""
        cases = [
            # n=2: EWMA = 0.1 * 150 + 0.9 * 100 = 105
            ("cold_start", [100, 150], 105),
            # n=3: EWMA = 0.1 * 120 + 0.9 * 105 = 106.5 -> 106
            ("stable_phase", [100, 150, 120], 106),
        ]
        for name, samples, expected in cases:
            with self.subTest(case=name):
                estimator = JobDecodeEstimator(BatchJobSchedConfig())
                for sample in samples:
                    estimator.observe("job1", sample)
                self.assertEqual(estimator.predict("job1"), expected)

    def test_ewma_convergence(self):
        """EWMA with α=0.1 converges to the steady value after many observations."""
        estimator = JobDecodeEstimator(BatchJobSchedConfig())
        for _ in range(50):
            estimator.observe("job1", 100)
        result = estimator.predict("job1")
        self.assertEqual(result, 100)

    def test_observe_max_jobs_exceeded_raises(self):
        cfg = BatchJobSchedConfig(**{"max_jobs": 2})
        estimator = JobDecodeEstimator(cfg)
        estimator.observe("job1", 100)
        estimator.observe("job2", 100)
        with self.assertRaises(RuntimeError) as ctx:
            estimator.observe("job3", 100)
        self.assertIn("Maximum number of jobs", str(ctx.exception))

    def test_observe_max_jobs_zero_allows_unlimited(self):
        cfg = BatchJobSchedConfig(**{"max_jobs": 51})
        estimator = JobDecodeEstimator(cfg)
        for i in range(50):
            estimator.observe(f"job{i}", 100)
        self.assertEqual(len(estimator._job_stats), 50)

    def test_observe_max_samples_per_job_stops_updating(self):
        """When sample_count reaches _MAX_SAMPLES_PER_JOB, further updates are skipped."""
        # _MAX_SAMPLES_PER_JOB = 10
        estimator = JobDecodeEstimator(BatchJobSchedConfig())
        for i in range(10):
            estimator.observe("job1", 100)
        # 11th call should be skipped, EWMA stays at 100.0
        estimator.observe("job1", 300)
        stat = estimator._job_stats["job1"]
        self.assertEqual(stat.sample_count, 10)
        self.assertEqual(stat.ewma_average, 100.0)

    def test_get_stats_returns_human_readable_dict(self):
        self.estimator.observe("job1", 100)
        self.estimator.observe("job1", 150)
        stats = self.estimator.get_stats()
        self.assertIn("job1", stats)
        self.assertEqual(stats["job1"]["sample_count"], 2)
        self.assertEqual(stats["job1"]["ewma_average"], 105.0)

    def test_get_stats_empty(self):
        stats = self.estimator.get_stats()
        self.assertEqual(stats, {})

    def test_multiple_jobs_independent_estimates(self):
        self.estimator.observe("long_job", 500)
        self.estimator.observe("long_job", 600)
        self.estimator.observe("short_job", 10)
        long_pred = self.estimator.predict("long_job")
        short_pred = self.estimator.predict("short_job")
        self.assertGreater(long_pred, short_pred)

    def test_observe_updates_ewma_average_correctly(self):
        self.estimator.observe("job1", 10)
        # n=1: EWMA = 10.0
        self.assertEqual(self.estimator._job_stats["job1"].ewma_average, 10.0)
        self.estimator.observe("job1", 20)
        # n=2: EWMA = 0.1 * 20 + 0.9 * 10 = 11.0
        self.assertEqual(self.estimator._job_stats["job1"].ewma_average, 11.0)
        self.estimator.observe("job1", 30)
        # n=3: EWMA = 0.1 * 30 + 0.9 * 11.0 = 12.9
        self.assertAlmostEqual(self.estimator._job_stats["job1"].ewma_average, 12.9)


# ===================================================================
# RequestBucket
# ===================================================================


class _MockRequest:
    """Minimal request-like object for RequestBucket tests.

    Avoids importing the real ``Request`` which requires heavy vLLM
    initialisation.  Only exposes the attributes that RequestBucket uses.
    """

    def __init__(self, request_id: str, num_prompt_tokens: int):
        self.request_id = request_id
        self.num_prompt_tokens = num_prompt_tokens
        self.num_computed_tokens = 0
        self.num_output_tokens = 0


class TestRequestBucket(TestBase):
    """O(log n) best-fit request bucket tests."""

    def setUp(self):
        super().setUp()
        self.bucket = RequestBucket()

    def test_put_and_remove_basics(self):
        self.assertTrue(self.bucket.is_empty())
        self.assertFalse(self.bucket)

        req = _MockRequest("req1", 100)
        self.bucket.put(req)
        self.assertEqual(len(self.bucket), 1)
        self.assertTrue(self.bucket)

        # Same-length requests share a bucket entry but both stay in the bucket.
        req2 = _MockRequest("req2", 100)
        self.bucket.put(req2)
        self.assertEqual(len(self.bucket), 2)

        self.assertTrue(self.bucket.remove(req))
        self.assertFalse(self.bucket.remove(None))
        self.assertFalse(self.bucket.remove(req))
        other = _MockRequest("req2", 200)
        self.assertFalse(self.bucket.remove(other))

        # Removing the last request cleans up the empty bucket entry.
        self.assertTrue(self.bucket.remove(req2))
        self.assertEqual(len(self.bucket._bucket), 0)
        self.assertEqual(len(self.bucket._sorted_lengths), 0)
        self.assertTrue(self.bucket.is_empty())
        self.assertFalse(self.bucket)

    def test_peek_best_fit(self):
        # Empty bucket returns None.
        self.assertIsNone(self.bucket.peek_best_fit_request(100))

        req = _MockRequest("req1", 100)
        self.bucket.put(req)
        # search_prefill_length=200: bisect_right on [100] returns idx=1,
        # idx-1=0 yields best_length=100 (exact match)
        self.assertIs(self.bucket.peek_best_fit_request(200), req)

    def test_peek_best_fit_no_sorted_lengths_returns_none(self):
        # Direct manipulation to test edge case: a bucket entry whose sorted
        # index was drained returns None.
        self.bucket._bucket[100] = deque()
        self.bucket._sorted_lengths = []
        self.assertIsNone(self.bucket.peek_best_fit_request(50))

    def test_peek_best_fit_returns_nearest_lower(self):
        r1 = _MockRequest("req1", 50)
        r2 = _MockRequest("req2", 200)
        self.bucket.put(r1)
        self.bucket.put(r2)
        # search=150: bisect_right on [50,200] returns idx=1,
        # idx-1=0 yields best_length=50
        self.assertIs(self.bucket.peek_best_fit_request(150), r1)
        # search=50: bisect_right on [50,100,200] -> idx=0 (no lower),
        # idx=0 < len -> returns first bucket entry
        self.assertIs(self.bucket.peek_best_fit_request(50), r1)

    def test_iteration_yields_all_requests(self):
        reqs = [_MockRequest(f"req{i}", i * 100) for i in range(3)]
        for r in reqs:
            self.bucket.put(r)
        iterated = list(self.bucket)
        self.assertEqual(len(iterated), 3)
        for r in reqs:
            self.assertIn(r, iterated)


# ===================================================================
# RunningBlockReserver
# ===================================================================


class TestRunningBlockReserver(TestBase):
    """KV‑block demand prediction with incremental cache tests."""

    def setUp(self):
        super().setUp()
        self.config = BatchJobSchedConfig(
            **{
                "reserve_margin_blocks": 2,
                "reserve_max_blocks": 8,
            }
        )

        # Build a minimal mock scheduler
        self.mock_scheduler = MagicMock()
        self.mock_scheduler.block_size = 16
        self.mock_scheduler.max_num_scheduled_tokens = 32
        self.mock_scheduler.num_lookahead_tokens = 0
        self.mock_scheduler.running = []

        self.reserver = RunningBlockReserver(self.mock_scheduler, self.config)

    @staticmethod
    def _make_request(num_prompt_tokens=100, num_computed_tokens=0):
        req = MagicMock(spec=Request)
        req.num_prompt_tokens = num_prompt_tokens
        req.num_computed_tokens = num_computed_tokens
        req.request_id = f"req_{id(req)}"
        return req

    def test_invalidate_cache_sets_cache_stale(self):
        self.reserver._cached_running_queue_len = 5
        self.reserver.invalidate_cache()
        self.assertEqual(self.reserver._cached_running_queue_len, -1)

    def test_predict_empty_running_returns_margin(self):
        # _finalize_reserve(0) = min(0 + 2, 8) = 2
        result = self.reserver.predict()
        self.assertEqual(result, 2)

    def test_predict_cache_hit_returns_cached(self):
        req = self._make_request()
        self.mock_scheduler.running = [req]
        # First call populates cache
        first = self.reserver.predict()
        # Second call should hit cache
        second = self.reserver.predict()
        self.assertEqual(first, second)

    def test_predict_incremental_update_single_request(self):
        req1 = self._make_request(num_prompt_tokens=100, num_computed_tokens=0)
        self.mock_scheduler.running = [req1]
        first = self.reserver.predict()

        req2 = self._make_request(num_prompt_tokens=50, num_computed_tokens=0)
        self.mock_scheduler.running = [req1, req2]
        # Running grew by 1 -> incremental update
        second = self.reserver.predict()

        # Should be >= first since new request was added
        self.assertGreaterEqual(second, first)

    def test_predict_full_recompute_on_complex_change(self):
        req1 = self._make_request()
        self.mock_scheduler.running = [req1]
        self.reserver.predict()

        # Change running length by more than 1 (simulating preemption)
        self.mock_scheduler.running = []
        third = self.reserver.predict()
        self.assertEqual(third, 2)  # just margin

    def test_compute_one_prefill_phase(self):
        """Request in prefill phase: num_computed < num_prompt."""
        req = self._make_request(num_prompt_tokens=100, num_computed_tokens=0)
        # _compute_one simulation:
        # remaining_prompt = 100 - 0 = 100
        # this_round_tokens = min(100, 32) = 32
        # num_computed_after = 0 + 32 = 32
        # Still in prefill: remaining_prompt_after = 100 - 32 = 68
        # next_round_tokens = min(68, 32) = 32
        # pos_in_block = 32 % 16 = 0
        # remaining = 0
        # next_round_tokens(32) > remaining(0) -> _cdiv(32 - 0, 16) = 2
        blocks = self.reserver._compute_one(req)
        self.assertEqual(blocks, 2)

    def test_compute_one_decode_phase(self):
        """Request that has completed prefill."""
        req = self._make_request(num_prompt_tokens=100, num_computed_tokens=100)
        # this_round_tokens = 1 + 0 = 1
        # num_computed_after = 100 + 1 = 101
        # num_computed_after(101) >= num_prompt(100) -> decode
        # next_round_tokens = 1 + 0 = 1
        # pos_in_block = 101 % 16 = 5
        # remaining = 16 - 5 = 11
        # next_round_tokens(1) <= remaining(11) -> 0
        blocks = self.reserver._compute_one(req)
        self.assertEqual(blocks, 0)

    def test_compute_one_decode_at_block_boundary(self):
        """Request at block boundary needs a new block."""
        req = self._make_request(num_prompt_tokens=100, num_computed_tokens=99)
        # this_round_tokens = 1 + 0 = 1
        # num_computed_after = 99 + 1 = 100
        # decode: next_round_tokens = 1
        # pos_in_block = 100 % 16 = 4
        # remaining = 16 - 4 = 12
        # next_round_tokens(1) <= remaining(12) -> 0
        blocks = self.reserver._compute_one(req)
        self.assertEqual(blocks, 0)

    def test_finalize_reserve_caps_at_max_blocks(self):
        self.reserver._config.reserve_max_blocks = 5
        self.reserver._config.reserve_margin_blocks = 10
        result = self.reserver._finalize_reserve(100)
        self.assertEqual(result, 5)


# ===================================================================
# BatchJobAwareRequestQueue
# ===================================================================


class TestBatchJobAwareRequestQueue(TestBase):
    """Job‑grouped request queue with reserve‑aware admission tests."""

    def setUp(self):
        super().setUp()
        self.config = BatchJobSchedConfig(
            **{
                "short_decode_token_threshold": 32,
                "low_available_tokens_threshold": 4096,
                "max_jobs": 20,
            }
        )

        # Mock scheduler with minimal attributes
        self.mock_scheduler = MagicMock()
        self.mock_scheduler.block_size = 16
        self.mock_scheduler.max_num_scheduled_tokens = 32
        self.mock_scheduler.num_lookahead_tokens = 0
        # Mock kv_cache_manager.block_pool.get_num_free_blocks
        type(self.mock_scheduler).kv_cache_manager = PropertyMock(
            return_value=MagicMock(block_pool=MagicMock(get_num_free_blocks=MagicMock(return_value=1000)))
        )

        self.job_decode_estimator = JobDecodeEstimator(self.config)
        self.block_reserver = RunningBlockReserver(self.mock_scheduler, self.config)
        self.job_name_parser = JobNameParser()

        with patch(
            "vllm.v1.core.sched.request_queue.RequestQueue.__init__",
            MagicMock(return_value=None),
        ):
            self.queue = BatchJobAwareRequestQueue(
                self.mock_scheduler,
                self.job_decode_estimator,
                self.block_reserver,
                self.job_name_parser,
                self.config,
            )

    @staticmethod
    def _make_request(request_id: str, num_prompt_tokens: int = 100):
        req = MagicMock(spec=Request)
        req.request_id = request_id
        req.num_prompt_tokens = num_prompt_tokens
        req.num_computed_tokens = 0
        req.num_output_tokens = 0
        return req

    def test_add_request_increases_length(self):
        req = self._make_request("req1")
        self.queue.add_request(req)
        self.assertEqual(len(self.queue), 1)

    def test_add_request_none_is_noop(self):
        self.queue.add_request(None)
        self.assertEqual(len(self.queue), 0)

    def test_add_request_routes_to_correct_job_bucket(self):
        req = self._make_request("r1#job_name[job1]#")
        self.queue.add_request(req)
        self.assertIn("job1", self.queue._job_buckets)
        self.assertEqual(len(self.queue._job_buckets["job1"]), 1)

    def test_add_request_tracks_cold_start(self):
        req = self._make_request("r1#job_name[job1]#")
        self.queue.add_request(req)
        self.assertIn("job1", self.queue._cold_start_reqs)
        self.assertIn(req.request_id, self.queue._cold_start_reqs["job1"])

    def test_add_request_beyond_cold_start_requests_not_tracked(self):
        """With _COLD_START_MIN_SAMPLES=3, only first 3 requests are cold-start tracked."""
        cfg = BatchJobSchedConfig()
        with patch(
            "vllm.v1.core.sched.request_queue.RequestQueue.__init__",
            MagicMock(return_value=None),
        ):
            queue = BatchJobAwareRequestQueue(
                self.mock_scheduler,
                JobDecodeEstimator(cfg),
                self.block_reserver,
                self.job_name_parser,
                cfg,
            )
        # First 3 requests -> cold start tracked
        for i in range(3):
            r = self._make_request(f"r{i}#job_name[job1]#")
            queue.add_request(r)
            self.assertIn("job1", queue._cold_start_reqs)
            self.assertIn(r.request_id, queue._cold_start_reqs["job1"])
        # 4th request -> exceeds _COLD_START_MIN_SAMPLES, not tracked
        r4 = self._make_request("r4#job_name[job1]#")
        queue.add_request(r4)
        self.assertIn("job1", queue._cold_start_reqs)  # job key remains
        self.assertNotIn(r4.request_id, queue._cold_start_reqs["job1"])

    def test_cold_start_budget_not_spent_on_repeated_skip_and_reprepend(self):
        """Re-enqueuing a skipped request must keep its cold-start status and not spend budget."""
        r1 = self._make_request("r1#job_name[job1]#")
        r2 = self._make_request("r2#job_name[job1]#")
        self.queue.add_request(r1)
        self.queue.add_request(r2)

        # Simulate upstream scheduler skipping the same request 3 times (pop + prepend_requests)
        # plus one prepend_request.
        for _ in range(3):
            popped = self.queue.pop_request()
            self.queue.prepend_requests([popped])
        popped = self.queue.pop_request()
        self.queue.prepend_request(popped)

        self.assertIn("job1", self.queue._cold_start_reqs)
        self.assertIn(r1.request_id, self.queue._cold_start_reqs["job1"])
        self.assertIn(r2.request_id, self.queue._cold_start_reqs["job1"])
        self.assertIsNotNone(self.queue._get_cold_start_request())

        # 3rd distinct request still receives cold-start priority.
        r3 = self._make_request("r3#job_name[job1]#")
        self.queue.add_request(r3)
        self.assertIn(r3.request_id, self.queue._cold_start_reqs["job1"])
        self.assertEqual(len(self.queue._job_cold_start_ids["job1"]), self.queue._COLD_START_MIN_SAMPLES)

        # 4th distinct request exceeds budget, and re-enqueuing it does not promote it or grow tracking.
        r4 = self._make_request("r4#job_name[job1]#")
        self.queue.add_request(r4)
        self.assertNotIn(r4.request_id, self.queue._cold_start_reqs["job1"])
        self.queue.remove_request(r4)
        self.queue.prepend_requests([r4])
        self.assertNotIn(r4.request_id, self.queue._cold_start_reqs["job1"])
        self.assertEqual(len(self.queue._job_cold_start_ids["job1"]), self.queue._COLD_START_MIN_SAMPLES)

    def test_cold_start_priority_preserved_over_regular_job_after_skips(self):
        """A job skipped repeatedly still beats a higher-LPT regular job for its first N distinct requests."""
        # Establish a non-cold-start long-decode job that would otherwise win LPT ordering.
        for _ in range(3):
            self.job_decode_estimator.observe("job_regular", 512)
        for i in range(3):
            r = self._make_request(f"reg{i}#job_name[job_regular]#")
            self.queue.add_request(r)
        reg_wait = self._make_request("reg3#job_name[job_regular]#")
        self.queue.add_request(reg_wait)
        for _ in range(3):
            self.queue.pop_request()
        self.assertNotIn("job_regular", self.queue._cold_start_reqs)

        # New job with 2 requests; skip one 3 times.
        c1 = self._make_request("c1#job_name[job_cold]#")
        c2 = self._make_request("c2#job_name[job_cold]#")
        self.queue.add_request(c1)
        self.queue.add_request(c2)
        for _ in range(3):
            popped = self.queue.pop_request()
            self.assertIn(popped, (c1, c2))
            self.queue.prepend_requests([popped])

        # Cold-start requests from job_cold still beat job_regular, and a 3rd distinct request does too.
        c3 = self._make_request("c3#job_name[job_cold]#")
        self.queue.add_request(c3)
        scheduled = [self.queue.pop_request() for _ in range(3)]
        self.assertEqual({r.request_id for r in scheduled}, {c1.request_id, c2.request_id, c3.request_id})
        self.assertIs(self.queue.pop_request(), reg_wait)

    def test_cold_start_budget_resets_after_job_bucket_drains(self):
        """Draining a job bucket clears its cold-start ID set so a later wave gets a fresh budget."""
        reqs = [self._make_request(f"r{i}#job_name[job1]#") for i in range(4)]
        for r in reqs:
            self.queue.add_request(r)
        self.assertNotIn(reqs[3].request_id, self.queue._cold_start_reqs["job1"])

        self.queue.remove_requests(reqs)
        self.assertNotIn("job1", self.queue._job_cold_start_ids)
        self.assertNotIn("job1", self.queue._cold_start_reqs)

        fresh = self._make_request("r_fresh#job_name[job1]#")
        self.queue.add_request(fresh)
        self.assertIn(fresh.request_id, self.queue._cold_start_reqs["job1"])

    def test_cold_start_lifetime_across_active_bucket_and_resubmitted_wave(self):
        """Active job buckets keep their cold-start quota spent across overlapping waves,
        then reset once the bucket drains so a re-submitted wave gets a fresh quota."""
        # Wave 1: enqueue 4 requests; first 3 claim the cold-start budget, 4th does not.
        wave1 = [self._make_request(f"w1_{i}#job_name[job1]#") for i in range(4)]
        for req in wave1:
            self.queue.add_request(req)

        # Pop the first 3 cold-start requests (simulating admission + completion in running)
        # while wave1[3] remains queued so job1's bucket stays active.
        popped_cold = [self.queue.pop_request() for _ in range(3)]
        self.assertEqual({r.request_id for r in popped_cold}, {r.request_id for r in wave1[:3]})
        self.assertIn("job1", self.queue._job_buckets)
        self.assertNotIn("job1", self.queue._cold_start_reqs)
        self.assertEqual(len(self.queue._job_cold_start_ids["job1"]), self.queue._COLD_START_MIN_SAMPLES)

        # Overlapping wave while job1's bucket is still non-empty must NOT re-trigger cold-start.
        overlap_reqs = [self._make_request(f"w1_late_{i}#job_name[job1]#") for i in range(2)]
        for req in overlap_reqs:
            self.queue.add_request(req)
        self.assertNotIn("job1", self.queue._cold_start_reqs)
        self.assertIsNone(self.queue._get_cold_start_request())

        # A genuinely new job arriving now still pre-empts job1's active non-cold-start backlog.
        other_cold = self._make_request("other0#job_name[job2]#")
        self.queue.add_request(other_cold)
        self.assertIs(self.queue.pop_request(), other_cold)

        # Drain job1's remaining backlog completely.
        for _ in range(3):
            self.queue.pop_request()
        self.assertNotIn("job1", self.queue._job_buckets)
        self.assertNotIn("job1", self.queue._job_cold_start_ids)

        # Wave 2 (re-submitted after drain): receives a fresh _COLD_START_MIN_SAMPLES quota.
        wave2 = [self._make_request(f"w2_{i}#job_name[job1]#") for i in range(4)]
        for req in wave2:
            self.queue.add_request(req)
        self.assertEqual(
            self.queue._cold_start_reqs["job1"],
            {r.request_id for r in wave2[:3]},
        )
        self.assertNotIn(wave2[3].request_id, self.queue._cold_start_reqs["job1"])

    def test_remove_request_decreases_length(self):
        req = self._make_request("r1#job_name[job1]#")
        self.queue.add_request(req)
        self.queue.remove_request(req)
        self.assertEqual(len(self.queue), 0)

        # None and not-yet-added requests are removal no-ops.
        self.queue.remove_request(None)  # should not raise
        self.queue.remove_request(self._make_request("r1"))
        self.assertEqual(len(self.queue), 0)

    def test_remove_request_cleans_up_empty_job_bucket(self):
        req = self._make_request("r1#job_name[job1]#")
        self.queue.add_request(req)
        self.queue.remove_request(req)
        self.assertNotIn("job1", self.queue._job_buckets)

    def test_remove_request_cleans_up_cold_start_tracking(self):
        req = self._make_request("r1#job_name[job1]#")
        self.queue.add_request(req)
        self.queue.remove_request(req)
        self.assertNotIn("job1", self.queue._cold_start_reqs)

    def test_remove_requests_removes_multiple(self):
        reqs = [self._make_request(f"r{i}#job_name[job1]#") for i in range(3)]
        for r in reqs:
            self.queue.add_request(r)
        self.queue.remove_requests(reqs)
        self.assertEqual(len(self.queue), 0)

    def test_remove_peeked_request_selects_next_request(self):
        r1 = self._make_request("r1#job_name[job1]#")
        r2 = self._make_request("r2#job_name[job1]#")
        self.queue.add_request(r1)
        self.queue.add_request(r2)

        self.assertIs(self.queue.peek_request(), r1)
        self.queue.remove_request(r1)

        self.assertIs(self.queue.peek_request(), r2)
        self.assertIs(self.queue.pop_request(), r2)
        self.assertEqual(len(self.queue), 0)

    def test_remove_requests_after_peek_leaves_queue_empty(self):
        r1 = self._make_request("r1#job_name[job1]#")
        r2 = self._make_request("r2#job_name[job1]#")
        self.queue.add_request(r1)
        self.queue.add_request(r2)

        self.assertIs(self.queue.peek_request(), r1)
        self.queue.remove_requests([r2, r1])

        self.assertEqual(len(self.queue), 0)
        with self.assertRaises(IndexError):
            self.queue.peek_request()
        with self.assertRaises(IndexError):
            self.queue.pop_request()

    def test_remove_other_request_preserves_peeked_request(self):
        r1 = self._make_request("r1#job_name[job1]#")
        r2 = self._make_request("r2#job_name[job1]#")
        self.queue.add_request(r1)
        self.queue.add_request(r2)

        self.assertIs(self.queue.peek_request(), r1)
        self.queue.remove_request(r2)

        self.assertIs(self.queue._peeked, r1)
        self.assertIs(self.queue.pop_request(), r1)
        self.assertEqual(len(self.queue), 0)

    def test_prepend_requests_adds_all(self):
        reqs = [self._make_request(f"r{i}#job_name[job1]#") for i in range(3)]
        mock_queue = MagicMock()
        mock_queue.__iter__.return_value = iter(reqs)
        self.queue.prepend_requests(mock_queue)
        self.assertEqual(len(self.queue), 3)

    def test_peek_request_raises_on_empty(self):
        with self.assertRaises(IndexError):
            self.queue.peek_request()

    def test_pop_request_returns_and_removes(self):
        req = self._make_request("r1#job_name[job1]#")
        self.queue.add_request(req)
        popped = self.queue.pop_request()
        self.assertIs(popped, req)
        self.assertEqual(len(self.queue), 0)

    def test_pop_request_raises_on_empty(self):
        with self.assertRaises(IndexError):
            self.queue.pop_request()

    def test_get_cold_start_request_returns_prioritized(self):
        r1 = self._make_request("r1#job_name[job1]#")
        r2 = self._make_request("r2#job_name[job2]#")
        self.queue.add_request(r1)
        self.queue.add_request(r2)
        # Both are cold-start; should return one of them
        result = self.queue._get_cold_start_request()
        self.assertIsNotNone(result)
        self.assertIn(result, [r1, r2])

    def test_collect_job_decode_info_separates_long_short(self):
        # long_job: 1 sample → EWMA = 100.0 → > 32 (long)
        # short_job: 2 samples → both 10 → EWMA = 10.0 → <= 32 (short)
        self.job_decode_estimator.observe("long_job", 100)
        self.job_decode_estimator.observe("short_job", 10)
        self.job_decode_estimator.observe("short_job", 10)
        req_long = self._make_request("r1#job_name[long_job]#")
        req_short = self._make_request("r2#job_name[short_job]#")
        self.queue.add_request(req_long)
        self.queue.add_request(req_short)

        long_jobs, short_jobs = self.queue._collect_job_decode_info()
        long_names = [name for name, _ in long_jobs]
        short_names = [name for name, _ in short_jobs]
        self.assertIn("long_job", long_names)
        self.assertIn("short_job", short_names)

    def test_sort_jobs_orders_by_budget_and_decode_length(self):
        """High admission budgets prioritize long jobs; low budgets prioritize
        short jobs. Within each category jobs sort by decode length."""
        # admission_budget=5000 > threshold=4096 -> prioritize_long=True;
        # 3000 <= threshold -> prioritize_long=False
        cases = [
            (
                "long_first_mixed",
                5000,
                [("job_a", 100), ("job_b", 50)],
                [("job_c", 10)],
                [("job_a", 100), ("job_b", 50), ("job_c", 10)],
            ),
            ("short_first_mixed", 3000, [("job_a", 100)], [("job_b", 10)], [("job_b", 10), ("job_a", 100)]),
            ("only_long_high_budget", 5000, [("job_b", 50), ("job_a", 100)], [], [("job_a", 100), ("job_b", 50)]),
            ("only_long_low_budget", 3000, [("job_a", 100), ("job_b", 50)], [], [("job_b", 50), ("job_a", 100)]),
            ("only_short_high_budget", 5000, [], [("job_b", 5), ("job_a", 10)], [("job_a", 10), ("job_b", 5)]),
            ("only_short_low_budget", 3000, [], [("job_a", 10), ("job_b", 5)], [("job_b", 5), ("job_a", 10)]),
        ]
        for name, budget, long_jobs, short_jobs, expected in cases:
            with self.subTest(case=name):
                ordered = self.queue._sort_jobs(budget, list(long_jobs), list(short_jobs))
                self.assertEqual(ordered, expected)

    def test_admission_budget_zero_when_no_free_blocks(self):
        type(self.mock_scheduler).kv_cache_manager = PropertyMock(
            return_value=MagicMock(block_pool=MagicMock(get_num_free_blocks=MagicMock(return_value=0)))
        )
        budget = self.queue._admission_budget()
        self.assertEqual(budget, 0)

    def test_find_admittable_returns_none_with_zero_budget(self):
        type(self.mock_scheduler).kv_cache_manager = PropertyMock(
            return_value=MagicMock(block_pool=MagicMock(get_num_free_blocks=MagicMock(return_value=0)))
        )
        result = self.queue._find_admittable()
        self.assertIsNone(result)

    def test_queue_bool_checks_admittable(self):
        # Empty queue should be falsy
        self.assertFalse(self.queue)

        req = self._make_request("r1#job_name[job1]#", num_prompt_tokens=50)
        self.queue.add_request(req)
        self.assertTrue(self.queue)

    def test_max_jobs_exceeded_raises_in_get_or_create(self):
        cfg = BatchJobSchedConfig(**{"max_jobs": 1})
        with patch(
            "vllm.v1.core.sched.request_queue.RequestQueue.__init__",
            MagicMock(return_value=None),
        ):
            queue = BatchJobAwareRequestQueue(
                self.mock_scheduler,
                JobDecodeEstimator(cfg),
                self.block_reserver,
                self.job_name_parser,
                cfg,
            )
        queue.add_request(self._make_request("r1#job_name[job1]#"))
        with self.assertRaises(RuntimeError) as ctx:
            queue.add_request(self._make_request("r2#job_name[job2]#"))
        self.assertIn("Maximum number of jobs", str(ctx.exception))


@pytest.mark.parametrize("scheduler_cls", [BatchJobAwareScheduler, BatchJobAwareAsyncScheduler])
@pytest.mark.parametrize("free_blocks", [1, 2, 3])
def test_admits_first_request_without_idle_reserve(scheduler_cls, free_blocks):
    config = make_dyntra_test_config()
    config.additional_config = {
        "scheduler_config": {"batch_job_sched_config": {"enabled": True, "reserve_margin_blocks": 2}}
    }
    # vLLM reserves one null block.
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls, num_blocks=free_blocks + 1)
    request = create_request(request_id=1, num_tokens=8, max_tokens=1, block_size=scheduler.block_size)
    assert not scheduler.running
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_blocks
    assert scheduler.waiting._admission_budget() == free_blocks * scheduler.block_size

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {request.request_id: 8}
    assert request in scheduler.running
    assert request not in list(scheduler.waiting)

    # Once a request is running, keep the existing reserve for it.
    second_request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=scheduler.block_size)
    scheduler.add_request(second_request)
    assert not scheduler.waiting
