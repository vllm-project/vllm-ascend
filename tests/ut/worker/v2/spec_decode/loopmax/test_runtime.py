# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from vllm import SamplingParams
from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode

from tests.ut.worker.v2.spec_decode.loopmax.test_verification import reference_draft_extension
from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata
from vllm_ascend.models import register_model
from vllm_ascend.models.huginn_config import HuginnConfig
from vllm_ascend.worker.v2.spec_decode import init_speculator
from vllm_ascend.worker.v2.spec_decode.loopmax import config as loopmax_config
from vllm_ascend.worker.v2.spec_decode.loopmax.config import BLOCK_SIZE, MAX_DRAFT_TOKENS, MIN_MATCH
from vllm_ascend.worker.v2.spec_decode.loopmax.graph import (
    LoopMaxConditionalProposalGraph,
    LoopMaxExtendedBlockGraph,
    LoopMaxExtendedPrefix,
    LoopMaxProposalGraph,
)
from vllm_ascend.worker.v2.spec_decode.loopmax.sampler import LoopMaxRejectionSampler
from vllm_ascend.worker.v2.spec_decode.loopmax.speculator import (
    MAX_GRAPH_STOP_TOKENS,
    LoopMaxRequest,
    LoopMaxSpeculator,
    PrefixAttention,
    _nucleus_logits,
)
from vllm_ascend.worker.v2.spec_decode.loopmax.verification import shallow_extension


class TestLoopMaxRuntime(TestCase):
    def test_batched_verification_requires_native_batch_invariant_attention(self):
        for enabled, native_ops, expected in ((False, True, False), (True, False, False), (True, True, True)):
            with (
                self.subTest(enabled=enabled, native_ops=native_ops),
                patch.object(loopmax_config.envs, "VLLM_BATCH_INVARIANT", enabled),
                patch.dict(
                    sys.modules,
                    {"vllm_ascend.batch_invariant": SimpleNamespace(HAS_ASCENDC_BATCH_INVARIANT=native_ops)},
                ),
            ):
                self.assertEqual(loopmax_config.use_batch_invariant_verification(), expected)

    def test_full_prefill_graph_requires_batch_invariance(self):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
            scheduler_config=SimpleNamespace(max_num_seqs=1, async_scheduling=False),
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
            cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto"),
            kv_transfer_config=None,
        )
        with patch.object(loopmax_config, "use_batch_invariant_verification", return_value=True):
            loopmax_config.validate_loopmax_runner(config)
        with (
            patch.object(loopmax_config, "use_batch_invariant_verification", return_value=False),
            self.assertRaisesRegex(ValueError, "full prefill replay requires batch-invariant verification"),
        ):
            loopmax_config.validate_loopmax_runner(config)

    def test_registered_speculator_uses_native_runner_factory(self):
        register_model()
        with (
            TemporaryDirectory() as directory,
            patch("vllm.model_executor.models.registry._run_in_subprocess", side_effect=lambda inspect: inspect()),
        ):
            HuginnConfig(architectures=["RavenForCausalLM"]).save_pretrained(directory)
            model = ModelConfig(model=directory, dtype="bfloat16", max_model_len=256, enforce_eager=True)
            parallel = ParallelConfig()
            config = SimpleNamespace(
                parallel_config=parallel,
                scheduler_config=SimpleNamespace(max_num_seqs=1, async_scheduling=False),
                model_config=model,
                cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto"),
                kv_transfer_config=None,
            )
            for method, scale, greedy, width in (("greedy", None, True, None), ("probabilistic", 0.5, False, 47)):
                with self.subTest(method=method):
                    options: dict[str, int | float] = {}
                    if width is not None:
                        options["num_speculative_tokens"] = width
                    if scale is not None and "draft_temperature_scale" in SpeculativeConfig.__dataclass_fields__:
                        options["draft_temperature_scale"] = scale
                    config.speculative_config = SpeculativeConfig(
                        method="loopmax",
                        model="local-drafter",
                        target_model_config=model,
                        target_parallel_config=parallel,
                        draft_sample_method=method,
                        **options,
                    )
                    speculator = init_speculator(config, torch.device("cpu"))
                    self.assertIsInstance(speculator, LoopMaxSpeculator)
                    self.assertEqual(speculator.window_offsets.numel(), width or MAX_DRAFT_TOKENS)
                    self.assertEqual(speculator.greedy_draft, greedy)

            with self.assertRaisesRegex(ValueError, "num_speculative_tokens"):
                SpeculativeConfig(
                    method="loopmax",
                    model="local-drafter",
                    target_model_config=model,
                    target_parallel_config=parallel,
                    num_speculative_tokens=48,
                )

    def test_add_request_replaces_metadata_for_a_reused_slot(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.requests = {}
        speculator.draft_token_limits = {}
        request = SimpleNamespace(
            req_id="first",
            prompt_len=12,
            lora_request=None,
            sampling_params=SamplingParams(temperature=0, stop_token_ids=[7, 3], max_tokens=4),
        )
        speculator.add_request(0, request)
        self.assertEqual(speculator.requests[0], LoopMaxRequest("first", (3, 7), 16))

        request.req_id = "second"
        request.sampling_params = SamplingParams(temperature=0.5, top_p=0.7)
        speculator.add_request(0, request)
        speculator.on_requests_finished({"first"})
        self.assertEqual(speculator.requests[0], LoopMaxRequest("second", (), 28, sampled=True, top_p=0.7))
        speculator.on_requests_finished({"second"})
        self.assertEqual(speculator.requests, {})

    def test_device_extension_matches_policy(self):
        draft = list(range(1, BLOCK_SIZE))
        for matching, stops in ((0, []), (8, []), (15, []), (15, [10]), (8, [20])):
            with self.subTest(matching=matching, stops=stops):
                predicted = draft[:matching] + [20] * (BLOCK_SIZE - matching)
                rows, anchor, allowed = shallow_extension(
                    torch.tensor([99] + draft),
                    torch.tensor(predicted),
                    torch.tensor(stops, dtype=torch.long),
                    MIN_MATCH,
                )
                result = reference_draft_extension(
                    draft,
                    predicted,
                    set(stops),
                    block_size=BLOCK_SIZE,
                    min_match=MIN_MATCH,
                    remaining_window=32,
                    remaining_context=64,
                )
                self.assertEqual(bool(allowed), result is not None)
                if result is not None:
                    self.assertEqual((int(rows), int(anchor[0])), (result.rows_to_keep, result.next_anchor))

    def test_draft_scratch_reads_committed_pages_and_leaves_them_unchanged(self):
        keys = torch.zeros(3, 2, 1, 1)
        values = torch.tensor([0.0, 0.0, 2.0, 200.0, 1.0, 3.0]).view_as(keys)
        layer = SimpleNamespace(kv_cache=(keys, values))
        pages = torch.tensor([2, 1])
        prefix = PrefixAttention(pages, torch.tensor(3), 1, 1)
        q, k = torch.zeros(2, 1), torch.zeros(2, 1)
        v = torch.tensor([[4.0], [5.0]])
        cached_before = values.clone()
        output = prefix.apply(layer, q, k, v, causal=True)
        torch.testing.assert_close(output, torch.tensor([[10.0 / 4], [15.0 / 5]]))
        staged = torch.zeros(3, 1), torch.tensor([[6.0], [7.0], [100.0]])
        output = prefix.apply(layer, q, k, v, causal=False, staged=staged, staged_rows=torch.tensor(2))
        torch.testing.assert_close(output, torch.full((2, 1), 28.0 / 7))
        torch.testing.assert_close(values, cached_before)

    def test_refill_builds_the_window_from_retained_prefix_and_bonus(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.device = torch.device("cpu")
        speculator.max_context = 128
        speculator.offsets = torch.arange(BLOCK_SIZE)
        speculator.window_offsets = torch.arange(MAX_DRAFT_TOKENS)
        speculator.heads = speculator.head_dim = 1
        speculator.model = SimpleNamespace(final_coda=130, shallow_coda=132)
        first = torch.arange(1, BLOCK_SIZE)
        second = torch.arange(30, 30 + BLOCK_SIZE - 1)

        def run(ids, positions, attention, *, draft, staged, staged_rows=None):
            if not draft:
                for i in (0, 1, 30, 31, 32, 33, 132, 133):
                    staged[i] = torch.zeros(BLOCK_SIZE, 1), torch.zeros(BLOCK_SIZE, 1)
                return torch.cat((first[:MIN_MATCH], torch.full((BLOCK_SIZE - MIN_MATCH,), 20)))
            if staged_rows is None:
                return first
            self.assertEqual(int(staged_rows), MIN_MATCH + 1)
            self.assertEqual(int(ids[0]), 20)
            self.assertIn(126, staged)
            self.assertIn(131, staged)
            return second

        with patch.object(speculator, "_run_blocks", side_effect=run):
            args = torch.tensor([42]), torch.tensor(24), torch.tensor([1, 2])
            extensible = speculator._draft_window(*args, torch.empty(0, dtype=torch.long))
            stopped = speculator._draft_window(*args, torch.tensor([3]))
        expected = torch.cat((first[:MIN_MATCH], torch.tensor([20]), second))
        torch.testing.assert_close(extensible[: expected.numel()], expected)
        self.assertTrue((extensible[expected.numel() :] == -1).all())
        torch.testing.assert_close(stopped[: first.numel()], first)
        self.assertTrue((stopped[first.numel() :] == -1).all())

    def test_extended_proposal_carries_matched_kv_rows_and_proposal_logits(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.device = torch.device("cpu")
        speculator.max_context = 72
        speculator.offsets = torch.arange(BLOCK_SIZE)
        speculator.window_offsets = torch.arange(3 * BLOCK_SIZE - 1)
        speculator.heads = speculator.head_dim = 1
        speculator.model = SimpleNamespace(
            final_coda=130,
            shallow_coda=132,
            cache_layers=[SimpleNamespace(kv_cache=(torch.empty(1, 24),))],
            transformer=SimpleNamespace(wte=SimpleNamespace(weight=torch.empty(0, dtype=torch.long))),
        )
        speculator.extended_proposal_graphs = {}
        speculator.extended_prefix = None

        def run(ids, positions, attention, *, draft, staged, staged_rows, return_logits, shallow_prefix=None):
            prior = staged if draft else shallow_prefix
            expected_positions = torch.arange(24, int(positions[0])).view(-1, 1)
            self.assertEqual(staged_rows, expected_positions.shape[0])
            if staged_rows:
                torch.testing.assert_close(prior[0][0][:staged_rows, :, 0], expected_positions)
                torch.testing.assert_close(prior[126 if draft else 2][0][:staged_rows, :, 0], expected_positions)
            if not draft:
                for index in (0, 1, 2, 30, 31, 32, 33, 132, 133):
                    staged[index] = (positions[:, None], positions[:, None])
            predictions = positions[:-1] + 1 if draft else positions + 1
            if partial and not draft and int(positions[0]) == 24:
                predictions[MIN_MATCH] = 99
            if return_logits:
                return torch.full((len(predictions), 128), -torch.inf).scatter_(1, predictions[:, None], 0)
            return predictions

        for top_p, sampled, partial, stops, limit, expected in (
            (1.0, False, False, (), None, list(range(25, 72))),
            (1.0, False, True, (), None, [*range(25, 33), 99, *range(34, 65)]),
            (0.7, True, False, (), None, list(range(25, 72))),
            (0.7, True, False, (52,), None, list(range(25, 53))),
            (1.0, True, False, (), 59, list(range(25, 59))),
        ):
            with (
                self.subTest(top_p=top_p, sampled=sampled, partial=partial),
                patch.object(speculator, "_run_blocks", side_effect=run),
                patch.object(speculator, "_draw", side_effect=lambda logits, *a, **kw: logits.argmax(-1)),
                patch.object(speculator, "_draw_nucleus", side_effect=lambda logits, *a: logits.argmax(-1)),
            ):
                tokens, logits = speculator._propose_extended_window(
                    torch.tensor([24]),
                    torch.tensor(24),
                    torch.tensor([1, 2]),
                    torch.tensor(stops, dtype=torch.long),
                    LoopMaxRequest("request", stops, limit, sampled=sampled, top_p=top_p),
                    temperature=torch.ones(1) if sampled else None,
                    seed=torch.zeros(1, dtype=torch.long) if sampled else None,
                )
                self.assertEqual(tokens.tolist(), expected)
                if sampled and top_p == 1:
                    assert logits is not None
                    torch.testing.assert_close(logits.argmax(-1), tokens)
                else:
                    self.assertIsNone(logits)

    def test_extended_graph_retains_kv_before_the_next_replay_reuses_scratch(self):
        graph = LoopMaxExtendedBlockGraph.__new__(LoopMaxExtendedBlockGraph)
        graph.pages = torch.full((4,), -1)
        graph.prefix_length = torch.zeros((), dtype=torch.long)
        graph.begin(torch.tensor([9, 5]), torch.tensor(19))
        self.assertEqual(graph.pages.tolist(), [9, 5, 0, 0])
        self.assertEqual(int(graph.prefix_length), 19)
        keys = torch.arange(BLOCK_SIZE).view(-1, 1, 1)
        values = keys.clone()
        graph.current_kv = {0: (keys, values)}
        graph.prefix = LoopMaxExtendedPrefix({0: (torch.zeros_like(keys), torch.zeros_like(values))}, {})
        graph.retain_shallow_kv(0, 9)
        keys.add_(20)
        values.add_(30)
        graph.retain_shallow_kv(9, 7)
        kept_keys, kept_values = graph.prefix.shallow[0]
        self.assertEqual(kept_keys.flatten().tolist(), [*range(9), *range(20, 27)])
        self.assertEqual(kept_values.flatten().tolist(), [*range(9), *range(30, 37)])

    @patch("vllm_ascend.worker.v2.sample.apply_top_k_top_p._USE_NPU_TOP_K_TOP_P", False)
    def test_nucleus_uses_temperature_and_keeps_cutoff_ties(self):
        logits = torch.tensor([[4.0, 2.0, 2.0, -1.0], [2.0, 4.0, 2.0, -1.0]], dtype=torch.bfloat16)
        top_p = torch.tensor([0.7])
        torch.testing.assert_close(
            _nucleus_logits(logits, torch.tensor([2.0]), top_p),
            torch.tensor([[4.0, 2.0, 2.0, -torch.inf], [2.0, 4.0, 2.0, -torch.inf]], dtype=logits.dtype),
        )
        torch.testing.assert_close(
            _nucleus_logits(logits, torch.tensor([0.5]), top_p),
            torch.tensor(
                [[4.0, -torch.inf, -torch.inf, -torch.inf], [-torch.inf, 4.0, -torch.inf, -torch.inf]],
                dtype=logits.dtype,
            ),
        )

    @patch("vllm_ascend.worker.v2.sample.apply_top_k_top_p._USE_NPU_TOP_K_TOP_P", False)
    def test_sampled_extension_caches_the_distribution_that_proposed_each_token(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.device = torch.device("cpu")
        speculator.max_context = 128
        speculator.offsets = torch.arange(BLOCK_SIZE)
        speculator.window_offsets = torch.arange(MAX_DRAFT_TOKENS)
        speculator.heads = speculator.head_dim = 1
        speculator.model = SimpleNamespace(final_coda=130, shallow_coda=132)
        first_logits = torch.tensor([[3.0, 1.0, 0.0]]).expand(BLOCK_SIZE - 1, -1)
        anchor_logits = torch.tensor([[1.0, 3.0, 0.0]])
        shallow_logits = torch.cat((first_logits, anchor_logits))
        second_logits = torch.tensor([[0.0, 1.0, 3.0]]).expand(BLOCK_SIZE - 1, -1)

        def run(ids, positions, attention, *, draft, staged, staged_rows=None, return_logits=False):
            self.assertTrue(return_logits)
            if not draft:
                for i in (30, 31, 32, 33, 132, 133):
                    staged[i] = torch.zeros(BLOCK_SIZE, 1), torch.zeros(BLOCK_SIZE, 1)
                return shallow_logits
            if staged_rows is None:
                return first_logits
            self.assertEqual(int(staged_rows), BLOCK_SIZE)
            self.assertEqual(int(ids[0]), 1)
            return second_logits

        args = torch.tensor([42]), torch.tensor(24), torch.tensor([1, 2])

        def draw(logits, *args, **kwargs):
            if logits.shape[-1] == 2 and not extend:
                return logits.argmax(-1).zero_()
            return logits.argmax(-1)

        for stops, size, extend, top_p in (
            ([], MAX_DRAFT_TOKENS, True, None),
            ([1], BLOCK_SIZE, True, None),
            ([], BLOCK_SIZE - 1, False, None),
            ([], MAX_DRAFT_TOKENS, True, torch.tensor([0.7])),
            ([0], 1, False, torch.tensor([0.7])),
        ):
            with (
                self.subTest(stops=stops, top_p=top_p),
                patch.object(speculator, "_run_blocks", side_effect=run),
                patch.object(speculator, "_draw", side_effect=draw) as sampler,
            ):
                inputs = (*args, torch.tensor(stops, dtype=torch.long), torch.tensor([0.7]), torch.tensor([123]))
                expected_logits = torch.cat((first_logits, anchor_logits, second_logits))
                if top_p is None:
                    tokens, logits = speculator._sampled_window(*inputs)
                    torch.testing.assert_close(logits, expected_logits)
                else:
                    tokens, can_refill, refill_inputs = speculator._prepare_nucleus_window(*inputs, top_p)
                    self.assertEqual(bool(can_refill), extend)
                    if can_refill:
                        tokens = speculator._refill_nucleus_window(args[1], args[2], *refill_inputs)
                    self.assertEqual(sampler.call_count, 3 if extend else 2)
                    for call, start_position in zip(sampler.call_args_list, (24, 24, 40)):
                        filtered, positions, _, seed = call.args
                        self.assertTrue((filtered.isfinite().sum(-1) == 1).all())
                        self.assertEqual(int(positions[0]), start_position)
                        self.assertEqual(int(seed[0]), 123)
                        self.assertFalse(call.kwargs["is_drafting"])
                torch.testing.assert_close(tokens[:size], expected_logits.argmax(-1)[:size])
                self.assertTrue((tokens[size:] == -1).all())

    @patch("vllm_ascend.worker.v2.spec_decode.loopmax.speculator.categorical_sample")
    @patch("vllm_ascend.worker.v2.spec_decode.loopmax.speculator.gumbel_sample")
    def test_draw_uses_target_sampler_only_for_shared_stream(self, gumbel, categorical):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        positions = torch.tensor([43, 44])
        temperature = torch.tensor([0.7])
        seed = torch.tensor([123])
        self.assertIs(
            speculator._draw(logits, positions, temperature, seed, is_drafting=False),
            categorical.return_value,
        )
        args, kwargs = categorical.call_args
        self.assertIs(args[3], seed)
        self.assertIs(args[4], positions)
        self.assertFalse(kwargs["is_drafting"])
        gumbel.assert_not_called()
        self.assertIs(speculator._draw(logits, positions, temperature, seed), gumbel.return_value)
        self.assertTrue(gumbel.call_args.kwargs["is_drafting"])

    def test_shared_target_verification_commits_matching_prefix_and_first_difference(self):
        verifier = LoopMaxRejectionSampler.__new__(LoopMaxRejectionSampler)
        verifier.num_speculative_steps = MAX_DRAFT_TOKENS
        logits = torch.zeros(4, 8)
        target_tokens = torch.tensor([2, 4, 3, 5])
        sampler = SimpleNamespace(
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(np=np.array([0.7])),
                top_p=SimpleNamespace(np=np.array([0.9])),
            ),
            sample=Mock(return_value=(target_tokens, logits)),
            get_logprobs_dims=Mock(return_value=None),
            trace_replay_state=None,
        )
        verifier.sampler = sampler
        for proposal, expected in (
            ([1, 2, 7, 3], [2, 4]),
            ([1, 2, 4, 3], [2, 4, 3, 5]),
            ([1, -1, 4, 3], [2]),
        ):
            with self.subTest(proposal=proposal):
                indices = torch.zeros(4, dtype=torch.int32)
                positions = torch.arange(4)
                processed, committed, count = verifier._verify(
                    logits,
                    None,
                    torch.tensor(proposal),
                    positions,
                    torch.tensor([0, 4]),
                    indices[:1],
                    np.array([0]),
                    indices,
                    positions,
                    [4],
                )
                self.assertIs(processed, logits)
                self.assertEqual(count.tolist(), [len(expected)])
                self.assertEqual(committed[0, : len(expected)].tolist(), expected)
                self.assertTrue((committed[0, len(expected) :] == -1).all())
                sampler.sample.assert_called()

    def test_nucleus_batch_respects_ragged_request_boundaries(self):
        verifier = LoopMaxRejectionSampler.__new__(LoopMaxRejectionSampler)
        verifier.num_speculative_steps = MAX_DRAFT_TOKENS
        target_tokens = torch.tensor([4, 5, 6, 7, 1, 3, 8])
        logits = torch.zeros(7, 10)
        verifier.sampler = SimpleNamespace(
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(np=np.array([1.0, 1.0, 1.0])),
                top_p=SimpleNamespace(np=np.array([0.7, 0.7, 0.7])),
            ),
            sample=Mock(return_value=(target_tokens, logits)),
            get_logprobs_dims=Mock(return_value=None),
            trace_replay_state=None,
        )
        offsets = torch.tensor([0, 4, 6, 7], dtype=torch.int32)
        slots = torch.tensor([2, 0, 1])
        expanded = torch.repeat_interleave(slots, offsets.diff())
        _, sampled, counts = verifier._verify(
            logits,
            None,
            torch.tensor([0, 4, 9, 6, 7, 1, 2]),
            torch.arange(7),
            offsets,
            slots,
            slots.numpy(),
            expanded,
            torch.tensor([0, 1, 2, 3, 0, 1, 0]),
            np.array([15, 24, 8]),
        )
        self.assertEqual(counts.tolist(), [2, 2, 1])
        self.assertEqual(sampled[:, :3].tolist(), [[4, 5, -1], [1, 3, -1], [8, -1, -1]])
        self.assertTrue((sampled[:, 3:] == -1).all())

    def test_proposal_batch_isolated_by_request_slot_and_replay_output(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.device = torch.device("cpu")
        speculator.max_num_reqs = 4
        speculator.draft_token_limits = {"paused": 8}
        speculator._sampling_cache = None
        speculator.model = object()
        speculator.greedy_draft = False
        speculator.requests = {
            2: LoopMaxRequest("sampled", (12,), None, sampled=True, top_p=0.7),
            0: LoopMaxRequest("prefill", (), None),
            3: LoopMaxRequest("greedy", (15,), None),
        }
        speculator.window_offsets = torch.arange(MAX_DRAFT_TOKENS)
        batch = SimpleNamespace(
            req_ids=["sampled", "prefill", "greedy"],
            num_reqs=3,
            idx_mapping_np=[2, 0, 3],
            num_scheduled_tokens=[BLOCK_SIZE, 2, BLOCK_SIZE],
            num_draft_tokens_per_req=[BLOCK_SIZE - 1, 0, BLOCK_SIZE - 1],
            num_computed_prefill_tokens_np=[4, 2, 6],
            prefill_len_np=[4, 8, 6],
            seq_lens=torch.tensor([40, 4, 90]),
        )
        replay = torch.empty_like(speculator.window_offsets)
        invocations = []

        def propose_window(anchor, prefix, pages, stops, *sampling, **kwargs):
            invocations.append(
                (
                    int(anchor[0]),
                    int(prefix),
                    pages.tolist(),
                    stops.tolist(),
                    [float(t[0]) for t in sampling[:2]],
                    kwargs["first_block_only"],
                )
            )
            return replay.fill_(int(anchor[0]))

        with (
            patch.object(speculator, "_pages", side_effect=lambda _batch, _meta, row: torch.tensor([row + 50])),
            patch.object(speculator, "_propose_window", side_effect=propose_window),
        ):
            result = speculator.propose(
                batch,
                {},
                None,
                None,
                None,
                num_sampled=torch.tensor([2, 0, 11]),
                num_rejected=torch.tensor([14, 0, 5]),
                last_sampled=torch.tensor([21, 22, 23, 24]),
                next_prefill_tokens=None,
                temperature=torch.tensor([0.0, 0.0, 1.0, 0.0]),
                seeds=torch.tensor([100, 101, 102, 103]),
                num_speculative_tokens=MAX_DRAFT_TOKENS,
            )
        self.assertEqual(invocations, [(23, 26, [50], [12], [1.0, 102.0], True), (24, 85, [52], [15], [], False)])
        self.assertEqual(result[:, 0].tolist(), [23, -1, 24])
        self.assertEqual(speculator.draft_token_limits, {"paused": 8, "prefill": 0})

    def test_proposal_replay_replaces_previous_request_buffers(self):
        proposal = LoopMaxProposalGraph.__new__(LoopMaxProposalGraph)
        proposal.anchor = torch.zeros(1, dtype=torch.long)
        proposal.prefix_length = torch.zeros((), dtype=torch.long)
        proposal.pages = torch.zeros(4, dtype=torch.long)
        proposal.stops = torch.zeros(4, dtype=torch.long)
        proposal.sampling_inputs = (torch.ones(1), torch.zeros(1, dtype=torch.long), torch.ones(1))
        proposal.output = torch.zeros(MAX_DRAFT_TOKENS, dtype=torch.long)

        def replay():
            proposal.output.fill_(int(proposal.anchor[0]))

        proposal.graph = SimpleNamespace(replay=replay)
        result = proposal.replay(
            torch.tensor([7]),
            torch.tensor(384),
            torch.tensor([9, 8, 7]),
            torch.tensor([6, 5]),
            torch.tensor([0.7]),
            torch.tensor([123]),
            torch.tensor([0.3]),
        )
        self.assertTrue((result == 7).all())
        proposal.replay(
            torch.tensor([42]),
            torch.tensor(112),
            torch.tensor([4]),
            torch.tensor([3]),
            torch.tensor([1.2]),
            torch.tensor([321]),
            torch.tensor([0.9]),
        )
        torch.testing.assert_close(proposal.anchor, torch.tensor([42]))
        torch.testing.assert_close(proposal.prefix_length, torch.tensor(112))
        torch.testing.assert_close(proposal.pages, torch.tensor([4, 0, 0, 0]))
        torch.testing.assert_close(proposal.stops, torch.tensor([3, -1, -1, -1]))
        torch.testing.assert_close(proposal.sampling_inputs[0], torch.tensor([1.2]))
        torch.testing.assert_close(proposal.sampling_inputs[1], torch.tensor([321]))
        torch.testing.assert_close(proposal.sampling_inputs[2], torch.tensor([0.9]))

    def test_proposal_chooses_smallest_page_graph_and_falls_back_for_large_stop_list(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.proposal_graphs = {
            1: SimpleNamespace(replay=lambda *args: "one page"),
            4: SimpleNamespace(replay=lambda *args: "four pages"),
        }
        anchor = torch.tensor([1])
        prefix = torch.tensor(120)
        stops = torch.tensor([9])
        self.assertEqual(speculator._propose_window(anchor, prefix, torch.tensor([4]), stops), "one page")
        self.assertEqual(speculator._propose_window(anchor, prefix, torch.tensor([4, 5]), stops), "four pages")
        with patch.object(speculator, "_draft_window", return_value="eager"):
            many_stops = torch.arange(MAX_GRAPH_STOP_TOKENS + 1)
            self.assertEqual(speculator._propose_window(anchor, prefix, torch.tensor([4]), many_stops), "eager")

    def test_greedy_graph_returns_the_window_selected_by_shallow_verification(self):
        graph = LoopMaxConditionalProposalGraph.__new__(LoopMaxConditionalProposalGraph)
        graph.refill_graph = Mock()
        first = torch.arange(MAX_DRAFT_TOKENS)
        graph.refilled = first + MAX_DRAFT_TOKENS
        decision = torch.tensor(False)
        with patch.object(LoopMaxProposalGraph, "replay", return_value=(first, decision, ())):
            tokens, refilled = graph.replay(None, None, None, None)
            self.assertIs(tokens, first)
            self.assertFalse(refilled)
            graph.refill_graph.replay.assert_not_called()
            decision.fill_(True)
            tokens, refilled = graph.replay(None, None, None, None)
            self.assertIs(tokens, graph.refilled)
            self.assertTrue(refilled)
            graph.refill_graph.replay.assert_called_once()
            decision.fill_(False)
            tokens, refilled = graph.replay(None, None, None, None)
            self.assertIs(tokens, first)
            self.assertFalse(refilled)
            graph.refill_graph.replay.assert_called_once()
            tokens, refilled = graph.replay(None, None, None, None, expect_refill=True)
            torch.testing.assert_close(tokens, first)
            self.assertTrue(refilled)
            self.assertEqual(graph.refill_graph.replay.call_count, 2)

    def test_a_changed_context_limit_discards_proposal_graphs(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.max_context = 256
        graph = object()
        speculator.proposal_graphs = {2: graph}
        speculator.sampled_proposal_graphs = {2: graph}
        speculator.nucleus_proposal_graphs = {2: graph}
        speculator.nucleus_first_block_graphs = {2: graph}
        speculator.extended_proposal_graphs = {(2, True): graph}
        speculator.update_max_model_len(256)
        self.assertEqual(speculator.proposal_graphs, {2: graph})
        speculator.update_max_model_len(128)
        self.assertEqual(speculator.max_context, 128)
        self.assertEqual(speculator.proposal_graphs, {})
        self.assertEqual(speculator.sampled_proposal_graphs, {})
        self.assertEqual(speculator.nucleus_proposal_graphs, {})
        self.assertEqual(speculator.nucleus_first_block_graphs, {})
        self.assertEqual(speculator.extended_proposal_graphs, {})

    def test_verifier_runs_native_rows_through_the_first_draft_rejection(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        batch = SimpleNamespace(
            input_ids=torch.tensor([7, 0, 1, 0]),
            logits_indices=torch.arange(4),
            positions=torch.arange(2, 6),
            idx_mapping_np=[0],
        )
        rows = torch.tensor([[5.0, 0.0], [4.0, 0.0], [0.0, 8.0], [0.0, 9.0]])
        for sampled, count in ((False, 2), (True, 4)):
            with self.subTest(sampled=sampled):
                speculator.requests = {0: LoopMaxRequest("request", (), None, sampled=sampled)}
                with patch.object(speculator, "_single_token_logits", side_effect=rows.split(1)) as decode:
                    logits = speculator.verify(batch, {})
                self.assertEqual(
                    [int(call.args[0]) for call in decode.call_args_list], batch.input_ids[:count].tolist()
                )
                self.assertEqual([call.args[2] for call in decode.call_args_list], list(range(2, 2 + count)))
                torch.testing.assert_close(logits[:count], rows[:count])
                torch.testing.assert_close(logits[count:], torch.zeros_like(rows[count:]))
                torch.testing.assert_close(batch.input_ids, torch.tensor([7, 0, 1, 0]))

    def test_verifier_scores_the_bonus_token_after_a_full_match(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.requests = {0: LoopMaxRequest("request", (), None)}
        batch = SimpleNamespace(
            input_ids=torch.tensor([7, 1, 0]),
            logits_indices=torch.arange(3),
            positions=torch.arange(125, 128),
            idx_mapping_np=[0],
        )
        rows = (torch.tensor([[0.0, 5.0]]), torch.tensor([[4.0, 0.0]]), torch.tensor([[0.0, 6.0]]))
        with patch.object(speculator, "_single_token_logits", side_effect=rows) as decode:
            logits = speculator.verify(batch, {})
        self.assertEqual(decode.call_count, 3)
        torch.testing.assert_close(logits, torch.cat(rows))
        torch.testing.assert_close(batch.input_ids, torch.tensor([7, 1, 0]))

    def test_verifier_stops_before_writing_tokens_after_a_terminal_draft(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.requests = {0: LoopMaxRequest("request", (1,), None)}
        batch = SimpleNamespace(
            input_ids=torch.tensor([7, 1, 0]),
            logits_indices=torch.arange(3),
            positions=torch.arange(128, 131),
            idx_mapping_np=[0],
        )
        with patch.object(speculator, "_single_token_logits", return_value=torch.tensor([[0.0, 5.0]])) as decode:
            speculator.verify(batch, {})
        decode.assert_called_once()
        torch.testing.assert_close(batch.input_ids, torch.tensor([7, -1, 0]))

    def test_proposal_skips_only_when_sampling_reaches_the_limit(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.device = torch.device("cpu")
        speculator.max_num_reqs = 1
        speculator.draft_token_limits = {}
        speculator.model = object()
        speculator.requests = {0: LoopMaxRequest("request", (), 12)}
        speculator.window_offsets = torch.arange(MAX_DRAFT_TOKENS)
        batch = SimpleNamespace(
            req_ids=["request"],
            num_reqs=1,
            idx_mapping=torch.tensor([0]),
            idx_mapping_np=[0],
            num_scheduled_tokens=[4],
            num_draft_tokens_per_req=[3],
            num_computed_tokens_np=[8],
            num_computed_prefill_tokens_np=[4],
            prefill_len_np=[4],
            seq_lens=torch.tensor([12]),
        )
        with (
            patch.object(speculator, "_pages", return_value=torch.tensor([0])),
            patch.object(speculator, "_propose_window", return_value=speculator.window_offsets) as draft,
        ):
            for accepted in (3, 2):
                result = speculator.propose(
                    batch,
                    {},
                    None,
                    None,
                    None,
                    num_sampled=torch.tensor([accepted]),
                    num_rejected=torch.tensor([4 - accepted]),
                    last_sampled=torch.tensor([1]),
                    next_prefill_tokens=None,
                    temperature=None,
                    seeds=None,
                    num_speculative_tokens=MAX_DRAFT_TOKENS,
                )
                if accepted == 3:
                    draft.assert_not_called()
                    torch.testing.assert_close(result, torch.full((1, MAX_DRAFT_TOKENS), -1))
                else:
                    draft.assert_called_once()
                    torch.testing.assert_close(result, speculator.window_offsets.unsqueeze(0))

    def test_nucleus_skips_shallow_after_a_short_acceptance(self):
        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.device = torch.device("cpu")
        speculator.max_num_reqs = 1
        speculator.draft_token_limits = {}
        speculator.model = object()
        speculator.greedy_draft = False
        speculator.requests = {0: LoopMaxRequest("request", (), None, sampled=True, top_p=0.7)}
        speculator.window_offsets = torch.arange(MAX_DRAFT_TOKENS)
        batch = SimpleNamespace(
            req_ids=["request"],
            num_reqs=1,
            idx_mapping=torch.tensor([0]),
            idx_mapping_np=[0],
            num_scheduled_tokens=[BLOCK_SIZE],
            num_draft_tokens_per_req=[BLOCK_SIZE - 1],
            num_computed_prefill_tokens_np=[4],
            prefill_len_np=[4],
            seq_lens=torch.tensor([30]),
        )
        cases = ((0, 1, False), (BLOCK_SIZE - 1, MIN_MATCH, True), (BLOCK_SIZE - 1, MIN_MATCH + 1, False))
        with (
            patch.object(speculator, "_pages", return_value=torch.tensor([0])),
            patch.object(speculator, "_propose_window", return_value=speculator.window_offsets) as draft,
        ):
            for previous_drafts, committed, first_block_only in cases:
                with self.subTest(previous_drafts=previous_drafts, committed=committed):
                    batch.num_draft_tokens_per_req = [previous_drafts]
                    speculator.propose(
                        batch,
                        {},
                        None,
                        None,
                        None,
                        num_sampled=torch.tensor([committed]),
                        num_rejected=torch.tensor([0]),
                        last_sampled=torch.tensor([1]),
                        next_prefill_tokens=None,
                        temperature=torch.tensor([1.0]),
                        seeds=torch.tensor([123]),
                        num_speculative_tokens=MAX_DRAFT_TOKENS,
                    )
                    self.assertTrue(draft.call_args.kwargs["nucleus"])
                    self.assertEqual(draft.call_args.kwargs["first_block_only"], first_block_only)

    def test_native_verifier_uses_the_exact_slot_and_one_query(self):
        slot_mapping = torch.tensor([7, 8, 9])
        block_tables = torch.tensor([[3, 1], [0, 0]])
        metadata = AscendMetadata(
            attn_state=AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=3,
            seq_lens_list=[131, 1],
            actual_seq_lengths_q=[3],
            slot_mapping=slot_mapping,
            block_tables=block_tables,
        )

        class Target:
            cache_layers = [SimpleNamespace(layer_name="target")]

            def __call__(self, ids, pos):
                return torch.tensor([[5.0, 0.0]])

            def compute_logits(self, hidden):
                return hidden

        speculator = LoopMaxSpeculator.__new__(LoopMaxSpeculator)
        speculator.model = Target()
        speculator.vllm_config = SimpleNamespace()
        with patch("vllm_ascend.worker.v2.spec_decode.loopmax.speculator.set_forward_context") as context:
            speculator._single_token_logits(
                torch.tensor([7]), torch.tensor([129]), 129, torch.tensor([1]), {"target": metadata}
            )
        native = context.call_args.args[0]
        self.assertEqual(native.attn_state, AscendAttentionState.DecodeOnly)
        self.assertEqual(native.actual_seq_lengths_q, [1])
        self.assertEqual(native.seq_lens_list, [130])
        torch.testing.assert_close(native.block_tables, block_tables[:1])
        torch.testing.assert_close(native.slot_mapping, torch.tensor([8]))
        self.assertEqual(metadata.seq_lens_list, [131, 1])
