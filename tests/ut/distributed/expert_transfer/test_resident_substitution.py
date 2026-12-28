# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend.distributed.expert_transfer import expert_offload_manager
from vllm_ascend.distributed.expert_transfer.resident_substitution import (
    ResidentSubstitution,
    biased_routing_scores,
    plan_substitution,
    substitute_with_resident_experts,
)

NUM_EXPERTS = 256
TOP_K = 6
# The binding cases route a six-expert layer with two slots. LOGITS is the logit of the scores
# a sigmoid gate emits, so the staged scores read back as the probabilities themselves: experts
# 4 and 5 are routed, 5 is replaceable and resident expert 1 is its stand-in.
ROUTER = SimpleNamespace(scoring_func="sigmoid", e_score_correction_bias=None)
LOGITS = torch.logit(torch.tensor([[0.10, 0.50, 0.10, 0.10, 0.90, 0.52]]))
# The same row widened to a four-slot layer, where experts 1 and 3 both score inside the band and
# so are the two stand-in candidates the eviction has to spare.
LOGITS_WIDE = torch.logit(torch.tensor([[0.10, 0.50, 0.10, 0.45, 0.90, 0.52]]))
ROUTES = [[4, 5]]
# The routing weights the router produced for those two routes, which the LRC term reads.
WEIGHTS = torch.tensor([[0.90, 0.52]])
# One eight-expert row for the hand-traced rule cases, strongest score first.
ROW = [0.90, 0.55, 0.52, 0.50, 0.49, 0.10, 0.10, 0.10]


def test_biased_routing_scores_match_their_definitions():
    logits = torch.randn(3, 8, generator=torch.Generator().manual_seed(3))
    bias = torch.randn(8, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(
        biased_routing_scores(logits, "sqrtsoftplus", bias),
        torch.logaddexp(logits, torch.zeros_like(logits)).sqrt() + bias,
    )
    torch.testing.assert_close(biased_routing_scores(logits, "sigmoid", None), 1.0 / (1.0 + (-logits).exp()))
    exponentials = logits.exp()
    torch.testing.assert_close(
        biased_routing_scores(logits, "softmax", None), exponentials / exponentials.sum(dim=1, keepdim=True)
    )
    # The band's arithmetic is fp32 whatever dtype the gate emits.
    assert biased_routing_scores(logits.bfloat16(), "sigmoid", None).dtype is torch.float32
    with pytest.raises(ValueError, match="scoring function"):
        biased_routing_scores(logits, "custom", None)


def reference_substitution(scores, topk_ids, expert_to_slot, threshold):
    """Row-by-row statement of the substitution rule, written for clarity rather than speed."""
    rows, top_k = topk_ids.shape
    resident = np.flatnonzero(expert_to_slot >= 0).tolist()
    miss = expert_to_slot[topk_ids] < 0
    boundary = [max(np.sort(scores[r])[-top_k - 1], np.float32(0.0)) for r in range(rows)]
    upper = [b * np.float32(1.0 + threshold) for b in boundary]
    lower = [b * np.float32(1.0 - threshold) for b in boundary]
    confident = {
        int(topk_ids[r, c])
        for r in range(rows)
        for c in range(top_k)
        if miss[r, c] and not scores[r, topk_ids[r, c]] < upper[r]
    }
    out = topk_ids.copy()
    for r in range(rows):
        picks = set(topk_ids[r].tolist())
        stand_ins = sorted(
            (e for e in resident if e not in picks and lower[r] <= scores[r, e] <= boundary[r]),
            key=lambda e: (-scores[r, e], e),
        )[:top_k]
        eligible = sorted(
            (c for c in range(top_k) if miss[r, c] and int(topk_ids[r, c]) not in confident),
            key=lambda c: (-scores[r, topk_ids[r, c]], c),
        )
        taken = min(len(eligible), len(stand_ins))
        for stand_in, c in zip(stand_ins, eligible[len(eligible) - taken :]):
            out[r, c] = stand_in
    replaced = out != topk_ids
    still_routed = set(topk_ids[miss & ~replaced].tolist())
    for r, c in zip(*np.nonzero(replaced)):
        if int(topk_ids[r, c]) in still_routed:
            out[r, c] = topk_ids[r, c]
    return out


def random_step(rng, rows, num_slots):
    # Correlated rows, so sources repeat across rows and atomicity is exercised.
    logits = rng.standard_normal(NUM_EXPERTS) + 0.3 * rng.standard_normal((rows, NUM_EXPERTS))
    bias = 0.05 * rng.standard_normal(NUM_EXPERTS)
    scores = (np.sqrt(np.logaddexp(0.0, logits)) + bias).astype(np.float32)
    topk_ids = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K].astype(np.int32)
    expert_to_slot: np.ndarray = np.full(NUM_EXPERTS, -1, dtype=np.int64)
    expert_to_slot[rng.choice(NUM_EXPERTS, num_slots, replace=False)] = np.arange(num_slots)
    return scores, topk_ids, expert_to_slot


def hand_step(row_scores, routes, resident):
    scores = np.array(row_scores, dtype=np.float32)
    expert_to_slot = np.full(scores.shape[1], -1, dtype=np.int64)
    expert_to_slot[resident] = np.arange(len(resident))
    return scores, np.array(routes, dtype=np.int32), expert_to_slot


@pytest.mark.parametrize(
    "rows,num_slots,threshold,padded",
    # `padded` gives the back half of the rows the first row's ids, as a captured replay does, so
    # the routed ids are not that row's own top_k and the boundary takes its other branch.
    [(1, 36, 0.02, False), (3, 36, 0.08, False), (6, 84, 0.04, False), (4, 84, 0.02, True), (6, 84, 0.04, True)],
)
def test_matches_reference_rule(rows, num_slots, threshold, padded):
    rng = np.random.default_rng(rows * 1000 + num_slots)
    for _ in range(25):
        scores, topk_ids, expert_to_slot = random_step(rng, rows, num_slots)
        if padded:
            topk_ids[rows // 2 :] = topk_ids[0]
        expected = reference_substitution(scores, topk_ids, expert_to_slot, threshold)
        routes = topk_ids.copy()
        plan = plan_substitution(scores, routes, expert_to_slot, threshold)
        # The classify phase rewrites nothing, so copies issued after it see the gate's ids.
        np.testing.assert_array_equal(routes, topk_ids)
        count = 0 if plan is None else plan.apply(routes)
        np.testing.assert_array_equal(routes, expected)
        assert count == np.count_nonzero(routes != topk_ids)


@pytest.mark.parametrize("rows", [1, 4, 11])
def test_substituted_routes_keep_offload_invariants(rows):
    rng = np.random.default_rng(rows)
    total = 0
    for _ in range(100):
        scores, topk_ids, expert_to_slot = random_step(rng, rows, 24)
        routes = topk_ids.copy()
        total += substitute_with_resident_experts(scores, routes, expert_to_slot, 0.25)
        changed = routes != topk_ids
        assert (expert_to_slot[topk_ids[changed]] < 0).all()
        assert (expert_to_slot[routes[changed]] >= 0).all()
        assert all(len(set(row)) == TOP_K for row in routes.tolist())
        assert not set(topk_ids[changed].tolist()) & set(topk_ids[~changed].tolist())
    assert total > 0


def test_scarce_stand_ins_replace_the_least_important_routes_rank_matched():
    # Expert 0 is confident, 1 and 2 are replaceable, and 3 is the boundary.
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1, 2]], [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 2
    assert routes.tolist() == [[0, 3, 4]]
    # One stand-in replaces the weakest of them, not the first.
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1, 2]], [3])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 1
    assert routes.tolist() == [[0, 1, 3]]
    # A resident the row itself picked is not a stand-in for that row.
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1, 3]], [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 1
    assert routes.tolist() == [[0, 4, 3]]
    # A fully resident step is settled from the map alone, so the scores are never read.
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1]], [0, 1, 3, 4])
    assert substitute_with_resident_experts(np.full_like(scores, np.nan), routes, expert_to_slot, 0.2) == 0
    assert routes.tolist() == [[0, 1]]


def test_a_restricted_row_keeps_its_routes_and_blocks_them_everywhere():
    """A pool-restricted row did not rank its own routes, so nothing substitutes what it needs."""
    rows = [ROW, ROW]
    routes_in = [[0, 1, 2], [0, 1, 2]]
    # Unrestricted, both rows replace routes 1 and 2 with residents 3 and 4.
    scores, routes, expert_to_slot = hand_step(rows, routes_in, [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 4
    assert routes.tolist() == [[0, 3, 4], [0, 3, 4]]
    # Restricting the second row keeps its sources in every row, so the first row loses them too.
    scores, routes, expert_to_slot = hand_step(rows, routes_in, [3, 4])
    forced = np.array([False, True])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2, forced_rows=forced) == 0
    assert routes.tolist() == routes_in


# Eight experts whose fourth score is the boundary, with one route on the confident cutoff and one
# resident on the weakest score the band still admits.
EDGE_ROW = [0.90, 0.625, 0.60, 0.50, 0.375, 0.10, 0.10, 0.10]


def test_the_band_edges_are_inclusive_at_the_exact_cutoffs():
    """A route exactly at the confident cutoff stays, and a resident exactly at the band's floor stands in."""
    # Expert 0 is resident and routed, 1 sits on the cutoff, 2 is replaceable, and resident 4 is
    # the only stand-in the band admits.
    scores, routes, expert_to_slot = hand_step([EDGE_ROW], [[0, 1, 2]], [0, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.25) == 1
    assert routes.tolist() == [[0, 1, 4]]


def learned_router(**overrides):
    router = {"scoring_func": "sqrtsoftplus", "e_score_correction_bias": None, "tid2eid": None}
    return SimpleNamespace(**(router | overrides))


def test_only_globally_ranked_learned_routing_substitutes():
    cpu = torch.device("cpu")
    for layer in (
        SimpleNamespace(router=learned_router(e_score_correction_bias=torch.zeros(8))),
        # Every group selected, or no grouping at all, leaves the ranking global.
        SimpleNamespace(router=learned_router(num_expert_group=8, topk_group=8)),
        SimpleNamespace(router=learned_router(num_expert_group=None, topk_group=None)),
    ):
        assert ResidentSubstitution.for_layer(layer, 0.04, 8, 2, 4, cpu) is not None
        # An unset threshold is what keeps offload exact.
        assert ResidentSubstitution.for_layer(layer, None, 8, 2, 4, cpu) is None
    for layer in (
        # Hash-routed and vision-biased layers do not rank every row by one shared score.
        SimpleNamespace(router=learned_router(tid2eid=torch.zeros(1))),
        SimpleNamespace(router=learned_router(bias_vl=torch.zeros(8))),
        SimpleNamespace(router=learned_router(scoring_func="custom")),
        # Selecting fewer groups than exist ranks a row against a subset of the experts.
        SimpleNamespace(router=learned_router(num_expert_group=8, topk_group=4)),
        # A custom routing function picks routes the scores here never ranked.
        SimpleNamespace(router=learned_router(custom_routing_function=lambda *args, **kwargs: None)),
        # Remapped experts route through physical positions, which do not index the scores.
        SimpleNamespace(router=learned_router(), log2phy=torch.zeros(8, dtype=torch.int32)),
        SimpleNamespace(router=learned_router(eplb_state=SimpleNamespace())),
        # Constant-substituted experts route through compact physical rows.
        SimpleNamespace(router=learned_router(), expert_substitution=SimpleNamespace(substituted_expert_ids=(1,))),
        SimpleNamespace(),
    ):
        assert ResidentSubstitution.for_layer(layer, 0.04, 8, 2, 4, cpu) is None


def test_eager_decode_substitutes_before_loading(expert_factory, manager_factory, monkeypatch):
    layer, _ = expert_factory(
        router=ROUTER, resident_substitution=True, substitution_band=0.5, cache_stats_log_interval=1
    )
    manager = manager_factory(layer)
    logged: list[str] = []
    monkeypatch.setattr(expert_offload_manager, "logger", SimpleNamespace(info=lambda f, *a: logged.append(f % a)))
    # Arm one decode token, as a real decode batch does: substitution runs for a step a request
    # produced, and a synthetic warmup forward reports none.
    manager.prepare_cache_observation(1, has_prefill=False)
    binding = layer._expert_offload_binding
    assert binding.resident_substitution is not None
    # Classification asks the map whether a route is resident, so -1 has to mean absent from the
    # moment storage is initialized and not only once a load has published a slot.
    assert binding.mapping._host_array.tolist() == [0, 1, -1, -1, -1, -1]
    reference = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    layer.ascend_router_logits = LOGITS
    routes = torch.tensor(ROUTES, dtype=torch.int32)
    view, physical, _, _ = binding.prepare(layer, routes, WEIGHTS)
    # Expert 4 was transferred into the slot expert 0 held; replaceable expert 5 reads resident
    # expert 1 instead of being transferred at all.
    assert binding.slot_to_expert == (4, 1)
    for name in binding.adapter.output_names:
        torch.testing.assert_close(
            getattr(view, name)[physical.long()].float(), reference[name][torch.tensor([[4, 1]])].float()
        )
    # The gate asked for 4 and 5 and held neither, so both are misses; expert 5 read resident
    # expert 1, which leaves expert 4 as the only one fetched. The misses are counted on the
    # routes the gate produced, so substituted_misses is the part of them no copy answered.
    assert (binding.cache_hits, binding.cache_misses) == (0, 2)
    assert binding.cache_substituted_misses == 1 and binding.cache_loads == 1
    assert len(logged) == 1 and "hits=0 misses=2 substituted_misses=1" in logged[0]


def test_graph_replay_substitutes_before_loading(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(
        router=ROUTER, resident_substitution=True, substitution_band=0.5, cache_stats_log_interval=1
    )
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    reference = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    # Only a batch a request produced is rewritten, so the step has to be armed as one.
    manager.prepare_cache_observation(1, has_prefill=False)

    physical = binding.prepare_graph(torch.tensor(ROUTES, dtype=torch.int32), WEIGHTS, router_logits=LOGITS)

    assert binding.slot_to_expert == (4, 1)
    # The slots come from the callback's own staging, not from remapping the gate's ids.
    assert physical.tolist() == [[0, 1]]
    for name in binding.adapter.output_names:
        torch.testing.assert_close(binding.resident[name][physical.long()], reference[name][torch.tensor([[4, 1]])])
    # The callback sees the same step as the eager path and accounts for it the same way.
    assert (binding.cache_hits, binding.cache_misses) == (0, 2)
    assert binding.cache_substituted_misses == 1 and binding.cache_loads == 1

    # A step no request produced is not rewritten, but still has to publish a slot for every
    # route, or the replay reads whatever the previous step happened to stage.
    native_runtime.calls.clear()
    binding.topk_ids_cpu[:2].copy_(torch.tensor([4, 1], dtype=torch.int32))
    binding.observation_tokens_cpu.fill_(0)
    binding.update_graph(2)
    assert native_runtime.calls == []
    assert binding.slot_to_expert == (4, 1)
    assert binding.resident_substitution.slot_ids_cpu[:2].tolist() == [0, 1]
    # A step with no observed tokens is left out of the statistics, not counted as a perfect one.
    assert (binding.cache_calls, binding.cache_substituted_misses) == (1, 1)


def test_graph_substitution_spares_the_stand_in_and_credits_the_router(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(slots=4, router=ROUTER, resident_substitution=True, substitution_band=0.5)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    state = binding.lrc.layer_states[0]
    # Slots 0..3 hold experts 0..3. The row finally reads experts 4 and 1, so 0, 2 and 3 may be
    # evicted, and the router term makes 3 the coldest of them.
    state.router_score[0], state.router_score[2] = 0.5, 0.1
    manager.prepare_cache_observation(1, has_prefill=False)

    binding.prepare_graph(torch.tensor(ROUTES, dtype=torch.int32), WEIGHTS, router_logits=LOGITS_WIDE)

    # Expert 4 is transferred into the coldest spare slot, while replaceable expert 5 reads
    # resident expert 1, whose own slot the eviction had to spare.
    assert binding.slot_to_expert == (0, 1, 2, 4)
    # The router term holds the weights the router produced, not the biased scores the rule ranks
    # by, and history credits the experts the router asked for rather than the stand-in.
    assert state.router_score[4] == pytest.approx(0.90) and state.router_score[5] == pytest.approx(0.52)
    assert state.freq == [0, 0, 0, 0, 1, 1]


def test_a_padded_replay_classifies_only_the_rows_a_request_produced(expert_factory, manager_factory, native_runtime):
    """A padding row carries the first row's routes but keeps its own scores, as capture leaves it."""
    layer, _ = expert_factory(slots=4, router=ROUTER, resident_substitution=True, substitution_band=0.5)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    manager.prepare_cache_observation(1, has_prefill=False)
    # Scores that would rank route 5 a confident miss, which blocks it in every row. Were the
    # padding row classified, it would veto the one substitution the real row asks for.
    hostile = torch.logit(torch.tensor([[0.10, 0.10, 0.10, 0.10, 0.90, 0.90]]))

    binding.prepare_graph(
        torch.tensor(ROUTES + ROUTES, dtype=torch.int32),
        torch.cat([WEIGHTS, WEIGHTS]),
        router_logits=torch.cat([LOGITS_WIDE, hostile]),
    )

    # The real row still substitutes: route 5 reads resident expert 1 and is never transferred,
    # while confident route 4 is.
    assert 5 not in binding.slot_to_expert
    assert 1 in binding.slot_to_expert and 4 in binding.slot_to_expert
    # Padding follows the real row, so the replay reads slots a rewritten route landed in.
    published = binding.resident_substitution.slot_ids_cpu[:4].reshape(2, 2).tolist()
    assert published[1] == published[0]


def test_a_replay_reads_the_roles_it_staged_not_the_pool_the_main_thread_moved_on(
    expert_factory, manager_factory, native_runtime
):
    """The callback reports a step the main thread may already have re-prepared the pool past."""
    from vllm_ascend.ops.triton.deepseek_expert_pool import RESTRICTED, UNRESTRICTED

    layer, _ = expert_factory(router=ROUTER, resident_substitution=True, substitution_band=0.5)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    manager.prepare_cache_observation(1, has_prefill=False)
    # This step's only row is pool-restricted, so its routes are not its own best by score and
    # nothing may stand in for them.
    manager.dspark_expert_pool = SimpleNamespace(
        roles=torch.tensor([RESTRICTED], dtype=torch.int32),
        role_values=np.array([RESTRICTED], dtype=np.int32),
        active=True,
    )
    binding._uses_dspark_expert_pool = True
    pending: list = []
    native_runtime.npu._launch_host_func.side_effect = lambda stream, callback, arg: pending.append((callback, arg))

    binding.prepare_graph(torch.tensor(ROUTES, dtype=torch.int32), WEIGHTS, router_logits=LOGITS)

    # The main thread reaches a batch whose rows are unrestricted before the report thread runs
    # the callback this step queued. Read live, that would substitute the restricted row.
    manager.dspark_expert_pool.role_values = np.array([UNRESTRICTED], dtype=np.int32)
    manager.dspark_expert_pool.active = False
    callback, arg = pending.pop()
    callback(arg)

    # Route 5 is absent and stays absent: a restricted row transfers whatever it routed to.
    assert 5 in binding.slot_to_expert
    assert sorted(binding.slot_to_expert) == [4, 5]
