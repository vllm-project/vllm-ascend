# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.forward_context import override_forward_context

from vllm_ascend.ascend_config import MoonEPConfig
from vllm_ascend.ops.fused_moe import moonep_comm, moonep_weight_manager


@pytest.mark.parametrize("use_mxfp8", [False, True], ids=["bf16", "mxfp8"])
@pytest.mark.parametrize("send_weights", [False, True], ids=["no-dedup", "dedup"])
def test_moonep_dispatch_metadata(monkeypatch, use_mxfp8, send_weights):
    capabilities = {"config": MoonEPConfig(enable_source_deduplication=send_weights)}
    expected_counts = torch.tensor([3, 0, 4], dtype=torch.int64)
    cu = torch.tensor([0, 0, 3, 3, 7], dtype=torch.int32)
    plan = SimpleNamespace(local_counts=expected_counts)
    rows = torch.zeros(8, 16, dtype=torch.bfloat16)
    scales = torch.zeros(8, 2, dtype=torch.uint8)
    dispatch = Mock(return_value=(rows, None, cu, plan))
    dispatch_mxfp8 = Mock(return_value=(rows, scales, None, cu, plan))
    combine = Mock(return_value=(rows, None, None))
    buffer = SimpleNamespace(
        _require_ctx=lambda: capabilities,
        dispatch=dispatch,
        dispatch_mxfp8=dispatch_mxfp8,
        combine_weighted=combine,
        combine_output=None,
    )
    pads = {
        "hidden": torch.zeros(4, 16, dtype=torch.bfloat16),
        "topk": torch.zeros(4, 2, dtype=torch.int32),
        "combine_route": torch.zeros(4, 8, dtype=torch.float32),
    }
    monkeypatch.setattr(moonep_comm, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    monkeypatch.setattr(moonep_comm, "_moonep_dispatch_transport", lambda *_: "mxfp8" if use_mxfp8 else "bf16")
    monkeypatch.setattr(moonep_comm, "get_moonep_tokens_capacity", lambda: 4)
    monkeypatch.setattr(moonep_comm, "_select_buffer_for_step", lambda *_: (buffer, 4, pads))
    ep_group = Mock(return_value=SimpleNamespace(world_size=2, rank_in_group=1))
    monkeypatch.setattr(moonep_comm, "get_ep_group", ep_group)

    dispatcher = object.__new__(moonep_comm.TokenDispatcherWithMoonEP)
    dispatcher.num_experts = 4
    dispatcher.top_k = 2
    dispatcher._logged_transports = set()
    original_weights = torch.tensor([[0.25, 0.75], [0.75, 0.25]])
    topk = torch.tensor([[0, 1], [2, 3]])
    inputs = SimpleNamespace(
        hidden_states=torch.zeros(2, 16, dtype=torch.bfloat16),
        topk_weights=original_weights,
        topk_ids=topk,
        quant=SimpleNamespace(quant_type=object()),
        routing=SimpleNamespace(apply_router_weight_on_input=False),
    )
    out = dispatcher.token_dispatch(inputs)
    selected, skipped = (dispatch_mxfp8, dispatch) if use_mxfp8 else (dispatch, dispatch_mxfp8)
    selected.assert_called_once()
    assert selected.call_args.kwargs["num_tokens"] == inputs.hidden_states.shape[0]
    assert selected.call_args.kwargs["zero_copy"]
    skipped.assert_not_called()
    _, dispatched_weights, expert_ids = selected.call_args.args
    torch.testing.assert_close(expert_ids[:2], topk.to(torch.int32))
    if send_weights:
        torch.testing.assert_close(dispatched_weights[:2], original_weights)
    else:
        assert dispatched_weights is None
        assert "route" not in pads

    torch.testing.assert_close(out.group_list, expected_counts)
    assert out.group_list is expected_counts
    ep_group.assert_not_called()
    assert out.group_list_type == 1
    assert out.combine_metadata.group_list is out.group_list
    if use_mxfp8:
        torch.testing.assert_close(out.dynamic_scale, scales)
    else:
        assert out.dynamic_scale is None

    assert dispatcher.token_combine(rows, out.combine_metadata).shape == inputs.hidden_states.shape
    assert combine.call_args.kwargs["row_counts"] is out.group_list
    assert not combine.call_args.kwargs["clear_publish_tail"]
    # GMM2 can write the whole symmetric shard. Its Combine still synchronizes ranks,
    # but neither publishes the result nor consumes the device-side prefix counts.
    buffer.combine_output = rows
    assert dispatcher.token_combine(rows, out.combine_metadata).shape == inputs.hidden_states.shape
    assert combine.call_args.kwargs["zero_copy"]
    assert combine.call_args.kwargs["num_tokens"] == inputs.hidden_states.shape[0]
    assert "fused_publish" not in combine.call_args.kwargs
    assert "row_counts" not in combine.call_args.kwargs
    source_weights = combine.call_args.kwargs["source_topk_weights_sk"]
    assert source_weights.dtype == torch.float32
    torch.testing.assert_close(source_weights[:2, :2], original_weights)
    torch.testing.assert_close(source_weights[:, 2:], torch.zeros(4, 6))


@pytest.mark.parametrize("tiers", [(16, 32, 64, 128, 256, 512, 4608, 8704, 12800, 16384), (16384,), (128, 16384)])
@pytest.mark.parametrize(
    ("local_counts", "has_dp_metadata", "shared_max", "expected"),
    [
        ([0] * 8, True, 0, 16),
        ([16, 1] * 4, True, 16, 16),
        ([1, 17] * 4, True, 17, 32),
        ([32, 1] * 4, True, 32, 32),
        ([1, 33] * 4, True, 33, 64),
        ([64, 1] * 4, True, 64, 64),
        ([1, 65] * 4, True, 65, 128),
        ([128, 1] * 4, True, 128, 128),
        ([1, 129] * 4, True, 129, 256),
        ([4096, 1] * 4, True, 4096, 4608),
        ([1, 16000] * 4, True, 16000, 16384),
        ([1, 129] * 4, False, None, 16384),
        ([1, 129] * 4, True, None, 16384),
    ],
)
def test_moonep_selects_same_capacity_across_ranks(
    monkeypatch, tiers, local_counts, has_dp_metadata, shared_max, expected
):
    monkeypatch.setattr(moonep_comm, "get_dp_group", lambda: SimpleNamespace(world_size=len(local_counts)))
    key = (256, 6, 4096)
    expected = next(tier for tier in tiers if tier >= expected)
    pool = {tier: object() for tier in tiers}
    runtime = SimpleNamespace(_ensure_initialized=lambda: None, _buffers={key: pool}, _pads={key: {}})
    monkeypatch.setattr(moonep_comm, "_MOONEP_RUNTIME", runtime)
    monkeypatch.setattr(moonep_comm, "_GEO_CACHE", {})
    for tokens in local_counts:
        # Without DP metadata the producer can only supply the local count.
        value = shared_max if has_dp_metadata else tokens
        ctx = SimpleNamespace(
            dp_metadata=object() if has_dp_metadata else None,
            additional_kwargs={"max_tokens_across_dp": value},
        )
        with override_forward_context(ctx):
            buffer, capacity, _ = moonep_comm._select_buffer_for_step(*key, tokens)
        assert capacity == expected
        assert buffer is pool[expected]


@pytest.mark.parametrize("use_udma", [False, True], ids=["mte", "udma"])
@pytest.mark.parametrize("send_weights", [False, True], ids=["no-weights", "with-weights"])
@pytest.mark.parametrize("zero_copy", [False, True])
def test_mxfp8_transport_passes_route_weights_and_plan(monkeypatch, use_udma, send_weights, zero_copy):
    from vllm_ascend.moonep import launchers, planning
    from vllm_ascend.moonep.mxfp8_transport import Mxfp8Transport

    capacity, top_k, hidden = 4, 2, 1024
    storage = torch.empty(capacity * top_k, hidden, dtype=torch.bfloat16)
    ctx = {
        "H": hidden,
        "S": capacity,
        "K": top_k,
        "E": 4,
        "NvS": capacity * top_k,
        "use_udma": use_udma,
        "hidden_buf": storage,
        "hidden_buf_local": storage,
        "rank": 0,
    }
    route_weights = None
    if send_weights:
        route_weights = torch.full((capacity, top_k), 0.5)
        ctx["weights_buf_local"] = torch.arange(capacity * top_k, dtype=torch.float32)
    plan = object()
    prefix = torch.tensor([0, 2, 4], dtype=torch.int32)
    buffer = SimpleNamespace(
        _require_ctx=lambda: ctx,
        _ensure_shmem_views=lambda: None,
        _reused_plan_outputs=lambda _: (plan, prefix),
    )
    monkeypatch.setattr(launchers, "fused_mxfp8_dispatch_available", lambda: True)
    monkeypatch.setattr(planning, "run_dispatch_planning", Mock())
    launch_fused = Mock()
    monkeypatch.setattr(launchers, "launch_fused_mxfp8_dispatch", launch_fused)

    transport = Mxfp8Transport(buffer)
    hidden_states = torch.zeros(2, hidden, dtype=torch.bfloat16)
    topk = torch.zeros(capacity, top_k, dtype=torch.int32)
    activation = torch.zeros(2, hidden, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(2, hidden // 64, 2, dtype=torch.uint8)
    output, output_scales, received_weights, *_ = transport.dispatch(
        hidden_states, route_weights, topk, quantize=lambda _: (activation, scales), zero_copy=zero_copy
    )
    assert output.is_contiguous() and output_scales.is_contiguous()
    assert (output.data_ptr() == storage.data_ptr()) == zero_copy
    assert (output_scales.data_ptr() == storage.data_ptr() + capacity * top_k * hidden) == zero_copy

    launch_fused.assert_called_once()
    args = launch_fused.call_args.args
    assert (args[6] is not None) == use_udma
    assert torch.equal(args[5], prefix[-1:])
    assert args[7] is route_weights
    assert args[-1] is plan
    if send_weights:
        torch.testing.assert_close(received_weights, ctx["weights_buf_local"])
    else:
        assert received_weights is None


def test_mxfp8_transport_requires_fused_dispatch(monkeypatch):
    from vllm_ascend.moonep import launchers
    from vllm_ascend.moonep.mxfp8_transport import Mxfp8Transport

    monkeypatch.setattr(launchers, "fused_mxfp8_dispatch_available", lambda: False)
    with pytest.raises(RuntimeError, match="fused Dispatch support"):
        Mxfp8Transport(SimpleNamespace())


def test_moonep_rejects_input_weighting_before_planning(monkeypatch):
    monkeypatch.setattr(moonep_comm, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    dispatcher = object.__new__(moonep_comm.TokenDispatcherWithMoonEP)
    dispatcher.top_k = 1
    inputs = SimpleNamespace(routing=SimpleNamespace(apply_router_weight_on_input=True))
    with pytest.raises(NotImplementedError, match="apply_router_weight_on_input"):
        dispatcher.token_dispatch(inputs)


@pytest.mark.parametrize("mode", ["none", "dispatch", "dispatch|home_gemm1"])
@pytest.mark.parametrize("use_udma", [False, True])
def test_prefetch_queue_requirement(mode, use_udma):
    config = MoonEPConfig(transport_type="udma" if use_udma else "mte", prefetch_overlap=mode)
    assert config.requires_prefetch_queue == (use_udma and mode != "none")


def test_capacity_tiers_include_max_and_drop_oversized_entries():
    config = MoonEPConfig(pool_token_capacity_tiers=(64, 32, 64, 2048))
    assert moonep_comm._moonep_pool_capacities(512, 1024, config) == [32, 64, 512]
    assert moonep_comm._moonep_pool_capacities(64, 1024, config) == [32, 64]


def test_auto_capacity_tiers_honor_budget_and_count():
    def tiers(**kwargs):
        return moonep_comm._moonep_pool_capacities(4096, 8192, MoonEPConfig(**kwargs))

    assert tiers(pool_memory_budget_mib=0) == tiers()
    assert len(tiers(pool_memory_budget_mib=1)) < len(tiers())
    assert len(tiers(pool_max_tier_count=8)) < len(tiers())


@pytest.mark.parametrize("bootstrap", ["ipport", "uid"])
def test_shmem_uses_moonep_config(monkeypatch, bootstrap):
    config = MoonEPConfig(transport_type="udma", shmem_bootstrap_type=bootstrap, shmem_bootstrap_port=29123)
    monkeypatch.setattr(moonep_comm, "get_ep_group", lambda: SimpleNamespace(rank_in_group=0))
    runtime, group = Mock(), object()
    if bootstrap == "ipport":
        parallel = SimpleNamespace(
            data_parallel_master_ip="127.0.0.1", data_parallel_size=2, data_parallel_size_local=2
        )
        monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: SimpleNamespace(parallel_config=parallel))
        monkeypatch.setitem(
            sys.modules, "vllm_ascend.moonep.buffer_c", SimpleNamespace(symmetric_descriptors=lambda: [])
        )
    moonep_comm._bootstrap_shmem(runtime, group, config)
    if bootstrap == "ipport":
        runtime.init_with_ip_port.assert_called_once_with(
            group=group,
            ip_port="tcp://127.0.0.1:29123",
            descriptors=[],
            enable_udma=True,
            qp_count=0,
            prefetch_overlap=True,
        )
        runtime.init_with_buffer.assert_not_called()
    else:
        runtime.init_with_buffer.assert_called_once_with(group=group, enable_udma=True, prefetch_overlap=True)
        runtime.init_with_ip_port.assert_not_called()


def test_cache_reuses_slots_only_within_configured_capacity():
    state = SimpleNamespace(
        cache_experts=[-1, -1],
        cache_next=0,
        cache_layer_index=0,
        caches={"w13": torch.zeros(1, 2, 1)},
        slots={"w13": torch.tensor([[10.0], [20.0], [30.0]])},
    )
    moonep_weight_manager._apply_slot_cache_updates(state, ([], [(1, 0), (2, 1), (3, 2)]))
    assert state.cache_experts == [3, 2]
    assert state.cache_next == 1
    moonep_weight_manager._apply_slot_cache_updates(state, ([(0, 0)], []))
    assert state.slots["w13"][0].item() == 30.0


def test_moonep_checks_configuration_before_shmem(monkeypatch):
    group = SimpleNamespace(world_size=2, cpu_group=object())
    config = MoonEPConfig(enable_moonep=True)
    peer = MoonEPConfig(enable_moonep=True, enable_source_deduplication=True)

    def gather(result, local, *, group):
        result[:] = [local, peer]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="same moonep_config"):
        moonep_comm._check_moonep_rank_config(config, group)
    moonep_comm._check_moonep_rank_config(peer, group)


@pytest.fixture
def prefetch_streams(monkeypatch):
    import torch_npu

    main, side = Mock(), Mock()
    monkeypatch.setattr(torch_npu.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch_npu.npu, "stream", lambda stream: nullcontext(stream))
    monkeypatch.setattr(moonep_weight_manager, "_PF", {"stream": side, "cur_key": None})
    return main, side


@pytest.mark.parametrize("use_udma", [False, True], ids=["mte", "udma"])
def test_prefetch_failure_aborts_dispatch(prefetch_streams, use_udma):
    _, side = prefetch_streams
    ctx = {
        "config": MoonEPConfig(transport_type="udma" if use_udma else "mte"),
        "use_udma": use_udma,
        "udma_prefetch_overlap_ready": True,
    }
    layer = SimpleNamespace(w13_weight=object())
    state = SimpleNamespace(cache_experts=[], prefetch_views=lambda: ["w13", "w2"])
    moonep_weight_manager.select_prefetch_layer(layer)
    buffer = SimpleNamespace(
        _require_ctx=lambda: ctx, prefetch_projections=Mock(side_effect=RuntimeError("partial GET"))
    )
    hook = moonep_weight_manager._pf_stream_hook(buffer, {id(layer.w13_weight): state}.get)
    with pytest.raises(RuntimeError, match="side-stream prefetch failed") as exc:
        hook(object())
    assert str(exc.value.__cause__) == "partial GET"
    buffer.prefetch_projections.assert_called_once()
    side.record_event.assert_not_called()
    assert "slot_prefetch_ready" not in ctx


@pytest.mark.parametrize("use_udma", [False, True], ids=["mte", "udma"])
def test_prefetch_uses_current_layer_and_joins_before_mlp(monkeypatch, prefetch_streams, use_udma):
    from vllm_ascend.moonep.planning import run_dispatch_planning
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

    main, side = prefetch_streams
    ctx = {
        "config": MoonEPConfig(transport_type="udma" if use_udma else "mte"),
        "use_udma": use_udma,
        "udma_prefetch_overlap_ready": True,
        "kernels": {"planning": Mock()},
    }
    buffer = SimpleNamespace(_require_ctx=lambda: ctx, prefetch_projections=Mock(), combine_output=None)
    layers = [SimpleNamespace(w13_weight=object()) for _ in range(2)]
    states = {id(layer.w13_weight): Mock(cache_experts=[]) for layer in layers}
    plan = object()
    monkeypatch.setattr(moonep_weight_manager, "_EXTRA_CTX", SimpleNamespace(capturing=False))
    mlp_input = MoEMlpComputeInput(
        hidden_states=torch.empty(1, 16),
        group_list=torch.ones(1),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=None,
        quant=None,
        fusion=False,
        layer=layers[1],
    )
    monkeypatch.setattr(moonep_weight_manager, "build_mlp_compute_input", lambda **kw: mlp_input)

    def apply_mlp(inputs, *args, **kwargs):
        main.wait_event.assert_called_once_with(side.record_event.return_value)
        assert inputs.weights is state.compute_weights.return_value
        return "rows", None

    monkeypatch.setattr(moonep_weight_manager, "apply_slot_mlp", apply_mlp)
    ctx["after_planning_hook"] = moonep_weight_manager._pf_stream_hook(buffer, states.get)
    for layer in layers:
        moonep_weight_manager.select_prefetch_layer(layer)
    state = states[id(layers[1].w13_weight)]
    run_dispatch_planning(ctx, None, None, plan)
    side.wait_event.assert_called_once_with(main.record_event.return_value)
    main.wait_event.assert_not_called()
    result = moonep_weight_manager.run_slot_forward(
        state=state,
        lookup_slot_state=states.get,
        buffer=buffer,
        plan=plan,
        token_dispatch_output=None,
        fused_experts_input=None,
        use_fusion_ops=None,
        quant_method=object(),
    )
    assert result == ("rows", None)
    buffer.prefetch_projections.assert_called_once_with(plan=plan, projections=state.prefetch_views.return_value)
    assert "slot_prefetch_ready" not in ctx


def test_rejects_mismatched_local_weight_count_before_allocating_slots(monkeypatch):
    layer = object()
    monkeypatch.setattr(moonep_weight_manager, "_layer_weight_layout", lambda *_: SimpleNamespace(epn=16))
    entries = [{"layer": layer, "E": 256, "H": 128, "nle": 32}]
    with pytest.raises(ValueError, match="expected 32 local experts, got 16"):
        moonep_weight_manager._build_slot_states(entries, rank=0, dev=0, cached_expert_count=0)
