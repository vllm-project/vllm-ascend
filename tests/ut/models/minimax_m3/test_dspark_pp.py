# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import pp_utils

from vllm_ascend.models.minimax_m3 import dspark_pp


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr("vllm_ascend.device.device_config.is_950", lambda: True)
    monkeypatch.setattr(dspark_pp, "get_pp_indices", lambda *_: (0, 31))
    target = SimpleNamespace(
        pipeline_parallel_size=2,
        tensor_parallel_size=4,
        use_sequence_parallel_moe=True,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
    )
    draft = SimpleNamespace(
        architectures=["DSparkMiniMaxDraftModel"],
        hf_config=SimpleNamespace(num_hidden_layers=5, dspark_target_layer_ids=[3, 17, 31, 45, 59]),
    )
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dspark",
            enforce_eager=True,
            target_parallel_config=target,
            draft_model_config=draft,
            draft_parallel_config=SimpleNamespace(tensor_parallel_size=4),
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(num_hidden_layers=60, hidden_size=6144),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16384),
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        aux_output_config=SimpleNamespace(enabled=False),
        parallel_config=target,
    )


def test_draft_single_pp_stage_uses_target_partition(config, monkeypatch):
    monkeypatch.setattr(dspark_pp, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    config.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    assert dspark_pp.use_token_parallel_fc(config)
    monkeypatch.setattr(dspark_pp, "get_pp_indices", lambda *_: (0, 30))
    assert not dspark_pp.use_token_parallel_fc(config)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("parallel_config", "use_sequence_parallel_moe", False),
        ("parallel_config", "tensor_parallel_size", 8),
        ("parallel_config", "data_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("model_config", "dtype", torch.float16),
        ("aux_output_config", "enabled", True),
        ("kv_transfer_config", "is_kv_consumer", True),
        ("speculative_config", "enforce_eager", False),
        ("speculative_config", "method", "eagle3"),
    ],
)
def test_other_layouts_keep_column_parallel_fc(config, section, field, value):
    setattr(getattr(config, section), field, value)
    assert not dspark_pp.use_token_parallel_fc(config)


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(dspark_pp, "PREFILL_ROWS", 8)
    monkeypatch.setattr(dspark_pp, "_WIDTH", 2)
    tp = SimpleNamespace(rank_in_group=2, world_size=4, all_gather=Mock(side_effect=lambda t, dim: t.repeat(4, 1)))
    monkeypatch.setattr(dspark_pp, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_utils, "get_tp_group", lambda: tp)
    pp = pp_utils.PPHandler.__new__(pp_utils.PPHandler)
    pp.local_aux_keys = pp.upstream_aux_keys = ("pp_transport_aux_hidden_states_0", "pp_transport_aux_hidden_states_1")
    pp.num_aux_hidden_states = 5
    pp.relay_positions = False
    pp.sequence_parallel = frozenset()
    decoder = SimpleNamespace(start_layer=0, end_layer=31, aux_hidden_state_layers=(4, 18, 32, 46, 60))
    keys = ("hidden_states", "residual", *pp.upstream_aux_keys)
    wire = {key: torch.full((2, 2), i, dtype=torch.bfloat16) for i, key in enumerate(keys)}
    buffers = IntermediateTensors({key: torch.full((8, 2), -1, dtype=torch.bfloat16) for key in keys})
    runner = SimpleNamespace(pp_handler=pp, intermediate_tensors=buffers)
    waits = []
    handles = [SimpleNamespace(wait=lambda key=key: waits.append(key)) for key in keys]
    return dspark_pp.DSparkPPTransport(decoder), runner, (wire, handles, []), waits, tp


def test_sender_does_not_shard_padded_tail_or_leak_step_state(pipeline):
    transport, runner, *_ = pipeline
    with transport(runner, 7, None):
        assert not transport.decoder.shard_pp_prefill
    with pytest.raises(ValueError), transport(runner, 8, None):
        assert transport.decoder.shard_pp_prefill
        raise ValueError
    assert not transport.decoder.shard_pp_prefill


def test_only_main_states_block_forward_and_persistent_buffers_survive(pipeline):
    transport, runner, received, waits, tp = pipeline
    pp = runner.pp_handler
    batch = SimpleNamespace(num_tokens=8, num_tokens_after_padding=8)

    def gather(tensor, dim):
        assert dim == 0 and waits == ["hidden_states", "residual"]
        return torch.cat([tensor + i * 10 for i in range(4)])

    tp.all_gather.side_effect = gather
    with transport(runner, 8, received) as inputs:
        assert not waits
        views = pp.prepare_intermediate_tensors(runner.intermediate_tensors, inputs, torch.arange(8), batch)
        assert waits == ["hidden_states", "residual"]
        expected = torch.arange(4, dtype=torch.bfloat16).repeat_interleave(2)[:, None].expand(8, 2) * 10
        torch.testing.assert_close(views["hidden_states"], expected)
        torch.testing.assert_close(views["residual"], expected + 1)
        local = [torch.full((8, 2), i, dtype=torch.bfloat16) for i in (4, 5, 6)]
        _, parts = pp.add_upstream_aux_hidden_states(views, (views["hidden_states"], local))
        runner.execute_model_state = SimpleNamespace(input_batch=batch, aux_hidden_states=parts)
    assert waits == list(received[0])
    assert tp.all_gather.call_count == 2
    assert len(parts) == 5
    torch.testing.assert_close(parts[2:], local)
    for key, part in zip(pp.upstream_aux_keys, parts[:2]):
        assert part is received[0][key]
        assert runner.intermediate_tensors[key].shape == (8, 2)
    # A full-width batch immediately following a sharded one waits for all four.
    waits.clear()
    full = {key: t.repeat(4, 1) for key, t in received[0].items()}
    with transport(runner, 8, (full, received[1], [])) as inputs:
        assert inputs["hidden_states"].shape == (8, 2)
        assert waits == list(full)


def test_receive_drains_all_work_on_failure(pipeline):
    transport, runner, received, waits, _ = pipeline
    with pytest.raises(ValueError), transport(runner, 8, received) as inputs:
        _ = inputs["hidden_states"]
        raise ValueError
    assert waits == list(received[0])


@pytest.mark.parametrize("failed", [0, 2])
def test_failed_wait_still_drains_remaining_receives(pipeline, failed):
    transport, runner, received, waits, tp = pipeline
    wire, handles, _ = received
    wait = handles[failed].wait

    def fail():
        wait()
        raise RuntimeError("receive failed")

    handles[failed].wait = fail
    with pytest.raises(RuntimeError, match="receive failed"), transport(runner, 8, received) as inputs:
        _ = inputs["hidden_states"]
        assert failed == 2
    assert waits == list(wire)
    assert tp.all_gather.call_count == (0 if failed == 0 else 2)


@pytest.mark.parametrize("layout", ["reordered", "missing", "mixed"])
def test_bad_wire_layout_fails_before_copying(pipeline, layout):
    transport, runner, received, waits, tp = pipeline
    wire, handles, _ = received
    if layout == "reordered":
        wire = dict(reversed(wire.items()))
        handles = handles[::-1]
    elif layout == "missing":
        del wire["hidden_states"]
        handles = handles[1:]
    else:
        wire["hidden_states"] = wire["hidden_states"].repeat(4, 1)
    with pytest.raises(RuntimeError, match="receive buffers"), transport(runner, 8, (wire, handles, [])):
        pytest.fail("Invalid layout entered forward")
    assert waits == list(wire)
    tp.all_gather.assert_not_called()


def test_local_projection_matches_full_fc_in_token_order(pipeline):
    *_, tp = pipeline
    generator = torch.Generator().manual_seed(42)
    parts = [torch.randint(-4, 5, (8, 2), generator=generator).bfloat16() for _ in range(5)]
    weight = torch.arange(20, dtype=torch.bfloat16).reshape(2, 10)
    expected = torch.nn.functional.linear(torch.cat(parts, -1), weight)

    def gather(tensor, dim):
        assert dim == 0
        # Only the other ranks are simulated. Keep this rank's actual projection.
        shards = list(expected.chunk(4))
        shards[tp.rank_in_group] = tensor
        return torch.cat(shards, dim=dim)

    tp.all_gather.side_effect = gather
    for rank in range(4):
        tp.rank_in_group = rank
        mixed = [t.chunk(4)[rank] for t in parts[:2]] + parts[2:]
        output = dspark_pp.project_local_rows(lambda x: torch.nn.functional.linear(x, weight), mixed, tp)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert tp.all_gather.call_count == 4


@pytest.mark.parametrize(("actual", "prefill", "reuse"), [(7, 7, False), (7, 7, True), (8, 7, True), (8, 8, True)])
def test_sender_checks_prefill_metadata_before_skipping_gathers(pipeline, monkeypatch, actual, prefill, reuse):
    from vllm_ascend.models.minimax_m3 import minimax_m3 as m3

    class Layer(torch.nn.Module):
        use_sequence_parallel = True

        def forward(self, positions, hidden, residual, input_is_sequence_parallel, prev_layer_aux=None):
            if prev_layer_aux is not None:
                prev_layer_aux.append(m3.sp_all_gather(hidden + residual))
            return hidden[:2] + 1, hidden[:2] * 2

    model = m3.MiniMaxM3Model.__new__(m3.MiniMaxM3Model)
    torch.nn.Module.__init__(model)
    model.start_layer, model.end_layer = 0, 31
    model.layers = torch.nn.ModuleList(Layer() for _ in range(31))
    model.aux_hidden_state_layers = (4, 18, 32, 46, 60)
    model._reuse_gathered_aux = reuse
    group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    meta = Mock(
        spec=m3.AscendMiniMaxM3SparseMetadata,
        num_prefills=1,
        num_actual_tokens=actual,
        num_prefill_tokens=prefill,
        prefill=object(),
    )
    ctx = SimpleNamespace(attn_metadata={"attention": meta}, is_padding=None)
    monkeypatch.setattr(m3, "PREFILL_ROWS", 8)
    monkeypatch.setattr(m3, "_is_eager_forward", lambda: True)
    monkeypatch.setattr(m3, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(m3, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(m3, "get_pp_group", lambda: group)
    gather = Mock(side_effect=lambda t: t.repeat(4, 1))
    monkeypatch.setattr(m3, "sp_all_gather", gather)
    _, runner, *_ = pipeline
    with dspark_pp.DSparkPPTransport(model)(runner, 8, None):
        out = model.forward(None, torch.arange(8), None, torch.zeros(8, 2, dtype=torch.bfloat16))
    assert tuple(out.tensors) == ("hidden_states", "residual", *runner.pp_handler.local_aux_keys)
    assert gather.call_count == (0 if prefill == 8 else 4)
    for tensor, value in zip(out.tensors.values(), (31, 60, 10, 52)):
        assert tensor.shape == (2 if prefill == 8 else 8, 2)
        assert torch.all(tensor == value)


def test_draft_projection_scopes_full_batch_to_one_proposal(pipeline, monkeypatch):
    from vllm_ascend.models.minimax_m3 import minimax_m3_dspark as adapter

    *_, tp = pipeline
    monkeypatch.setattr(adapter, "get_tp_group", lambda: tp)
    monkeypatch.setattr(adapter, "PREFILL_ROWS", 8)
    fc = SimpleNamespace(weight=torch.ones(2, 10, dtype=torch.bfloat16), input_size=10, output_size=2)
    model = SimpleNamespace(token_parallel_fc=True, fc=fc, _full_pp_prefill=False)
    draft = SimpleNamespace(model=model, combine_hidden_states=lambda x: x @ fc.weight.T)
    project = adapter.MiniMaxFlashDSparkForCausalLM.project_sharded_context
    batch = SimpleNamespace(num_tokens=8, num_tokens_after_padding=8)
    parts = [torch.ones(rows, 2, dtype=torch.bfloat16) for rows in (2, 2, 8, 8, 8)]
    last = torch.zeros_like(parts[-1])
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator, DSparkSpeculator

    draft.project_sharded_context = project.__get__(draft)
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model, spec.model_state, spec.pcp_manager = draft, SimpleNamespace(force_draft=False), None

    def propose(self, input_batch, metadata, mappings, hidden, aux, *args, **kwargs):
        assert aux is None and model._full_pp_prefill
        assert hidden.shape == last.shape and torch.all(hidden == 10)
        raise RuntimeError("draft failed")

    monkeypatch.setattr(DSparkSpeculator, "propose", propose)
    with pytest.raises(RuntimeError, match="draft failed"):
        spec.propose(batch, {}, {}, last, parts, *[torch.zeros(1)] * 6)
    assert not model._full_pp_prefill
    model.token_parallel_fc = False
    with project(draft, batch, last, parts) as (hidden, aux):
        assert hidden is last and all(t.shape == last.shape for t in aux)
        assert not model._full_pp_prefill
