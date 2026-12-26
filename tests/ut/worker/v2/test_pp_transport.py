# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.parallel_state import GroupCoordinator, _split_tensor_dict
from vllm.sequence import IntermediateTensors

from vllm_ascend.worker.v2 import pp_transport
from vllm_ascend.worker.v2.pp_transport import resolve_spec_pp_support


@pytest.mark.parametrize(
    "indexer_type,use_index_cache,pattern,expected",
    [
        ("full", True, "FFSF", True),
        ("full", True, "FFFF", False),
        ("full", False, "FFSF", False),
        ("shared", False, "FFFF", True),
        ("shared", True, "FFFF", True),
        ("shared", True, "FFSF", True),
    ],
)
def test_topk_boundary_combines_indexshare_and_indexcache(indexer_type, use_index_cache, pattern, expected):
    config = SimpleNamespace(
        num_hidden_layers=4,
        indexer_types=["full", "shared", indexer_type, "shared"],
        use_index_cache=use_index_cache,
        index_topk_pattern=pattern,
    )
    assert pp_transport.pp_stage_requires_topk_indices(config, 2) is expected
    assert not pp_transport.pp_stage_requires_topk_indices(config, 0)
    assert not pp_transport.pp_stage_requires_topk_indices(config, config.num_hidden_layers)


@pytest.mark.parametrize(
    "method,architecture,needs_aux",
    [
        ("mtp", "Qwen3_5ForConditionalGeneration", False),
        ("eagle3", "MiniMaxM3SparseForCausalLM", True),
        ("eagle3", "MiniMaxM3SparseForConditionalGeneration", True),
        ("dspark", "DeepseekV4ForCausalLM", True),
        ("dspark", "GlmMoeDsaForCausalLM", True),
    ],
)
@pytest.mark.parametrize("pp_size", [1, 2])
def test_resolve_spec_pp_support(method, architecture, needs_aux, pp_size):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(architecture=architecture),
        speculative_config=SimpleNamespace(method=method),
    )
    support = resolve_spec_pp_support(config)
    if pp_size == 1:
        assert support is None
    else:
        assert support.needs_aux_hidden_states is needs_aux


@pytest.mark.parametrize("method", [None, "ngram", "eagle3"])
def test_unregistered_spec_pp_support(method):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=SimpleNamespace(architecture="OtherModel"),
        speculative_config=SimpleNamespace(method=method) if method else None,
    )
    assert resolve_spec_pp_support(config) is None


def test_aux_buffer_includes_stage_boundary():
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4), start_layer=2, aux_hidden_state_layers=(0, 2, 4))
    factory = pp_transport.make_empty_intermediate_tensors(
        model, lambda batch, dtype, device: IntermediateTensors({"hidden_states": torch.zeros(batch, 4)})
    )
    tensors = factory(3, torch.float32, torch.device("cpu"))
    aux = pp_transport.get_pp_transport_tensors(tensors, pp_transport.PPTransportDataType.AUX_HIDDEN_STATES)
    assert len(aux) == 2
    assert all(t.shape == (3, 4) for t in aux)


def _make_config(
    architecture: str,
    *,
    method: str = "dspark",
    pipeline_parallel_size: int = 2,
):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
        ),
        model_config=SimpleNamespace(architecture=architecture),
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "KimiLinearForCausalLM",
        "KimiK3ForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ],
)
def test_kimi_k3_dspark_pp_supports_all_target_aliases(architecture):
    support = resolve_spec_pp_support(_make_config(architecture))

    assert support is not None
    assert support.needs_aux_hidden_states


@pytest.mark.parametrize(
    "config",
    [
        _make_config("KimiLinearForCausalLM", pipeline_parallel_size=1),
        _make_config("KimiK31ForConditionalGeneration", pipeline_parallel_size=1),
        _make_config("UnsupportedForPP"),
        _make_config("KimiLinearForCausalLM", method="eagle"),
        _make_config("KimiK31ForConditionalGeneration", method="eagle"),
    ],
)
def test_kimi_k3_dspark_pp_support_stays_scoped(config):
    assert resolve_spec_pp_support(config) is None


@pytest.mark.parametrize("rows", [1, 16384])
def test_batched_pp_round_trip(monkeypatch, rows):
    dist = Mock()
    monkeypatch.setattr(pp_transport, "dist", dist)
    work = Mock()
    dist.batch_isend_irecv.return_value = [work]
    pp = Mock(ranks=[1, 3, 5], rank_in_group=1)
    pp._should_use_all_gather = GroupCoordinator._should_use_all_gather.__get__(pp)
    tp = Mock(world_size=2, rank_in_group=1)
    transport = pp_transport.BatchedPPTransport(pp)
    dist.barrier.assert_called_once_with(group=pp.device_group)
    data = {
        "hidden": torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta"),
        "aux": torch.arange(3),
        "empty": torch.empty(0, device="meta"),
        "step": 7,
        "residual": torch.empty(2, 8, device="meta")[:, ::2],
        "odd": torch.empty(3, device="meta"),
    }

    def check_batch(op, peer):
        dist.batch_isend_irecv.assert_called_once()
        ops = dist.P2POp.call_args_list
        assert [c.args[1].numel() for c in ops] == [rows * 2048, 4, 3]
        assert all(c.args[0] is op and c.args[2] == peer and c.kwargs["group"] is pp.device_group for c in ops)
        assert ops[0].args[1].storage_offset() == rows * 2048
        assert ops[1].args[1].is_contiguous()

    sends = transport.isend_tensor_dict(data, all_gather_group=tp)
    pp.isend_object.assert_called_once_with(_split_tensor_dict(data)[0], dst=2)
    dist.isend.assert_called_once_with(data["aux"], 5, group=pp.cpu_group)
    check_batch(dist.isend, 5)
    shard = weakref.ref(dist.P2POp.call_args_list[1].args[1])
    dist.reset_mock()
    assert shard() is not None
    for handle in sends:
        handle.wait()
    assert shard() is None
    pp.isend_object.return_value.wait.assert_called_once()
    dist.isend.return_value.wait.assert_called_once()
    work.wait.assert_called_once()

    pp.recv_object.return_value = pp.isend_object.call_args.args[0]
    received, handles, gather = transport.irecv_tensor_dict(all_gather_group=tp)
    pp.recv_object.assert_called_once_with(src=0)
    dist.irecv.assert_called_once_with(received["aux"], 1, group=pp.cpu_group)
    check_batch(dist.irecv, 1)
    tp.all_gather.assert_not_called()
    tp.all_gather.side_effect = [data["hidden"], data["residual"]]
    for handle in handles:
        handle.wait()
    for fn in gather:
        fn()
    assert tp.all_gather.call_count == 2
    assert received["step"] == 7
    assert all(received[k].shape == v.shape for k, v in data.items() if isinstance(v, torch.Tensor))


@pytest.mark.parametrize("size", [0, 1])
def test_pp_skips_batch_for_at_most_one_tensor(monkeypatch, size):
    dist = Mock()
    monkeypatch.setattr(pp_transport, "dist", dist)
    pp = Mock(ranks=[0, 1, 2], rank_in_group=1)
    transport = pp_transport.BatchedPPTransport(pp)
    data = {"x": torch.empty(size, device="meta"), "empty": torch.empty(0, device="meta")}
    transport.isend_tensor_dict(data, all_gather_group=None)
    pp.recv_object.return_value = pp.isend_object.call_args.args[0]
    received, _, gather = transport.irecv_tensor_dict(all_gather_group=None)
    assert received["x"].shape == (size,)
    assert not gather
    assert dist.isend.call_count == dist.irecv.call_count == size
    dist.batch_isend_irecv.assert_not_called()
