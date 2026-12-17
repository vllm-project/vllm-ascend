# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_ascend.worker.v2 import pp_transport
from vllm_ascend.worker.v2.pp_overlap import PPOverlap
from vllm_ascend.worker.v2.pp_transport import resolve_spec_pp_support


@pytest.mark.parametrize("tp_size", [None, 1, 2])
def test_pp_overlap_relay(monkeypatch, tp_size):
    from vllm_ascend.worker.worker import AsyncIntermediateTensors

    main = MagicMock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch.npu, "Stream", MagicMock)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())
    pp = MagicMock()
    wires = []
    pp.isend_tensor_dict.side_effect = lambda tensors, **kwargs: wires.append(tensors) or []
    hidden = torch.arange(24).view(4, 2, 3)
    aux = torch.arange(5)
    payload = {"hidden_states": hidden, "aux": aux, "empty": hidden[:0]}
    for rank in range(tp_size or 1):
        tp = SimpleNamespace(world_size=tp_size, rank_in_group=rank) if tp_size else None
        sender = PPOverlap()
        sender.send(pp, payload, tp)
        sender._send_stream.wait_stream.assert_called_once_with(main)
        assert wires[-1]["hidden_states"].numel() == 24 // (tp_size or 1)
    # A graph replay or a new receive overwrites the same model buffers.
    hidden.zero_()
    aux.zero_()
    events = []

    def gather(shard, dim):
        events.append("gather")
        assert shard is wires[0]["hidden_states"]
        return torch.cat([wire["hidden_states"] for wire in wires], dim=dim)

    handle = SimpleNamespace(wait=lambda: events.append("wait"))
    pp.irecv_tensor_dict.return_value = (dict(wires[0]), [handle], [])
    receiver = PPOverlap()
    tensors, handles, postprocess = receiver.recv(pp, SimpleNamespace(all_gather=gather) if tp_size else None)
    received = AsyncIntermediateTensors(tensors, comm_handles=handles, comm_postprocess=postprocess)
    assert events == []
    assert torch.equal(received["hidden_states"], torch.arange(24).view(4, 2, 3))
    assert torch.equal(received["aux"], torch.arange(5))
    assert received["empty"].shape == (0, 2, 3)
    assert set(received.tensors) == set(payload)
    assert events == (["wait", "gather"] if tp_size == 2 else ["wait"])
    pp.irecv_tensor_dict.return_value = ({"hidden_states": hidden}, [], [])
    with pytest.raises(RuntimeError, match="all pipeline stages"):
        receiver.recv(pp, None)


def test_pp_overlap_reuses_slot_for_smaller_batch():
    overlap = PPOverlap()
    first = overlap._stage({"x": torch.ones(9)}, None)["x"]
    second = overlap._stage({"x": torch.arange(3, dtype=torch.float32)}, None)["x"]
    assert first.data_ptr() == second.data_ptr()
    assert torch.equal(second, torch.arange(3))
    assert overlap._stage({"x": torch.arange(12)}, None)["x"].dtype == torch.int64
    with pytest.raises(ValueError, match="Reserved PP metadata key"):
        overlap._stage({"_ascend_pp_gather_shapes": torch.ones(1)}, None)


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
