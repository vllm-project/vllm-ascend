# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.ops import head_parallel
from vllm_ascend.ops import vocab_parallel_embedding as vocab
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def _build_embedding(monkeypatch, group):
    text = SimpleNamespace(
        vocab_size=128, hidden_size=4, layer_types=[], linear_num_key_heads=2, linear_num_value_heads=2
    )
    config = SimpleNamespace(
        lora_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=2,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        model_config=SimpleNamespace(hf_text_config=text),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    monkeypatch.setattr(model, "get_ascend_device_type", lambda: None)
    monkeypatch.setattr(model, "use_fused_mtp_entry", lambda: True)
    monkeypatch.setattr(head_parallel, "get_head_parallel_size", lambda _: 2)
    monkeypatch.setattr(model.upstream_model, "is_hc_sequence_parallel_enabled", lambda _: False)
    monkeypatch.setattr(model.upstream_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    monkeypatch.setattr(vocab, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(vocab, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(vocab, "get_pcp_group", lambda: group)
    monkeypatch.setattr(vocab, "enable_pcp_embedding_lmhead_weight_sharding", lambda: True)
    monkeypatch.setattr(vocab, "embedding_tp_enable", lambda: False)
    monkeypatch.setattr(vocab, "get_potential_max_tokens", lambda: 8)
    monkeypatch.setattr(vocab, "is_forward_context_available", lambda: False)

    # Exercise the upstream constructor and Ascend prefix wrapper, stopping before decoder allocation.
    class EmbeddingBuilt(Exception):
        pass

    def build(*args, **kwargs):
        raise EmbeddingBuilt(vocab.AscendVocabParallelEmbedding(*args, **kwargs))

    monkeypatch.setattr(model, "VocabParallelEmbedding", build)
    with pytest.raises(EmbeddingBuilt) as result:
        model.AscendQwen4ExpModel(vllm_config=config)
    layer = result.value.args[0]
    assert layer.prefix == "embed_tokens"
    assert layer.parallel_mode is vocab.VocabParallelMode.PCP_X_TP
    return layer


def _wrapper(layer, multimodal):
    cls = model.AscendQwen4ExpForConditionalGeneration if multimodal else model.AscendQwen4ExpForCausalLM
    wrapper = cls.__new__(cls)
    nn.Module.__init__(wrapper)
    core = model.AscendQwen4ExpModel.__new__(model.AscendQwen4ExpModel)
    nn.Module.__init__(core)
    # PCP must still exchange tokens when the standard TP lookup is enabled.
    core._fuse_vocab_embedding = True
    core.embed_tokens = layer
    if multimodal:
        # The upstream language model has no Ascend padding hook.
        wrapper.language_model = SimpleNamespace(model=core)
    else:
        wrapper.model = core
    return wrapper


@pytest.mark.parametrize("rank", [0, 1])
def test_idle_rank_supplies_remote_token(monkeypatch, rank):
    # Rank 0 requests token 65, which only the idle rank 1 owns.
    weight = torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4)
    ids = torch.tensor([[65, 0], [0, 0]])
    events: list[str] = []

    def gather(rows, dim):
        events.append("gather")
        assert dim == 0
        torch.testing.assert_close(rows, ids[rank])
        return ids.flatten()

    def scatter(rows, dim):
        events.append("scatter")
        assert dim == 0
        owned = (ids.flatten() // 64 == rank).unsqueeze(-1)
        torch.testing.assert_close(rows, weight[ids.flatten()] * owned)
        return weight[ids[rank]]

    group = SimpleNamespace(world_size=2, rank_in_group=rank, all_gather=gather, reduce_scatter=scatter)
    layer = _build_embedding(monkeypatch, group)
    layer.weight_loader(layer.weight, weight)
    state = AscendModelState.__new__(AscendModelState)
    state.model = _wrapper(layer, multimodal=False)
    state.supports_mm_inputs = False
    state.prompt_embeds_state = None
    state.inputs_embeds = torch.ones(2, 4)
    batch = SimpleNamespace(input_ids=ids[rank], num_tokens=1 - rank, num_tokens_after_padding=2)
    output = state.prepare_inputs_embeds({}, batch, req_states=None)
    assert events == ["gather", "scatter"]
    if rank == 0:
        torch.testing.assert_close(output[0], weight[65])
    else:
        torch.testing.assert_close(output, torch.zeros(2, 4))


def test_multimodal_updates_span(monkeypatch):
    layer = _build_embedding(monkeypatch, SimpleNamespace(world_size=2, rank_in_group=0))
    wrapper = _wrapper(layer, multimodal=True)
    for span in (4, 2):
        wrapper.set_embedding_num_tokens_padded(span)
        assert layer._embedding_num_tokens_padded == span


@pytest.mark.parametrize("multimodal", [False, True])
def test_skip_missing_embedding(multimodal):
    _wrapper(PPMissingLayer(), multimodal).set_embedding_num_tokens_padded(2)
