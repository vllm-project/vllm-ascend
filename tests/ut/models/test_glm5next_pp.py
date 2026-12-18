# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash pipeline payloads and auxiliary hidden states."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.model_executor.model_loader import utils as model_loader_utils
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import model as glm5next_model
from vllm_ascend.models.glm5next.model import Glm5NextModel
from vllm_ascend.utils import vllm_version_is

HIDDEN_SIZE = 8
N_STREAMS = 4


def _stub_model(*, mhc: bool) -> Glm5NextModel:
    # The PP plumbing only reads ``config`` plus the active layer slice, so a
    # stub avoids building the NPU-bound attention / MoE stack.
    model = Glm5NextModel.__new__(Glm5NextModel)
    nn.Module.__init__(model)
    model.do_not_compile = True
    model.config = SimpleNamespace(
        hidden_size=HIDDEN_SIZE,
        mhc=mhc,
        hc_mult=N_STREAMS,
        num_hidden_layers=3,
    )
    model.is_sequence_parallel = False
    model.start_layer = 0
    model.end_layer = 1
    model.aux_hidden_state_layers = ()
    return model


def _pp_group(*, is_first_rank: bool, is_last_rank: bool):
    return lambda: SimpleNamespace(is_first_rank=is_first_rank, is_last_rank=is_last_rank, world_size=2)


def test_pp_skips_nonlocal_fp8_indexer_weights():
    model = _stub_model(mhc=False)
    model.config.n_routed_experts = None
    model.layers = nn.ModuleList([nn.Identity(), PPMissingLayer()])
    prefix = "layers.1.self_attn.indexer.wk."
    weights = [
        (prefix + "weight", torch.zeros(128, 128, dtype=torch.float8_e4m3fn)),
        (prefix + "weight_scale_inv", torch.ones(1, 1)),
    ]

    assert model.load_weights(weights) == set()


class _DeferredStateLayer(nn.Module):
    def __init__(self, index: int, *, mhc: bool = True):
        super().__init__()
        self.index = index
        self.mhc = mhc

    def hc_post(self, x, residual, post, comb):
        return residual + post * x.unsqueeze(1) + comb.sum(dim=-1, keepdim=True)

    def forward(self, positions, hidden_states, residual, post, comb):
        if not self.mhc:
            return hidden_states + 1, hidden_states, None, None
        if post is not None:
            hidden_states = self.hc_post(hidden_states, residual, post, comb)
        if self.index == 0:
            hidden_states = glm5next_model.hc_expand(hidden_states, N_STREAMS)
        assert hidden_states.ndim == 3
        x = hidden_states[:, 0] + 1
        post = torch.arange(1, N_STREAMS + 1, dtype=x.dtype).expand(len(x), -1).unsqueeze(-1)
        comb = torch.eye(N_STREAMS, dtype=x.dtype).expand(len(x), -1, -1)
        if self.index == 2:
            x = self.hc_post(x, hidden_states, post, comb)
            return glm5next_model.hc_contract(x, N_STREAMS), None, None, None
        return x, hidden_states, post, comb


@pytest.mark.parametrize(
    "pp_rank,draft_arch,has_embedding",
    [
        pytest.param(0, None, True, id="first-stage-loads"),
        pytest.param(1, "DFlash2DraftModel", False, id="middle-stage-skips-with-draft"),
        pytest.param(2, None, False, id="last-stage-skips-without-draft"),
        pytest.param(2, "DFlashDraftModel", True, id="last-stage-shares-with-dflash"),
        pytest.param(2, "DFlash2DraftModel", True, id="last-stage-shares-with-dflash2"),
    ],
)
def test_spec_decode_pp_embedding_is_loaded_by_target(monkeypatch, pp_rank, draft_arch, has_embedding):
    group = SimpleNamespace(is_first_rank=pp_rank == 0, is_last_rank=pp_rank == 2, world_size=3)
    monkeypatch.setattr(glm5next_model, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    if vllm_version_is("0.35.0"):
        monkeypatch.setattr(eagle_utils, "in_single_pp_stage", lambda: group.world_size > 1)
    else:
        monkeypatch.setattr(model_loader_utils, "get_model_cls", lambda _: SimpleNamespace(has_own_embed_tokens=False))
    monkeypatch.setattr(glm5next_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(glm5next_model, "make_layers", lambda *args, **kwargs: (0, 0, nn.ModuleList()))
    monkeypatch.setattr(glm5next_model, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(
        glm5next_model, "VocabParallelEmbedding", lambda vocab, hidden, **kw: nn.Embedding(vocab, hidden)
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                vocab_size=4,
                hidden_size=HIDDEN_SIZE,
                index_topk=None,
                num_hidden_layers=3,
                num_attention_heads=1,
                rms_norm_eps=1e-5,
                n_routed_experts=None,
                num_nextn_predict_layers=0,
            )
        ),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        speculative_config=(
            SimpleNamespace(
                method="dflash",
                uses_target_hidden_states=True,
                draft_model_config=SimpleNamespace(architectures=[draft_arch], may_use_target_embed=True),
            )
            if draft_arch is not None
            else None
        ),
    )
    target = Glm5NextModel(vllm_config=config)
    if not has_embedding:
        assert isinstance(target.embed_tokens, PPMissingLayer)
        return

    weight = torch.arange(4 * HIDDEN_SIZE, dtype=torch.float32).reshape(4, HIDDEN_SIZE)
    with torch.no_grad():
        assert target.load_weights([("embed_tokens.weight", weight)]) == {"embed_tokens.weight"}
    torch.testing.assert_close(target.embed_tokens.weight, weight)
    if group.is_last_rank:
        # The draft checkpoint has no embedding of its own. The upstream
        # sharing check must reuse the embedding loaded by the target.
        draft_inner = nn.Module()
        draft_inner.embed_tokens = nn.Embedding(4, HIDDEN_SIZE)
        eagle_utils.maybe_share_target_embed(SimpleNamespace(has_own_embed_tokens=False), draft_inner, target)
        assert draft_inner.embed_tokens is target.embed_tokens


@pytest.mark.parametrize("mhc", [True, False])
@pytest.mark.parametrize("tokens", [1, 5])
def test_pp_boundary_matches_receiver_buffer(monkeypatch, mhc, tokens):
    sender = _stub_model(mhc=mhc)
    sender._active_layers = [_DeferredStateLayer(0, mhc=mhc)]
    receiver = _stub_model(mhc=mhc)
    receiver.start_layer = 1
    inputs = torch.arange(tokens * HIDDEN_SIZE, dtype=torch.bfloat16).reshape(tokens, HIDDEN_SIZE)
    monkeypatch.setattr(glm5next_model, "get_pp_group", _pp_group(is_first_rank=True, is_last_rank=False))
    payload = sender(None, torch.arange(tokens), None, inputs_embeds=inputs)
    buffers = receiver.make_empty_intermediate_tensors(tokens, inputs.dtype, inputs.device)
    expected_keys = {"hidden_states"} if mhc else {"hidden_states", "residual"}
    assert payload.tensors.keys() == buffers.tensors.keys() == expected_keys
    for name in expected_keys:
        assert payload[name].shape == buffers[name].shape
        assert payload[name].dtype == buffers[name].dtype == inputs.dtype
    if mhc:
        expected = torch.stack([inputs + i * (inputs + 1) + 1 for i in range(1, N_STREAMS + 1)], dim=1)
        torch.testing.assert_close(payload["hidden_states"], expected)
    else:
        torch.testing.assert_close(payload["hidden_states"], inputs + 1)
        torch.testing.assert_close(payload["residual"], inputs)


def test_non_first_rank_without_mhc_reads_plain_payload(monkeypatch):
    model = _stub_model(mhc=False)
    layer = _DeferredStateLayer(1, mhc=False)
    model._active_layers = [layer]
    model.norm = nn.Identity()
    monkeypatch.setattr(glm5next_model, "get_pp_group", _pp_group(is_first_rank=False, is_last_rank=True))
    hidden_states = torch.zeros(3, HIDDEN_SIZE, dtype=torch.bfloat16)
    payload = IntermediateTensors(
        {"hidden_states": hidden_states, "residual": torch.zeros(3, HIDDEN_SIZE, dtype=torch.bfloat16)}
    )

    out = model(input_ids=None, positions=torch.arange(3), intermediate_tensors=payload)

    torch.testing.assert_close(out, hidden_states + 1)


@pytest.mark.parametrize("stage_sizes", [(3,), (1, 2), (1, 1, 1), (1, 0, 2), (0, 3), (3, 0)])
def test_aux_hidden_states_follow_global_layer_order(monkeypatch, stage_sizes):
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    positions = torch.arange(3)
    inputs = torch.zeros(3, HIDDEN_SIZE)
    payload = None
    start = 0
    for rank, size in enumerate(stage_sizes):
        group = SimpleNamespace(
            is_first_rank=rank == 0,
            is_last_rank=rank == len(stage_sizes) - 1,
            world_size=len(stage_sizes),
        )
        monkeypatch.setattr(parallel_state, "get_pp_group", lambda group=group: group)
        monkeypatch.setattr(glm5next_model, "get_pp_group", lambda group=group: group)
        model = _stub_model(mhc=True)
        model.start_layer = start
        model.end_layer = start + size
        model._active_layers = [_DeferredStateLayer(i) for i in range(start, start + size)]
        model.norm = nn.Identity()
        model._set_aux_hidden_state_layers((0, 1, 2, 3))
        target = SimpleNamespace(model=model)
        if payload is not None:
            buffers = model.make_empty_intermediate_tensors(len(inputs), inputs.dtype, inputs.device)
            assert payload["hidden_states"].shape == buffers["hidden_states"].shape
        output = model(None, positions, payload, inputs_embeds=inputs)
        handler = PPHandler.__new__(PPHandler)
        handler.configure_aux_hidden_state_relay(target)
        if not group.is_last_rank:
            payload = handler.relay_aux_hidden_states(payload, output)
        elif hasattr(handler, "add_upstream_aux_hidden_states"):
            # Newer vLLM assembles the full list in the runner, while v0.33.0
            # collects earlier stages' snapshots inside the model forward.
            output = handler.add_upstream_aux_hidden_states(payload, output)
        start += size

    hidden, aux = output
    assert len(aux) == 4
    torch.testing.assert_close(aux[0], inputs)
    streams = inputs.unsqueeze(1)
    weights = torch.arange(1, N_STREAMS + 1).view(1, N_STREAMS, 1)
    for snapshot in aux[1:]:
        streams = streams + weights * (streams[:, :1] + 1) + 1
        torch.testing.assert_close(snapshot, streams.mean(dim=1))
    torch.testing.assert_close(hidden, aux[-1])
