# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline-parallel contract of the GLM-5.3-Flash text model.

An mHC decoder layer defers its ``hc_post`` state (``post`` / ``comb``) to the
next layer. Across a PP boundary that state must travel with the intermediate
tensors: dropping it would make multi-stage execution differ from the
single-stage math. These tests pin the payload key set (which must match
``make_empty_intermediate_tensors``) and the hand-off between two stages.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm import envs
from vllm.config.compilation import CompilationMode
from vllm.distributed import parallel_state
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.model_loader import utils as model_loader_utils
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import model as glm5next_model
from vllm_ascend.models.glm5next.model import Glm5NextModel
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator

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
    """Emulates an mHC decoder layer.

    Records the deferred state it received and hands a fresh one to the next
    layer, mirroring ``Glm5NextDecoderLayer``'s 4-tuple contract.
    """

    def __init__(self) -> None:
        super().__init__()
        self.incoming: tuple[torch.Tensor | None, torch.Tensor | None] | None = None

    def forward(self, positions, hidden_states, residual, post, comb):
        del positions
        self.incoming = (post, comb)
        return (
            hidden_states + 1,
            residual,
            torch.full((hidden_states.shape[0], N_STREAMS, 1), 2.0),
            torch.full((hidden_states.shape[0], N_STREAMS, N_STREAMS), 3.0),
        )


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
def test_make_empty_intermediate_tensors_matches_pp_payload(mhc):
    model = _stub_model(mhc=mhc)

    tensors = model.make_empty_intermediate_tensors(batch_size=5, dtype=torch.bfloat16, device=torch.device("cpu"))

    assert tensors["hidden_states"].shape == (5, HIDDEN_SIZE)
    assert tensors["hidden_states"].dtype == torch.bfloat16
    if mhc:
        # The per-token stream stays 2D; the hyper-connection streams live in
        # ``residual`` and the deferred state is FP32 (hc_pre kernel output).
        assert tensors["residual"].shape == (5, N_STREAMS, HIDDEN_SIZE)
        assert tensors["post"].shape == (5, N_STREAMS, 1)
        assert tensors["comb"].shape == (5, N_STREAMS, N_STREAMS)
        assert tensors["post"].dtype == torch.float32
        assert tensors["comb"].dtype == torch.float32
    else:
        assert set(tensors.tensors) == {"hidden_states", "residual"}
        assert tensors["residual"].shape == (5, HIDDEN_SIZE)


@pytest.mark.parametrize("mhc", [True, False])
def test_non_last_rank_ships_state_the_next_rank_loads(monkeypatch, mhc):
    model = _stub_model(mhc=mhc)
    model._active_layers = [_DeferredStateLayer()]
    monkeypatch.setattr(glm5next_model, "get_pp_group", _pp_group(is_first_rank=True, is_last_rank=False))
    inputs_embeds = torch.zeros(3, HIDDEN_SIZE, dtype=torch.bfloat16)

    out = model(input_ids=None, positions=torch.arange(3), intermediate_tensors=None, inputs_embeds=inputs_embeds)

    # Next rank indexes these keys directly, so the shipped set must match the
    # placeholder factory key-for-key.
    expected_keys = {"hidden_states", "residual"} | ({"post", "comb"} if mhc else set())
    assert set(out.tensors) == expected_keys
    torch.testing.assert_close(out["hidden_states"], inputs_embeds + 1)
    if mhc:
        assert out["post"].dtype == torch.float32
        assert out["comb"].dtype == torch.float32


def test_non_first_rank_continues_deferred_mhc_state(monkeypatch):
    model = _stub_model(mhc=True)
    layer = _DeferredStateLayer()
    model._active_layers = [layer]
    model.norm = nn.Identity()
    monkeypatch.setattr(glm5next_model, "get_pp_group", _pp_group(is_first_rank=False, is_last_rank=True))
    hidden_states = torch.zeros(3, HIDDEN_SIZE, dtype=torch.bfloat16)
    residual = torch.zeros(3, N_STREAMS, HIDDEN_SIZE, dtype=torch.bfloat16)
    post = torch.ones(3, N_STREAMS, 1)
    comb = torch.ones(3, N_STREAMS, N_STREAMS)
    payload = IntermediateTensors({"hidden_states": hidden_states, "residual": residual, "post": post, "comb": comb})

    out = model(input_ids=None, positions=torch.arange(3), intermediate_tensors=payload)

    # The receiving first layer must run hc_post_pre on the previous rank's
    # state instead of falling back to a standalone pre.
    assert layer.incoming is not None
    assert layer.incoming[0] is post
    assert layer.incoming[1] is comb
    torch.testing.assert_close(out, hidden_states + 1)


def test_non_first_rank_without_mhc_reads_plain_payload(monkeypatch):
    model = _stub_model(mhc=False)
    layer = _DeferredStateLayer()
    model._active_layers = [layer]
    model.norm = nn.Identity()
    monkeypatch.setattr(glm5next_model, "get_pp_group", _pp_group(is_first_rank=False, is_last_rank=True))
    hidden_states = torch.zeros(3, HIDDEN_SIZE, dtype=torch.bfloat16)
    payload = IntermediateTensors(
        {"hidden_states": hidden_states, "residual": torch.zeros(3, HIDDEN_SIZE, dtype=torch.bfloat16)}
    )

    out = model(input_ids=None, positions=torch.arange(3), intermediate_tensors=payload)

    assert layer.incoming == (None, None)
    torch.testing.assert_close(out, hidden_states + 1)


@pytest.mark.parametrize("stage_sizes", [(3,), (1, 2), (1, 1, 1)])
def test_aux_hidden_states_follow_global_layer_order(monkeypatch, stage_sizes):
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    # A snapshot requested at a PP boundary includes the preceding layer's deferred mHC state.
    monkeypatch.setattr(
        Glm5NextModel,
        "_aux_hidden_state",
        lambda self, hidden, residual, post, comb: hidden if post is None else hidden + post[:, 0] + comb[:, 0, :1],
    )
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
        model._active_layers = [_DeferredStateLayer() for _ in range(size)]
        model.norm = nn.Identity()
        model._set_aux_hidden_state_layers((0, 1, 2, 3))
        target = SimpleNamespace(model=model)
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
    torch.testing.assert_close(hidden, inputs + 3)
    assert len(aux) == 4
    for snapshot, value in zip(aux, (0, 6, 7, 8)):
        torch.testing.assert_close(snapshot, inputs + value)


@pytest.mark.parametrize(
    "fallback",
    [
        None,
        "unregistered_target",
        "unregistered_draft",
        "pcp",
        "target_dcp",
        "batch_invariant",
        "quantized",
        "override",
        "input_width",
        "output_width",
    ],
)
def test_dflash_projects_sequence_shards_before_gather(monkeypatch, fallback):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", fallback == "batch_invariant")
    model = _stub_model(mhc=True)
    model.is_sequence_parallel = True
    model._active_layers = [_DeferredStateLayer()]
    model.norm = nn.Identity()
    model._set_aux_hidden_state_layers((0, 1))
    monkeypatch.setattr(model, "_aux_hidden_state", lambda hidden, *args: hidden)
    group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    monkeypatch.setattr(glm5next_model, "get_pp_group", lambda: group)
    monkeypatch.setattr(glm5next_model, "pad_sequence_parallel_tokens", lambda x: x)
    monkeypatch.setattr(glm5next_model, "sp_shard", lambda x: x[:2])
    gathered = []

    def gather(x):
        gathered.append(x.shape)
        return torch.cat((x, x))

    monkeypatch.setattr(glm5next_model, "sp_all_gather", gather)
    if fallback == "unregistered_target":
        monkeypatch.setattr(model, "bind_sp_aux_projection", None, raising=False)
    else:
        # Loading a different draft must also clear any previous projection.
        model.sp_aux_projection = lambda x: x
    draft_cls = DFlashQwen3ForCausalLM if fallback == "unregistered_draft" else DFlash2Qwen3ForCausalLM
    draft = draft_cls.__new__(draft_cls)
    nn.Module.__init__(draft)
    fc = ReplicatedLinear.__new__(ReplicatedLinear)
    nn.Module.__init__(fc)
    fc.input_size = 2 * HIDDEN_SIZE + int(fallback == "input_width")
    fc.output_size = HIDDEN_SIZE + int(fallback == "output_width")
    fc.params_dtype = torch.bfloat16
    fc.return_bias = False
    fc.bias = None
    fc.quant_method = object() if fallback == "quantized" else UnquantizedLinearMethod()
    fc.forward = lambda x: x[:, :HIDDEN_SIZE] + 2 * x[:, HIDDEN_SIZE:]
    draft.model = SimpleNamespace(fc=fc, use_aux_hidden_state=True)
    if fallback == "override":
        draft.combine_hidden_states = lambda x: x

    spec = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    spec.dtype = torch.bfloat16
    spec.hidden_size = HIDDEN_SIZE
    spec.pcp_manager = None
    spec.hidden_states = torch.zeros(4, HIDDEN_SIZE, dtype=spec.dtype)
    spec._aux_staging = torch.zeros(4, 2 * HIDDEN_SIZE, dtype=spec.dtype)
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2 if fallback == "pcp" else 1,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dflash"),
        quant_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft)
    # A replicated draft can have DCP=1 even when the target uses DCP.
    target_parallel = SimpleNamespace(**vars(spec.vllm_config.parallel_config))
    if fallback == "target_dcp":
        target_parallel.decode_context_parallel_size = 2
    lm = SimpleNamespace(model=model, vllm_config=SimpleNamespace(parallel_config=target_parallel))
    spec.model = spec.load_draft_model(SimpleNamespace(language_model=lm), set())

    # Two equal local shards, with one padded row at the end of the second.
    inputs = torch.tensor([0, 1, 0], dtype=spec.dtype)[:, None].expand(-1, HIDDEN_SIZE)
    hidden, aux = model(None, torch.arange(3), None, inputs_embeds=inputs)
    torch.testing.assert_close(hidden, inputs + 1)
    if fallback:
        assert model.sp_aux_projection is None
        assert gathered == [(2, HIDDEN_SIZE)] * 3
        torch.testing.assert_close(aux, [inputs, inputs + 1])
        assert spec._aux_staging is not None
        return
    assert gathered == [(2, HIDDEN_SIZE)] * 2
    torch.testing.assert_close(aux, [3 * inputs + 2])
    assert spec._aux_staging is None
    for graph_tokens in (0, 2, 4):
        spec.hidden_states.zero_()
        spec._store_hidden_states(3, hidden, aux, graph_tokens)
        torch.testing.assert_close(spec.hidden_states[:3], aux[0])
        assert not torch.count_nonzero(spec.hidden_states[3])

    # An adapter exposing just the hooks needs no model-specific attributes.
    target_adapter = SimpleNamespace(bind_sp_aux_projection=model.bind_sp_aux_projection)
    draft_adapter = SimpleNamespace(get_sp_aux_projection=draft.get_sp_aux_projection)
    model.sp_aux_projection = None
    assert spec._bind_sp_aux_projection(
        SimpleNamespace(model=target_adapter, vllm_config=lm.vllm_config), draft_adapter
    )
    assert model.sp_aux_projection == draft.combine_hidden_states


def test_dflash_sp_aux_projection_revalidates_and_syncs_staging_on_tap_reload(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    model = _stub_model(mhc=True)
    model.is_sequence_parallel = True
    model.end_layer = 2
    model._active_layers = [_DeferredStateLayer(), _DeferredStateLayer()]
    model.norm = nn.Identity()
    model._set_aux_hidden_state_layers((0, 1))
    monkeypatch.setattr(model, "_aux_hidden_state", lambda hidden, *args: hidden)
    group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    monkeypatch.setattr(glm5next_model, "get_pp_group", lambda: group)
    monkeypatch.setattr(glm5next_model, "pad_sequence_parallel_tokens", lambda x: x)
    monkeypatch.setattr(glm5next_model, "sp_shard", lambda x: x[:2])
    gathered = []

    def gather(x):
        gathered.append(x.shape)
        return torch.cat((x, x))

    monkeypatch.setattr(glm5next_model, "sp_all_gather", gather)

    draft = DFlash2Qwen3ForCausalLM.__new__(DFlash2Qwen3ForCausalLM)
    nn.Module.__init__(draft)
    fc = ReplicatedLinear.__new__(ReplicatedLinear)
    nn.Module.__init__(fc)
    fc.input_size = 2 * HIDDEN_SIZE
    fc.output_size = HIDDEN_SIZE
    fc.params_dtype = torch.bfloat16
    fc.return_bias = False
    fc.bias = None
    fc.quant_method = UnquantizedLinearMethod()
    fc.forward = lambda x: sum((idx + 1) * tile for idx, tile in enumerate(x.split(HIDDEN_SIZE, dim=-1)))
    draft.model = SimpleNamespace(fc=fc, use_aux_hidden_state=True)

    spec = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    spec.dtype = torch.bfloat16
    spec.hidden_size = HIDDEN_SIZE
    spec.pcp_manager = None
    spec.hidden_states = torch.zeros(4, HIDDEN_SIZE, dtype=spec.dtype)
    spec._aux_staging = torch.zeros(4, 2 * HIDDEN_SIZE, dtype=spec.dtype)
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dflash"),
        quant_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft)
    lm = SimpleNamespace(model=model, vllm_config=SimpleNamespace(parallel_config=spec.vllm_config.parallel_config))
    spec.model = spec.load_draft_model(SimpleNamespace(language_model=lm), set())
    assert model.sp_aux_projection == draft.combine_hidden_states
    assert spec._sp_aux_projected and spec._aux_staging is None

    inputs = torch.tensor([0, 1, 0], dtype=spec.dtype)[:, None].expand(-1, HIDDEN_SIZE)

    # Incompatible reloads (width mismatch, single tap, out-of-range, or unsorted direct mutation) fall back cleanly.
    for bad_taps, direct, expected_taps in (
        ((0, 1, 2), False, [inputs, inputs + 1, inputs + 2]),
        ((1,), False, [inputs + 1]),
        ((0, 5), False, [inputs]),
        ((2, 0), True, [inputs, inputs + 2]),
    ):
        gathered.clear()
        if direct:
            model.aux_hidden_state_layers = bad_taps
        else:
            model._set_aux_hidden_state_layers(bad_taps)
        hidden, aux = model(None, torch.arange(3), None, inputs_embeds=inputs)
        torch.testing.assert_close(hidden, inputs + 2)
        assert model.sp_aux_projection is None
        assert not spec._sp_aux_projected
        assert spec._aux_staging is not None and spec._aux_staging.shape == (4, len(bad_taps) * HIDDEN_SIZE)
        assert gathered == [(2, HIDDEN_SIZE)] * (1 + len(expected_taps))
        for actual_tap, expected_tap in zip(aux, expected_taps, strict=True):
            torch.testing.assert_close(actual_tap, expected_tap)

    # On the 2-tap fallback, FULL-graph prefix staging into _aux_staging and eager tail combination both work.
    spec.hidden_states.zero_()
    spec._store_hidden_states(3, hidden, aux, num_graph_tokens=2)
    assert spec._aux_staging is not None
    spec.hidden_states[:2].copy_(draft.combine_hidden_states(spec._aux_staging[:2]))
    torch.testing.assert_close(spec.hidden_states[:3], inputs + 2 * (inputs + 2))

    # Reloading compatible taps (and widened 3-tap draft FC) restores pre-gather projection and disables _aux_staging.
    for taps, width, expected in (
        ((1, 2), 2 * HIDDEN_SIZE, (inputs + 1) + 2 * (inputs + 2)),
        ((0, 1, 2), 3 * HIDDEN_SIZE, inputs + 2 * (inputs + 1) + 3 * (inputs + 2)),
    ):
        gathered.clear()
        fc.input_size = width
        model._set_aux_hidden_state_layers(taps)
        hidden, aux = model(None, torch.arange(3), None, inputs_embeds=inputs)
        assert model.sp_aux_projection == draft.combine_hidden_states
        assert spec._sp_aux_projected and spec._aux_staging is None
        assert gathered == [(2, HIDDEN_SIZE)] * 2
        torch.testing.assert_close(aux, [expected])
        spec.hidden_states.zero_()
        spec._store_hidden_states(3, hidden, aux, num_graph_tokens=2)
        torch.testing.assert_close(spec.hidden_states[:3], expected)
