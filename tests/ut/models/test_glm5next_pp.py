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
from typing import Any

import pytest
import torch
from torch import nn
from vllm import envs
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.forward_context import BatchDescriptor
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.model_loader import utils as model_loader_utils
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.compilation import acl_graph
from vllm_ascend.distributed.expert_transfer import expert_offload_utils
from vllm_ascend.models import qwen3_dflash2
from vllm_ascend.models.glm5next import model as glm5next_model
from vllm_ascend.models.glm5next.model import Glm5NextModel
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model
from vllm_ascend.worker.v2 import aclgraph_utils
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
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


def _setup_sp_aux_target_and_spec(
    monkeypatch,
    *,
    num_layers: int = 1,
    pcp_size: int = 1,
    batch_invariant: bool = False,
):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    model = _stub_model(mhc=True)
    model.is_sequence_parallel = True
    model.end_layer = num_layers
    model._active_layers = [_DeferredStateLayer() for _ in range(num_layers)]
    model.norm = nn.Identity()
    model._set_aux_hidden_state_layers((0, 1))
    monkeypatch.setattr(model, "_aux_hidden_state", lambda hidden, *args: hidden)
    group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    monkeypatch.setattr(glm5next_model, "get_pp_group", lambda: group)
    monkeypatch.setattr(glm5next_model, "pad_sequence_parallel_tokens", lambda x: x)
    monkeypatch.setattr(glm5next_model, "sp_shard", lambda x: x[:2])
    gathered: list[torch.Size] = []

    def gather(x: torch.Tensor) -> torch.Tensor:
        gathered.append(x.shape)
        return torch.cat((x, x))

    monkeypatch.setattr(glm5next_model, "sp_all_gather", gather)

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
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dflash"),
        quant_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    return model, spec, gathered


def _make_fc_draft(
    draft_cls,
    weight: torch.Tensor | None = None,
    *,
    input_size: int = 2 * HIDDEN_SIZE,
    output_size: int = HIDDEN_SIZE,
    forward_fn: Any = None,
):
    draft = draft_cls.__new__(draft_cls)
    nn.Module.__init__(draft)
    fc = ReplicatedLinear.__new__(ReplicatedLinear)
    nn.Module.__init__(fc)
    fc.input_size = weight.shape[1] if weight is not None else input_size
    fc.output_size = weight.shape[0] if weight is not None else output_size
    fc.params_dtype = weight.dtype if weight is not None else torch.bfloat16
    fc.return_bias = False
    fc.bias = None
    fc.quant_method = UnquantizedLinearMethod()
    if weight is not None:
        fc.weight = nn.Parameter(weight, requires_grad=False)
        fc.forward = lambda x: torch.nn.functional.linear(x, fc.weight)
    else:
        fc.forward = forward_fn
    draft.model = SimpleNamespace(fc=fc, use_aux_hidden_state=True, _build_fused_kv_buffers=lambda: None)
    return draft, fc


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
    model, spec, gathered = _setup_sp_aux_target_and_spec(
        monkeypatch,
        pcp_size=2 if fallback == "pcp" else 1,
        batch_invariant=fallback == "batch_invariant",
    )
    if fallback == "unregistered_target":
        monkeypatch.setattr(model, "bind_sp_aux_projection", None, raising=False)
    else:
        # Loading a different draft must also clear any previous projection.
        model.sp_aux_projection = lambda x: x
    draft_cls = DFlashQwen3ForCausalLM if fallback == "unregistered_draft" else DFlash2Qwen3ForCausalLM
    draft, fc = _make_fc_draft(
        draft_cls,
        input_size=2 * HIDDEN_SIZE + int(fallback == "input_width"),
        output_size=HIDDEN_SIZE + int(fallback == "output_width"),
        forward_fn=lambda x: x[:, :HIDDEN_SIZE] + 2 * x[:, HIDDEN_SIZE:],
    )
    if fallback == "quantized":
        fc.quant_method = object()
    if fallback == "override":
        draft.combine_hidden_states = lambda x: x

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
    model, spec, gathered = _setup_sp_aux_target_and_spec(monkeypatch, num_layers=2)
    draft, fc = _make_fc_draft(
        DFlash2Qwen3ForCausalLM,
        forward_fn=lambda x: sum((idx + 1) * tile for idx, tile in enumerate(x.split(HIDDEN_SIZE, dim=-1))),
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


def _setup_sp_aux_lifecycle_harness(monkeypatch):
    model, spec, gathered = _setup_sp_aux_target_and_spec(monkeypatch)

    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=3, num_reqs=3, num_active_loras=0)

    def init_base_cg(cg, *args, **kwargs):
        cg.graphs = {}
        cg._graphs_captured = False
        cg._capture_descs = {CUDAGraphMode.FULL: [desc]}
        cg._candidates = {(desc.num_tokens, 0): [desc]}
        cg._decode_descs = {}
        cg._lora_dispatch_map = {}
        cg._max_lora_case = 0
        cg.breakable_cg_runner = None
        cg.hidden_states = None
        cg.aux_hidden_states = []
        cg.intermediate_tensors = None
        cg.graph_outputs = {}

    monkeypatch.setattr(ModelCudaGraphManager, "__init__", init_base_cg)
    monkeypatch.setattr(expert_offload_utils, "prepare_graph_capture", lambda *args: None)
    lm = SimpleNamespace(model=model, vllm_config=SimpleNamespace(parallel_config=spec.vllm_config.parallel_config))
    runner = SimpleNamespace(model=SimpleNamespace(language_model=lm), speculator=spec, update_stream=None)
    target_cg = ModelAclGraphManager(
        spec.vllm_config,
        torch.device("cpu"),
        CUDAGraphMode.FULL,
        {1: 3},
        runner,
    )
    assert spec.target_cudagraph_manager is target_cg
    assert not any(isinstance(v, CudaGraphManager) for v in vars(spec).values())

    draft_cg = CudaGraphManager.__new__(CudaGraphManager)
    draft_cg.graphs = {}
    draft_cg._graphs_captured = False
    draft_cg._capture_descs = {CUDAGraphMode.FULL: [desc]}
    draft_cg.breakable_cg_runner = None
    spec.query_cudagraph_manager = draft_cg

    return model, spec, lm, target_cg, draft_cg, desc, gathered


def _capture_simulated_target_graph(model, draft, target_cg, draft_cg, desc, inputs):
    """Simulate FULL graph capture by binding capture-time projection and FC storage."""
    fc = draft.model.fc if draft is not None else None
    captured_projection = model.sp_aux_projection
    captured_weight = (
        torch.tensor([], dtype=fc.weight.dtype).set_(
            fc.weight.untyped_storage(),
            fc.weight.storage_offset(),
            fc.weight.shape,
            fc.weight.stride(),
        )
        if fc is not None and captured_projection is not None
        else None
    )

    def replay():
        assert desc in target_cg.graphs and target_cg._graphs_captured
        original_projection = model.sp_aux_projection
        if captured_projection is None or captured_weight is None:
            model.sp_aux_projection = None
        else:
            model.sp_aux_projection = lambda x: torch.nn.functional.linear(x.to(captured_weight.dtype), captured_weight)
        try:
            hidden, aux = model(None, torch.arange(inputs.shape[0]), None, inputs_embeds=inputs)
        finally:
            model.sp_aux_projection = original_projection
        if not target_cg.aux_hidden_states:
            target_cg.aux_hidden_states = [torch.empty_like(t) for t in aux]
        target_cg.hidden_states = hidden.clone()
        for idx, tensor in enumerate(aux):
            target_cg.aux_hidden_states[idx].copy_(tensor)
        target_cg.graph_outputs[desc] = (target_cg.hidden_states, list(target_cg.aux_hidden_states))
        return hidden, [t.clone() for t in target_cg.aux_hidden_states]

    target_cg.graphs[desc] = SimpleNamespace(replay=replay)
    target_cg._graphs_captured = True
    draft_cg.graphs[desc] = object()
    draft_cg._graphs_captured = True
    return replay()


def test_dflash_reload_without_projection_clears_hook_and_invalidates_graphs(monkeypatch):
    model, spec, lm, target_cg, draft_cg, desc, gathered = _setup_sp_aux_lifecycle_harness(monkeypatch)
    wrapper = acl_graph.ACLGraphWrapper.__new__(acl_graph.ACLGraphWrapper)
    wrapper.concrete_aclgraph_entries = {BatchDescriptor(num_tokens=3): acl_graph.ACLGraphEntry(BatchDescriptor(3))}
    wrapper.first_run_finished = True
    acl_graph._acl_graph_wrappers.add(wrapper)
    try:
        init_weight = torch.cat((torch.eye(HIDDEN_SIZE), 2 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
        draft_with_hook, _ = _make_fc_draft(DFlash2Qwen3ForCausalLM, init_weight)
        monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft_with_hook)
        spec.model = spec.load_draft_model(SimpleNamespace(language_model=lm), set())
        assert model.sp_aux_projection == draft_with_hook.combine_hidden_states
        assert spec._sp_aux_projected and spec._aux_staging is None

        inputs = torch.tensor([0, 1, 0], dtype=spec.dtype)[:, None].expand(-1, HIDDEN_SIZE)
        gathered.clear()
        _, aux = _capture_simulated_target_graph(model, draft_with_hook, target_cg, draft_cg, desc, inputs)
        assert gathered == [(2, HIDDEN_SIZE)] * 2
        assert len(target_cg.aux_hidden_states) == 1
        torch.testing.assert_close(aux, [3 * inputs + 2])

        # Reloading a draft without get_sp_aux_projection clears the target hook and releases stale graphs.
        draft_without_hook, _ = _make_fc_draft(DFlashQwen3ForCausalLM, init_weight)
        monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft_without_hook)
        spec.model = spec.load_draft_model(SimpleNamespace(language_model=lm), set())
        assert model.sp_aux_projection is None
        assert not spec._sp_aux_projected
        assert spec._aux_staging is not None and spec._aux_staging.shape == (4, 2 * HIDDEN_SIZE)
        assert draft_with_hook._sp_aux_refresh_callback is None
        assert not target_cg.graphs and not target_cg._graphs_captured and target_cg.needs_capture()
        assert target_cg.aux_hidden_states == [] and not target_cg.graph_outputs
        assert not draft_cg.graphs and not draft_cg._graphs_captured
        assert not wrapper.concrete_aclgraph_entries and not wrapper.first_run_finished

        # Recapturing the target graph cleanly resizes aux_hidden_states to the 2 unprojected taps.
        gathered.clear()
        hidden, recaptured_aux = _capture_simulated_target_graph(
            model, draft_without_hook, target_cg, draft_cg, desc, inputs
        )
        assert gathered == [(2, HIDDEN_SIZE)] * 3
        assert len(target_cg.aux_hidden_states) == 2
        torch.testing.assert_close(hidden, inputs + 1)
        torch.testing.assert_close(recaptured_aux, [inputs, inputs + 1])
    finally:
        acl_graph._acl_graph_wrappers.discard(wrapper)


def test_dflash_fc_weight_update_refreshes_or_invalidates_target_graph(monkeypatch):
    # DFlash2Qwen3Model keeps fc in ND storage so in-place reloads preserve data_ptr.
    def init_parent(self, **kwargs):
        nn.Module.__init__(self)
        self.use_aux_hidden_state = True
        self.fc = SimpleNamespace(skip_weight_nz_conversion=False)
        self.config = SimpleNamespace(
            hidden_size=HIDDEN_SIZE,
            vocab_size=32,
            dflash_config={"selector_rank": 4, "selector_top_k": 2},
        )

    monkeypatch.setattr(DFlashQwen3Model, "__init__", init_parent)
    monkeypatch.setattr(qwen3_dflash2, "CandidateSelector", lambda **kwargs: nn.Identity())
    stub_vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    dflash2_model = DFlash2Qwen3Model(vllm_config=stub_vllm_config)
    assert dflash2_model.fc.skip_weight_nz_conversion is True

    model, spec, lm, target_cg, draft_cg, desc, _ = _setup_sp_aux_lifecycle_harness(monkeypatch)
    init_weight = torch.cat((torch.eye(HIDDEN_SIZE), 2 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
    draft, fc = _make_fc_draft(DFlash2Qwen3ForCausalLM, init_weight)
    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft)
    spec.model = spec.load_draft_model(SimpleNamespace(language_model=lm), set())

    inputs = torch.tensor([0, 1, 0], dtype=spec.dtype)[:, None].expand(-1, HIDDEN_SIZE)
    _, aux = _capture_simulated_target_graph(model, draft, target_cg, draft_cg, desc, inputs)
    torch.testing.assert_close(aux, [3 * inputs + 2])
    initial_ptr = fc.weight.data_ptr()

    # In-place weight reload preserves data_ptr; the captured target graph observes new weights without churn.
    inplace_weight = torch.cat((4 * torch.eye(HIDDEN_SIZE), 5 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
    fc.weight.data.copy_(inplace_weight)
    draft.process_weights_after_loading()
    assert fc.weight.data_ptr() == initial_ptr
    assert desc in target_cg.graphs and target_cg._graphs_captured
    _, replay_aux = target_cg.graphs[desc].replay()
    torch.testing.assert_close(replay_aux, [9 * inputs + 5])

    # A weight update that reallocates fc.weight storage invalidates target and draft graphs until recapture.
    replaced_weight = torch.cat((7 * torch.eye(HIDDEN_SIZE), 3 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
    fc.weight = nn.Parameter(replaced_weight, requires_grad=False)
    assert fc.weight.data_ptr() != initial_ptr
    draft.process_weights_after_loading()
    assert not target_cg.graphs and not target_cg._graphs_captured and target_cg.needs_capture()
    assert not draft_cg.graphs and not draft_cg._graphs_captured
    _, recaptured_aux = _capture_simulated_target_graph(model, draft, target_cg, draft_cg, desc, inputs)
    torch.testing.assert_close(recaptured_aux, [10 * inputs + 3])

    # If a weight transform converts fc.weight to an internal NPU format, refresh disables the hook and graphs.
    monkeypatch.setattr(qwen3_dflash2, "is_internal_npu_format", lambda tensor: True)
    draft.refresh_derived_weights()
    assert model.sp_aux_projection is None
    assert not spec._sp_aux_projected and spec._aux_staging is not None
    assert not target_cg.graphs and not draft_cg.graphs


def test_dflash_draft_swap_and_target_capture_order(monkeypatch):
    model, spec, lm, target_cg, draft_cg, desc, _ = _setup_sp_aux_lifecycle_harness(monkeypatch)
    target_wrapper = target_cg.model_runner.model
    inputs = torch.tensor([0, 1, 0], dtype=spec.dtype)[:, None].expand(-1, HIDDEN_SIZE)

    # 1. Any target graph captured before draft binding is invalidated once binding runs.
    _capture_simulated_target_graph(model, None, target_cg, draft_cg, desc, inputs)
    assert target_cg.dispatch(3, 3, None, 0).cg_mode == CUDAGraphMode.FULL
    w1 = torch.cat((torch.eye(HIDDEN_SIZE), 2 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
    draft1, _ = _make_fc_draft(DFlash2Qwen3ForCausalLM, w1)
    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft1)
    spec.model = spec.load_draft_model(target_wrapper, set())
    assert model.sp_aux_projection == draft1.combine_hidden_states
    assert not target_cg.graphs and target_cg.dispatch(3, 3, None, 0).cg_mode == CUDAGraphMode.NONE

    # 2. Target capture binds an attached draft before recording graphs.
    model.bind_sp_aux_projection(None)
    assert model.sp_aux_projection is None
    captured_projections: list[Any] = []
    monkeypatch.setattr(
        ModelCudaGraphManager,
        "capture",
        lambda self, *args, **kwargs: captured_projections.append(model.sp_aux_projection),
    )
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", lambda: torch.no_grad())
    target_cg.capture(
        target_wrapper,
        SimpleNamespace(device_metadata=None),
        None,
        None,
        None,
        [],
        None,
    )
    assert captured_projections == [draft1.combine_hidden_states]

    # 3. Swapping the draft without recapturing target graphs drops stale graphs on dispatch and calls the new draft.
    _capture_simulated_target_graph(model, draft1, target_cg, draft_cg, desc, inputs)
    assert target_cg.dispatch(3, 3, None, 0).cg_mode == CUDAGraphMode.FULL
    w2 = torch.cat((5 * torch.eye(HIDDEN_SIZE), 6 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
    draft2, _ = _make_fc_draft(DFlash2Qwen3ForCausalLM, w2)
    spec.model = draft2
    assert target_cg.dispatch(3, 3, None, 0).cg_mode == CUDAGraphMode.NONE
    assert model.sp_aux_projection == draft2.combine_hidden_states
    assert draft1._sp_aux_refresh_callback is None
    _, eager_aux = model(None, torch.arange(3), None, inputs_embeds=inputs)
    torch.testing.assert_close(eager_aux, [11 * inputs + 6])

    # 4. A failed reload still clears the prior draft binding and releases captured target graphs before loading.
    _capture_simulated_target_graph(model, draft2, target_cg, draft_cg, desc, inputs)

    def fail_load(*args):
        raise RuntimeError("reload boom")

    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", fail_load)
    with pytest.raises(RuntimeError, match="reload boom"):
        spec.load_draft_model(target_wrapper, set())
    assert model.sp_aux_projection is None
    assert not spec._sp_aux_projected and spec._aux_staging is not None
    assert not target_cg.graphs and target_cg.dispatch(3, 3, None, 0).cg_mode == CUDAGraphMode.NONE

    # 5. Direct load_weights, speculator swap, or shutdown refreshes/clears the binding and invalidates target graphs.
    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", lambda *args: draft2)
    spec.model = spec.load_draft_model(target_wrapper, set())
    _capture_simulated_target_graph(model, draft2, target_cg, draft_cg, desc, inputs)
    monkeypatch.setattr(DFlashQwen3ForCausalLM, "load_weights", lambda self, weights: {"model.fc.weight"})
    w3 = torch.cat((2 * torch.eye(HIDDEN_SIZE), 4 * torch.eye(HIDDEN_SIZE)), dim=1).to(torch.bfloat16)
    draft2.model.fc.weight = nn.Parameter(w3, requires_grad=False)
    assert draft2.load_weights([]) == {"model.fc.weight"}
    assert not target_cg.graphs

    _capture_simulated_target_graph(model, draft2, target_cg, draft_cg, desc, inputs)
    target_cg.model_runner.speculator = None
    assert target_cg.dispatch(3, 3, None, 0).cg_mode == CUDAGraphMode.NONE
    assert model.sp_aux_projection is None
    _, unprojected_aux = model(None, torch.arange(3), None, inputs_embeds=inputs)
    torch.testing.assert_close(unprojected_aux, [inputs, inputs + 1])

    target_cg.model_runner.speculator = spec
    spec._bind_sp_aux_projection(target_wrapper, draft2)
    _capture_simulated_target_graph(model, draft2, target_cg, draft_cg, desc, inputs)
    monkeypatch.setattr(DFlashSpeculator, "shutdown", lambda self: None)
    spec.shutdown()
    assert model.sp_aux_projection is None
    assert not target_cg.graphs
