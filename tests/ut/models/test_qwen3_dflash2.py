# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Check the Ascend DFlash2 MLA draft's attention settings and context KV path."""

import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

upstream_dflash = pytest.importorskip("vllm.model_executor.models.qwen3_dflash")

from vllm.models.kimi_k3.amd import linear as upstream_kimi
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import mla
from vllm_ascend.ops.triton.spec_decode import dflash2_score_edges as score_edges_ops


@pytest.mark.parametrize("per_layer", [False, True])
def test_context_compaction_drops_only_fully_evicted_rows(per_layer):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(sliding_window=2)) for _ in range(2)]
    states = torch.arange(12).reshape(4, 3)
    positions = torch.arange(4)
    first = torch.tensor([0, PAD_SLOT_ID, 1, PAD_SLOT_ID])
    second = torch.tensor([0, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID])
    mapping = [first, second] if per_layer else first
    with patch.object(dflash2.torch.npu, "is_current_stream_capturing", return_value=False):
        actual_states, actual_positions, actual_mapping = dflash2._compact_dflash_context_inputs(
            states, positions, mapping, layers
        )
    torch.testing.assert_close(actual_states, states[torch.tensor([0, 2])])
    torch.testing.assert_close(actual_positions, positions[torch.tensor([0, 2])])
    if per_layer:
        torch.testing.assert_close(actual_mapping[0], torch.tensor([0, 1]))
        torch.testing.assert_close(actual_mapping[1], torch.tensor([0, PAD_SLOT_ID]))
    else:
        torch.testing.assert_close(actual_mapping, torch.tensor([0, 1]))


def test_context_compaction_handles_all_evicted_rows():
    layers = [SimpleNamespace(self_attn=SimpleNamespace(sliding_window=2))]
    mapping = torch.full((3,), PAD_SLOT_ID)
    with patch.object(dflash2.torch.npu, "is_current_stream_capturing", return_value=False):
        states, positions, actual_mapping = dflash2._compact_dflash_context_inputs(
            torch.ones(3, 2), torch.arange(3), mapping, layers
        )
    assert states.shape == (0, 2)
    assert positions.shape == (0,)
    assert actual_mapping.shape == (0,)


@pytest.mark.parametrize("reason", ["mixed_attention", "short_context", "graph_capture", "missing_mapping"])
def test_context_compaction_preserves_unsupported_paths(reason):
    if reason == "mixed_attention":
        layers = [
            SimpleNamespace(self_attn=SimpleNamespace(sliding_window=1)),
            SimpleNamespace(self_attn=SimpleNamespace(sliding_window=None)),
        ]
    else:
        window = 1 if reason == "graph_capture" else 4
        layers = [SimpleNamespace(self_attn=SimpleNamespace(sliding_window=window))]
    states = torch.ones(2, 3)
    positions = torch.arange(2)
    mapping = None if reason == "missing_mapping" else torch.tensor([PAD_SLOT_ID, 0])
    with patch.object(dflash2.torch.npu, "is_current_stream_capturing", return_value=reason == "graph_capture"):
        actual_states, actual_positions, actual_mapping = dflash2._compact_dflash_context_inputs(
            states, positions, mapping, layers
        )
    assert actual_states is states
    assert actual_positions is positions
    assert actual_mapping is mapping


def test_selector_edges_match_sequential_reference():
    torch.manual_seed(1)
    batch, steps, top_k, rank = 2, 4, 3, 5
    vocab = 17
    predecessors = torch.randn(vocab, rank)
    successors = torch.randn(vocab, rank)
    candidate_ids = torch.randint(vocab, (batch, steps, top_k))
    unary = torch.randn(batch, steps, top_k)
    hidden = torch.randn(batch, steps, rank)
    anchors = torch.randint(vocab, (batch,))

    actual = dflash2._score_edges(predecessors, successors, candidate_ids, unary, hidden, anchors, top_k)
    expected = torch.empty_like(actual)
    for step in range(steps):
        pred = anchors[:, None].expand(-1, top_k) if step == 0 else candidate_ids[:, step - 1]
        expected[:, step] = unary[:, step, None] + torch.einsum(
            "bpr,bcr->bpc",
            predecessors[pred] * hidden[:, step, None],
            successors[candidate_ids[:, step]],
        )

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_selector_edges_clamp_prefill_anchor(dtype):
    table = torch.ones(4, 3, dtype=dtype)
    hidden = torch.tensor([[[1.0, 0.00390625, 0.0009765625]]], dtype=dtype).expand(2, -1, -1)
    candidates = torch.tensor([[[1, 2]], [[2, 3]]])
    unary = torch.zeros(2, 1, 2, dtype=dtype)
    args = (table, table, candidates, unary, hidden)
    actual = dflash2._score_edges(*args, torch.tensor([-1, 99]), 2)
    expected = dflash2._score_edges(*args, torch.tensor([0, 3]), 2)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 3, 2), (2, 0, 2), (2, 3, 0)])
def test_selector_edges_empty_output(shape):
    table = torch.ones(4, 3)
    actual = dflash2._score_edges_reference(
        table,
        table,
        torch.empty(shape, dtype=torch.int64),
        torch.empty(shape),
        torch.empty(*shape[:2], 3),
        torch.zeros(shape[0], dtype=torch.int64),
        shape[-1],
    )
    assert actual.shape == (*shape, shape[-1])
    assert actual.dtype == torch.float32


def test_selector_edges_dispatches_supported_npu_inputs():
    predecessor = torch.ones(4, 3, dtype=torch.bfloat16)
    candidates = SimpleNamespace(device=SimpleNamespace(type="npu"))
    unary = torch.zeros(2, 1, 2)
    hidden = torch.ones(2, 1, 3, dtype=torch.bfloat16)
    anchors = torch.zeros(2, dtype=torch.int64)
    expected = object()
    with (
        patch.object(dflash2, "HAS_TRITON", True),
        patch(
            "vllm_ascend.models.qwen3_dflash2.torch.ops.vllm.ascend_dflash2_score_edges", return_value=expected
        ) as fused,
    ):
        actual = dflash2._score_edges(predecessor, predecessor, candidates, unary, hidden, anchors, 2)
    assert actual is expected
    fused.assert_called_once_with(predecessor, predecessor, candidates, unary, hidden, anchors)


def test_selector_edges_fake_preserves_output_metadata():
    candidates = torch.empty(2, 3, 4, dtype=torch.int64)
    output = score_edges_ops.dflash2_score_edges_fake(
        torch.empty(8, 16),
        torch.empty(8, 16),
        candidates,
        torch.empty(2, 3, 4),
        torch.empty(2, 3, 16),
        torch.zeros(2, dtype=torch.int64),
    )
    assert output.shape == (2, 3, 4, 4)
    assert output.dtype == torch.float32
    assert output.device == candidates.device


def test_dflash_context_kv_keeps_per_layer_k_norm():
    from vllm_ascend.patch.worker import patch_qwen3_dflash  # noqa: F401

    norms = [nn.LayerNorm(4), nn.LayerNorm(4)]
    model = SimpleNamespace(
        hidden_norm=nn.LayerNorm(4),
        layers=[SimpleNamespace(self_attn=SimpleNamespace(k_norm=norm)) for norm in norms],
        use_aux_hidden_state=False,
        _attn_layers=[],
        _fused_kv_weight=torch.ones(8, 4),
    )
    states = torch.randn(3, 4)
    cls = upstream_dflash.DFlashQwen3Model
    torch.testing.assert_close(cls._normalize_context_states(model, states), model.hidden_norm(states))
    assert set(cls.context_kv_modules(model)) == {model.hidden_norm, *norms}


@pytest.fixture
def build_mla_layer(monkeypatch):
    speculative_config: Any = SimpleNamespace(
        num_speculative_tokens=7,
        draft_model_config=None,
        prefill_context_kv_only=False,
    )
    speculative_config.speculator_config = dflash2.DFlash2SpeculatorConfig(speculative_config)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(num_hidden_layers=2)),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=speculative_config,
    )
    monkeypatch.setattr(upstream_dflash, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(mla, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(mla, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(upstream_kimi, "get_tensor_model_parallel_world_size", lambda: 1)
    for module in ("MergedColumnParallelLinear", "ColumnParallelLinear", "RowParallelLinear", "RMSNorm"):
        monkeypatch.setattr(upstream_kimi, module, nn.Identity)
    monkeypatch.setattr(kimi_k3, "get_rope", lambda *args, **kwargs: nn.Identity())

    # Capture what the registered Kimi wrapper supplies at backend construction.
    def attention_layer(*, sliding_window, dflash_draft_window, **kwargs):
        return SimpleNamespace(
            sliding_window=sliding_window,
            impl=SimpleNamespace(dflash_draft_window=dflash_draft_window),
            process_weights_after_loading=lambda: None,
        )

    monkeypatch.setattr(mla, "AscendMLAAttention", attention_layer)
    for module in ("Qwen3MLP", "RMSNorm", "DFlashGroupedConv"):
        monkeypatch.setattr(dflash2, module, nn.Identity)

    def build(layer_idx=0, dflash_config=None, **fields):
        config = SimpleNamespace(
            rope_parameters={"rope_type": "default"},
            max_position_embeddings=4096,
            hidden_size=8,
            intermediate_size=16,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            q_lora_rank=4,
            kv_lora_rank=4,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            v_head_dim=2,
            num_attention_heads=2,
            num_hidden_layers=2,
            dflash_config={"conv_kernel_size": 2, "conv_group_size": 2, **(dflash_config or {})},
            **fields,
        )
        return dflash2.DFlash2Qwen3MLADecoderLayer(vllm_config, config=config, layer_idx=layer_idx)

    return build


_SLIDING = "sliding_attention"
_FULL = "full_attention"


@pytest.mark.parametrize(
    ("fields", "layer_idx", "window", "causal", "needs_non_causal", "uniform_causal"),
    [
        ({"sliding_window": 1024}, 0, None, False, True, False),
        ({"layer_types": [_SLIDING] * 2, "sliding_window": 1024, "max_window_layers": 1}, 1, 1024, True, False, True),
        ({"layer_types": [_SLIDING, _FULL], "sliding_window": 1024}, 0, 1024, True, True, False),
        ({"layer_types": [_SLIDING, _FULL], "sliding_window": 1024}, 1, None, False, True, False),
        (
            {"layer_types": [_FULL] * 2, "dflash_config": {"use_swa": True, "swa_window_size": 512}},
            0,
            512,
            False,
            True,
            False,
        ),
        ({"layer_types": [_SLIDING] * 2, "sliding_window": 0}, 0, 0, True, False, False),
    ],
)
def test_mla_layer_attention_settings(
    build_mla_layer, fields, layer_idx, window, causal, needs_non_causal, uniform_causal
):
    layer = build_mla_layer(layer_idx, **fields)
    attention = layer.self_attn._attention_layer
    assert attention.sliding_window == window
    assert attention.impl.dflash_draft_window is uniform_causal
    assert attention.non_causal_multi_token_decode is needs_non_causal
    draft = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    assert dflash2.DFlash2Qwen3ForCausalLM.get_draft_attn_causal(draft) == [causal]


@pytest.fixture
def mla_context_model(monkeypatch):
    class TupleLinear(nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    model = dflash2.DFlash2Qwen3MLAModel.__new__(dflash2.DFlash2Qwen3MLAModel)
    nn.Module.__init__(model)
    model.hidden_norm = nn.LayerNorm(3)
    model.use_aux_hidden_state = False
    model.layers = nn.ModuleList([nn.Module()])
    attn = model.layers[0].self_attn = nn.Module()
    attn._attention_layer = nn.Module()
    attn.fused_qkv_a_proj = TupleLinear(3, 4, bias=False)
    attn.kv_a_layernorm = nn.LayerNorm(2)
    attn.q_lora_rank = 1
    attn.impl = SimpleNamespace(kv_lora_rank=2)
    monkeypatch.setattr(dflash2, "get_cos_and_sin_mla", lambda _: (None, None))
    return model


def test_gqa_context_compaction_skips_evicted_projection():
    module = runpy.run_path(str(Path(__file__).resolve().parents[3] / "vllm_ascend/patch/worker/patch_qwen3_dflash.py"))
    precompute_and_store_context_kv = module["precompute_and_store_context_kv"]

    states = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    positions = torch.arange(4)
    mapping = torch.tensor([0, PAD_SLOT_ID, 1, PAD_SLOT_ID])
    model = SimpleNamespace(
        _num_attn_layers=1,
        _kv_size=2,
        _head_dim=2,
        _num_kv_heads=1,
        hidden_norm=nn.Identity(),
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    sliding_window=2,
                    k_norm=nn.Identity(),
                    rotary_emb=lambda positions, query, _: (query, None),
                    v_scale=None,
                )
            )
        ],
        _attn_layers=[SimpleNamespace(kv_cache=object(), impl=SimpleNamespace(do_kv_cache_update=MagicMock()))],
    )
    model._project_context_kv = MagicMock(return_value=(torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2)))
    with patch.object(dflash2.torch.npu, "is_current_stream_capturing", return_value=False):
        precompute_and_store_context_kv(model, states, positions, mapping)
    args = model._project_context_kv.call_args.args
    torch.testing.assert_close(args[0], states[torch.tensor([0, 2])])
    assert args[1] == 2


def test_mla_context_compaction_skips_evicted_rows(mla_context_model):
    model = mla_context_model
    model.hidden_norm = nn.Identity()
    model.layers[0].self_attn._attention_layer.sliding_window = 2
    states = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    positions = torch.arange(4)
    mapping = torch.tensor([0, PAD_SLOT_ID, 1, PAD_SLOT_ID])
    with (
        patch.object(dflash2.torch.npu, "is_current_stream_capturing", return_value=False),
        patch.object(dflash2, "store_mla_draft_context_kv") as store,
    ):
        model.precompute_and_store_context_kv(states, positions, mapping)
    store.assert_called_once()
    args = store.call_args.args
    torch.testing.assert_close(args[1], states[torch.tensor([0, 2])])
    torch.testing.assert_close(args[4], torch.tensor([0, 1]))


@pytest.mark.skipif(
    not hasattr(DFlashSpeculator, "free_unused_weights"), reason="Core has no prefill-only weight pruning"
)
@pytest.mark.parametrize("supports_prolog", [False, True])
def test_mla_context_write_after_weight_pruning(mla_context_model, supports_prolog):
    model = mla_context_model
    attn = model.layers[0].self_attn
    attn.kv_cache = torch.zeros(4, 3)
    attn.q_a_layernorm = nn.LayerNorm(1)
    attn.q_b_proj = nn.Linear(1, 2, bias=False)
    attn.o_proj = nn.Linear(2, 3, bias=False)
    attn.impl.supports_prolog_v3_writer = lambda: supports_prolog
    attn.impl._cache_requires_prolog_v3_writer = lambda cache: False

    def write(kv, cos, sin, cache, slots, *, return_bf16_kv=True):
        cache[0][slots] = attn.kv_a_layernorm(kv[:, :2])
        cache[1][slots] = kv[:, 2:]

    attn.impl.exec_kv_prefill = write
    states = torch.tensor([[0.0, 1.0, 3.0], [2.0, 0.0, 1.0]])
    positions, slots = torch.arange(2), torch.tensor([3, 1])
    model.precompute_and_store_context_kv(states, positions, slots)
    expected = attn.kv_cache.clone()
    attn.kv_cache[slots] = torch.nan
    spec = SimpleNamespace(model=model, context_kv_only=True, _speculator_name="dflash")
    DFlashSpeculator.free_unused_weights(spec, nn.Module())
    model.precompute_and_store_context_kv(states, positions, slots)
    torch.testing.assert_close(attn.kv_cache, expected)
    assert attn.o_proj.weight.numel() == 0
    # Cache layout is chosen after pruning. PROLOG_V3 also reads the Q weights.
    assert (attn.q_a_layernorm.weight.numel(), attn.q_b_proj.weight.numel()) == ((1, 2) if supports_prolog else (0, 0))


def test_mla_profiles_context_without_cache(mla_context_model):
    model = mla_context_model
    proj = model.layers[0].self_attn.fused_qkv_a_proj
    states = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    with patch.object(proj, "forward", wraps=proj.forward) as project:
        model.precompute_and_store_context_kv(states, torch.arange(4))
    project.assert_called_once()
    torch.testing.assert_close(project.call_args.args[0], model.hidden_norm(states))
