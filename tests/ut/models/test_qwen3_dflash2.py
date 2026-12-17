# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Check the Ascend DFlash2 MLA draft's attention settings and context KV path."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import nn

upstream_dflash = pytest.importorskip("vllm.model_executor.models.qwen3_dflash")

from vllm.models.kimi_k3.amd import linear as upstream_kimi
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import mla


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
            hidden_size=fields.pop("hidden_size", 8),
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


@pytest.mark.parametrize(
    "sink,hidden,group,enabled",
    [(True, 7168, 16, True), (False, 7168, 16, False), (True, 4096, 32, False), (True, 4608, 16, False)],
)
def test_window_conv_selection(build_mla_layer, monkeypatch, sink, hidden, group, enabled):
    class Conv(nn.Module):
        use_a3_two_tap = False

        def __init__(self, taps, group_size, block_size, **kwargs):
            super().__init__()
            self.taps, self.group_size, self.block_size = taps, group_size, block_size

    monkeypatch.setattr(dflash2, "DFlashGroupedConv", Conv)
    monkeypatch.setattr(
        kimi_k3.AscendKimiMLAAttention, "impl", property(lambda self: SimpleNamespace(use_a3_mla_sink=sink))
    )
    layer = build_mla_layer(
        hidden_size=hidden, dflash_config={"conv_group_size": group}, layer_types=[_SLIDING] * 2, sliding_window=1024
    )
    assert layer.attention_conv.use_a3_two_tap is enabled
    assert layer.mlp_conv.use_a3_two_tap is enabled


@pytest.mark.parametrize("draft_dcp", [1, 16], ids=["windowed", "full_attention"])
@pytest.mark.parametrize("rows", [(8, 8), (3, 5)], ids=["padded", "uneven"])
def test_kimi_dcp_keeps_aux_projection_local(monkeypatch, draft_dcp, rows):
    # The parent supplies a replicated FC. Exercise different features even
    # when both ranks have identically shaped graph staging buffers.
    tp = 16
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31")),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, decode_context_parallel_size=tp),
        speculative_config=SimpleNamespace(draft_tensor_parallel_size=tp, draft_decode_context_parallel_size=draft_dcp),
    )

    def init_parent(self, **kwargs):
        nn.Module.__init__(self)
        self.use_aux_hidden_state = True
        self.quant_config = None
        self.fc = dflash2.ReplicatedLinear(96, 16, bias=False, params_dtype=torch.bfloat16, return_bias=False)

    def unexpected_gather(*args, **kwargs):
        pytest.fail("The DFlash2 FC must not gather channels across DCP ranks")

    monkeypatch.setattr(dflash2.DFlash2Qwen3Model, "__init__", init_parent)
    monkeypatch.setattr(dflash2, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr("vllm.model_executor.layers.linear.tensor_model_parallel_all_gather", unexpected_gather)
    monkeypatch.setattr("vllm_ascend.ops.linear.get_replicated_op", lambda *args: (None, 0, 1))
    weight = torch.arange(16 * 96).view(16, 96).remainder(7).bfloat16()
    for rank, count in zip((0, tp - 1), rows):
        monkeypatch.setattr("vllm_ascend.ops.linear.get_parallel_op", lambda *args, rank=rank: (None, rank, tp))
        for module in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
            monkeypatch.setattr(f"{module}.get_tensor_model_parallel_world_size", lambda: tp)
            monkeypatch.setattr(f"{module}.get_tensor_model_parallel_rank", lambda rank=rank: rank)
        model = dflash2.DFlash2Qwen3MLAModel(vllm_config=config, prefix="model")
        assert model.fc.weight.shape == weight.shape
        model.fc.weight.weight_loader(model.fc.weight, weight)
        monkeypatch.setattr(
            model.fc.quant_method, "apply", lambda layer, x, bias: nn.functional.linear(x, layer.weight, bias)
        )
        features = torch.arange(count * 96, dtype=torch.float32).view(count, 96).remainder(13) + rank
        actual = dflash2.DFlash2Qwen3ForCausalLM.combine_hidden_states(SimpleNamespace(model=model), features)
        torch.testing.assert_close(actual, nn.functional.linear(features.bfloat16(), weight), rtol=0, atol=0)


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


@pytest.fixture
def kimi_context_draft(mla_context_model, monkeypatch):
    for module in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_rank", lambda: 0)
    model = mla_context_model
    model.hidden_norm = nn.Identity()
    model.quant_config = None
    attn = model.layers[0].self_attn
    attn.hidden_size = 3
    attn.kv_lora_rank = 2
    attn.qk_rope_head_dim = 1
    attn.use_output_gate = False
    attn.fused_qkv_a_proj = dflash2.AscendMergedColumnParallelLinear(
        3, [1, 3], bias=False, disable_tp=True, params_dtype=torch.bfloat16
    )
    attn.kv_cache = torch.zeros(4, 3, dtype=torch.bfloat16)
    attn.impl.use_mla_rope = True
    attn.impl.use_flashmla = False
    attn.impl._uses_strided_kv_adapter = lambda: False
    attn.impl._cache_requires_prolog_v3_writer = lambda _: False

    def write(kv, cos, sin, cache, slots, *, return_bf16_kv):
        assert not return_bf16_kv
        assert kv.is_contiguous()
        cache[0][slots], cache[1][slots] = kv.split([2, 1], dim=-1)

    attn.impl.exec_kv_prefill = write
    monkeypatch.setattr(dflash2, "get_rotation_path", lambda _: None)
    monkeypatch.setattr(dflash2, "get_offloader", dflash2.NoopOffloader)
    monkeypatch.setattr(torch.ops.vllm, "unquantized_gemm", nn.functional.linear, raising=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31")), lora_config=None
    )
    draft = dflash2.DFlash2Qwen3ForCausalLM.__new__(dflash2.DFlash2Qwen3ForCausalLM)
    nn.Module.__init__(draft)
    draft.model = model
    return draft, config, attn


def test_kimi_context_projects_live_kv_rows_only(kimi_context_draft):
    draft, config, attn = kimi_context_draft
    draft.post_process(config)
    states = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    positions, slots = torch.arange(2), torch.tensor([3, 1])
    weight = attn.fused_qkv_a_proj.weight
    for sign in (1, -1):
        weight.data.copy_(sign * torch.arange(12).view(4, 3))
        with patch.object(torch.ops.vllm, "unquantized_gemm", wraps=nn.functional.linear) as gemm:
            draft.model.precompute_and_store_context_kv(states, positions, [slots])
        gemm.assert_called_once()
        kv_weight = gemm.call_args.args[1]
        assert kv_weight.shape == (3, 3)
        assert kv_weight.data_ptr() == weight[1:].data_ptr()
        torch.testing.assert_close(attn.kv_cache[slots], nn.functional.linear(states, weight)[:, 1:])

    with patch.object(attn.fused_qkv_a_proj, "forward", wraps=attn.fused_qkv_a_proj.forward) as project:
        draft.model.precompute_and_store_context_kv(states, positions)
        # Shared writer defaults to the regular projection for DSpark.
        dflash2.store_mla_draft_context_kv(draft.model.layers, states, None, None, slots)
        assert project.call_count == 2


@pytest.mark.parametrize("reason", ["quantized", "lora", "nz", "hook", "gate", "other_target"])
def test_kimi_context_preserves_full_projection(kimi_context_draft, monkeypatch, reason):
    draft, config, attn = kimi_context_draft
    proj = attn.fused_qkv_a_proj
    if reason == "quantized":
        draft.model.quant_config = object()
    elif reason == "lora":
        config.lora_config = object()
    elif reason == "nz":
        monkeypatch.setattr(dflash2, "is_internal_npu_format", lambda _: True)
    elif reason == "hook":
        proj.register_forward_hook(lambda *args: None)
    elif reason == "gate":
        attn.use_output_gate = True
    else:
        config.model_config.hf_config.model_type = "other"
    draft.post_process(config)
    states = torch.ones(2, 3, dtype=torch.bfloat16)
    with patch.object(proj, "forward", wraps=proj.forward) as project:
        draft.model.precompute_and_store_context_kv(states, torch.arange(2), torch.arange(2))
    project.assert_called_once()


def test_kimi_context_preserves_prolog_and_skipped_layers(kimi_context_draft):
    draft, config, attn = kimi_context_draft
    draft.post_process(config)
    attn.impl._cache_requires_prolog_v3_writer = lambda _: True
    states = torch.ones(2, 3, dtype=torch.bfloat16)
    positions, slots = torch.arange(2), torch.tensor([3, 1])
    with (
        patch.object(attn.impl, "exec_context_kv_prolog_v3", create=True) as prolog,
        patch.object(torch.ops.vllm, "unquantized_gemm", side_effect=AssertionError("unexpected projection")),
    ):
        draft.model.precompute_and_store_context_kv(states, positions, [None])
        draft.model.precompute_and_store_context_kv(states, positions, slots)
    prolog.assert_called_once()
    assert prolog.call_args.args[0] is states
    assert prolog.call_args.args[-1] is slots


@pytest.mark.parametrize("route", ["direct", "flashmla", "adapter", "other_target"])
def test_kimi_only_uses_int64_context_slots_for_direct_writes(kimi_context_draft, route):
    draft, config, attn = kimi_context_draft
    attn.impl.use_flashmla = route == "flashmla"
    attn.impl._uses_strided_kv_adapter = lambda: route == "adapter"
    if route == "other_target":
        config.model_config.hf_config.model_type = "other"
    draft.post_process(config)
    assert draft.context_slot_dtype == (torch.int64 if route == "direct" else torch.int32)


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_dflash2_embedding_scale(mla_context_model, scale):
    model = mla_context_model
    model.input_embedding_scale = scale
    embeddings = torch.randn(8, 3, dtype=torch.bfloat16)
    with patch.object(dflash2.DFlashQwen3Model, "embed_input_ids", return_value=embeddings):
        output = model.embed_input_ids(torch.arange(8))
    torch.testing.assert_close(output, embeddings * scale)
    assert (output is embeddings) == (scale == 1.0)
