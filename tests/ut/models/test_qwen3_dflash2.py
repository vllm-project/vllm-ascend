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


@pytest.mark.parametrize("active", [(0, 1, 2), (0, 2), (1,), ()])
def test_dflash_packed_context_preserves_layer_slots(active):
    from vllm_ascend.patch.worker.patch_qwen3_dflash import precompute_and_store_context_kv

    written = {}
    normalized = []
    keys = torch.arange(12, dtype=torch.bfloat16).reshape(3, 2, 1, 2)
    values = keys + 32
    positions = torch.tensor([2, 7])
    slots = [torch.tensor([i, i + 3]) if i in active else None for i in range(3)]

    def normalize(i, k):
        normalized.append(i)
        # A norm may accumulate in FP32. The packed keys must keep the projection dtype.
        return k.float() + i

    def write(attn, k, v, cache, mapping):
        written[cache] = (k, v, mapping)

    def rotate(pos, k, v):
        assert k.dtype == keys.dtype
        assert k.shape == (len(active) * len(positions), 2)
        return k + pos[:, None], v

    model = SimpleNamespace(
        _num_attn_layers=3,
        _kv_size=2,
        _num_kv_heads=1,
        _head_dim=2,
        _project_context_kv=lambda *args: (keys, values.clone()),
        _attn_layers=[SimpleNamespace(kv_cache=i, impl=SimpleNamespace(do_kv_cache_update=write)) for i in range(3)],
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    k_norm=lambda k, i=i: normalize(i, k),
                    rotary_emb=rotate,
                    v_scale=2,
                )
            )
            for i in range(3)
        ],
    )
    precompute_and_store_context_kv(model, torch.zeros(2, 2), positions, slots)
    assert normalized == list(active)
    assert list(written) == list(active)
    for i in active:
        k, v, mapping = written[i]
        assert torch.equal(k, keys[i] + i + positions[:, None, None])
        assert torch.equal(v, values[i] * 2)
        assert mapping is slots[i]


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
    def attention_layer(*, layer_name, sliding_window, dflash_draft_window, **kwargs):
        return SimpleNamespace(
            layer_name=layer_name,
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
