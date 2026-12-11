# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Check the Ascend DFlash2 MLA draft's attention settings and context KV path."""

from dataclasses import fields
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import nn

upstream_dflash = pytest.importorskip("vllm.model_executor.models.qwen3_dflash")

from vllm.compilation.caching import aot_compile_hash_factors
from vllm.compilation.decorators import support_torch_compile
from vllm.compilation.passes.utility.fix_functionalization import FixFunctionalizationPass
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    PassConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.models.kimi_k3.amd import linear as upstream_kimi
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import mla


def test_grouped_conv_keeps_nonfinite_taps_inside_each_request():
    hidden_states = torch.tensor([[1.0, 1.0], [torch.nan, torch.inf], [2.0, 3.0], [5.0, 7.0]])
    for block_size in (2, torch.tensor([2], dtype=torch.int64)):
        output = dflash2._grouped_conv(
            hidden_states,
            torch.zeros(4, 2, 1),
            torch.ones(2, 2),
            block_size=block_size,
            num_groups=1,
            group_size=2,
            taps=2,
        )
        torch.testing.assert_close(output[2:], torch.tensor([[2.0, 3.0], [7.0, 10.0]]))


@pytest.mark.parametrize(("num_tokens", "block_size"), [(8, 8), (8, 4), (4, 2), (2, 2), (2, 1)])
def test_grouped_conv_dynamic_runtime_block_size_matches_static(num_tokens: int, block_size: int):
    torch.manual_seed(0)
    taps, num_groups, group_size = 4, 2, 2
    hidden_states = torch.randn(num_tokens, num_groups * group_size)
    delta = torch.randn(num_tokens, taps, num_groups)
    base = torch.randn(taps, num_groups * group_size)

    expected = dflash2._grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps)
    actual = dflash2._grouped_conv(
        hidden_states, delta, base, torch.tensor([block_size], dtype=torch.int64), num_groups, group_size, taps
    )
    torch.testing.assert_close(actual, expected)

    conv = dflash2.DFlashGroupedConv.__new__(dflash2.DFlashGroupedConv)
    nn.Module.__init__(conv)
    conv.block_size = 8
    conv.taps = taps
    conv.num_groups = num_groups
    conv.group_size = group_size
    conv.register_buffer("base_kernel", torch.stack([base, base]), persistent=False)
    conv.register_buffer("runtime_block_size", torch.tensor([8], dtype=torch.int64), persistent=False)

    model = dflash2.DFlash2Qwen3Model.__new__(dflash2.DFlash2Qwen3Model)
    nn.Module.__init__(model)
    model._grouped_convs = (conv,)
    ptr_before = conv.runtime_block_size.data_ptr()
    model.set_draft_block_size(block_size)
    assert conv.runtime_block_size.data_ptr() == ptr_before
    assert int(conv.runtime_block_size.item()) == block_size
    torch.testing.assert_close(conv._convolve(hidden_states, delta, side=0), expected)


def test_grouped_conv_tensor_width_masks_invalid_fp16_overflow_taps():
    """Width < taps must mask the full tap term so an overflowing FP16 coefficient cannot produce NaN."""
    hidden_states = torch.tensor([[1.0], [2.0], [10.0], [20.0]], dtype=torch.float16)
    base = torch.tensor([[1.0], [1.0], [40000.0]], dtype=torch.float16)
    delta = torch.zeros((4, 3, 1), dtype=torch.float16)
    delta[:, 2, 0] = 40000.0

    expected = dflash2._grouped_conv(hidden_states, delta, base, 2, num_groups=1, group_size=1, taps=3)
    actual = dflash2._grouped_conv(
        hidden_states, delta, base, torch.tensor([2], dtype=torch.int64), num_groups=1, group_size=1, taps=3
    )
    torch.testing.assert_close(expected.flatten(), torch.tensor([1.0, 3.0, 10.0, 30.0], dtype=torch.float16))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@support_torch_compile
class _CompiledDFlashConvProbe(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        conv = dflash2.DFlashGroupedConv.__new__(dflash2.DFlashGroupedConv)
        nn.Module.__init__(conv)
        conv.block_size = 4
        conv.taps = 3
        conv.group_size = 2
        conv.num_groups = 2
        conv.base_kernel = nn.Parameter(torch.zeros(2, 3, 4, dtype=torch.float32), requires_grad=False)
        conv.base_kernel.data[0, 0].fill_(1.0)
        conv.base_kernel.data[0, 1].fill_(10.0)
        conv.register_buffer("runtime_block_size", torch.tensor([4], dtype=torch.int64), persistent=False)
        self.conv = conv

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        delta = torch.zeros(hidden_states.shape[0], 3, 2, dtype=hidden_states.dtype, device=hidden_states.device)
        return self.conv._convolve(hidden_states, delta, 0)


def test_dflash2_grouped_conv_shares_aot_cache_across_static_and_dynamic_launches(monkeypatch, tmp_path):
    """Static and dynamic launches share the vLLM AOT compile key and must both read runtime_block_size."""
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setattr(type(current_platform), "pass_key", property(lambda _self: "post_grad_custom_post_pass"))
    monkeypatch.setattr(
        type(current_platform),
        "get_pass_manager_cls",
        classmethod(lambda _cls: "vllm.compilation.passes.pass_manager.PostGradPassManager"),
    )
    monkeypatch.setattr(FixFunctionalizationPass, "__call__", lambda _self, _graph: None)
    if hasattr(torch, "accelerator"):
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    def _make_spec_cfg(schedule: list[tuple[int, int, int]] | None) -> SpeculativeConfig:
        spec = object.__new__(SpeculativeConfig)
        for dc_field in fields(SpeculativeConfig):
            default = dc_field.default
            raw_default = getattr(default, "default", default)
            factory = getattr(default, "default_factory", dc_field.default_factory)
            if isinstance(raw_default, (bool, int, float, str)) or raw_default is None:
                setattr(spec, dc_field.name, raw_default)
            elif callable(factory):
                setattr(spec, dc_field.name, factory())
            else:
                setattr(spec, dc_field.name, None)
        spec.method = "dflash"
        spec.num_speculative_tokens = 3
        spec.num_speculative_tokens_per_batch_size = schedule
        return spec

    static_spec = _make_spec_cfg(None)
    dynamic_spec = _make_spec_cfg([(1, 1, 3), (2, 4, 1)])
    assert static_spec.compile_factors() == dynamic_spec.compile_factors()

    def _make_cfg(spec: SpeculativeConfig) -> VllmConfig:
        cfg = VllmConfig(
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                backend="inductor",
                pass_config=PassConfig(
                    fuse_norm_quant=False,
                    fuse_act_quant=False,
                    fuse_attn_quant=False,
                    fuse_allreduce_rms=False,
                    eliminate_noops=False,
                ),
            )
        )
        cfg.speculative_config = spec
        return cfg

    static_cfg = _make_cfg(static_spec)
    dynamic_cfg = _make_cfg(dynamic_spec)
    assert aot_compile_hash_factors(static_cfg) == aot_compile_hash_factors(dynamic_cfg)

    hidden_states = torch.tensor([[1.0] * 4, [2.0] * 4, [10.0] * 4, [20.0] * 4], dtype=torch.float32)
    try:
        init_ascend_config(static_cfg)
        with set_current_vllm_config(static_cfg):
            static_model = _CompiledDFlashConvProbe(vllm_config=static_cfg)
            static_out = static_model(hidden_states)
        assert static_model.was_aot_compile_fn_loaded_from_disk is False
        torch.testing.assert_close(static_out[:, 0], torch.tensor([1.0, 12.0, 30.0, 120.0]))

        init_ascend_config(dynamic_cfg)
        with set_current_vllm_config(dynamic_cfg):
            dynamic_model = _CompiledDFlashConvProbe(vllm_config=dynamic_cfg)
            dynamic_model.conv.runtime_block_size.fill_(2)
            narrowed_out = dynamic_model(hidden_states)
            assert dynamic_model.was_aot_compile_fn_loaded_from_disk is True
            # At query width 2, token 2 starts request 2 and must not read token 1 from request 1.
            torch.testing.assert_close(narrowed_out[:, 0], torch.tensor([1.0, 12.0, 10.0, 120.0]))

            dynamic_model.conv.runtime_block_size.fill_(4)
            restored_out = dynamic_model(hidden_states)
            torch.testing.assert_close(restored_out[:, 0], torch.tensor([1.0, 12.0, 30.0, 120.0]))
    finally:
        clear_ascend_config()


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
