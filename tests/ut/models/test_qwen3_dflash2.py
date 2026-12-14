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

from vllm.compilation import backends as compilation_backends
from vllm.compilation.backends import set_model_tag
from vllm.compilation.caching import aot_compile_hash_factors
from vllm.compilation.decorators import _model_hash_key, support_torch_compile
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
from vllm_ascend.attention.utils import is_pcp_enabled, is_replicated_draft_model_tag
from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.models.kimi_k3 import kimi_k3
from vllm_ascend.ops import mla
from vllm_ascend.platform import _is_supported_flash_attn_draft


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


def _reference_grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    blocks = hidden_states.float().unflatten(-1, (num_groups, group_size))
    coefficients = base.float().view(1, taps, num_groups, group_size) + delta.float().unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    num_tokens = hidden_states.shape[0]
    position = torch.arange(num_tokens, device=hidden_states.device) % block_size
    for tap in range(1, min(taps, block_size)):
        shifted = torch.nn.functional.pad(blocks, (0, 0, 0, 0, tap, 0))[:num_tokens]
        output += torch.where((position >= tap).view(-1, 1, 1), coefficients[:, tap] * shifted, 0.0)
    return output.flatten(-2).to(hidden_states.dtype)


def test_grouped_conv_keeps_nonfinite_taps_inside_each_request():
    hidden_states = torch.tensor([[1.0, 1.0], [torch.nan, torch.inf], [2.0, 3.0], [5.0, 7.0]])
    output = dflash2._grouped_conv(
        hidden_states,
        torch.zeros(4, 2, 1),
        torch.ones(2, 2),
        block_size=torch.tensor([2], dtype=torch.int64),
        num_groups=1,
        group_size=2,
        taps=2,
    )
    torch.testing.assert_close(output[2:], torch.tensor([[2.0, 3.0], [7.0, 10.0]]))


def test_grouped_conv_static_path_uses_fused_triton_op(monkeypatch):
    hidden_states = torch.randn(4, 4)
    delta = torch.randn(4, 3, 2)
    base = torch.randn(2, 3, 4)
    conv = dflash2.DFlashGroupedConv.__new__(dflash2.DFlashGroupedConv)
    nn.Module.__init__(conv)
    conv.block_size = 8
    conv.taps = 3
    conv.num_groups = 2
    conv.group_size = 2
    conv._dynamic_block_size = False
    conv.register_buffer("base_kernel", base, persistent=False)
    conv.register_buffer("runtime_block_size", torch.tensor([8], dtype=torch.int64), persistent=False)

    calls: list[tuple[Any, ...]] = []
    sentinel = torch.zeros_like(hidden_states)

    def _fake_fused(x, d, b, bs, gs):
        calls.append((x, d, b, bs, gs))
        return sentinel

    monkeypatch.setattr(dflash2, "dflash2_grouped_conv", _fake_fused)
    monkeypatch.setattr(
        dflash2, "_grouped_conv", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected fallback"))
    )

    assert conv._convolve(hidden_states, delta, side=1) is sentinel
    assert len(calls) == 1
    assert calls[0][0] is hidden_states and calls[0][1] is delta
    assert torch.equal(calls[0][2], base[1]) and calls[0][3:] == (8, 2)


def test_uses_dynamic_draft_block_size_matches_dflash2_narrowing_guards():
    class _DSpineConfigStub(dflash2.DFlash2SpeculatorConfig):
        pass

    class _LiLiCorrConfigStub(dflash2.DFlashSpeculatorConfig):
        pass

    def _make_cfg(
        *,
        speculator_cfg: Any = None,
        schedule: list[tuple[int, int, int]] | None = None,
        max_steps: int = 3,
        dp_size: int = 1,
        prefill_only: bool = False,
        max_num_seqs: int | None = 8,
    ) -> Any:
        if speculator_cfg is None:
            speculator_cfg = object.__new__(dflash2.DFlash2SpeculatorConfig)
        spec = SimpleNamespace(
            speculator_config=speculator_cfg,
            num_speculative_tokens=max_steps,
            num_speculative_tokens_per_batch_size=schedule,
            prefill_context_kv_only=prefill_only,
            uses_dynamic_speculative_decoding=lambda: schedule is not None,
        )
        return SimpleNamespace(
            speculative_config=spec,
            parallel_config=SimpleNamespace(data_parallel_size=dp_size),
            scheduler_config=None if max_num_seqs is None else SimpleNamespace(max_num_seqs=max_num_seqs),
        )

    narrow_schedule = [(1, 2, 3), (3, 8, 1)]
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=narrow_schedule)) is True
    # Missing scheduler_config falls back to the validated schedule's max range_end.
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=narrow_schedule, max_num_seqs=None)) is True
    # Truncated max_num_seqs=2 never reaches the narrowed range (3, 8, 1).
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=narrow_schedule, max_num_seqs=2)) is False
    # Non-narrowing schedules (max_K-only or max_K + 0) keep fused Triton.
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=[(1, 4, 3), (5, 8, 0)])) is False
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=[(1, 8, 3)])) is False
    # Excluded speculator types, DP > 1, and prefill-context-only keep fused Triton.
    assert (
        dflash2._uses_dynamic_draft_block_size(
            _make_cfg(speculator_cfg=object.__new__(_LiLiCorrConfigStub), schedule=narrow_schedule)
        )
        is False
    )
    assert (
        dflash2._uses_dynamic_draft_block_size(
            _make_cfg(speculator_cfg=object.__new__(_DSpineConfigStub), schedule=narrow_schedule)
        )
        is False
    )
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=narrow_schedule, dp_size=2)) is False
    assert dflash2._uses_dynamic_draft_block_size(_make_cfg(schedule=narrow_schedule, prefill_only=True)) is False


@pytest.mark.parametrize(("num_tokens", "block_size"), [(8, 8), (8, 4), (4, 2), (2, 2), (2, 1)])
def test_grouped_conv_dynamic_runtime_block_size_matches_static(num_tokens: int, block_size: int):
    torch.manual_seed(0)
    taps, num_groups, group_size = 4, 2, 2
    hidden_states = torch.randn(num_tokens, num_groups * group_size)
    delta = torch.randn(num_tokens, taps, num_groups)
    base = torch.randn(taps, num_groups * group_size)

    expected = _reference_grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps)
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
    conv._dynamic_block_size = True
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
    """Width < taps masks invalid taps and promotes valid FP16 arithmetic to FP32 like fused Triton."""
    hidden_states = torch.tensor([[1.0], [2.0], [10.0], [20.0]], dtype=torch.float16)
    base = torch.tensor([[1.0], [1.0], [40000.0]], dtype=torch.float16)
    delta = torch.zeros((4, 3, 1), dtype=torch.float16)
    delta[:, 2, 0] = 40000.0

    actual = dflash2._grouped_conv(
        hidden_states, delta, base, torch.tensor([2], dtype=torch.int64), num_groups=1, group_size=1, taps=3
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.flatten(), torch.tensor([1.0, 3.0, 10.0, 30.0], dtype=torch.float16))

    # Valid FP16 taps where base + delta = 80000 overflows FP16 must accumulate in FP32
    # so 80000 * 0.5 == 40000 and 80000 * 0.0 == 0.0 (not +inf / NaN).
    valid_x = torch.tensor([[0.5], [0.0], [0.5], [0.0]], dtype=torch.float16)
    valid_base = torch.tensor([[40000.0], [40000.0]], dtype=torch.float16)
    valid_delta = torch.full((4, 2, 1), 40000.0, dtype=torch.float16)
    valid_out = dflash2._grouped_conv(
        valid_x, valid_delta, valid_base, torch.tensor([2], dtype=torch.int64), num_groups=1, group_size=1, taps=2
    )
    expected_valid = _reference_grouped_conv(valid_x, valid_delta, valid_base, 2, 1, 1, 2)
    assert valid_out.dtype == torch.float16 and torch.isfinite(valid_out).all()
    torch.testing.assert_close(valid_out, expected_valid)
    torch.testing.assert_close(
        valid_out.flatten(),
        torch.tensor([40000.0, 40000.0, 40000.0, 40000.0], dtype=torch.float16),
    )

    # Cross-tap cancellation in FP32: (80000 * 0.5) + (-80000 * 0.5) == 0.0 without intermediate FP16 inf.
    cancel_x = torch.tensor([[0.5], [0.5]], dtype=torch.float16)
    cancel_base = torch.tensor([[-40000.0], [40000.0]], dtype=torch.float16)
    cancel_delta = torch.tensor([[[-40000.0], [40000.0]], [[-40000.0], [40000.0]]], dtype=torch.float16)
    cancel_out = dflash2._grouped_conv(
        cancel_x, cancel_delta, cancel_base, torch.tensor([2], dtype=torch.int64), num_groups=1, group_size=1, taps=2
    )
    assert cancel_out.dtype == torch.float16 and torch.isfinite(cancel_out).all()
    torch.testing.assert_close(cancel_out.flatten(), torch.tensor([-40000.0, 0.0], dtype=torch.float16))


@support_torch_compile
class _StaticDFlashConvProbe(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        conv = dflash2.DFlashGroupedConv.__new__(dflash2.DFlashGroupedConv)
        nn.Module.__init__(conv)
        conv.block_size = 4
        conv.taps = 3
        conv.group_size = 2
        conv.num_groups = 2
        conv._dynamic_block_size = False
        conv.base_kernel = nn.Parameter(torch.zeros(2, 3, 4, dtype=torch.float32), requires_grad=False)
        conv.base_kernel.data[0, 0].fill_(1.0)
        conv.base_kernel.data[0, 1].fill_(10.0)
        conv.register_buffer("runtime_block_size", torch.tensor([4], dtype=torch.int64), persistent=False)
        self.conv = conv

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        delta = torch.zeros(hidden_states.shape[0], 3, 2, dtype=hidden_states.dtype, device=hidden_states.device)
        return self.conv._convolve(hidden_states, delta, 0)


class _DynamicDFlashConvProbe(_StaticDFlashConvProbe):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        dflash2._rebind_dynamic_compile_prefix(self, "dflash2_dynamic_head")
        self.conv._dynamic_block_size = True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states)


def test_dflash2_grouped_conv_isolates_aot_cache_between_static_and_dynamic_launches(monkeypatch, tmp_path):
    """Static fused-Triton and dynamic runtime_block_size paths must use distinct AOT cache keys."""
    assert _model_hash_key(dflash2.DFlash2Qwen3Model.forward) != _model_hash_key(
        dflash2._DynamicDFlash2Qwen3Model.forward
    )
    assert _model_hash_key(dflash2.DFlash2Qwen3MLAModel.forward) != _model_hash_key(
        dflash2._DynamicDFlash2Qwen3MLAModel.forward
    )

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
    monkeypatch.setattr(
        dflash2,
        "dflash2_grouped_conv",
        lambda x, delta, base, block_size, group_size: _reference_grouped_conv(
            x, delta, base, block_size, x.shape[-1] // group_size, group_size, base.shape[0]
        ),
    )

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
        with set_current_vllm_config(static_cfg), set_model_tag("dflash_head"):
            static_model = _StaticDFlashConvProbe(vllm_config=static_cfg)
            static_out = static_model(hidden_states)
        assert static_model._compile_prefix == ""
        assert static_model.was_aot_compile_fn_loaded_from_disk is False
        torch.testing.assert_close(static_out[:, 0], torch.tensor([1.0, 12.0, 30.0, 120.0]))

        init_ascend_config(dynamic_cfg)
        with set_current_vllm_config(dynamic_cfg), set_model_tag("dflash_head"):
            dynamic_model = _DynamicDFlashConvProbe(vllm_config=dynamic_cfg)
            assert compilation_backends.model_tag == "dflash_head"
            assert dynamic_model._compile_prefix == "dflash2_dynamic_head"
            dynamic_model.conv.runtime_block_size.fill_(2)
            narrowed_out = dynamic_model(hidden_states)
            assert dynamic_model.was_aot_compile_fn_loaded_from_disk is False
            # At query width 2, token 2 starts request 2 and must not read token 1 from request 1.
            torch.testing.assert_close(narrowed_out[:, 0], torch.tensor([1.0, 12.0, 10.0, 120.0]))

            reloaded_dynamic = _DynamicDFlashConvProbe(vllm_config=dynamic_cfg)
            reloaded_dynamic.conv.runtime_block_size.fill_(2)
            reloaded_narrow = reloaded_dynamic(hidden_states)
            assert reloaded_dynamic.was_aot_compile_fn_loaded_from_disk is True
            torch.testing.assert_close(reloaded_narrow[:, 0], torch.tensor([1.0, 12.0, 10.0, 120.0]))

            reloaded_dynamic.conv.runtime_block_size.fill_(4)
            restored_out = reloaded_dynamic(hidden_states)
            torch.testing.assert_close(restored_out[:, 0], torch.tensor([1.0, 12.0, 30.0, 120.0]))
    finally:
        clear_ascend_config()


@pytest.mark.parametrize("model_cls", [dflash2._DynamicDFlash2Qwen3Model, dflash2._DynamicDFlash2Qwen3MLAModel])
def test_dynamic_dflash2_preserves_dflash_head_tag_for_attention_selection(monkeypatch, model_cls):
    """Dynamic DFlash2 must keep model_tag='dflash_head' during layer/attention init while isolating compile prefix."""
    draft_hf = SimpleNamespace(
        hidden_size=8,
        vocab_size=16,
        dflash_config={"selector_rank": 4, "selector_top_k": 2},
    )
    spec = SimpleNamespace(
        method="dflash",
        target_model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen4_exp")),
        draft_model_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
        speculator_config=object.__new__(dflash2.DFlash2SpeculatorConfig),
    )
    pcp_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=2))
    observed: dict[str, Any] = {}
    rebound_prefixes: list[tuple[str, str]] = []

    def fake_parent_init(self, *, vllm_config, start_layer_id=0, prefix=""):
        nn.Module.__init__(self)
        self.config = draft_hf
        self.do_not_compile = False
        self._compile_tag = compilation_backends.model_tag
        observed["model_tag"] = compilation_backends.model_tag
        observed["flash_attn_eligible"] = _is_supported_flash_attn_draft(spec, compilation_backends.model_tag)
        observed["replicated_draft_tag"] = is_replicated_draft_model_tag()
        observed["pcp_enabled"] = is_pcp_enabled(pcp_vllm_config)

    monkeypatch.setattr(dflash2.DFlashQwen3Model, "__init__", fake_parent_init)
    monkeypatch.setattr(
        dflash2,
        "ReplicatedLinear",
        lambda in_d, out_d, **_: nn.Linear(in_d, out_d, bias=False),
    )
    monkeypatch.setattr(
        dflash2.TorchCompileWithNoGuardsWrapper,
        "__init__",
        lambda self, compile_prefix="", is_encoder=False: rebound_prefixes.append(
            (type(self).__name__, compile_prefix)
        ),
    )

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 16, dtype=torch.float32),
        speculative_config=spec,
    )
    with set_current_vllm_config(VllmConfig()), set_model_tag("dflash_head"):
        model = model_cls(vllm_config=cfg)
        assert compilation_backends.model_tag == "dflash_head"

    assert observed == {
        "model_tag": "dflash_head",
        "flash_attn_eligible": True,
        "replicated_draft_tag": True,
        "pcp_enabled": False,
    }
    assert rebound_prefixes == [(model_cls.__name__, "dflash2_dynamic_head"), ("CandidateSelector", "")]
    assert model._compile_tag == "dflash2_dynamic_head"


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


@pytest.mark.parametrize("model_cls", [dflash2.DFlash2Qwen3Model, dflash2._DynamicDFlash2Qwen3Model])
def test_dflash2_model_validates_target_vocab_within_draft_codebook(monkeypatch, model_cls):
    """DFlash2 models reject target_vocab_size > draft_vocab_size at load time instead of clamping anchors."""
    draft_hf = SimpleNamespace(
        hidden_size=8,
        vocab_size=16,
        dflash_config={"selector_rank": 4, "selector_top_k": 2},
    )

    parent_calls: list[int] = []

    def fake_parent_init(self, *, vllm_config, start_layer_id=0, prefix=""):
        parent_calls.append(1)
        nn.Module.__init__(self)
        self.config = draft_hf

    monkeypatch.setattr(dflash2.DFlashQwen3Model, "__init__", fake_parent_init)
    monkeypatch.setattr(
        dflash2,
        "ReplicatedLinear",
        lambda in_d, out_d, **_: nn.Linear(in_d, out_d, bias=False),
    )

    # Pre-init guard rejects bad checkpoints before parent @support_torch_compile init runs
    # (preventing leaked bytecode hooks when VLLM_USE_BYTECODE_HOOK is enabled).
    pre_init_bad_cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 32, dtype=torch.float32),
        speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=draft_hf)),
    )
    with pytest.raises(ValueError, match="target_vocab_size <= draft_vocab_size"):
        model_cls(vllm_config=pre_init_bad_cfg)
    assert parent_calls == []

    bad_cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 32, dtype=torch.float32),
        speculative_config=None,
    )
    with pytest.raises(ValueError, match="target_vocab_size <= draft_vocab_size"):
        model_cls(vllm_config=bad_cfg)
    assert len(parent_calls) == 1

    ok_cfg = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: 12, dtype=torch.float32),
        speculative_config=None,
    )
    with set_current_vllm_config(VllmConfig()):
        model = model_cls(vllm_config=ok_cfg)
    assert model.candidate_selector.predecessor_codebook.shape == (16, 4)
    pred = torch.arange(16 * 4, dtype=torch.float32).view(16, 4)
    succ = torch.ones((16, 4), dtype=torch.float32)
    cand_ids = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.long)
    unary = torch.zeros((1, 2, 2), dtype=torch.float32)
    hidden = torch.ones((1, 2, 4), dtype=torch.float32)
    scores = dflash2._score_edges(pred, succ, cand_ids, unary, hidden, torch.tensor([11]), top_k=2)
    torch.testing.assert_close(scores[0, 0], pred[11].sum().expand(2, 2))
