# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402

from contextlib import nullcontext
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch
from vllm.config import CUDAGraphMode

from tests.deepseek_v41_utils import hc_mixes_reference, hc_post_reference
from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module
from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer


def _layer() -> DeepseekV41DecoderLayer:
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.hc_mult = 4
    layer.hc_sinkhorn_iters = 3
    layer.norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.use_deepgemm_mega_mhc = False
    layer.use_sequence_parallel = False
    return layer


@pytest.mark.parametrize(
    "mode, backend, draft, global_bs, expected",
    [
        (CUDAGraphMode.FULL_DECODE_ONLY, "mc2", False, 0, True),
        (CUDAGraphMode.FULL, "mc2", False, 384, False),
        (CUDAGraphMode.NONE, "mc2", False, 0, False),
        (CUDAGraphMode.FULL, "deepgemm", False, 0, False),
        (CUDAGraphMode.FULL, "cann", False, 0, False),
        (CUDAGraphMode.FULL, "cann", True, 0, True),
        (CUDAGraphMode.FULL, "mc2", False, None, False),
    ],
)
def test_uses_masked_mc2_graph(mode, backend, draft, global_bs, expected):
    config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=mode))
    moe = SimpleNamespace(deepgemm_mega_moe=backend == "deepgemm")
    ascend = SimpleNamespace(megamoe_shared_expert_fusion=backend == "cann")
    mc2 = None if global_bs is None else SimpleNamespace(token_dispatcher=SimpleNamespace(global_bs=global_bs))
    with (
        patch.object(deepseek_v41_module, "get_ascend_config", return_value=ascend),
        patch("vllm_ascend.ascend_forward_context.use_cann_megamoe", return_value=backend == "cann"),
        patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", return_value=mc2),
    ):
        assert deepseek_v41_module._uses_masked_mc2_graph(config, moe, draft) is expected


def _rms_norm(value, gamma, eps):
    fp32 = value.float()
    return (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps) * gamma.float()).to(value.dtype)


class _MixConfig(NamedTuple):
    hc_mult: int
    norm_eps: float
    hc_eps: float
    hc_sinkhorn_iters: int


def _mega_mhc_reference(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations):
    new_residual = hc_post_reference(x, residual, post, comb)
    args = _MixConfig(4, norm_eps, hc_eps, iterations)
    new_pre, new_post, new_comb = hc_mixes_reference(args, new_residual, projection, scale, base)
    attn_input = DeepseekV41DecoderLayer.hc_collapse(new_residual, pre)
    return new_residual, _rms_norm(attn_input, gamma, norm_eps), new_post, new_comb, new_pre


def _cross_layer_fixture(layer_type, idx):
    class RMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(1024, dtype=torch.bfloat16))

        def forward(self, value):
            return _rms_norm(value, self.weight, 1e-6)

    layer = layer_type.__new__(layer_type)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = idx
    layer.use_deepgemm_mega_mhc = True
    layer.engram = None
    layer.hc_mult = 4
    layer.hidden_size = 1024
    layer.hc_sinkhorn_iters = 3
    layer.norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.use_pcp = False
    layer.use_sequence_parallel = False
    layer.input_layernorm = RMSNorm()
    layer.post_attention_layernorm = RMSNorm()
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling: value)
    layer.mlp = MagicMock(
        spec=["tp_size"], side_effect=lambda value, **_kwargs: (value.float() * 0.1).bfloat16(), tp_size=1
    )
    for kind in ("attn", "ffn"):
        setattr(layer, f"hc_{kind}_fn", torch.nn.Parameter(torch.randn(24, 4096) / 64))
        setattr(layer, f"hc_{kind}_scale", torch.nn.Parameter(torch.rand(3)))
        setattr(layer, f"hc_{kind}_base", torch.nn.Parameter(torch.randn(24)))

    def reference_pre(residual, projection, scale, base, incoming_pre):
        pre, post, comb = hc_mixes_reference(layer, residual, projection, scale, base)
        return layer.hc_collapse(residual, incoming_pre), post, comb, pre

    layer.hc_pre = MagicMock(side_effect=reference_pre)
    layer.hc_post = MagicMock(side_effect=hc_post_reference)
    return layer


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("layout", ["local", "sp", "pcp", "tp"])
def test_cross_layer_mega_mhc_preserves_residual_and_delayed_mix(monkeypatch, draft, layout):
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkDecoderLayer

    torch.manual_seed(42)
    layer_type = DeepseekV41DSparkDecoderLayer if draft else DeepseekV41DecoderLayer
    first, second = (_cross_layer_fixture(layer_type, idx) for idx in range(2))
    states = torch.randn(3, 4, 1024, dtype=torch.bfloat16)
    positions = torch.arange(3)
    pre = torch.rand(3, 4)
    if layout == "sp":
        # Rank 1 owns two real rows and one padding row in a five-token TP2 batch.
        first.use_sequence_parallel = second.use_sequence_parallel = True
        first.mlp.tp_size = second.mlp.tp_size = 2
        positions = torch.arange(5)
        monkeypatch.setattr(
            deepseek_v41_module, "sp_all_gather", lambda local: torch.cat((torch.zeros_like(local), local))
        )
        monkeypatch.setattr(
            deepseek_v41_module, "sp_reduce_scatter", lambda full: torch.cat((full[3:], torch.zeros_like(full[:1])))
        )
    elif layout == "pcp":
        first.use_pcp = second.use_pcp = not draft
        positions = torch.tensor([4, 0, 2])
        states = states[[2, 0, 1]]
    elif layout == "tp":
        first.mlp.tp_size = second.mlp.tp_size = 2

    native = MagicMock(side_effect=_mega_mhc_reference)
    monkeypatch.setattr(deepseek_v41_module, "mega_mhc", native)
    first.use_deepgemm_mega_mhc = second.use_deepgemm_mega_mhc = False
    residual_ref, pre_ref = first(positions, states, pre)
    output_ref, final_pre_ref = second(positions, residual_ref, pre_ref)
    first.use_deepgemm_mega_mhc = second.use_deepgemm_mega_mhc = True
    first.hc_post.reset_mock()
    second.hc_pre.reset_mock()
    native.reset_mock()

    state = deepseek_v41_module.DecoderMHCState()
    residual, next_pre = first(positions, states, pre, next_layer=second, mhc_state=state)
    assert state.attention_inputs is not None
    output, final_pre = second(positions, residual, next_pre, mhc_state=state)

    for actual, expected in (
        (residual, residual_ref),
        (next_pre, pre_ref),
        (output, output_ref),
        (final_pre, final_pre_ref),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert state.attention_inputs is None
    assert native.call_count == 3
    cross_args = native.call_args_list[1].args
    assert cross_args[2] is next_pre
    assert cross_args[5] is second.hc_attn_fn
    assert cross_args[8] is second.input_layernorm.weight
    first.hc_post.assert_not_called()
    second.hc_pre.assert_not_called()
    assert list(first._modules) == ["input_layernorm", "post_attention_layernorm"]

    if not draft and layout == "local":
        model = SimpleNamespace(
            layers=[first, second],
            decoder_replay_start=0,
            end_layer=2,
            aux_hidden_state_layers=(1,),
            use_sequence_parallel=False,
        )
        native.reset_mock()
        replay_outputs = deepseek_v41_module.DeepseekV41Model._run_replay_layers(model, states, pre, positions, None)
        expected = (output_ref, final_pre_ref, residual_ref.mean(dim=1))
        for actual, reference in zip(replay_outputs, expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert native.call_count == 3


def test_cross_layer_mega_mhc_carry_is_local_to_compiled_forward(monkeypatch):
    # Dynamo initializes accelerator streams even though this test only uses CPU tensors.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    class Attention(torch.nn.Module):
        def forward(self, positions, value, scaling):
            return value

    class MLP(torch.nn.Module):
        def forward(self, value, **kwargs):
            return value * 0.25

    first, second = (_cross_layer_fixture(DeepseekV41DecoderLayer, idx) for idx in range(2))
    for layer in (first, second):
        layer.self_attn = Attention()
        layer.mlp = MLP()
        layer.hc_pre = layer.hc_pre.side_effect
        layer.hc_post = hc_post_reference
    monkeypatch.setattr(deepseek_v41_module, "mega_mhc", _mega_mhc_reference)

    def stack(positions, hidden, pre):
        state = deepseek_v41_module.DecoderMHCState()
        hidden, pre = first(positions, hidden, pre, next_layer=second, mhc_state=state)
        return second(positions, hidden, pre, mhc_state=state)

    compiled = torch.compile(stack, fullgraph=True, backend="eager")
    for _ in range(2):
        positions = torch.arange(3)
        hidden, pre = torch.randn(3, 4, 1024).bfloat16(), torch.rand(3, 4)
        torch.testing.assert_close(compiled(positions, hidden, pre), stack(positions, hidden, pre), rtol=0, atol=0)


@pytest.mark.parametrize("boundary", ["engram", "disabled", "dtype", "none"])
def test_cross_layer_mega_mhc_falls_back_at_unsupported_boundary(monkeypatch, boundary):
    first, second = (_cross_layer_fixture(DeepseekV41DecoderLayer, idx) for idx in range(2))
    match boundary:
        case "engram":
            second.engram = torch.nn.Identity()
        case "disabled":
            second.use_deepgemm_mega_mhc = False
        case "dtype":
            second.input_layernorm.float()
        case "none":
            second = None
    states = torch.rand(2, 4, 1024, dtype=torch.bfloat16)
    pre = torch.rand(2, 4)
    collapsed = states[:, 0, :]
    native = MagicMock(return_value=(states, collapsed, pre, torch.eye(4).repeat(2, 1, 1), pre))
    monkeypatch.setattr(deepseek_v41_module, "mega_mhc", native)
    state = deepseek_v41_module.DecoderMHCState()
    first(torch.arange(2), states, pre, next_layer=second, mhc_state=state)
    assert state.attention_inputs is None
    native.assert_called_once()
    first.hc_post.assert_called_once()


@pytest.mark.parametrize("layout", ["local", "tp", "sp", "pcp", "empty"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cross_layer_mega_mhc_accepts_optional_fused_ffn_without_repeating_mlp(monkeypatch, enabled, layout):
    first, second = (_cross_layer_fixture(DeepseekV41DecoderLayer, idx) for idx in range(2))
    rows = 0 if layout == "empty" else 2
    states = torch.rand(rows, 4, 1024, dtype=torch.bfloat16)
    pre = torch.rand(rows, 4)
    bf16_input = states[:, 0, :]
    moe_output = states[:, 1, :]
    comb = torch.eye(4).repeat(rows, 1, 1)
    native = MagicMock(return_value=(states, bf16_input, pre, comb, pre))
    monkeypatch.setattr(deepseek_v41_module, "mega_mhc", native)

    class FusedMLP(torch.nn.Module):
        tp_size = 1

        def forward_after_mega_mhc(self, *args, **kwargs):
            return invoke_fused(*args, **kwargs)

        def forward(self, *args, **kwargs):
            return invoke_mlp(*args, **kwargs)

    invoke_fused = MagicMock(return_value=(states, moe_output, pre, comb, pre) if enabled else None)
    invoke_mlp = MagicMock(return_value=moe_output)
    first.mlp = FusedMLP()
    if layout == "tp":
        first.mlp.tp_size = 2
    elif layout == "pcp":
        first.use_pcp = True
    elif layout == "sp":
        first.use_sequence_parallel = True
        monkeypatch.setattr(deepseek_v41_module, "sp_all_gather", lambda x: x)
        monkeypatch.setattr(deepseek_v41_module, "sp_reduce_scatter", lambda x: x)
    ids = torch.arange(rows)
    state = deepseek_v41_module.DecoderMHCState()
    first(torch.arange(rows), states, pre, input_ids=ids, next_layer=second, mhc_state=state)

    if layout == "local":
        invoke_fused.assert_called_once()
        assert invoke_fused.call_args.kwargs["input_ids"] is ids
        assert invoke_fused.call_args.args[5] is first.hc_ffn_fn
    else:
        invoke_fused.assert_not_called()
    used_fused = enabled and layout == "local"
    assert invoke_mlp.call_count == (0 if used_fused else 1)
    assert native.call_count == (1 if used_fused else 2)
    assert native.call_args.args[0] is moe_output
    assert native.call_args.args[5] is second.hc_attn_fn
    assert state.attention_inputs is not None


@pytest.mark.parametrize("draft", [False, True])
def test_mega_mhc_ffn_uses_layer_layout_after_model_tag_exits(monkeypatch, draft):
    from vllm.compilation.backends import set_model_tag

    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkDecoderLayer

    runtime = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8, use_sequence_parallel_moe=False),
        cache_config=None,
        quant_config=None,
    )
    config = SimpleNamespace(
        hidden_size=1024,
        rope_parameters={"original_max_position_embeddings": 4096},
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_sinkhorn_iters=3,
        hc_eps=1e-6,
    )
    layer_type = DeepseekV41DSparkDecoderLayer if draft else DeepseekV41DecoderLayer
    mlp = MagicMock(tp_size=1)
    monkeypatch.setattr(layer_type, "attention_cls", MagicMock())
    monkeypatch.setattr(deepseek_v41_module, "DeepseekV41MoE", MagicMock(return_value=mlp))
    monkeypatch.setattr(deepseek_v41_module, "RMSNorm", torch.nn.RMSNorm)
    monkeypatch.setattr(deepseek_v41_module, "supports_deepgemm_mega_mhc", lambda: True)
    monkeypatch.setattr(deepseek_v41_module, "_uses_masked_mc2_graph", lambda *_: False)
    with set_model_tag("dspark_head") if draft else nullcontext():
        layer = layer_type(runtime, "mtp.0" if draft else "layers.0", config=config, is_draft_layer=draft)

    layer.bfloat16()
    residual = torch.zeros(2, 4, 1024, dtype=torch.bfloat16)
    x = residual[:, 0, :]
    mixes = deepseek_v41_module.MHCMixes(torch.ones(2, 4), torch.ones(2, 4), torch.eye(4).repeat(2, 1, 1))
    outputs = (residual, x, mixes.post, mixes.comb, mixes.pre)
    mlp.forward_after_mega_mhc.return_value = outputs
    fallback = MagicMock(return_value=outputs)
    monkeypatch.setattr(deepseek_v41_module, "mega_mhc", fallback)
    layer._forward_ffn(x, residual, mixes, input_ids=None)
    assert layer.prefill_context_parallel_size == 8
    assert mlp.forward_after_mega_mhc.call_count == (1 if draft else 0)
    assert fallback.call_count == (0 if draft else 1)


def test_v41_hc_pre_dispatches_fused_operator_with_pre_mix():
    layer = _layer()
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 32, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(2, 4, dtype=torch.float32)
    expected = (
        torch.randn(2, 8, dtype=torch.bfloat16),
        torch.randn(2, 4),
        torch.randn(2, 4, 4),
        torch.randn(2, 4),
    )

    with patch.object(
        torch.ops._C_ascend,
        "npu_hc_pre_v3",
        create=True,
        return_value=expected,
    ) as op:
        actual = layer.hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    assert actual is expected
    op.assert_called_once_with(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
        hc_mult=4,
        hc_sinkhorn_iters=3,
        norm_eps=1e-6,
        hc_eps=1e-6,
    )


def test_v41_forward_threads_pre_mix_through_fused_hc_pre():
    layer = _layer()
    hidden_states = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    incoming_pre = torch.randn(2, 4, dtype=torch.float32)
    attn_pre = torch.randn(2, 4, dtype=torch.float32)
    ffn_pre = torch.randn(2, 4, dtype=torch.float32)
    post = torch.randn(2, 4, dtype=torch.float32)
    comb = torch.randn(2, 4, 4, dtype=torch.float32)
    collapsed = torch.randn(2, 8, dtype=torch.bfloat16)
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_pre = MagicMock(
        side_effect=[
            (collapsed, post, comb, attn_pre),
            (collapsed, post, comb, ffn_pre),
        ]
    )
    layer.input_layernorm = MagicMock(side_effect=lambda value: value)
    normalized = torch.randn_like(collapsed)
    layer.post_attention_layernorm = MagicMock(return_value=normalized)
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling: value)
    layer.mlp = MagicMock(side_effect=lambda value, **_kwargs: value)
    layer.hc_post = MagicMock(side_effect=lambda _x, residual, _post, _comb: residual)

    input_ids = torch.tensor([11, 22])
    output, next_pre = layer.forward(torch.arange(2), hidden_states, incoming_pre, input_ids=input_ids)

    assert output is hidden_states
    assert next_pre is ffn_pre
    assert layer.hc_pre.call_args_list[0].args[-1] is incoming_pre
    assert layer.hc_pre.call_args_list[1].args[-1] is attn_pre
    layer.post_attention_layernorm.assert_called_once_with(collapsed)
    layer.mlp.assert_called_once_with(
        normalized,
        input_ids=input_ids,
        already_sequence_parallel=False,
    )


@pytest.mark.parametrize("o_proj_owns_rs", [False, True], ids=["decoder_rs", "o_proj_mmrs"])
def test_v41_forward_gathers_attention_and_keeps_moe_sharded(monkeypatch, o_proj_owns_rs):
    layer = _layer()
    layer.use_sequence_parallel = True
    layer.fuse_o_proj_mm_reduce_scatter = o_proj_owns_rs
    hidden_states = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    collapsed = torch.randn(2, 8, dtype=torch.bfloat16)
    gathered = torch.randn(4, 8, dtype=torch.bfloat16)
    attn_shard = torch.randn(2, 8, dtype=torch.bfloat16)
    post = torch.randn(2, 4, dtype=torch.float32)
    comb = torch.randn(2, 4, 4, dtype=torch.float32)
    pre = torch.randn(2, 4, dtype=torch.float32)
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_pre = MagicMock(side_effect=[(collapsed, post, comb, pre)] * 2)
    layer.input_layernorm = MagicMock(side_effect=lambda value: value)
    layer.post_attention_layernorm = MagicMock(return_value=collapsed)
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling: attn_shard if o_proj_owns_rs else value)
    layer.mlp = MagicMock(side_effect=lambda value, **_kwargs: value)
    layer.hc_post = MagicMock(side_effect=lambda _x, residual, _post, _comb: residual)
    all_gather = MagicMock(return_value=gathered)
    reduce_scatter = MagicMock(return_value=attn_shard)
    monkeypatch.setattr(deepseek_v41_module, "sp_all_gather", all_gather)
    monkeypatch.setattr(deepseek_v41_module, "sp_reduce_scatter", reduce_scatter)

    layer.forward(torch.arange(4), hidden_states, pre, input_ids=torch.tensor([1, 2]))

    all_gather.assert_called_once_with(collapsed)
    torch.testing.assert_close(layer.self_attn.call_args.args[1], gathered)
    if o_proj_owns_rs:
        reduce_scatter.assert_not_called()
    else:
        reduce_scatter.assert_called_once()
        torch.testing.assert_close(reduce_scatter.call_args.args[0], gathered)
    assert layer.hc_post.call_args_list[0].args[0] is attn_shard
    assert layer.mlp.call_args.kwargs["already_sequence_parallel"] is True


def test_v41_hc_reference_supports_hidden_size_5120():
    torch.manual_seed(7)
    layer = _layer()
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * 5120, dtype=torch.float32) / 5120
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)

    pre, post, comb = hc_mixes_reference(layer, x, hc_fn, hc_scale, hc_base)
    y = layer.hc_collapse(x, pre)

    assert y.shape == (2, 5120)
    assert y.dtype == torch.bfloat16
    assert post.shape == (2, 4)
    assert post.dtype == torch.float32
    assert comb.shape == (2, 4, 4)
    assert comb.dtype == torch.float32
    torch.testing.assert_close(comb.sum(-2), torch.ones(2, 4), atol=2e-5, rtol=2e-5)

    restored = hc_post_reference(y, x, post, comb)
    assert restored.shape == x.shape
    assert restored.dtype == x.dtype


def test_v41_hc_post_matches_reference_equation():
    torch.manual_seed(11)
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)

    actual = hc_post_reference(x, residual, post, comb)
    expected = (post.unsqueeze(-1) * x.unsqueeze(-2) + (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=-3)).to(
        x.dtype
    )
    torch.testing.assert_close(actual, expected)


def test_v41_hc_post_dispatches_fused_operator_with_batch_dimension():
    layer = _layer()
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)
    expected = torch.randn_like(residual).unsqueeze(0)

    with patch.object(
        torch.ops._C_ascend,
        "npu_hc_post",
        create=True,
        return_value=expected,
    ) as op:
        actual = layer.hc_post(x, residual, post, comb)

    torch.testing.assert_close(actual, expected.squeeze(0))
    op.assert_called_once()
    for actual_arg, expected_arg in zip(
        op.call_args.args,
        (
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post.unsqueeze(0),
            comb.unsqueeze(0),
        ),
    ):
        torch.testing.assert_close(actual_arg, expected_arg)


def test_v41_delivered_hc_pre_pads_weight_and_uses_delayed_mix():
    torch.manual_seed(13)
    layer = _layer()
    layer.mhc_delivered = True
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * 5120, dtype=torch.float32) / 5120
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(2, 4, dtype=torch.float32)
    delivered_y = torch.randn(2, 7168, dtype=torch.bfloat16)
    delivered = (
        delivered_y,
        torch.ones(2, 4),
        torch.zeros(2, 16),
        torch.ones(2, 4),
    )

    with patch.object(deepseek_v41_module.DeviceOperator, "mhc_pre_v41", return_value=delivered) as op:
        y, post, comb, pre = layer.hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    actual_x, actual_fn, actual_scale, actual_base, actual_mult, actual_iters, actual_norm, actual_hc = (
        op.call_args.args
    )
    assert actual_x.shape == (2, 4, 7168)
    assert actual_fn.shape == (24, 4 * 7168)
    blocks = actual_fn.view(24, 4, 7168)
    fold = (5120 / 7168) ** 0.5
    torch.testing.assert_close(blocks[:, :, :5120], hc_fn.view(24, 4, 5120) * fold)
    assert torch.count_nonzero(blocks[:, :, 5120:]) == 0
    assert actual_scale is hc_scale and actual_base is hc_base
    assert (actual_mult, actual_iters, actual_norm, actual_hc) == (4, 20, 1e-6, 1e-6)
    torch.testing.assert_close(y, DeepseekV41DecoderLayer.hc_collapse(x, pre_mix))
    assert y.dtype == x.dtype
    assert post is delivered[1] and comb is delivered[2] and pre is delivered[3]

    # Without a pre_mix handoff the operator's collapsed output is sliced back
    # to the model's native width.
    with patch.object(
        deepseek_v41_module.DeviceOperator,
        "mhc_pre_v41",
        return_value=(delivered_y, delivered[1], delivered[2], delivered[3]),
    ):
        collapsed, *_ = layer.hc_pre(x, hc_fn, hc_scale, hc_base)
    torch.testing.assert_close(collapsed, delivered_y[:, :5120])


def test_v41_delivered_hc_pre_refills_padded_weight_cache_in_place():
    torch.manual_seed(17)
    layer = _layer()
    layer.mhc_delivered = True
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * 5120, dtype=torch.float32) / 5120
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    delivered = (torch.zeros(2, 7168, dtype=torch.bfloat16), torch.ones(2, 4), torch.zeros(2, 16), torch.ones(2, 4))

    with patch.object(deepseek_v41_module.DeviceOperator, "mhc_pre_v41", return_value=delivered) as op:
        layer.hc_pre(x, hc_fn, hc_scale, hc_base)
        first_padded = op.call_args.args[1]
        hc_fn.add_(0.5)
        # Before reset the cache keeps its fixed graph address and stale values.
        layer.hc_pre(x, hc_fn, hc_scale, hc_base)
        assert op.call_args.args[1] is first_padded
        torch.testing.assert_close(
            first_padded.view(24, 4, 7168)[:, :, :5120],
            (hc_fn - 0.5).view(24, 4, 5120) * (5120 / 7168) ** 0.5,
        )
        # Reset refreshes the snapshot in place for the next graph replay.
        layer.reset_hc_pre_cache()
        layer.hc_pre(x, hc_fn, hc_scale, hc_base)
        second_padded = op.call_args.args[1]
        assert second_padded is first_padded
        torch.testing.assert_close(
            second_padded.view(24, 4, 7168)[:, :, :5120],
            hc_fn.view(24, 4, 5120) * (5120 / 7168) ** 0.5,
        )


def test_v41_delivered_hc_post_uses_delivered_operator():
    layer = _layer()
    layer.mhc_delivered = True
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)

    with patch.object(deepseek_v41_module.DeviceOperator, "mhc_post_v41", return_value=residual) as op:
        actual = layer.hc_post(x, residual, post, comb)

    assert actual is residual
    op.assert_called_once_with(x, residual, post, comb)


def test_v41_delivered_hc_pre_falls_back_to_reference(monkeypatch):
    torch.manual_seed(19)
    layer = _layer()
    layer.mhc_delivered = True
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 32, dtype=torch.float32) / 8
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)

    with patch.object(
        deepseek_v41_module.DeviceOperator, "mhc_pre_v41", side_effect=RuntimeError("mhc_pre_sinkhorn unavailable")
    ):
        actual = layer.hc_pre(x, hc_fn, hc_scale, hc_base)

    expected = deepseek_v41_module._hc_pre_torch(
        x, hc_fn, hc_scale, hc_base, None, 4, layer.hc_sinkhorn_iters, layer.norm_eps, layer.hc_eps
    )
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(actual_value, expected_value)


def test_v41_dspark_propagates_delayed_mix_and_collapses_final_stream():
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.hc_mult = 2
    model.needs_moe_input_ids = False
    model.decoder_replay_layers = None
    model.use_sequence_parallel_moe = False
    model.embed_tokens = torch.nn.Embedding(4, 3)
    seen = []

    class Layer(torch.nn.Module):
        hc_collapse = staticmethod(DeepseekV41DecoderLayer.hc_collapse)

        def forward(self, positions, hidden, pre_mix, llama_4_scaling=None, input_ids=None, **kwargs):
            seen.append(pre_mix.clone())
            return hidden + 1, pre_mix.flip(-1)

    model.layers = torch.nn.ModuleDict({"40": Layer(), "41": Layer(), "42": Layer()})
    ids = torch.tensor([0, 1])
    result = model(ids, torch.tensor([2, 3]))
    torch.testing.assert_close(result, model.embed_tokens(ids) + 3)
    assert [x[0].tolist() for x in seen] == [[1, 0], [0, 1], [1, 0]]


def test_v41_target_emits_input_residual_for_selected_aux_layers():
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.decoder_replay_layers = None
    model.hc_mult = 2
    model.start_layer = 0
    model.end_layer = 3
    model.decoder_replay_start = 3
    model.decoder_replay_layers = None
    model.use_sequence_parallel = False
    model.needs_moe_input_ids = False
    model.embed_tokens = torch.nn.Embedding(4, 3)
    model.norm = torch.nn.Identity()
    model.shared_attention_state = MagicMock()
    # forward reads the MTP buffer (None = collapse locally), which __init__
    # normally allocates; the __new__-built fixture skips that.
    model._mtp_hidden_buffer = None
    model._set_aux_hidden_state_layers((0, 2))

    class Layer(torch.nn.Module):
        hc_collapse = staticmethod(DeepseekV41DecoderLayer.hc_collapse)

        def __init__(self, idx):
            super().__init__()
            self.layer_idx = idx
            self.engram = None

        def forward(self, positions, hidden, pre_mix, scaling, input_ids=None, **kwargs):
            return hidden + 1, pre_mix

    model.layers = torch.nn.ModuleList([Layer(i) for i in range(3)])
    ids = torch.tensor([0, 1])
    with patch(
        "vllm_ascend.models.deepseek_v41.model.get_pp_group",
        return_value=MagicMock(is_first_rank=True, is_last_rank=True),
    ):
        output, aux = model.forward(
            ids,
            torch.tensor([0, 1]),
            None,
            engram_lookups={},
            engram_mask=torch.empty(0, dtype=torch.bool),
        )
    embedded = model.embed_tokens(ids)
    torch.testing.assert_close(output, embedded + 3)
    assert len(aux) == 2
    torch.testing.assert_close(aux[0], embedded)
    torch.testing.assert_close(aux[1], embedded + 2)


def test_v41_dspark_decoder_uses_draft_experts_instead_of_target_config():
    from contextlib import ExitStack
    from types import SimpleNamespace

    import vllm_ascend.models.deepseek_v41.dspark as shared
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    draft = SimpleNamespace(
        hc_mult=4,
        hidden_size=8,
        head_dim=4,
        dspark_block_size=5,
        dspark_markov_rank=4,
        num_nextn_predict_layers=3,
        dspark_target_layer_ids=[37, 38, 39],
        num_hidden_layers=40,
        vocab_size=16,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        n_routed_experts=128,
        num_experts_per_tok=3,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(n_routed_experts=384), dtype=torch.float16),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        speculative_config=SimpleNamespace(
            prefill_context_kv_only=False, draft_model_config=SimpleNamespace(hf_text_config=draft)
        ),
        quant_config=None,
    )

    def make_layer(*args, **kwargs):
        layer = torch.nn.Module()
        layer.mlp = SimpleNamespace(gate=SimpleNamespace(tid2eid=None, bias_vl=None))
        layer.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=MagicMock())))
        return layer

    factory = MagicMock(side_effect=make_layer)
    with ExitStack() as stack:
        for name in (
            "VocabParallelEmbedding",
            "ColumnParallelLinear",
            "MergedColumnParallelLinear",
            "RMSNorm",
            "DSparkMarkovHead",
            "DSparkConfidenceHead",
        ):
            stack.enter_context(patch.object(shared, name, side_effect=lambda *args, **kwargs: torch.nn.Identity()))
        stack.enter_context(patch.object(shared, "DeepseekV41DSparkDecoderLayer", factory))
        model = DeepseekV41DSparkModel(vllm_config=config)
    assert len(model.layers) == factory.call_count == 3
    for call in factory.call_args_list:
        assert call.kwargs["config"] is draft
        assert call.kwargs["config"].n_routed_experts == 128
        assert call.kwargs["is_draft_layer"]
    assert config.model_config.hf_config.n_routed_experts == 384
