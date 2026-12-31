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
from vllm.model_executor.models.utils import PPMissingLayer

from tests.deepseek_v41_utils import hc_mixes_reference, hc_post_reference
from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.models.deepseek_v41 import mega_mhc as mhc_ops
from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module
from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer, DeepseekV41MoE, MHCMixes


@pytest.fixture(autouse=True)
def base_device(monkeypatch):
    monkeypatch.setattr(BaseDeviceAdaptor, "_hc_post_pre_norm", None)
    monkeypatch.setattr(A5DeviceAdaptor, "_mega_mhc_ops", None)
    monkeypatch.setattr(deepseek_v41_module, "DeviceOperator", BaseDeviceAdaptor)
    monkeypatch.setattr("vllm_ascend.utils.enable_custom_op", lambda: True)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", None, raising=False)


@pytest.fixture
def a5_device(base_device, monkeypatch):
    monkeypatch.setattr(deepseek_v41_module, "DeviceOperator", A5DeviceAdaptor)


def _layer(layer_cls=DeepseekV41DecoderLayer) -> DeepseekV41DecoderLayer:
    layer = layer_cls.__new__(layer_cls)
    torch.nn.Module.__init__(layer)
    layer.hc_mult = 4
    layer.hc_sinkhorn_iters = 3
    layer.norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer._is_disaggregated_pd = False
    layer.use_deepgemm_mega_mhc = False
    layer.use_pcp = False
    layer.engram = None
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
    layer._is_disaggregated_pd = False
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
        spec=["tp_size", "needs_fp32_router_input"],
        needs_fp32_router_input=False,
        side_effect=lambda value, **_kwargs: (value.float() * 0.1).bfloat16(),
        tp_size=1,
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
@pytest.mark.usefixtures("a5_device")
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
    monkeypatch.setattr(mhc_ops, "mega_mhc", native)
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


@pytest.mark.usefixtures("a5_device")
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
    monkeypatch.setattr(mhc_ops, "mega_mhc", _mega_mhc_reference)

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
@pytest.mark.usefixtures("a5_device")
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
    monkeypatch.setattr(mhc_ops, "mega_mhc", native)
    state = deepseek_v41_module.DecoderMHCState()
    first(torch.arange(2), states, pre, next_layer=second, mhc_state=state)
    assert state.attention_inputs is None
    native.assert_called_once()
    first.hc_post.assert_called_once()


@pytest.mark.usefixtures("a5_device")
def test_cross_layer_a5_packed_qkv_preserves_activation_and_scale(monkeypatch):
    layer = _cross_layer_fixture(DeepseekV41DecoderLayer, 1)
    residual = torch.randn(2, 4, 1024, dtype=torch.bfloat16)
    x = residual[:, 0]
    mixes = MHCMixes(torch.rand(2, 4), torch.rand(2, 4), torch.rand(2, 4, 4))
    activation, scale = torch.empty_like(x), torch.rand(2)
    plain = MagicMock(return_value=(residual, x, mixes.post, mixes.comb, mixes.pre))
    packed = MagicMock(return_value=(residual, x, mixes.post, mixes.comb, mixes.pre, activation, scale))
    monkeypatch.setattr(mhc_ops, "mega_mhc", plain)
    monkeypatch.setattr(mhc_ops, "mega_mhc_qkv", packed)
    layer._forward_ffn(x, residual, mixes, input_ids=None)
    plain.assert_called_once()
    # The cross-layer boundary should reuse both functions resolved at the FFN boundary.
    monkeypatch.delattr(mhc_ops, "mega_mhc_qkv")
    monkeypatch.setattr(layer, "_can_emit_packed_attention_input", lambda _: True)
    state = deepseek_v41_module.DecoderMHCState()
    assert layer._prepare_cross_layer_input(x, residual, mixes, state, layer.hc_post) is residual
    packed.assert_called_once()
    assert packed.call_args.args[5] is layer.hc_attn_fn
    assert state.attention_inputs == (x, mixes)
    assert state.attention_qkv == (activation, scale)
    layer.hc_post.assert_not_called()


@pytest.mark.parametrize("layout", ["local", "tp", "sp", "pcp", "empty"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.usefixtures("a5_device")
def test_cross_layer_mega_mhc_accepts_optional_fused_ffn_without_repeating_mlp(monkeypatch, enabled, layout):
    first, second = (_cross_layer_fixture(DeepseekV41DecoderLayer, idx) for idx in range(2))
    rows = 0 if layout == "empty" else 2
    states = torch.rand(rows, 4, 1024, dtype=torch.bfloat16)
    pre = torch.rand(rows, 4)
    bf16_input = states[:, 0, :]
    moe_output = states[:, 1, :]
    comb = torch.eye(4).repeat(rows, 1, 1)
    native = MagicMock(return_value=(states, bf16_input, pre, comb, pre))
    monkeypatch.setattr(mhc_ops, "mega_mhc", native)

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
    image_mask = ids == 0
    state = deepseek_v41_module.DecoderMHCState(image_token_mask=image_mask)
    first(torch.arange(rows), states, pre, input_ids=ids, next_layer=second, mhc_state=state)

    if layout in ("local", "pcp"):
        invoke_fused.assert_called_once()
        assert invoke_fused.call_args.kwargs["input_ids"] is ids
        assert invoke_fused.call_args.kwargs["image_token_mask"] is image_mask
        assert invoke_fused.call_args.args[5] is first.hc_ffn_fn
    else:
        invoke_fused.assert_not_called()
    used_fused = enabled and layout in ("local", "pcp")
    assert invoke_mlp.call_count == (0 if used_fused else 1)
    assert native.call_count == (1 if used_fused else 2)
    assert native.call_args.args[0] is moe_output
    assert native.call_args.args[5] is second.hc_attn_fn
    assert state.attention_inputs is not None


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.usefixtures("a5_device")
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
    monkeypatch.setattr(mhc_ops, "mega_mhc", fallback)
    ids = torch.tensor([1, 2])
    image_mask = torch.tensor([True, False])
    layer._forward_ffn(x, residual, mixes, input_ids=ids, image_token_mask=image_mask)
    assert layer.prefill_context_parallel_size == 8
    assert layer.use_pcp is (not draft)
    mlp.forward_after_mega_mhc.assert_called_once()
    assert mlp.forward_after_mega_mhc.call_args.kwargs["input_ids"] is ids
    assert mlp.forward_after_mega_mhc.call_args.kwargs["image_token_mask"] is image_mask
    fallback.assert_not_called()


@pytest.mark.parametrize("rows", [1, 0], ids=["one_row_dummy", "zero_rows"])
@pytest.mark.usefixtures("a5_device")
def test_pcp_empty_rank_routes_dummy_row_to_fused_ffn_and_falls_back_on_zero_rows(monkeypatch, rows):
    layer = _cross_layer_fixture(DeepseekV41DecoderLayer, 0)
    layer.use_pcp = True
    x = torch.zeros(rows, 1024, dtype=torch.bfloat16)
    residual = torch.zeros(rows, 4, 1024, dtype=torch.bfloat16)
    pre = torch.ones(rows, 4)
    post = torch.ones(rows, 4)
    comb = torch.eye(4).repeat(rows, 1, 1)
    mixes = MHCMixes(pre=pre, post=post, comb=comb)
    ids = torch.zeros(rows, dtype=torch.int64)
    image_mask = torch.zeros(rows, dtype=torch.bool)
    fused_output = (residual, x, post, comb, pre)
    invoke_fused = MagicMock(return_value=fused_output)
    invoke_mlp = MagicMock(return_value=x)
    fallback = MagicMock(return_value=fused_output)
    monkeypatch.setattr(mhc_ops, "mega_mhc", fallback)

    class FusedMLP(torch.nn.Module):
        tp_size = 1
        needs_fp32_router_input = False

        def forward_after_mega_mhc(self, *args, **kwargs):
            return invoke_fused(*args, **kwargs)

        def forward(self, *args, **kwargs):
            return invoke_mlp(*args, **kwargs)

    layer.mlp = FusedMLP()
    out_residual, out_x, out_mixes = layer._forward_ffn(x, residual, mixes, input_ids=ids, image_token_mask=image_mask)
    assert out_residual is residual
    assert out_x is x
    assert out_mixes == mixes
    if rows == 1:
        invoke_fused.assert_called_once()
        assert invoke_fused.call_args.args[0] is x
        assert invoke_fused.call_args.kwargs["input_ids"] is ids
        assert invoke_fused.call_args.kwargs["image_token_mask"] is image_mask
        invoke_mlp.assert_not_called()
        fallback.assert_not_called()
    else:
        invoke_fused.assert_not_called()
        fallback.assert_called_once()
        invoke_mlp.assert_called_once()


@pytest.mark.parametrize(
    ("kept_rows", "expected_ids", "expected_mask"),
    [
        ([1, 3], [101, 103, 0], [True, False, False]),
        ([], [0, 0, 0], [False, False, False]),
    ],
    ids=["compacted_with_padding", "empty_pcp_rank_zero_padded"],
)
@pytest.mark.usefixtures("a5_device")
def test_pcp_swa_bounded_replay_preserves_image_token_mask_in_fused_ffn(
    monkeypatch, kept_rows, expected_ids, expected_mask
):
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers

    layer = _cross_layer_fixture(DeepseekV41DecoderLayer, 0)
    layer.use_pcp = True
    seen: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class FusedMLP(torch.nn.Module):
        tp_size = 1
        needs_fp32_router_input = False

        def forward_after_mega_mhc(self, x, residual, pre, post, comb, *args, input_ids=None, image_token_mask=None):
            seen.append((x, input_ids, image_token_mask))
            return residual, x, post, comb, pre

        def forward(self, *args, **kwargs):
            raise AssertionError("PCP replay should route through forward_after_mega_mhc")

    layer.mlp = FusedMLP()
    fallback = MagicMock()
    monkeypatch.setattr(mhc_ops, "mega_mhc", fallback)

    model = SimpleNamespace(
        layers=[layer],
        decoder_replay_start=0,
        end_layer=1,
        aux_hidden_state_layers=(),
        use_sequence_parallel=False,
    )
    replay = AscendDecoderReplayLayers(
        window=2,
        run_layers=lambda *args: deepseek_v41_module.DeepseekV41Model._run_replay_layers(model, *args),
        row_buffers=[],
    )
    replay.context_factory = nullcontext
    replay.rows = torch.tensor(kept_rows, dtype=torch.int64)
    replay.num_actual_rows = len(kept_rows)
    replay.num_padded_rows = 3

    hidden_states = torch.randn(4, 4, 1024, dtype=torch.bfloat16)
    pre_mix = torch.rand(4, 4)
    positions = torch.arange(4)
    input_ids = torch.tensor([100, 101, 102, 103], dtype=torch.int64)
    image_token_mask = torch.tensor([False, True, True, False], dtype=torch.bool)

    out_hidden, out_pre = replay.forward(
        hidden_states,
        pre_mix,
        positions,
        input_ids,
        num_late_aux=0,
        image_token_mask=image_token_mask,
    )

    assert len(seen) == 1
    fused_x, fused_ids, fused_mask = seen[0]
    assert fused_x.shape == (3, 1024)
    assert fused_ids.tolist() == expected_ids
    assert fused_mask.dtype == torch.bool
    assert fused_mask.tolist() == expected_mask
    fallback.assert_not_called()
    assert out_hidden.shape == hidden_states.shape
    assert out_pre.shape == pre_mix.shape


@pytest.mark.parametrize("is_hash_layer", [True, False], ids=["hash_layer", "non_hash_layer"])
@pytest.mark.usefixtures("a5_device")
def test_pcp_hash_layer_skips_prequantized_mx_in_fused_ffn(monkeypatch, is_hash_layer):
    """Verify PCP>1 hash layers fall back safely without borrowing prequantized MX buffers."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from vllm_ascend.ops.fused_moe import deepgemm_mega_moe, fused_moe, routed_experts

    layer = _cross_layer_fixture(DeepseekV41DecoderLayer, 0)
    layer.use_pcp = True
    hidden_size = 1024
    experts, topk = 384, 6
    x = torch.randn(2, hidden_size, dtype=torch.bfloat16)
    residual = torch.randn(2, 4, hidden_size, dtype=torch.bfloat16)
    pre = torch.rand(2, 4)
    post = torch.rand(2, 4)
    comb = torch.eye(4).repeat(2, 1, 1)
    mixes = MHCMixes(pre=pre, post=post, comb=comb)
    input_ids = torch.tensor([11, 22], dtype=torch.int64)
    image_mask = torch.tensor([True, False], dtype=torch.bool)
    mx = (
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty((2, hidden_size // 64), dtype=torch.int16),
    )

    backend = object.__new__(deepgemm_mega_moe.DeepGemmExperts)
    backend.num_logical_experts = experts
    backend.topk = topk
    backend.hidden = hidden_size
    backend.max_tokens = 16
    backend.mx_activation_output = MagicMock(return_value=mx)

    router = routed_experts.AscendFusedTopKRouter(
        top_k=topk,
        global_num_experts=experts,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.0,
        tid2eid=torch.zeros((32, topk), dtype=torch.int32) if is_hash_layer else None,
        bias_vl=torch.zeros(experts),
    )
    routed = SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        mix_placement=False,
        router=router,
        _deepgemm_mega_moe=backend,
        enable_npugraph_ex_static_kernel=False,
    )
    routed.can_use_mega_gate = routed_experts.AscendRoutedExperts.can_use_mega_gate.__get__(routed)

    gate = SimpleNamespace(
        weight=torch.ones((experts, hidden_size), dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(experts),
    )
    seen_runner_calls: list[dict[str, object]] = []
    seen_mhc_kwargs: list[dict[str, object]] = []

    class Runner:
        layer_name = "model.layers.0.mlp.experts"
        routed_experts = routed
        _megamoe_shared_expert_fused = True
        is_internal_router = True
        moe_config = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))
        mega_mhc_mx_output = fused_moe.AscendMoERunner.mega_mhc_mx_output

        def __init__(self, gate_obj):
            self.gate = gate_obj

        def __call__(self, hidden, router_logits, *, input_ids, prequantized_mx, image_token_mask):
            seen_runner_calls.append(
                {
                    "hidden": hidden,
                    "router_logits": router_logits,
                    "input_ids": input_ids,
                    "prequantized_mx": prequantized_mx,
                    "image_token_mask": image_token_mask,
                }
            )
            return hidden + 1

    runner = Runner(gate)

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.tp_size = 1
    moe.is_sequence_parallel = False
    moe.experts = runner
    layer.mlp = moe

    def fake_mega_mhc_into(
        x_arg,
        residual_arg,
        pre_arg,
        post_arg,
        comb_arg,
        *args,
        out_fp8=None,
        out_scale=None,
        out_fp4=None,
        out_fp4_scale=None,
    ):
        seen_mhc_kwargs.append(
            {
                "out_fp8": out_fp8,
                "out_scale": out_scale,
                "out_fp4": out_fp4,
                "out_fp4_scale": out_fp4_scale,
            }
        )
        return residual_arg.clone(), x_arg.clone(), post_arg.clone(), comb_arg.clone(), pre_arg.clone()

    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False))
    moe_ctx = SimpleNamespace(
        in_profile_run=False,
        moe_comm_type=routed_experts.MoECommType.FUSED_MC2,
        padded_num_tokens=8,
        draft_moe_comm_types={},
    )
    monkeypatch.setattr(deepseek_v41_module, "get_ascend_config", lambda: ascend_cfg)
    monkeypatch.setattr(deepseek_v41_module, "is_deepgemm_mega_moe_requested", lambda: True)
    monkeypatch.setattr(moe_runner, "get_layer_from_name", lambda name: runner)
    monkeypatch.setattr(mhc_ops, "mega_mhc_into", fake_mega_mhc_into)
    monkeypatch.setattr(fused_moe, "_EXTRA_CTX", moe_ctx)
    monkeypatch.setattr(routed_experts, "_EXTRA_CTX", moe_ctx)

    out_residual, out_x, out_mixes = layer._forward_ffn(
        x, residual, mixes, input_ids=input_ids, image_token_mask=image_mask
    )
    torch.testing.assert_close(out_residual, residual)
    torch.testing.assert_close(out_x, x + 1)
    torch.testing.assert_close(out_mixes.pre, pre)
    assert len(seen_mhc_kwargs) == 1
    assert len(seen_runner_calls) == 1
    torch.testing.assert_close(seen_runner_calls[0]["input_ids"], input_ids)
    torch.testing.assert_close(seen_runner_calls[0]["image_token_mask"], image_mask)
    if is_hash_layer:
        backend.mx_activation_output.assert_not_called()
        assert seen_mhc_kwargs[0]["out_fp8"] is None
        assert seen_mhc_kwargs[0]["out_scale"] is None
        assert seen_runner_calls[0]["prequantized_mx"] is None
    else:
        backend.mx_activation_output.assert_called_once()
        assert seen_mhc_kwargs[0]["out_fp8"] is mx[0]
        assert seen_mhc_kwargs[0]["out_scale"] is mx[1]
        assert seen_runner_calls[0]["prequantized_mx"] is mx


@pytest.mark.usefixtures("a5_device")
def test_pcp_fused_ffn_fx_capture_preserves_image_token_mask(monkeypatch):
    """Verify PCP>1 FX capture traces dsv41_mega_mhc_moe with image_token_mask intact."""
    from torch.fx.experimental.proxy_tensor import make_fx
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    layer = _cross_layer_fixture(DeepseekV41DecoderLayer, 0)
    hidden_size = 1024
    x = torch.randn(2, hidden_size, dtype=torch.bfloat16)
    residual = torch.randn(2, 4, hidden_size, dtype=torch.bfloat16)
    pre = torch.rand(2, 4)
    post = torch.rand(2, 4)
    comb = torch.eye(4).repeat(2, 1, 1)
    input_ids = torch.tensor([10, 20], dtype=torch.int64)
    image_mask = torch.tensor([False, True], dtype=torch.bool)
    mx = (
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty((2, hidden_size // 64), dtype=torch.int16),
    )

    seen_masks: list[torch.Tensor] = []

    def fake_mega_mhc_into(
        x_arg,
        residual_arg,
        pre_arg,
        post_arg,
        comb_arg,
        *args,
        out_fp8=None,
        out_scale=None,
        out_fp4=None,
        out_fp4_scale=None,
    ):
        assert out_fp8 is mx[0] and out_scale is mx[1]
        assert out_fp4 is None and out_fp4_scale is None
        return residual_arg.clone(), x_arg.clone(), post_arg.clone(), comb_arg.clone(), pre_arg.clone()

    def run_moe(a, b, *, input_ids, prequantized_mx, image_token_mask):
        assert prequantized_mx is mx
        seen_masks.append(image_token_mask)
        return a + 1

    runner = MagicMock(side_effect=run_moe)
    runner.layer_name = "model.layers.0.mlp.experts"
    runner.is_internal_router = True
    runner.routed_experts = SimpleNamespace(_deepgemm_mega_moe=object(), enable_npugraph_ex_static_kernel=False)
    runner.mega_mhc_mx_output.return_value = mx

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.tp_size = 1
    moe.is_sequence_parallel = False
    moe.experts = runner

    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False))
    monkeypatch.setattr(deepseek_v41_module, "get_ascend_config", lambda: ascend_cfg)
    monkeypatch.setattr(deepseek_v41_module, "is_deepgemm_mega_moe_requested", lambda: True)
    monkeypatch.setattr(moe_runner, "get_layer_from_name", lambda _: runner)
    monkeypatch.setattr(mhc_ops, "mega_mhc_into", fake_mega_mhc_into)

    def trace_ffn(x_in, residual_in, pre_in, post_in, comb_in, hc_fn, hc_scale, hc_base, norm_w, ids_in, mask_in):
        layer_view = _layer()
        layer_view.use_deepgemm_mega_mhc = True
        layer_view.use_pcp = True
        layer_view.hc_ffn_fn = hc_fn
        layer_view.hc_ffn_scale = hc_scale
        layer_view.hc_ffn_base = hc_base
        layer_view.post_attention_layernorm = SimpleNamespace(weight=norm_w)
        layer_view.mlp = moe
        out_res, out_x, out_mixes = layer_view._forward_ffn(
            x_in,
            residual_in,
            MHCMixes(pre=pre_in, post=post_in, comb=comb_in),
            input_ids=ids_in,
            image_token_mask=mask_in,
        )
        return out_res, out_x, out_mixes.post, out_mixes.comb, out_mixes.pre

    args = (
        x,
        residual,
        pre,
        post,
        comb,
        layer.hc_ffn_fn.detach(),
        layer.hc_ffn_scale.detach(),
        layer.hc_ffn_base.detach(),
        layer.post_attention_layernorm.weight.detach(),
        input_ids,
        image_mask,
    )
    graph = make_fx(trace_ffn, tracing_mode="fake")(*args)
    op_nodes = [
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target is torch.ops.vllm_ascend.dsv41_mega_mhc_moe.default
    ]
    assert len(op_nodes) == 1
    outputs = graph(*args)
    runner.mega_mhc_mx_output.assert_called_once()
    torch.testing.assert_close(runner.mega_mhc_mx_output.call_args.args[1], image_mask)
    assert len(seen_masks) == 1
    torch.testing.assert_close(seen_masks[0], image_mask)
    torch.testing.assert_close(outputs[1], x + 1)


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
        hidden_states_fp32=None,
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


@pytest.mark.parametrize(
    ("connector", "role", "child_role", "enabled"),
    [
        (None, None, None, True),
        ("MooncakeConnectorV2", "kv_producer", None, False),
        ("MooncakeConnectorV2", "kv_consumer", None, False),
        ("AscendStoreConnector", "kv_both", None, True),
        ("MultiConnector", "kv_both", "kv_producer", False),
        ("MultiConnector", "kv_both", "kv_consumer", False),
        ("MultiConnector", "kv_both", "kv_both", True),
        ("MultiConnector", "kv_both", None, True),
        ("DecodeBenchConnector", "kv_both", None, False),
    ],
)
@pytest.mark.parametrize("draft", [False, True])
def test_v41_mhc_deployment(monkeypatch, connector, role, child_role, enabled, draft):
    transfer = None
    if connector:
        transfer = SimpleNamespace(
            kv_connector=connector,
            kv_role=role,
            kv_connector_extra_config={"connectors": [{"kv_role": child_role}]} if child_role else None,
        )
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkDecoderLayer

    layer = _layer(DeepseekV41DSparkDecoderLayer if draft else DeepseekV41DecoderLayer)
    layer._is_disaggregated_pd = deepseek_v41_module._is_disaggregated_pd(transfer)
    x = torch.empty(1, 5120, dtype=torch.bfloat16)
    residual = x[:, None].expand(-1, 4, -1)
    mixes = MHCMixes(torch.ones(1, 4), torch.ones(1, 4), torch.eye(4)[None])
    layer.hc_ffn_fn = layer.hc_attn_fn = torch.empty(24, 20480)
    layer.hc_ffn_scale = layer.hc_attn_scale = torch.ones(3)
    layer.hc_ffn_base = layer.hc_attn_base = torch.zeros(24)
    norm = MagicMock(weight=x[0], variance_epsilon=1e-6, bias_loaded=False, return_value=x)
    layer.input_layernorm = layer.post_attention_layernorm = norm
    layer.hc_post = MagicMock(return_value=residual)
    layer.hc_pre = MagicMock(return_value=(x, mixes.post, mixes.comb, mixes.pre))
    layer.self_attn = torch.nn.Identity()
    layer.mlp = MagicMock(return_value=x, needs_fp32_router_input=False)
    op = MagicMock(return_value=(x, None, residual, mixes.post, mixes.comb, mixes.pre))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", op)
    layer._forward_ffn(x, residual, mixes, None)
    state = deepseek_v41_module.DecoderMHCState()
    updated = layer._prepare_cross_layer_input(x, residual, mixes, state, layer.hc_post)
    assert updated is residual
    assert (state.attention_inputs is not None) == enabled
    assert op.call_count == (2 if enabled else 0)
    assert layer.hc_post.call_count == 2 * int(not enabled)
    assert layer.hc_pre.call_count == norm.call_count == int(not enabled)
    layer.mlp.assert_called_once()


@pytest.mark.parametrize(
    ("hc_mult", "hidden_size", "sinkhorn_iters", "enabled"),
    [(4, 5120, 1, True), (2, 5120, 1, False), (4, 4096, 1, False), (4, 5120, 0, False)],
)
def test_v41_hc_post_pre_norm_requires_supported_checkpoint(monkeypatch, hc_mult, hidden_size, sinkhorn_iters, enabled):
    x = torch.empty(1, hidden_size, dtype=torch.bfloat16)
    residual = x[:, None].expand(-1, hc_mult, -1)
    fused = MagicMock(return_value=(x, None, residual, None, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", fused)
    outputs, fp32, packed_qkv = BaseDeviceAdaptor.megamhc(
        x,
        residual,
        MHCMixes(None, None, None),
        None,
        None,
        None,
        SimpleNamespace(weight=x[0], variance_epsilon=1e-6),
        1e-6,
        1e-6,
        sinkhorn_iters,
        hc_post=MagicMock(return_value=residual),
    )
    updated, hidden, _, _, _ = outputs
    assert updated is residual
    assert fp32 is None and packed_qkv is None
    assert (hidden is x) == enabled
    assert fused.call_count == int(enabled)


@pytest.mark.parametrize("use_sequence_parallel", [False, True])
@pytest.mark.parametrize("draft_layer", [False, True])
@pytest.mark.parametrize("needs_fp32", [False, True])
def test_v41_forward_uses_fused_attention_to_ffn_boundary(monkeypatch, use_sequence_parallel, draft_layer, needs_fp32):
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkDecoderLayer

    layer = _layer(DeepseekV41DSparkDecoderLayer if draft_layer else DeepseekV41DecoderLayer)
    layer.use_sequence_parallel = use_sequence_parallel
    hidden_size = 5120
    residual = torch.empty(2, 4, hidden_size, dtype=torch.bfloat16)
    hidden = torch.empty(2, hidden_size, dtype=torch.bfloat16)
    attention_output = torch.empty_like(hidden)
    sharded_output = torch.empty_like(hidden)
    incoming_pre, attn_pre, attn_post, ffn_pre, ffn_post = [torch.empty(2, 4) for _ in range(5)]
    attn_comb, ffn_comb = torch.empty(2, 4, 4), torch.empty(2, 4, 4)
    new_residual = torch.empty_like(residual)
    y = torch.empty_like(hidden)
    y_fp32 = torch.empty_like(y, dtype=torch.float32) if needs_fp32 else None
    moe_output = torch.empty_like(y)
    layer.hc_attn_fn = torch.empty(24, 4 * hidden_size)
    layer.hc_attn_scale = torch.empty(3)
    layer.hc_attn_base = torch.empty(24)
    layer.hc_ffn_fn = torch.empty_like(layer.hc_attn_fn)
    layer.hc_ffn_scale = torch.empty_like(layer.hc_attn_scale)
    layer.hc_ffn_base = torch.empty_like(layer.hc_attn_base)
    layer.hc_pre = MagicMock(return_value=(hidden, attn_post, attn_comb, attn_pre))
    layer.input_layernorm = MagicMock(return_value=hidden)
    layer.post_attention_layernorm = MagicMock(
        weight=torch.empty(hidden_size, dtype=torch.bfloat16), variance_epsilon=1e-20, bias_loaded=False
    )
    layer.self_attn = MagicMock(return_value=attention_output)
    layer.mlp = MagicMock(return_value=moe_output, needs_fp32_router_input=needs_fp32)
    layer.hc_post = MagicMock(return_value=new_residual)
    monkeypatch.setattr(deepseek_v41_module, "sp_all_gather", lambda x: x)
    reduce_scatter = MagicMock(return_value=sharded_output)
    monkeypatch.setattr(deepseek_v41_module, "sp_reduce_scatter", reduce_scatter)

    fused = MagicMock(return_value=(y, y_fp32, new_residual, ffn_post, ffn_comb, ffn_pre))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", fused)
    output, next_pre = layer.forward(torch.arange(2), residual, incoming_pre)

    assert output is new_residual
    assert next_pre is ffn_pre
    assert layer.hc_pre.call_count == 1
    if use_sequence_parallel:
        reduce_scatter.assert_called_once_with(attention_output)
    else:
        reduce_scatter.assert_not_called()
    fused.assert_called_once_with(
        sharded_output if use_sequence_parallel else attention_output,
        residual,
        attn_post,
        attn_comb,
        attn_pre,
        layer.hc_ffn_fn,
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.post_attention_layernorm.weight,
        hc_sinkhorn_iters=3,
        hc_eps=1e-6,
        hc_norm_eps=1e-6,
        ffn_norm_eps=1e-20,
        return_fp32=needs_fp32,
    )
    layer.mlp.assert_called_once_with(
        y, input_ids=None, hidden_states_fp32=y_fp32, already_sequence_parallel=use_sequence_parallel
    )
    layer.hc_post.assert_called_once_with(moe_output, new_residual, ffn_post, ffn_comb)


@pytest.mark.parametrize("fused_path", [False, True])
@pytest.mark.parametrize(
    ("internal", "weight_dtype", "precast", "needs_fp32"),
    [
        (False, torch.bfloat16, False, False),
        (False, torch.float32, False, True),
        (True, torch.bfloat16, True, True),
        (True, torch.float32, False, False),
    ],
)
def test_v41_ffn_preserves_loaded_norm_bias_for_experts_and_router(
    monkeypatch, fused_path, internal, weight_dtype, precast, needs_fp32
):
    layer = _layer()
    hidden_size = 5120
    x = torch.ones(2, hidden_size, dtype=torch.bfloat16)
    residual = torch.ones(2, 4, hidden_size, dtype=torch.bfloat16)
    pre = post = torch.ones(2, 4)
    comb = torch.eye(4).expand(2, -1, -1)
    bias = torch.full((hidden_size,), 0.1)
    bias[0] = 0.5
    layer.hc_ffn_fn = torch.empty(24, 4 * hidden_size)
    layer.hc_ffn_scale = torch.empty(3)
    layer.hc_ffn_base = torch.empty(24)
    layer.hc_post = MagicMock(return_value=residual)
    layer.hc_pre = MagicMock(return_value=(x, post, comb, pre))
    norm = MagicMock(
        side_effect=lambda activation: activation.clone().add_(bias),
        bias=bias,
        bias_loaded=True,
        weight=torch.ones(hidden_size, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
    )
    layer.post_attention_layernorm = norm

    moe = DeepseekV41MoE.__new__(DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.is_sequence_parallel = False
    moe.tp_size = 1
    moe.gate = MagicMock(spec=torch.nn.Linear, side_effect=lambda activation: activation)
    moe.gate.weight = torch.ones(1, hidden_size, dtype=weight_dtype)
    if precast:
        moe.gate.weight_fp32 = moe.gate.weight.float()
    moe.experts = MagicMock(is_internal_router=internal, return_value=x)
    assert moe.needs_fp32_router_input is needs_fp32
    layer.mlp = moe

    fused = MagicMock(return_value=(x.clone(), None, residual, post, comb, pre))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", fused if fused_path else None)
    with patch.object(deepseek_v41_module.DeviceOperator, "rms_norm_cast") as cast:
        layer._forward_ffn(x, residual, MHCMixes(pre=pre, post=post, comb=comb), input_ids=None)

    expected = (x.float() + bias).to(torch.bfloat16)
    moe.experts.assert_called_once()
    torch.testing.assert_close(moe.experts.call_args.kwargs["hidden_states"], expected, rtol=0, atol=0)
    if internal:
        moe.gate.assert_not_called()
        router_input = moe.experts.call_args.kwargs["router_logits"]
    else:
        moe.gate.assert_called_once()
        router_input = moe.gate.call_args.args[0]
    expected_input = expected.float() if fused_path and needs_fp32 else expected
    torch.testing.assert_close(router_input, expected_input, rtol=0, atol=0)
    cast.assert_not_called()
    if fused_path:
        fused.assert_called_once()
        assert fused.call_args.kwargs["return_fp32"] is False
        norm.assert_not_called()
    else:
        fused.assert_not_called()
        norm.assert_called_once_with(x)


@pytest.mark.parametrize("num_tokens", [0, 36, 37, 90, 128, 129, 256])
@pytest.mark.parametrize("draft_layer", [False, True])
def test_v41_cross_layer_fusion_independent_of_token_count(monkeypatch, num_tokens, draft_layer):
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkDecoderLayer

    layer = _layer(DeepseekV41DSparkDecoderLayer if draft_layer else DeepseekV41DecoderLayer)
    x = torch.zeros(num_tokens, 5120, dtype=torch.bfloat16)
    residual = x.unsqueeze(1).repeat(1, 4, 1)
    post = pre_mix = torch.zeros(num_tokens, 4)
    comb = torch.zeros(num_tokens, 4, 4)
    layer.hc_attn_fn = torch.empty(24, 4 * 5120)
    layer.hc_attn_scale = torch.empty(3)
    layer.hc_attn_base = torch.empty(24)
    layer.hc_post = MagicMock(return_value=residual)
    layer.hc_pre = MagicMock(return_value=(x, post, comb, pre_mix))
    layer.self_attn = torch.nn.Identity()
    layer.mlp = MagicMock()
    layer.input_layernorm = MagicMock(
        return_value=x, weight=torch.ones(5120, dtype=torch.bfloat16), variance_epsilon=1e-6, bias_loaded=False
    )
    fused = MagicMock(return_value=(x, None, residual, post, comb, pre_mix))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post_pre_norm", fused)
    state = deepseek_v41_module.DecoderMHCState()
    updated = layer._prepare_cross_layer_input(
        x, residual, MHCMixes(pre=pre_mix, post=post, comb=comb), state, layer.hc_post
    )
    assert updated is residual

    assert state.attention_qkv is None
    if num_tokens == 0:
        assert state.attention_inputs is None
        layer.hc_post.assert_called_once_with(x, residual, post, comb)
        fused.assert_not_called()
    else:
        layer.hc_post.assert_not_called()
        assert state.attention_inputs == (x, MHCMixes(pre=pre_mix, post=post, comb=comb))
        fused.assert_called_once()
        assert fused.call_args.kwargs["return_fp32"] is False
    layer.hc_pre.assert_not_called()
    layer.input_layernorm.assert_not_called()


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


@pytest.mark.parametrize("cross_layer", [False, True])
@pytest.mark.parametrize("num_layers", [1, 3])
def test_v41_dspark_propagates_delayed_mix_and_collapses_final_stream(cross_layer, num_layers):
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

        def forward(self, positions, hidden, pre_mix, llama_4_scaling=None, input_ids=None, *, next_layer, mhc_state):
            has_prepared_input = mhc_state.attention_inputs is not None
            prepare_next = cross_layer and next_layer is not None
            seen.append((pre_mix[0].tolist(), has_prepared_input, prepare_next))
            next_pre = pre_mix.flip(-1)
            mhc_state.attention_inputs = (hidden, MHCMixes(next_pre, next_pre, next_pre)) if prepare_next else None
            return hidden + 1, next_pre

    model.layers = torch.nn.ModuleDict({str(40 + i): Layer() for i in range(num_layers)})
    ids = torch.tensor([0, 1])
    result = model(ids, torch.tensor([2, 3]))
    torch.testing.assert_close(result, model.embed_tokens(ids) + num_layers)
    assert seen == [
        ([1, 0] if i % 2 == 0 else [0, 1], cross_layer and i > 0, cross_layer and i + 1 < num_layers)
        for i in range(num_layers)
    ]


@pytest.mark.parametrize(
    ("adapter", "custom_ops"),
    [(BaseDeviceAdaptor, True), (BaseDeviceAdaptor, False), (A5DeviceAdaptor, True)],
)
def test_v41_mhc_fallback_stays_on_selected_device(monkeypatch, adapter, custom_ops):
    enabled = MagicMock(return_value=custom_ops)
    monkeypatch.setattr("vllm_ascend.utils.enable_custom_op", enabled)
    monkeypatch.setattr(deepseek_v41_module, "DeviceOperator", adapter)
    native = MagicMock()
    monkeypatch.setattr(mhc_ops, "mega_mhc", native)
    layer = _layer()
    custom = MagicMock()
    monkeypatch.setattr(
        torch.ops._C_ascend, "npu_hc_post_pre_norm", custom if adapter is A5DeviceAdaptor or not custom_ops else None
    )
    x = torch.ones(2, 5120, dtype=torch.bfloat16)
    residual = x[:, None].expand(-1, 4, -1)
    mixes = MHCMixes(torch.ones(2, 4), torch.ones(2, 4), torch.eye(4).repeat(2, 1, 1))
    layer.hc_ffn_fn = layer.hc_attn_fn = torch.empty(24, 20480)
    layer.hc_ffn_scale = layer.hc_attn_scale = torch.ones(3)
    layer.hc_ffn_base = layer.hc_attn_base = torch.zeros(24)
    layer.self_attn = torch.nn.Identity()
    layer.mlp = MagicMock(return_value=x, needs_fp32_router_input=False)
    layer.input_layernorm = layer.post_attention_layernorm = MagicMock(weight=x[0], return_value=x)
    layer.hc_post = MagicMock(return_value=residual)
    layer.hc_pre = MagicMock(return_value=(x, mixes.post, mixes.comb, mixes.pre))
    with patch.object(adapter, "megamhc", wraps=adapter.megamhc) as dispatch:
        result = layer._forward_ffn(x, residual, mixes, input_ids=None)
        layer.hc_post.assert_called_once()
        assert result[0] is residual and result[1] is x and result[2] == mixes
        state = deepseek_v41_module.DecoderMHCState()
        previous_post = MagicMock(return_value=residual)
        assert layer._prepare_cross_layer_input(x, residual, mixes, state, previous_post) is residual
        previous_post.assert_called_once_with(x, residual, mixes.post, mixes.comb)
        assert state.attention_inputs is None
        layer.hc_pre.assert_called_once()
        if adapter is A5DeviceAdaptor:
            enabled.assert_not_called()
        assert dispatch.call_count == 2
    native.assert_not_called()
    custom.assert_not_called()


def test_v41_cross_layer_fusion_uses_global_indices_on_later_pp_stage():
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.start_layer = 2
    model.end_layer = 4
    model.decoder_replay_start = model.start_layer
    model.use_sequence_parallel = False
    first, second = _layer(), _layer()
    first.layer_idx, second.layer_idx = 2, 3
    model.layers = torch.nn.ModuleList(
        [PPMissingLayer(), PPMissingLayer(), first, second, PPMissingLayer(), PPMissingLayer()]
    )
    hidden, mix = torch.ones(2, 4, 8), torch.ones(2, 4)
    first.forward = MagicMock(return_value=(hidden, mix))
    second.forward = MagicMock(return_value=(hidden, mix))
    for selected in ((), (3,)):
        model.aux_hidden_state_layers = selected
        _, _, *aux = model._run_replay_layers(hidden, mix, torch.arange(2), None)
        assert first.forward.call_args.kwargs["next_layer"] is second
        assert len(aux) == len(selected)
        if selected:
            torch.testing.assert_close(aux[0], hidden.mean(dim=1))
        assert second.forward.call_args.kwargs["next_layer"] is None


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
