# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts of the Muse Spark Ascend adapter.

The NPU kernels are replaced by PyTorch references here; the end-to-end run
on NPU lives in ``tests/e2e/pull_request/one_card/test_muse_spark.py``.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.muse_spark.amd.model", reason="vLLM without Muse Spark")

import vllm.models.muse_spark.common.layers as upstream_layers  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.models.muse_spark.amd.model import MuseSparkAttention  # noqa: E402
from vllm.models.muse_spark.common.layers import (  # noqa: E402
    MuseSparkRMSNorm,
    MuseSparkRMSNormWithInputScale,
)

import vllm_ascend.models.muse_spark as muse_spark  # noqa: E402
from vllm_ascend import models  # noqa: E402
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner  # noqa: E402
from vllm_ascend.quantization.configs.modelslim_config import (  # noqa: E402
    AscendModelSlimConfig,
    get_quant_type_for_layer,
)


@pytest.mark.parametrize(
    ("adapter", "model_type"),
    [
        (muse_spark.AscendMuseSpark1xForCausalLM, "muse_spark_text"),
        (muse_spark.AscendMuseSparkForConditionalGeneration, "muse_spark"),
    ],
)
def test_modelslim_resolves_muse_packed_modules(adapter, model_type):
    attention = "model.layers.0.self_attn"
    config = AscendModelSlimConfig()
    config.quant_description = {
        **{f"{attention}.{shard}.weight": "W4A8_DYNAMIC" for shard in ("q_proj", "k_proj", "v_proj", "gate_proj")},
    }
    adapter.__new__(adapter, quant_config=config)
    config._update_packed_modules_mapping(model_type)
    assert config.packed_modules_mapping["qkv_proj"] == ["q_proj", "k_proj", "v_proj", "gate_proj"]
    assert config.packed_modules_mapping["experts"] == [
        "experts.0.gate_proj",
        "experts.0.up_proj",
        "experts.0.down_proj",
    ]
    assert (
        get_quant_type_for_layer(config.quant_description, f"{attention}.qkv_proj", config.packed_modules_mapping)
        == "W4A8_DYNAMIC"
    )


def test_modelslim_resolves_muse_stacked_expert_weights():
    prefix = "model.layers.0.feed_forward.experts"
    config = AscendModelSlimConfig()
    config.quant_description = {
        f"{prefix}.w13_weight": "W4A8_MXFP",
        f"{prefix}.w13_weight_scale": "W4A8_MXFP",
        f"{prefix}.w2_weight": "W4A8_MXFP",
        f"{prefix}.w2_weight_scale": "W4A8_MXFP",
        f"{prefix}.gate_up_proj": "FLOAT",
        f"{prefix}.down_proj": "FLOAT",
    }
    layer = object.__new__(muse_spark.AscendMuseSparkRoutedExperts)
    nn.Module.__init__(layer)
    layer.moe_config = Mock()
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="muse_spark")))

    with (
        patch(
            "vllm_ascend.quantization.configs.modelslim_config.get_current_vllm_config",
            return_value=vllm_config,
        ),
        patch("vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer") as create_scheme,
        patch("vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod") as fused_moe,
    ):
        method = config.get_quant_method(layer, prefix)

    create_scheme.assert_called_once_with("W4A8_MXFP", prefix, "moe")
    fused_moe.assert_called_once_with(create_scheme.return_value, layer.moe_config)
    assert method is fused_moe.return_value


NUM_TOKENS = 5
NUM_HEADS = 2
HEAD_DIM = 8
EPS = 1e-5


def _reference_fused_rmsnorm(x, weight, eps, *, out_dtype=None, gain_center=0.0, input_scale=False, **_):
    """What upstream's fused RMSNorm kernel computes, on CPU.

    Same contract as the kernel: fp32 throughout, ``weight + gain_center`` for
    the zero-centered gammas, the weight applied before the norm instead of
    after when ``input_scale`` is set, and one rounding at the end.
    """
    out_dtype = out_dtype or x.dtype
    x32 = x.float()
    gamma = None if weight is None else weight.float() + gain_center
    if input_scale and gamma is not None:
        x32 = x32 * gamma
        gamma = None
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    if gamma is not None:
        x32 = x32 * gamma
    return x32.to(out_dtype)


@pytest.fixture(autouse=True)
def _rmsnorm_on_cpu():
    """Stand in for the fused RMSNorm kernel for the whole module.

    The norms keep upstream's Triton kernel on Ascend, and these tests run on
    CPU, so anything calling a norm's ``forward`` -- the attention tests reach
    ``qk_norm`` through ``_qk_norm_rope_kv_insert`` -- would launch a device
    kernel with no device under it. Patched rather than switched off by a flag,
    so the tests exercise the path that ships.
    """
    with (
        patch.object(upstream_layers, "fused_rmsnorm_fwd", side_effect=_reference_fused_rmsnorm),
        patch.object(muse_spark, "_EXTRA_CTX", SimpleNamespace(moe_comm_type=None)),
    ):
        yield


def _registered_architectures() -> dict[str, str]:
    registered: dict[str, str] = {}
    with patch.object(
        models.ModelRegistry,
        "register_model",
        side_effect=lambda name, target: registered.setdefault(name, target),
    ):
        models.register_model()
    return registered


def test_both_entry_points_are_registered():
    registered = _registered_architectures()

    assert registered["MuseSpark1xForCausalLM"] == "vllm_ascend.models.muse_spark:AscendMuseSpark1xForCausalLM"
    assert (
        registered["MuseSparkForConditionalGeneration"]
        == "vllm_ascend.models.muse_spark:AscendMuseSparkForConditionalGeneration"
    )


def _post_expert_norm(hidden_size: int) -> nn.Module:
    norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden_size,
        eps=EPS,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
    )
    with torch.no_grad():
        norm.weight.normal_(0, 0.1)
    return norm


class _StubMlpStage(nn.Module):
    """An Ascend MoE method reduced to the one call the norm wraps."""

    rows: torch.Tensor

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        return self.rows


class _StubAdapter(nn.Module):
    """``AscendFusedMoEMethod``'s shape: an adapter holding the live scheme."""

    def __init__(self, scheme: nn.Module) -> None:
        super().__init__()
        self.quant_method = scheme


def _bare_moe_method(rows: torch.Tensor | None = None) -> nn.Module:
    method = _StubMlpStage()
    if rows is not None:
        method.rows = rows
    muse_spark.adopt_post_expert_norm(method)
    return method


def test_the_pre_norm_all_reduce_reaches_a_quantized_checkpoints_scheme():
    """A quantized checkpoint's MLP stage is the scheme the adapter wraps, and
    the TP all-reduce has to land there too.

    This is what a subclass of the unquantized MoE method cannot do: the
    quantized path never constructs one, so the partial rows would be
    normalized unreduced and every TP rank would return a different answer.
    """
    experts = object.__new__(muse_spark.AscendMuseSparkRoutedExperts)
    nn.Module.__init__(experts)
    experts.moe_config = SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_size=2))
    scheme = _StubMlpStage()
    adapter = _StubAdapter(scheme)
    experts.quant_method = adapter

    assert experts.adopt_mlp_stage() is scheme

    assert scheme.pre_norm_all_reduce is True
    assert not muse_spark.has_post_expert_norm(adapter)


def test_muse_restores_activation_dtype_before_moe_finalize():
    layer = object.__new__(muse_spark.AscendMuseSparkRoutedExperts)
    combined = torch.tensor([[0.12345, -0.6789]], dtype=torch.float32)

    unchanged = muse_spark.AscendRoutedExperts._prepare_routed_output_for_finalize(layer, combined, torch.bfloat16)
    assert unchanged is combined
    output = layer._prepare_routed_output_for_finalize(combined, torch.bfloat16)
    torch.testing.assert_close(output, combined.to(torch.bfloat16))


def test_tp_partial_rows_are_summed_before_the_norm():
    """Without expert parallelism each TP rank holds half of every expert's
    intermediate size, so its down-projection rows are partial sums. Summing
    them before the norm gives the unsharded rows' norm on every rank;
    normalizing the partials and summing afterwards does not.
    """
    torch.manual_seed(0)
    hidden_size, intermediate_size, num_rows = 8, 6, NUM_TOKENS * 3
    norm = _post_expert_norm(hidden_size)
    activated = torch.randn(num_rows, intermediate_size)
    w2 = torch.randn(hidden_size, intermediate_size)
    half = intermediate_size // 2
    partial_rows = [activated[:, :half] @ w2[:, :half].T, activated[:, half:] @ w2[:, half:].T]

    outputs = []
    for rank_rows in partial_rows:
        method = _bare_moe_method(rank_rows)
        method.post_expert_norm_fn = norm.forward
        method.pre_norm_all_reduce = True
        with patch.object(
            muse_spark,
            "tensor_model_parallel_all_reduce",
            side_effect=lambda rows: partial_rows[0] + partial_rows[1],
        ) as all_reduce:
            outputs.append(method.apply_gmm2(None, None, None))
        assert all_reduce.call_count == 1
        assert all_reduce.call_args.args[0] is rank_rows

    expected = norm.forward_native(activated @ w2.T, out_dtype=torch.float32)
    for output in outputs:
        torch.testing.assert_close(output, expected)
    normalized_partials = sum(norm.forward_native(rows, out_dtype=torch.float32) for rows in partial_rows)
    assert not torch.allclose(normalized_partials, expected)


def test_the_norm_lands_on_the_scheme_a_quantized_checkpoint_installs():
    """Quantized, ``apply_gmm2`` runs on the scheme the adapter wraps, not the
    adapter, because that is the object handed to ``fused_experts``."""
    torch.manual_seed(0)
    hidden_size = 8
    routed_rows = torch.randn(NUM_TOKENS, hidden_size)
    scheme = _StubMlpStage()
    scheme.rows = routed_rows
    adapter = _StubAdapter(scheme)

    target = muse_spark.adopt_post_expert_norm(adapter)

    assert target is scheme
    assert not muse_spark.has_post_expert_norm(adapter)
    norm = _post_expert_norm(hidden_size)
    target.post_expert_norm_fn = norm.forward
    torch.testing.assert_close(
        scheme.apply_gmm2(None, None, None),
        norm.forward_native(routed_rows, out_dtype=routed_rows.dtype),
    )


def _attention(rotary_emb=None) -> muse_spark.AscendMuseSpark1xAttention:
    attention = object.__new__(MuseSparkAttention)
    nn.Module.__init__(attention)
    attention.num_heads = NUM_HEADS
    attention.num_kv_heads = NUM_HEADS
    attention.head_dim = HEAD_DIM
    attention.q_size = NUM_HEADS * HEAD_DIM
    attention.kv_size = NUM_HEADS * HEAD_DIM
    attention.rms_norm_eps = EPS
    attention.use_o_gate = True
    attention.use_o_norm = True
    attention.defer_reduce = False
    attention.o_norm = MuseSparkRMSNorm(HEAD_DIM, eps=EPS, has_weight=False)
    attention.fuse_o_norm_gate = True
    attention.use_attn_temperature_tuning = False
    attention.qk_norm = MuseSparkRMSNorm(HEAD_DIM, eps=EPS, has_weight=False)
    attention.rotary_emb = rotary_emb
    attention.fused_qk_norm_rope_kv_insert = True
    attention.attn = SimpleNamespace(kv_cache_update_bypass=True)
    muse_spark.adopt_ascend_modules(attention)
    return attention


def test_attention_hands_the_kv_cache_write_back_to_the_backend():
    attention = _attention()

    assert type(attention) is muse_spark.AscendMuseSpark1xAttention
    # The norms are left on their upstream classes; the fused kernel serves them.
    assert type(attention.qk_norm) is MuseSparkRMSNorm
    assert attention.fused_qk_norm_rope_kv_insert is False
    assert attention.attn.kv_cache_update_bypass is False


class _Rope:
    """A rotary embedding that records how it was entered.

    ``forward_native`` is here to fail the test if it is ever taken again: the
    real rotary embedding is an ``AscendRotaryEmbedding``, so the model must
    call it rather than step around it.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, torch.Tensor, torch.Tensor]] = []

    def __call__(self, positions, query, key):
        self.calls.append(("kernel", query, key))
        return query + 1, key + 1

    def forward_native(self, positions, query, key):
        self.calls.append(("reference", query, key))
        return query + 1, key + 1


def test_qk_norm_and_rope_run_in_fp32_and_round_once():
    rope = _Rope()
    attention = _attention(rotary_emb=rope)
    qkv = torch.randn(NUM_TOKENS, 4 * NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16)

    q, k, v, og = attention._qk_norm_rope_kv_insert(qkv, torch.arange(NUM_TOKENS))

    (path, q_rope_in, k_rope_in) = rope.calls[0]
    assert len(rope.calls) == 1
    assert path == "kernel"
    # The Ascend kernel rotates in fp32 whatever it is handed and writes the
    # input's dtype back, so fp32 in keeps the rounding below the only one.
    assert q_rope_in.dtype == k_rope_in.dtype == torch.float32
    rope_inputs = [q_rope_in, k_rope_in]

    # The upstream kernel rounds once at the store, so RoPE must see the fp32
    # norm output itself, not a bf16 copy of it.
    q_in, k_in, _, _ = qkv.split(NUM_HEADS * HEAD_DIM, dim=-1)
    q_norm, k_norm = (
        attention.qk_norm.forward_native(x.reshape(-1, HEAD_DIM), out_dtype=torch.float32).reshape(NUM_TOKENS, -1)
        for x in (q_in, k_in)
    )
    assert len(rope_inputs) == 2
    assert torch.equal(rope_inputs[0], q_norm)
    assert torch.equal(rope_inputs[1], k_norm)
    assert torch.equal(q, (q_norm + 1).to(torch.bfloat16))
    assert torch.equal(k, (k_norm + 1).to(torch.bfloat16))
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert og is not None and og.shape == (NUM_TOKENS, NUM_HEADS * HEAD_DIM)


def test_output_gate_uses_upstream_norm_and_sigmoid():
    attention = _attention()
    attention.qkv_proj = lambda hidden: (hidden, None)
    attention.attn = lambda q, k, v: q
    attention.o_proj = lambda x: (x, None)
    hidden = torch.randn(NUM_TOKENS, 4 * NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16)
    positions = torch.arange(NUM_TOKENS)

    assert attention.fuse_o_norm_gate is False
    output = attention(positions, hidden)

    q, _, _, og = attention._qk_norm_rope_kv_insert(hidden, positions)
    assert og is not None and not og.is_contiguous()
    rows = q.reshape(-1, HEAD_DIM).float()
    normed = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + EPS)
    expected = normed.to(q.dtype).reshape_as(og) * og.sigmoid()
    torch.testing.assert_close(output, expected)


def test_quantization_configs_other_than_modelslim_are_rejected():
    """Their schemes reach method classes the per-route norm was never put on."""
    model = object.__new__(muse_spark.AscendMuseSpark1xForCausalLM)
    vllm_config = SimpleNamespace(quant_config=SimpleNamespace(get_name=lambda: "compressed-tensors"))

    with pytest.raises(NotImplementedError, match="ModelSlim"):
        muse_spark.AscendMuseSpark1xForCausalLM.__init__(model, vllm_config=vllm_config)


def _moe_vllm_config(
    *,
    enable_expert_parallel: bool,
    enable_eplb: bool = False,
    data_parallel_size: int = 1,
    prefill_context_parallel_size: int = 1,
) -> SimpleNamespace:
    text_config = SimpleNamespace(
        hidden_size=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=0,
        routed_scaling_factor=1.0,
        output_multiplier=1.0,
        moe_hidden_size=8,
        moe_intermediate_size=8,
        rms_norm_eps=EPS,
        post_norm_eps=EPS,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text_config, dtype=torch.float32),
        # The real VllmConfig always carries this, and the MoE hands it to the
        # expert factory. None is the unquantized case these tests build.
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=enable_expert_parallel,
            enable_eplb=enable_eplb,
            use_sequence_parallel_moe=False,
            data_parallel_size=data_parallel_size,
            prefill_context_parallel_size=prefill_context_parallel_size,
        ),
    )


class _StubLinear(nn.Module):
    """Stands in for the vLLM linear layers, which need an initialized TP group."""

    def __init__(self, input_size: int, output_size: int, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_size, input_size), requires_grad=False)


class _FakeRoutedExperts(nn.Module):
    """The container the factory returns, with the real norm plumbing on it.

    The methods are taken from the class under test rather than reimplemented,
    so a change to how the norm is installed shows up here.
    """

    mlp_stage_method = muse_spark.AscendMuseSparkRoutedExperts.mlp_stage_method
    attach_post_expert_norm = muse_spark.AscendMuseSparkRoutedExperts.attach_post_expert_norm


class _FakeRunner(nn.Module):
    """Stands in for the runner the factory returns."""

    def __init__(self) -> None:
        super().__init__()
        self.routed_experts = _FakeRoutedExperts()
        self.routed_experts.quant_method = _bare_moe_method()


def _ep_group(world_size: int, rank: int = 0) -> SimpleNamespace:
    return SimpleNamespace(device_group=SimpleNamespace(size=lambda: world_size), rank_in_group=rank)


def _build_moe(*, vllm_config=None, ep_world_size: int = 1, ep_rank: int = 0, enable_fused_mc2: int = 0):
    """Build the MoE with the factory, the vLLM linears and the groups stubbed.

    Returns the layer and the keyword arguments the factory was called with.
    """
    if vllm_config is None:
        vllm_config = _moe_vllm_config(enable_expert_parallel=False)
    factory = patch.object(muse_spark, "FusedMoEFactory", side_effect=lambda **kwargs: _FakeRunner())
    with (
        factory as fused_moe,
        patch.object(muse_spark, "GateLinear", _StubLinear),
        patch.object(muse_spark, "ReplicatedLinear", _StubLinear),
        patch.object(parallel_state, "_EP", _ep_group(ep_world_size, ep_rank)),
        patch.object(
            muse_spark,
            "get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=enable_fused_mc2),
        ),
    ):
        moe = muse_spark.AscendMuseSpark1xMoE(vllm_config, layer_idx=1, prefix="model.layers.1.mlp")
    return moe, fused_moe.call_args.kwargs


def test_moe_builds_under_tensor_parallelism_without_ep():
    # vLLM builds the EP group over the TP ranks of every MoE model, so TP=2
    # yields a two-rank EP group even with expert parallelism disabled.
    moe, _ = _build_moe(ep_world_size=2)

    assert moe.ep_size == 1
    assert moe.n_local_physical_experts == moe.n_physical_experts == 4


def test_moe_shards_the_experts_across_the_expert_parallel_group():
    """The per-route norm is row-wise, so a rank normalizing its own rows is
    still normalizing per route. Only the expert bookkeeping changes."""
    moe, _ = _build_moe(
        vllm_config=_moe_vllm_config(enable_expert_parallel=True),
        ep_world_size=2,
        ep_rank=1,
    )

    assert moe.use_ep
    assert moe.ep_size == 2
    assert moe.n_physical_experts == 4
    assert moe.n_local_physical_experts == 2
    assert (moe.physical_expert_start, moe.physical_expert_end) == (2, 4)


def test_moe_rejects_the_fused_dispatch_mlp_combine_path():
    """That operator has no MLP-stage boundary, so it would drop the norm."""
    with pytest.raises(NotImplementedError, match="enable_fused_mc2"):
        _build_moe(vllm_config=_moe_vllm_config(enable_expert_parallel=True), ep_world_size=2, enable_fused_mc2=1)


def test_moe_rejects_eplb():
    """Redundant experts would break the fixed n_redundant_experts = 0 bookkeeping."""
    with pytest.raises(NotImplementedError, match="EPLB"):
        _build_moe(vllm_config=_moe_vllm_config(enable_expert_parallel=True, enable_eplb=True), ep_world_size=2)


def _runner(tp_size: int) -> muse_spark.AscendMuseSparkMoERunner:
    runner = muse_spark.AscendMuseSparkMoERunner.__new__(muse_spark.AscendMuseSparkMoERunner)
    runner.moe_config = SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_size=tp_size))
    return runner


def test_runner_skips_the_final_all_reduce_after_the_pre_norm_one():
    """The rows were summed before the norm; reducing again would multiply by TP."""
    runner = _runner(tp_size=2)
    states = torch.randn(NUM_TOKENS, 4)

    with patch.object(AscendMoERunner, "_maybe_reduce_final_output", side_effect=AssertionError("final all-reduce")):
        assert runner._maybe_reduce_final_output(states, trunc_size=None) is states
        torch.testing.assert_close(runner._maybe_reduce_final_output(states, trunc_size=2), states[..., :2])
    assert runner._fused_output_is_reduced


def test_moe_sizes_the_experts_to_the_pooled_width():
    """The experts live after the pooler, so they take the latent width."""
    config = _moe_vllm_config(enable_expert_parallel=False).model_config.hf_text_config
    _, kwargs = _build_moe()

    assert kwargs["hidden_size"] == config.moe_hidden_size
    assert kwargs["hidden_size"] != config.hidden_size
    assert kwargs["intermediate_size"] == config.moe_intermediate_size
    assert kwargs["num_experts"] == config.num_local_experts


def _bare_routed_experts(num_experts: int, hidden_size: int, intermediate_size: int):
    """The routed experts without their constructor, which needs a live vLLM config.

    Each expert parameter records what reaches its weight loader. The real
    loader is upstream's: it keeps this rank's experts and TP slice.
    """
    experts = object.__new__(muse_spark.AscendMuseSparkRoutedExperts)
    nn.Module.__init__(experts)
    experts.layer_name = "model.layers.1.feed_forward.experts"
    experts.moe_config = SimpleNamespace(num_logical_experts=num_experts, num_experts=num_experts)
    calls: list[tuple[str, str, int, torch.Tensor]] = []

    def record(param, loaded_weight, weight_name, shard_id, expert_id):
        calls.append((weight_name, shard_id, expert_id, loaded_weight))

    shapes = {
        "w13_weight": (num_experts, 2 * intermediate_size, hidden_size),
        "w2_weight": (num_experts, hidden_size, intermediate_size),
    }
    for name, shape in shapes.items():
        param = nn.Parameter(torch.empty(shape), requires_grad=False)
        param.weight_loader = record
        setattr(experts, name, param)
    return experts, calls


def test_routed_experts_load_the_consolidated_checkpoint_tensors():
    """The checkpoint stacks every expert into one tensor per projection.

    The generic ``RoutedExperts.load_weights`` matches neither ``w13_weight``
    nor ``w2_weight`` and skips them without an error, which the loader's
    unloaded-weight check does not catch for MoE parameters.
    """
    num_experts, hidden_size, intermediate_size = 3, 4, 2
    experts, calls = _bare_routed_experts(num_experts, hidden_size, intermediate_size)
    w13 = torch.randn(num_experts, 2 * intermediate_size, hidden_size)
    w2 = torch.randn(num_experts, hidden_size, intermediate_size)

    loaded = list(experts.load_weights([("w13_weight", w13), ("w2_weight", w2)]))

    assert isinstance(experts, muse_spark.AscendRoutedExperts)
    assert loaded == ["w13_weight", "w2_weight"]
    # Global expert ids: the expert weight loader maps them to this rank.
    expected = [
        *(("w13_weight", "w1", expert, w13[expert, :intermediate_size]) for expert in range(num_experts)),
        *(("w13_weight", "w3", expert, w13[expert, intermediate_size:]) for expert in range(num_experts)),
        *(("w2_weight", "w2", expert, w2[expert]) for expert in range(num_experts)),
    ]
    assert [call[:3] for call in calls] == [call[:3] for call in expected]
    for (*_, actual), (*_, wanted) in zip(calls, expected):
        assert torch.equal(actual, wanted)


def test_routed_experts_reject_expert_tensors_they_cannot_place():
    """An unknown expert tensor fails the load instead of being skipped."""
    experts, calls = _bare_routed_experts(num_experts=2, hidden_size=4, intermediate_size=2)

    with pytest.raises(AttributeError, match="unexpected expert weight"):
        list(experts.load_weights([("0.gate_proj.weight", torch.randn(2, 4))]))
    assert calls == []
