# SPDX-License-Identifier: Apache-2.0
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.models.mistral_large5.config import NanoConfig
from vllm_ascend.models.mistral_large5.ops import (
    batch_causal_conv,
    causal_conv,
    combine_tokens,
    expert_shard,
    gdp_decode,
    route_tokens,
    routed_clamped_relu2,
)


@pytest.mark.parametrize("length", [2047, 2048, 2049])
def test_dense_mqa_context_bound(length):
    quant = {"quant_method": "mistral_large5", "mxfp8_linears": True}
    text = SimpleNamespace(
        hidden_size=3072, moe_latent_size=768, linear_num_householder=3, index_topk=2048, quantization_config=quant
    )
    model = SimpleNamespace(
        hf_text_config=text,
        hf_config=SimpleNamespace(quantization_config=quant),
        model_arch_config=SimpleNamespace(quantization_config=quant),
        enforce_eager=True,
        dtype=torch.bfloat16,
        multimodal_config=SimpleNamespace(language_model_only=True),
        quantization=None,
        quantization_config=None,
        max_model_len=length,
    )
    if length > 2048:
        with pytest.raises(ValueError, match="max-model-len"):
            NanoConfig.verify_and_update_model_config(model)
        assert text.index_topk == 2048
    else:
        NanoConfig.verify_and_update_model_config(model)
        assert not hasattr(text, "index_topk")
        assert not hasattr(text, "quantization_config")
        assert model.model_arch_config.quantization_config is None
        assert not hasattr(model.hf_config, "quantization_config")


def test_tp4_cache_precision_and_parallelism():
    cache = SimpleNamespace(
        enable_prefix_caching=False, cache_dtype="auto", mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto"
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    config = SimpleNamespace(cache_config=cache, parallel_config=parallel, speculative_config=None)
    NanoConfig.verify_and_update_config(config)
    assert cache.mamba_ssm_cache_dtype == "float32"
    cache.mamba_cache_dtype = "float16"
    with pytest.raises(ValueError, match="convolution history"):
        NanoConfig.verify_and_update_config(config)
    cache.mamba_cache_dtype = "bfloat16"
    parallel.data_parallel_size = 2
    with pytest.raises(ValueError, match="tensor parallelism only"):
        NanoConfig.verify_and_update_config(config)


def test_conv_chunk_boundary_preserves_raw_history():
    x = torch.arange(30).reshape(10, 3).float() / 10
    weight = torch.tensor([[1, 2, 3, 4], [-2, 3, 1, -4], [1, -1, 1, -1]], dtype=torch.float32)
    history = torch.zeros(3, 3)
    outputs = []
    for chunk in x.split([1, 7, 2]):
        output, history = causal_conv(chunk, history, weight)
        outputs.append(output)
    expected = F.conv1d(F.pad(x.T, (3, 0)), weight[:, None], groups=3)
    torch.testing.assert_close(torch.cat(outputs), F.silu(expected.T))
    torch.testing.assert_close(history, x[-3:].T)


def test_three_updates_apply_decay_once_and_read_after_last_update():
    gen = torch.Generator().manual_seed(17)
    q = torch.randn(2, 3, 128, generator=gen)
    k = torch.randn(2, 3, 3, 128, generator=gen)
    v = torch.randn(2, 3, 3, 64, generator=gen)
    state = torch.randn(2, 3, 64, 128, generator=gen)
    decay = -torch.rand(2, 3, generator=gen)
    beta = torch.rand(2, 3, 3, generator=gen)
    output, final = gdp_decode(q, k, v, decay, beta, state)

    # Independent matrix form S' = S (I - beta k k^T) + beta v k^T.
    expected = state.double() * decay.double().exp()[..., None, None]
    for step in range(3):
        key = k[:, :, step].double().unsqueeze(-1)
        key = key / (key.square().sum(-2, keepdim=True) + 1e-6).sqrt()
        strength = beta[:, :, step, None, None].double()
        transform = torch.eye(128) - strength * key @ key.mT
        expected = expected @ transform + strength * v[:, :, step, :, None].double() @ key.mT
    query = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
    readout = (expected @ query.unsqueeze(-1)).squeeze(-1) / 128**0.5
    torch.testing.assert_close(final, expected.float())
    torch.testing.assert_close(output, readout.float())


@pytest.mark.parametrize("projection,dim", [("w1", 0), ("w2", 1)])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_tp_shards_keep_whole_mx_groups(projection, dim, tp):
    weight = torch.arange(16 * 128, dtype=torch.uint8).view(16, 128)
    scale = torch.arange(16 * 8, dtype=torch.uint8).view(16, 8)
    shards = [expert_shard(weight, scale, projection, rank, tp) for rank in range(tp)]
    torch.testing.assert_close(torch.cat([w for w, _ in shards], dim), weight)
    torch.testing.assert_close(torch.cat([s for _, s in shards], dim), scale)


@pytest.mark.parametrize("groups,tp", [(3, 1), (4, 8)])
def test_bad_mx_group_layout(groups, tp):
    with pytest.raises(ValueError, match="MXFP4"):
        expert_shard(torch.zeros(8, 64, dtype=torch.uint8), torch.zeros(8, groups, dtype=torch.uint8), "w2", 0, tp)


def test_grouped_experts_restore_token_order_with_unused_experts():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    ids = torch.tensor([[3, 1], [1, 0], [-1, -1]])
    scores = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.0, 0.0]])
    grouped, order, ends = route_tokens(x, ids, 5)
    assert ends.tolist() == [3, 5, 5, 6, 6]
    gains = torch.tensor([2, 3, 5, 7, 11])
    result = grouped * gains.repeat_interleave(torch.diff(ends, prepend=ends.new_zeros(1)))[:, None]
    expected = x * (scores * gains[ids]).sum(1, keepdim=True)
    torch.testing.assert_close(combine_tokens(result, order, scores), expected)


def test_routed_experts_round_before_squaring():
    x = torch.linspace(-20, 20, 128).bfloat16()
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    expected = clamped.bfloat16().relu().square()
    assert not torch.equal(expected, clamped.relu().square().bfloat16())
    torch.testing.assert_close(routed_clamped_relu2(x, 16.0), expected, rtol=0, atol=0)


def test_mixed_conv_preserves_per_request_history():
    x = torch.arange(24).view(8, 3).float() / 10
    weight = torch.arange(12).view(3, 4).float() / 10
    history = torch.arange(36).view(4, 3, 3).float()
    expected = [causal_conv(part, history[i], weight) for i, part in enumerate(x.split([1, 1, 2, 4]))]
    out = batch_causal_conv(x, history, weight, 2, (0, 2, 6))
    torch.testing.assert_close(out, torch.cat([item[0] for item in expected]))
    torch.testing.assert_close(history, torch.stack([item[1] for item in expected]))


@pytest.fixture(scope="module")
def nano_modules():
    # Allow CPU CI on vLLM pins predating #75326. Keep the Ascend metadata
    # builder, layer forward, shard tracking and AutoWeightsLoader real.
    nvidia = "vllm.models.mistral.mistral_large5.nvidia"
    stubs = {
        f"{nvidia}.gdp": SimpleNamespace(MistralGDPAttention=torch.nn.Module, _expand_householder_updates=None),
        f"{nvidia}.model": SimpleNamespace(
            MistralLarge5ForCausalLM=torch.nn.Module,
            _make_empty_wide_residual_intermediate_tensors_factory=None,
            map_ml5_weight_name=lambda name, blocks: name,
        ),
        f"{nvidia}.wide_residual": SimpleNamespace(WideResidualConnection=None, WideResidualReadout=None),
        f"{nvidia}.mlp": SimpleNamespace(ClampedReLU2FeedForward=torch.nn.Module),
        f"{nvidia}.moe": SimpleNamespace(sigmoid_bias_routing=None),
        "vllm.models.mistral.common.layer_pattern": SimpleNamespace(
            blocks_of_sublayers=lambda pattern: (), get_ml5_layer_specs=None
        ),
    }
    # Isolate just these model imports. Other plugins register custom ops at
    # import time and must stay cached across the rest of the unit test suite.
    package = import_module("vllm_ascend.models.mistral_large5")
    with pytest.MonkeyPatch.context() as mp:
        for name, stub in stubs.items():
            mp.setitem(sys.modules, name, stub)
        for leaf in ("attention", "moe", "model"):
            path = f"{package.__name__}.{leaf}"
            mp.setattr(package, leaf, None, raising=False)
            mp.setitem(sys.modules, path, None)
            del sys.modules[path]
        yield import_module(f"{package.__name__}.model"), import_module(f"{package.__name__}.attention")


@pytest.mark.parametrize("lengths,indices", [((10, 10), (0, 0, 1, 0)), ((21, 22), (0, 0, 1, 0, 1, 1))])
def test_gdp_prefill_chunks_are_per_request(nano_modules, lengths, indices):
    _, attention = nano_modules
    builder = object.__new__(attention.NanoGDPMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(linear_num_householder=3, linear_num_value_heads=24)
        ),
    )
    starts = (0, lengths[0], sum(lengths))
    meta = SimpleNamespace(
        num_prefills=2,
        non_spec_query_start_loc=torch.tensor([0, 1, 1 + lengths[0], 1 + sum(lengths)]),
        prefill_query_start_loc=torch.tensor(starts),
        has_initial_state=torch.tensor([True, False, False]),
    )
    builder._attach_non_spec_prefill_metadata(meta, SimpleNamespace(cu_seqlens_host=starts), torch.arange(3))
    assert meta.gdp_chunk.chunk_indices_chunk64_host == indices
    assert meta.gdp_chunk.chunk_indices_chunk64.flatten().tolist() == list(indices)
    assert meta.gdp_chunk.cu_seqlens_host == tuple(3 * n for n in starts)
    assert meta.gdp_cu_seqlens.tolist() == list(meta.gdp_chunk.cu_seqlens_host)
    assert meta.non_spec_prefill_metadata.chunk.cu_seqlens_host == starts


def test_gdp_mixed_forward_recycles_slots_and_keeps_decode_separate(nano_modules, monkeypatch):
    _, attention = nano_modules
    meta = SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=1,
        num_actual_tokens=3,
        non_spec_query_start_loc=torch.tensor([0, 1, 3]),
        non_spec_state_indices_tensor=torch.tensor([2, 0]),
        non_spec_prefill_metadata=SimpleNamespace(chunk=SimpleNamespace(cu_seqlens_host=(0, 2))),
        gdp_cu_seqlens=torch.tensor([0, 6]),
        gdp_chunk=object(),
    )
    conv = torch.full((3, 11, 3), 5.0)
    cache = torch.full((3, 1, 1, 2), 7.0)
    layer = attention.NanoGDP()
    layer._metadata = lambda: meta
    layer.q_dim, layer.k_dim, layer.v_dim, layer.output_dim = 2, 6, 3, 1
    layer.tp_size = layer.local_v_heads = layer.head_v_dim = 1
    layer.num_householder = 3
    layer.kv_cache = (conv, cache)
    layer._conv_state_and_weight = lambda: (conv, torch.ones(11, 4))
    layer.wqkv_gate = lambda x: (torch.ones(len(x), 12), None)
    layer.w_decay_beta = lambda x: (torch.zeros(len(x), 4), None)
    layer._beta_logits = lambda x: x.view(-1, 1, 3)
    layer._gates = lambda d, b: (d, b)
    layer._split_qkv = lambda x: (x[:, None, :2], x[:, 2:8].view(-1, 1, 3, 2), x[:, 8:].view(-1, 1, 3, 1))
    layer.o_norm = lambda x, gate: x
    layer.o_proj = lambda x: (x, None)
    monkeypatch.setattr(attention, "_expand_householder_updates", lambda *args: args)

    def prefill(**kwargs):
        assert kwargs["q"].shape[0] == 2
        assert kwargs["prebuilt_meta"] is meta.gdp_chunk
        assert kwargs["cu_seqlens"].tolist() == [0, 6]
        torch.testing.assert_close(kwargs["initial_state"], torch.zeros(1, 1, 2, 1))
        return torch.arange(6.0).view(1, 6, 1, 1), torch.full((1, 1, 2, 1), 11.0)

    monkeypatch.setattr(attention, "chunk_gated_delta_rule", prefill)
    out = layer(torch.tensor([9, 0, 1]), torch.zeros(3, 1))
    torch.testing.assert_close(out[:, 0], torch.tensor([7.0, 2.0, 5.0]))
    torch.testing.assert_close(cache[:, 0, 0, 0], torch.tensor([11.0, 7.0, 7.0]))
    torch.testing.assert_close(conv[:, 0], torch.tensor([[0.0, 1.0, 1.0], [5.0, 5.0, 5.0], [5.0, 5.0, 1.0]]))


def test_missing_gdp_metadata_only_allowed_for_profiling(nano_modules, monkeypatch):
    _, attention = nano_modules
    layer = attention.NanoGDP()
    layer.prefix = "layers.0.self_attn"
    layer._metadata = lambda: None
    context = SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(attention, "get_forward_context", lambda: context)
    x = torch.ones(1, 2)
    torch.testing.assert_close(layer(None, x), torch.zeros_like(x))
    context.attn_metadata = {"other": object()}
    with pytest.raises(RuntimeError, match=layer.prefix):
        layer(None, x)


@pytest.mark.parametrize(
    "omit,error",
    [
        (None, None),
        ("wk.weight", "qkv.weight.k"),
        ("dt_bias", "dt_bias"),
        ("mlp.experts.0.w2.weight_scale", "Incomplete Nano expert"),
    ],
)
def test_nano_load_requires_complete_text_and_expert_shards(nano_modules, monkeypatch, omit, error):
    from vllm.model_executor.layers.linear import StackedColumnParallelLinear
    from vllm.model_executor.models.utils import WeightsMapper

    model, _ = nano_modules
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)

    class TinyQKV(StackedColumnParallelLinear):
        shard_ids = ("q", "k", "v")

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.loaded_shard_ids = {}
            self.weight = torch.nn.Parameter(torch.zeros(3))
            self.weight.weight_loader = self.load_shard

        def _get_shard_size_mapping(self, shard):
            return 1

        def load_shard(self, param, data):
            self.validate_shard_id(data.shard_id, param)
            param[self.shard_ids.index(data.shard_id)] = data

    layer = torch.nn.Module()
    layer.config = SimpleNamespace(hybrid_layer_pattern="")
    layer.num_moe_layers = layer.num_routed_experts = 1
    layer.qkv = TinyQKV()
    layer.dt_bias = torch.nn.Parameter(torch.zeros(1))
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.ParameterDict({p: torch.zeros(1, 32, 32) for p in ("w1", "w2")})
    layer._packed_weights_mapper = lambda: WeightsMapper(
        orig_to_new_stacked={f"w{s}.": ("qkv.", s) for s in ("q", "k", "v")}
    )
    weights = {f"w{s}.weight": torch.tensor(float(i)) for i, s in enumerate(("q", "k", "v"), 1)}
    weights["dt_bias"] = torch.ones(1)
    for projection in ("w1", "w2"):
        prefix = f"mlp.experts.0.{projection}"
        weights[f"{prefix}.weight_scale"] = torch.full((32, 1), 127, dtype=torch.uint8)
        weights[f"{prefix}.weight"] = torch.full((32, 16), 0x21, dtype=torch.uint8)
    if error:
        del weights[omit]
        with pytest.raises(ValueError, match=error):
            model.AscendNanoForCausalLM.load_weights(layer, weights.items())
    else:
        loaded = model.AscendNanoForCausalLM.load_weights(layer, weights.items())
        assert loaded == set(dict(layer.named_parameters()))
        torch.testing.assert_close(layer.qkv.weight, torch.tensor([1.0, 2.0, 3.0]))
        torch.testing.assert_close(layer.mlp.experts.w2[0, :2, 0], torch.tensor([0.5, 1.0]))
