# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest
import torch
from vllm.config import CUDAGraphMode, KVTransferConfig

from vllm_ascend.models.hy_v4_flash import native_model as model


@pytest.fixture
def runtime(monkeypatch):
    text = SimpleNamespace(
        validate_flash_config=lambda: None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        engram_layer_ids=[],
        enable_ihc=True,
        learnable_sink=True,
        gated_mla=True,
        gating_type="elementwise",
        swa_qk_rope_head_dim=64,
        num_attention_heads=32,
        swa_num_attention_heads=64,
    )
    monkeypatch.setattr(model, "is_950", lambda: True)
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text, dtype=torch.bfloat16, quantization="ascend", enforce_eager=False
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_dbo=False,
            tensor_parallel_size=1,
        ),
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        quant_config=SimpleNamespace(quant_description={"model_quant_type": "W4A8_MXFP", "group_size": 32}),
    )


def test_flash_eplb_target_only(runtime, monkeypatch):
    parallel = runtime.parallel_config
    parallel.enable_eplb = True
    # Guard older vLLM builds even when DFly is off.
    monkeypatch.setattr(model, "TargetForCausalLM", SimpleNamespace())
    with pytest.raises(ValueError, match="76153"):
        model.validate_runtime(runtime)
    monkeypatch.setattr(model, "TargetForCausalLM", SimpleNamespace(set_eplb_state=lambda: None))
    parallel.enable_elastic_ep = False
    parallel.enable_expert_parallel = True
    parallel.expert_placement_strategy = "linear"
    parallel.eplb_config = SimpleNamespace(num_redundant_experts=0, initial_placement=None)
    runtime.speculative_config = SimpleNamespace(method="dfly", draft_enable_eplb=False)
    model.validate_runtime(runtime)

    runtime.speculative_config.draft_enable_eplb = True
    with pytest.raises(ValueError, match="draft_enable_eplb"):
        model.validate_runtime(runtime)
    runtime.speculative_config = None
    parallel.enable_elastic_ep = True
    with pytest.raises(ValueError, match="fixed ranks"):
        model.validate_runtime(runtime)
    parallel.enable_elastic_ep = False
    parallel.eplb_config.num_redundant_experts = 1
    with pytest.raises(ValueError, match="redundant"):
        model.validate_runtime(runtime)
    parallel.eplb_config.num_redundant_experts = 0
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=1))
    with pytest.raises(ValueError, match="enable_fused_mc2"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize(
    "tp,pp,dp,connector,layerwise",
    [
        (4, 1, 1, "MooncakeConnectorV2", False),
        (1, 1, 4, "MooncakeConnectorV2", False),
        (2, 2, 1, "MooncakeConnectorV2", False),
        (1, 1, 4, "MooncakeConnectorV2", True),
        (4, 1, 1, "AscendStoreConnector", True),
    ],
)
def test_flash_runtime_accepts_kv_transfer_configs(runtime, tp, pp, dp, connector, layerwise):
    runtime.model_config.quantization = None
    runtime.model_config.enforce_eager = True
    runtime.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    parallel = runtime.parallel_config
    parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size = tp, pp, dp
    parallel.use_sequence_parallel_moe = pp > 1
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector=connector,
        kv_role="kv_producer" if dp == 1 else "kv_consumer",
        kv_connector_extra_config={"use_layerwise": layerwise},
    )
    model.validate_runtime(runtime)


@pytest.mark.parametrize("push", [False, True])
def test_flash_runtime_accepts_layerwise_pool_with_pd(runtime, push):
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {"use_layerwise": push}},
                {"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": {"use_layerwise": True}},
            ]
        },
    )
    model.validate_runtime(runtime)


def test_modelslim_mxfp4_weights_with_fp8_kv(runtime):
    model.validate_runtime(runtime)


@pytest.mark.parametrize("recipe", ["W4A8_MXFP", "W4A4_MXFP4"])
def test_routed_megamoe(runtime, monkeypatch, recipe):
    runtime.quant_config.quant_description["model_quant_type"] = recipe
    if recipe == "W4A4_MXFP4":
        runtime.kv_transfer_config = _mooncake_transfer("kv_producer")
        runtime.model_config.enforce_eager = True
        runtime.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    ascend = SimpleNamespace(enable_fused_mc2=1, megamoe_shared_expert_fusion=False)
    monkeypatch.setattr(model, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(model, "use_cann_megamoe", lambda vc: vc is runtime)
    model.validate_runtime(runtime)
    ascend.megamoe_shared_expert_fusion = True
    with pytest.raises(ValueError, match="MegaMoE"):
        model.validate_runtime(runtime)
    ascend.megamoe_shared_expert_fusion = False
    monkeypatch.setattr(model, "use_cann_megamoe", lambda vc: False)
    with pytest.raises(ValueError, match="MegaMoE"):
        model.validate_runtime(runtime)


def _mooncake_transfer(role):
    return SimpleNamespace(
        kv_role=role,
        kv_connector="MooncakeConnectorV2",
        get_from_extra_config=lambda key, default: default,
    )


def test_modelslim_w4a4_supports_dedicated_prefill(runtime):
    runtime.kv_transfer_config = _mooncake_transfer("kv_producer")
    runtime.quant_config.quant_description["model_quant_type"] = "W4A4_MXFP4"
    model.validate_runtime(runtime)


@pytest.mark.parametrize(
    "recipe,role,is_950,group_size",
    [
        ("W4A4_MXFP4", None, True, 32),
        ("W4A4_MXFP4", "kv_consumer", True, 32),
        ("W4A4_MXFP4", "kv_producer", False, 32),
        ("W4A4_MXFP4", "kv_producer", True, 64),
        ("W4A8_DYNAMIC", None, True, 32),
        ("W4A8_MXFP", None, True, 64),
        ("W4A8_MXFP", None, False, 32),
    ],
)
def test_unsupported_modelslim_config(runtime, monkeypatch, recipe, role, is_950, group_size):
    monkeypatch.setattr(model, "is_950", lambda: is_950)
    runtime.kv_transfer_config = _mooncake_transfer(role) if role else None
    runtime.quant_config.quant_description = {"model_quant_type": recipe, "group_size": group_size}
    with pytest.raises(ValueError, match="group size 32 on Ascend 950"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("block", [(128, 128), (64, 128)])
def test_native_fp8_retains_its_block_scale_contract(runtime, block):
    runtime.model_config.quantization = "fp8"
    runtime.quant_config = SimpleNamespace(weight_block_size=block)
    if block == (128, 128):
        model.validate_runtime(runtime)
    else:
        with pytest.raises(ValueError, match="128x128 block scales"):
            model.validate_runtime(runtime)


def test_aclgraph_requires_fp8_kv_cache(runtime):
    runtime.cache_config.cache_dtype = "auto"
    with pytest.raises(ValueError, match="requires FP8 KV cache"):
        model.validate_runtime(runtime)


class TestModelOwnedQuantization(TestCase):
    def test_mxfp4_fusion_and_group_limit_preserve_clipping(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from vllm_ascend.models.hy_v4_flash import moe

        hidden = torch.tensor([[20.0, -20.0, 2.0, -20.0, 20.0, 3.0]])
        gate, up = hidden.chunk(2, -1)
        expected = torch.nn.functional.silu(gate.clamp(max=7)) * up.clamp(-7, 7)
        for cls in (moe._ClampedW4A4MoE, moe._ClampedW4A8MoE):
            for group_type, groups in ((0, 3), (1, 256), (1, 257), (2, 3)):
                with self.subTest(cls=cls.__name__, group_type=group_type, groups=groups):
                    method = object.__new__(cls)
                    method._fp4_weights = True
                    method.clamp_scale_alg = 0
                    inputs = SimpleNamespace(
                        activation=MoEActivation.SILU,
                        swiglu_limit=7.0,
                        group_list_type=group_type,
                        group_list=torch.zeros(groups, dtype=torch.int64),
                    )

                    def fused(x, **kwargs):
                        self.assertEqual(kwargs["swiglu_mode"], 2)
                        self.assertEqual((kwargs["glu_alpha"], kwargs["glu_bias"], kwargs["scale_alg"]), (1.0, 0.0, 0))
                        g, u = x.chunk(2, -1)
                        return torch.nn.functional.silu(g.clamp(max=kwargs["clamp_limit"])) * u.clamp(
                            -7, 7
                        ), torch.ones(1)

                    with (
                        patch.object(method, "apply_gmm1", return_value=hidden.clone()),
                        patch.object(method, "apply_act_quant", side_effect=lambda _, x: (x, torch.ones(1))) as quant,
                        patch.object(
                            moe.torch_npu,
                            "npu_swiglu",
                            side_effect=lambda x: torch.nn.functional.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1],
                        ),
                        patch.object(moe.torch_npu, "npu_swiglu_mx_quant", side_effect=fused, create=True) as fusion,
                    ):
                        actual, _ = method.apply_gmm1_act_quant(inputs)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    fallback = group_type == 2 or groups > 256
                    self.assertEqual(quant.call_count, int(fallback))
                    self.assertEqual(fusion.call_count, int(not fallback))

    def test_mxfp8_preserves_public_scheme_state_without_repacking(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from vllm_ascend.models.hy_v4_flash import moe
        from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

        original = object.__new__(moe.AscendW8A8MXFP8DynamicFusedMoEMethod)
        original.layout_state = object()
        inputs = MoEMlpComputeInput(
            torch.empty(2, 32), torch.tensor([2]), 1, None, None, None, None, True, swiglu_limit=7.0
        )
        projection = torch.ones(2, 32)
        result = (torch.ones(2, 16), torch.ones(2))
        for scale_alg in (0, 1):
            with self.subTest(scale_alg=scale_alg):
                original._dynamic_mx_quant_scale_alg = scale_alg
                method = moe._ClampedMXFP8MoE(original)
                self.assertIs(method.layout_state, original.layout_state)
                with (
                    patch.object(method, "apply_gmm1", return_value=projection),
                    patch.object(moe.torch_npu, "npu_swiglu_mx_quant", return_value=result, create=True) as shared,
                ):
                    actual, actual_scale = method.apply_gmm1_act_quant(inputs)
                    self.assertIs(actual, result[0])
                    self.assertIs(actual_scale, result[1])
                self.assertIs(shared.call_args.args[0], projection)
                self.assertEqual(method.clamp_scale_alg, scale_alg)
                self.assertEqual(shared.call_args.kwargs["swiglu_mode"], 2)
                self.assertEqual(shared.call_args.kwargs["clamp_limit"], 7.0)
                self.assertEqual(inputs.activation, MoEActivation.SILU)

    def test_dense_query_retains_resolved_block_weights(self):
        from vllm_ascend.models.hy_v4_flash import native_attention as attention
        from vllm_ascend.quantization.methods.w8a8.fp8_block import resolve_block_scales

        original = object.__new__(attention.AscendFp8BlockLinearMethod)
        original.block_n = original.block_k = 128
        original.model_dtype = torch.bfloat16
        original.layout_state = object()
        method = attention._DenseQueryProjection(original)
        self.assertIs(method.layout_state, original.layout_state)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.ones(128, 128, dtype=torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(torch.full((1, 1), 1.5), requires_grad=False)
        expected = resolve_block_scales(layer.weight, layer.weight_scale_inv, 128, 128, torch.bfloat16)
        with patch.object(attention, "maybe_trans_nz", side_effect=lambda x: x):
            method.process_weights_after_loading(layer)
        self.assertFalse(method.use_mxfp8)
        self.assertFalse(hasattr(layer, "weight_scale_inv"))
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,local,expected",
    [
        (None, 7, [24]),
        (0, 0, []),
        (1, 1, [6]),
        (6, 6, [6]),
        (7, 7, [24]),
        (24, 9, [24]),
        (49, 49, [96]),
        (96, 96, [96]),
        (97, 97, [96, 6]),
        (193, 7, [96, 96, 6]),
        (192, 0, [96, 96]),
        (513, 513, [96] * 6),
    ],
)
def test_latent_moe_dispatch_uses_dp_max(monkeypatch, tokens, local, expected):
    from vllm_ascend.models.hy_v4_flash import moe

    monkeypatch.setattr(moe, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=tokens))
    monkeypatch.setattr(moe.HYV4FlashMoE, "forward", lambda *args: pytest.fail("unexpected native MoE"))
    layer = object.__new__(moe.AscendFlashMoE)
    torch.nn.Module.__init__(layer)
    layer.gate = lambda x: (x + 1, None)
    runtime = SimpleNamespace(sizes=(6, 24, 96), world=1)
    layer.latent_moe = moe.LatentMoELayer(runtime, {}, {})
    calls = []

    def launch(x, logits, bias, scale, capacity):
        assert len(x) <= capacity
        if x.numel():
            torch.testing.assert_close(logits, x + 1)
        calls.append(capacity)
        return x + 2

    monkeypatch.setattr(layer.latent_moe, "_launch", launch)
    layer.expert_bias = None
    layer._router_scale = 3.998
    x = torch.arange(local * 4, dtype=torch.float32).reshape(1, local, 4)
    torch.testing.assert_close(layer(x), x + 2)
    assert calls == expected


def test_latent_moe_workspace_bound():
    from vllm_ascend.models.hy_v4_flash.latent_moe import _program_sizes

    layout = SimpleNamespace(max_output=8 * 16, intermediate=1536)
    sizes = _program_sizes((6, 96, 8192, 16384), layout)
    assert sizes[:2] == (6, 96)
    assert len(sizes) == 3
    assert sizes[-1] * 128 * 3072 < 2**31 <= (sizes[-1] + 1) * 128 * 3072


def test_latent_moe_owns_only_packed_storage():
    from vllm_ascend.models.hy_v4_flash.latent_moe import install_weights

    def module(*names):
        m = torch.nn.Module()
        m.quant_method = object()
        for name in names:
            m.register_parameter(name, torch.nn.Parameter(torch.ones(2), requires_grad=False))
        return m

    routed = module("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    shared = SimpleNamespace(gate_up_proj=module("weight", "weight_scale"), down_proj=module("weight", "weight_scale"))
    moe = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=routed),
        shared_experts=shared,
        gate=module("weight"),
        routed_expert_down_proj=module("weight"),
        routed_expert_up_proj=module("weight"),
        combine_output_norm=module("weight"),
    )
    names = (
        "weights",
        "weight_scales",
        "weight2",
        "weight_scales2",
        "shared_weight1",
        "shared_scale1",
        "shared_weight2",
        "shared_scale2",
        "down_weight",
        "up_weight",
        "norm_weight",
    )
    packed = {name: torch.full((3,), i, dtype=torch.uint8) for i, name in enumerate(names)}
    modules = [routed, shared.gate_up_proj, shared.down_proj, moe.routed_expert_down_proj, moe.routed_expert_up_proj]
    params = [p for m in [*modules, moe.combine_output_norm] for p in m.parameters()]
    install_weights(moe, packed)
    assert all(m.quant_method is None for m in modules)
    assert moe.gate.quant_method is not None
    for param, name in zip(params, names, strict=True):
        assert param.data_ptr() == packed[name].data_ptr()


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_latent_moe_configuration(runtime, monkeypatch, world):
    from vllm_ascend.models.hy_v4_flash import latent_moe

    monkeypatch.setattr("vllm_ascend.device.device_config.is_950", lambda: True)
    runtime.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    runtime.load_config = SimpleNamespace(load_format="auto")
    runtime.model_config.enable_sleep_mode = False
    pc = runtime.parallel_config
    pc.enable_expert_parallel = world > 1
    pc.data_parallel_size = pc.data_parallel_size_local = world
    pc.enable_elastic_ep = False
    pc.expert_placement_strategy = "linear"
    pc.eplb_config = SimpleNamespace(num_redundant_experts=0)
    cfg = SimpleNamespace(
        hidden_size=3072,
        routed_expert_hidden_size=1536,
        expert_hidden_dim=1536,
        num_experts=512,
        num_shared_experts=1,
        num_experts_per_tok=16,
        route_norm=True,
        swiglu_limit=10,
        sandwich_norm=True,
        rms_norm_eps=1e-5,
    )
    latent_moe.validate_config(runtime, cfg)
    if world > 1:
        pc.enable_expert_parallel = False
        with pytest.raises(ValueError, match="expert parallelism"):
            latent_moe.validate_config(runtime, cfg)
        pc.enable_expert_parallel = True
        pc.data_parallel_size_local = world // 2
        with pytest.raises(ValueError, match="single-node"):
            latent_moe.validate_config(runtime, cfg)
        pc.data_parallel_size_local = world
    pc.enable_eplb = True
    with pytest.raises(ValueError, match="EPLB"):
        latent_moe.validate_config(runtime, cfg)
    pc.enable_eplb = False
    cfg.num_experts_per_tok = 8
    with pytest.raises(ValueError, match="layout"):
        latent_moe.validate_config(runtime, cfg)


def test_latent_moe_padding_and_output_lifetime(monkeypatch):
    from vllm_ascend.models.hy_v4_flash import latent_moe as dsl

    rows, k = 12, dsl.TOP_K
    tensors = {
        "x": torch.ones(rows, 4),
        "topk_ids": torch.full((rows * k,), -1, dtype=torch.int32),
        "topk_weights": torch.ones(rows, k),
        "output": torch.zeros(rows, 4),
    }
    dummy = torch.arange(k, dtype=torch.int32)
    program = SimpleNamespace(
        tensors=tensors,
        dummy=dummy,
        artifact=lambda block_num: tensors["output"].copy_(tensors["x"]),
    )
    runtime = SimpleNamespace(programs={rows: program}, workers=32, sizes=(rows,))
    layer = dsl.LatentMoELayer(runtime, {}, {rows: ()})
    probs = torch.full((1, k), 1 / k)
    ids = dummy.flip(0).unsqueeze(0)
    monkeypatch.setattr(dsl.torch_npu, "npu_moe_gating_top_k", lambda logits, **kwargs: (probs, ids, None))
    x = torch.full((1, 4), 2.0)
    output = layer.forward(x, torch.ones(1, 512), None, 3.998, rows)
    torch.testing.assert_close(tensors["topk_ids"].view(rows, k), torch.cat((ids, dummy.expand(rows - 1, k))))
    torch.testing.assert_close(tensors["topk_weights"][:1], probs)
    assert not tensors["topk_weights"][1:].any()
    assert not tensors["x"][1:].any()
    tensors["output"].zero_()
    torch.testing.assert_close(output, x)

    # With remote tokens but no local requests, the rank must still launch
    # the padded kernel to process assignments from other ranks.
    from vllm_ascend.models.hy_v4_flash import moe

    runtime.sizes = (rows,)
    monkeypatch.setattr(moe, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=rows))
    monkeypatch.setattr(dsl.torch_npu, "npu_moe_gating_top_k", lambda *args, **kwargs: pytest.fail("idle top-k"))
    idle = object.__new__(moe.AscendFlashMoE)
    torch.nn.Module.__init__(idle)
    idle.latent_moe = layer
    idle.gate = lambda x: pytest.fail("idle gate")
    idle.expert_bias = None
    idle._router_scale = 1.0
    tensors["output"].fill_(1)
    assert idle(x[:0]).shape == (0, 4)
    assert not tensors["output"].any()
    assert not tensors["topk_weights"].any()


def test_latent_moe_target_sizes(runtime):
    from vllm_ascend.models.hy_v4_flash.latent_moe import decode_sizes

    runtime.scheduler_config = SimpleNamespace(max_num_batched_tokens=128, max_num_seqs=20)
    runtime.uniform_decode_query_len = 6
    runtime.get_decode_cudagraph_query_lens = lambda query: {query: 20}
    cc = runtime.compilation_config
    cc.decode_cudagraph_capture_request_sizes = [16, 1, 4, 4, 32]
    cc.max_cudagraph_capture_size = 128
    cc.max_decode_cudagraph_capture_tokens = 100
    assert decode_sizes(runtime) == (6, 24, 96)
    runtime.speculative_config = SimpleNamespace(enable_adaptive_verification=True)
    runtime.get_varlen_decode_cudagraph_token_sizes = lambda query: [query, 2, 32, 2]
    assert decode_sizes(runtime) == (2, 6, 32)
    cc.cudagraph_mode = CUDAGraphMode.NONE
    assert decode_sizes(runtime) == (120,)


def test_latent_moe_pack_once_across_sizes(monkeypatch):
    from vllm_ascend.models.hy_v4_flash import latent_moe as dsl

    calls = []

    def pack(layout, moe):
        calls.append(moe)
        return {"weight": torch.ones(1)}

    monkeypatch.setattr(dsl, "pack_layer", pack)
    sizes = (6, 24, 96)
    layout = SimpleNamespace(world=4, experts_per_rank=128)
    programs = {size: SimpleNamespace(layout=layout, bind=lambda w: (w["weight"],)) for size in sizes}
    runtime = SimpleNamespace(sizes=sizes, programs=programs, rank=2)
    moe = SimpleNamespace(ep_size=4, ep_rank=2, n_local_physical_experts=128)
    layer = dsl.LatentMoERuntime.bind(runtime, moe)
    assert calls == [moe]
    assert all(layer.args[size][0] is layer.weights["weight"] for size in sizes)

    moe.ep_rank = 1
    with pytest.raises(ValueError, match="expert mapping"):
        dsl.LatentMoERuntime.bind(runtime, moe)
    assert len(calls) == 1


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_latent_moe_ep_shard(monkeypatch, world):
    from vllm_ascend.models.hy_v4_flash import latent_moe as dsl

    group = object()
    monkeypatch.setattr(dsl.dist, "get_world_size", lambda g: world if g is group else 0)
    monkeypatch.setattr(dsl.dist, "get_rank", lambda g: world - 1 if g is group else -1)
    assert dsl._ep_topology(group, world) == (world, world - 1)
    with pytest.raises(ValueError, match="EP to match DP"):
        dsl._ep_topology(group, world * 2)

    # Compact projection dimensions retain the real number of experts per rank.
    local = 512 // world
    gmm = SimpleNamespace(experts=local, n=64, k=128, scale_groups=4)
    weight = torch.zeros(local, 64, 64, dtype=torch.uint8)
    scales = torch.arange(local * 64 * 4, dtype=torch.uint8).reshape(local, 64, 4)
    data, packed = dsl._routed_weights(gmm, weight, scales)
    assert data.shape == weight.shape
    assert packed.shape == (local, 64, 2, 2)
    torch.testing.assert_close(packed.flatten(2), scales)
    with pytest.raises(ValueError, match="weight shape"):
        dsl._routed_weights(gmm, weight[:-1], scales)
    with pytest.raises(ValueError, match="scales"):
        dsl._routed_weights(gmm, weight, scales[:-1])
