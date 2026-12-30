# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from operator import attrgetter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest
import torch
from vllm.config import CUDAGraphMode, KVTransferConfig

from vllm_ascend.models.hy_v4_flash import native_model as model
from vllm_ascend.models.hy_v4_flash.dfly_config import AscendFlashDFlyConfig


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
            use_sequence_parallel_moe=False,
        ),
        use_v2_model_runner=True,
        scheduler_config=SimpleNamespace(async_scheduling=True),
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
        (2, 2, 1, "AscendStoreConnector", True),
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


@pytest.fixture
def eager_pp(runtime, pp, role):
    runtime.parallel_config.pipeline_parallel_size = pp
    runtime.parallel_config.tensor_parallel_size = 2
    runtime.model_config.enforce_eager = True
    runtime.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    runtime.kv_transfer_config = _mooncake_transfer(role) if role else None
    return runtime


@pytest.mark.parametrize(
    "pp,role,method,sequence_parallel,error",
    [
        (1, None, "dfly", True, None),
        (2, None, None, False, None),
        (2, None, "dfly", False, None),
        (2, None, "dfly", True, "sequence-parallel MoE"),
        (2, "kv_consumer", "dfly", False, None),
        (2, "kv_consumer", "dfly", True, "sequence-parallel MoE"),
        (3, "kv_consumer", "dfly", False, None),
        (4, "kv_consumer", "dfly", False, None),
        (2, "kv_consumer", None, False, None),
        (2, "kv_consumer", None, True, "sequence-parallel MoE"),
        (2, "kv_producer", "dfly", False, "PP prefill does not support speculative decoding"),
        # The connector validates whether it accepts both KV roles.
        (2, "kv_both", "dfly", False, None),
        (2, None, "mtp", False, "requires DFly"),
    ],
)
def test_pipeline_decode_roles(eager_pp, method, sequence_parallel, error):
    eager_pp.parallel_config.use_sequence_parallel_moe = sequence_parallel
    eager_pp.speculative_config = SimpleNamespace(method=method) if method else None
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        model.validate_runtime(eager_pp)


@pytest.mark.parametrize("pp,role", [(2, None), (2, "kv_consumer")])
def test_pipeline_dfly_requires_async_scheduling(eager_pp):
    eager_pp.scheduler_config.async_scheduling = False
    model.validate_runtime(eager_pp)
    eager_pp.speculative_config = SimpleNamespace(method="dfly")
    with pytest.raises(ValueError, match="requires async scheduling"):
        model.validate_runtime(eager_pp)
    eager_pp.parallel_config.pipeline_parallel_size = 1
    model.validate_runtime(eager_pp)


def test_pipeline_eager_requires_ihc(runtime):
    runtime.parallel_config.pipeline_parallel_size = 2
    runtime.model_config.enforce_eager = True
    runtime.model_config.hf_text_config.enable_ihc = False
    with pytest.raises(ValueError, match="requires iHC"):
        model.validate_runtime(runtime)


_PP_GRAPH_ERROR = "PP graph mode.*--enforce-eager"


@pytest.mark.parametrize(
    "field,value,error",
    [
        (None, None, None),
        ("kv_transfer_config", _mooncake_transfer("kv_producer"), _PP_GRAPH_ERROR),
        ("kv_transfer_config", _mooncake_transfer("kv_both"), _PP_GRAPH_ERROR),
        ("kv_transfer_config", None, _PP_GRAPH_ERROR),
        ("speculative_config", None, _PP_GRAPH_ERROR),
        ("parallel_config.tensor_parallel_size", 2, None),
        ("parallel_config.data_parallel_size", 2, None),
        ("parallel_config.tensor_parallel_size", 3, "num_attention_heads must be divisible by tensor_parallel_size"),
        ("parallel_config.pipeline_parallel_size", 3, _PP_GRAPH_ERROR),
        ("parallel_config.pipeline_parallel_size", 4, _PP_GRAPH_ERROR),
        ("model_config.hf_text_config.enable_ihc", False, "requires iHC"),
        ("model_config.quantization", None, _PP_GRAPH_ERROR),
        ("compilation_config.cudagraph_mode", CUDAGraphMode.NONE, _PP_GRAPH_ERROR),
        ("speculative_config.method", "mtp", "requires DFly"),
        *[("speculative_config.num_speculative_tokens", k, None) for k in (None, 1, 2, 3, 4)],
        ("speculative_config.num_speculative_tokens", 6, _PP_GRAPH_ERROR),
        ("scheduler_config.async_scheduling", False, "async scheduling"),
        ("cache_config.cache_dtype", "bfloat16", "FP8 KV cache"),
        ("kv_transfer_config.get_from_extra_config", {"use_layerwise": True}.get, None),
        ("kv_transfer_config.kv_connector", "AscendStoreConnector", None),
    ],
)
def test_pp2_consumer_decode_graph(runtime, monkeypatch, field, value, error):
    runtime.parallel_config.pipeline_parallel_size = 2
    runtime.parallel_config.data_parallel_size = 1
    runtime.kv_transfer_config = _mooncake_transfer("kv_consumer")
    runtime.model_config.hf_config = SimpleNamespace(dfly_block_size=6)
    runtime.speculative_config = SimpleNamespace(
        method="dfly", num_speculative_tokens=5, target_model_config=runtime.model_config
    )
    if field:
        path, _, attr = field.rpartition(".")
        monkeypatch.setattr(attrgetter(path)(runtime) if path else runtime, attr, value)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        if field == "speculative_config.num_speculative_tokens":
            AscendFlashDFlyConfig.resolve_num_speculative_tokens(runtime.speculative_config)
        model.validate_runtime(runtime)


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
