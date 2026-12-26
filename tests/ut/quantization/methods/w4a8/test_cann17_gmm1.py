# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import mrv2_draft_routing_context
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.fused_moe.moe_utils import enable_fusion_gmmswigluquant
from vllm_ascend.quantization.methods.w4a8 import w4a8


def model(arch="Qwen4MoeForConditionalGeneration", kind="qwen4_moe", dims=(2048, 512, 256)):
    text = NS(model_type=f"{kind}_text", hidden_size=dims[0], moe_intermediate_size=dims[1], num_experts=dims[2])
    return NS(hf_config=NS(architectures=[arch], model_type=kind, text_config=text))


class TestW4A8Gmm1Backend(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        install = stack.enter_context
        self.addCleanup(enable_fusion_gmmswigluquant.cache_clear)
        parallel = NS(enable_expert_parallel=True, enable_eplb=False)
        self.cfg = NS(model_config=model(), quant_config=Mock(quant_description={}), parallel_config=parallel)
        self.ops = install(patch.object(torch.ops, "_C_ascend", Mock()))
        self.probe = self.ops.is_cann17_weight_nz_v2_available
        self.probe.return_value = True
        self.cann = self.ops.grouped_matmul_swiglu_quant_weight_nz_v2_cann
        self.active = install(patch("vllm_ascend.ascend_config.get_ascend_config")).return_value
        install(patch.object(w4a8, "get_current_vllm_config", return_value=self.cfg))
        install(patch.multiple(w4a8, get_mc2_group=lambda: None, use_cann_megamoe=lambda _: False))
        install(patch.object(w4a8, "get_ascend_config", return_value=NS(enable_fused_mc2=1)))
        install(patch("vllm_ascend.ops.fused_moe.moe_mlp.maybe_record_event"))
        install(patch.object(torch.Tensor, "npu", lambda t: t, create=True))
        self.nz = install(patch.object(w4a8.torch_npu, "get_npu_format", return_value=29))
        install(patch.multiple(w4a8.torch_npu, npu_grouped_matmul=self.ops.gmm, npu_dynamic_quant=self.ops.quant))
        install(patch.object(w4a8.torch_npu, "npu_swiglu", self.ops.swiglu, create=True))

    def load(self, backend="auto", fusion=True, source=w4a8.ASCEND_QUANTIZATION_METHOD):
        self.cfg.quant_config.get_name.return_value = source
        config = w4a8.AscendFusionConfig(fusion_ops_gmmswigluquant=fusion, gmm1_backend=backend)
        self.active.ascend_fusion_config = config
        self.cfg.additional_config = {"ascend_fusion_config": config}
        method = w4a8.AscendW4A8DynamicFusedMoEMethod()
        compressed = source == w4a8.COMPRESSED_TENSORS_METHOD
        layer = NS(activation=MoEActivation.SILU, moe_config=NS(swiglu_limit=0))
        layer.w13_weight_scale, layer.w2_weight_scale = torch.ones(2, 64, 1), torch.ones(2, 16, 1)
        layer.w13_weight = torch.ones(2, 64 if compressed else 32, 16, dtype=torch.int8)
        layer.w2_weight = torch.ones(2, 16 if compressed else 8, 32, dtype=torch.int8)
        if not compressed:
            layer.w13_scale_bias, layer.w2_scale_bias = torch.ones(2, 64, 1), torch.zeros(2, 16, 16)
        method.process_weights_after_loading(layer)
        return method, layer

    def run_mlp(self, method, layer, kind=1, groups=(1, 2)):
        m = 3 if any(groups) else 0
        self.ops.gmm.return_value = [torch.ones(m, 16)]
        self.cann.return_value = self.ops.quant.return_value = (torch.ones(m, 32, dtype=torch.int8), torch.ones(m))
        self.ops.grouped_matmul_swiglu_quant_v2.return_value = self.cann.return_value
        experts = Mock(layer=layer, activation=layer.activation, lora_context=None)
        tokens = Mock(hidden_states=torch.zeros(m, 16, dtype=torch.int8), dynamic_scale=torch.ones(m))
        tokens.group_list, tokens.group_list_type = torch.tensor(groups, dtype=torch.int32), kind
        inputs = build_mlp_compute_input(fused_experts_input=experts, token_dispatch_output=tokens)
        self.assertIs(apply_moe_mlp(inputs, method)[0], self.ops.gmm.return_value[0])

    def test_model_allowlist_and_backend_modes(self):
        other = model("Qwen3NextForCausalLM", "qwen3_next")
        flash = "Qwen4ExpForConditionalGeneration"
        targets = (model(), model(kind="qwen4_exp"), model(flash, "qwen4_exp", (2560, 640, 512)))
        neighbors = (None, other, model("Qwen4ExpMTP", "qwen4_exp"), model(flash, "qwen4_exp", (4096, 1024, 512)))
        cases = [(m, "auto", True) for m in targets] + [(m, "auto", False) for m in neighbors]
        for owner, backend, hit in cases + [(other, "cann17", True), (model(), "custom18", False)]:
            with self.subTest(owner=owner, backend=backend):
                self.cfg.model_config = owner
                self.probe.reset_mock()
                method, _ = self.load(backend)
                self.assertIs(method._cann17_gmm1, self.cann if hit else None)
                self.assertEqual(self.probe.call_count, int(hit))

    def test_incompatible_layer_fallback_and_strict_error(self):
        method, layer = self.load()
        for obj, name, value in (
            *((layer, "w13_scale_bias", a) for a in (None, torch.ones(2, 64).half(), torch.ones(2, 63))),
            (layer, "w13_weight_scale", torch.ones(2, 64)),
            (layer, "w13_weight", layer.w13_weight.byte()),
            (self.nz, "return_value", 2),
            (layer, "w13_weight", torch.empty(2, 15, 8, dtype=torch.int32)),
            (layer, "w13_weight", torch.empty(2, 16, 7, dtype=torch.int32)),
            (layer.moe_config, "swiglu_limit", 7),
            (layer, "activation", MoEActivation.SITU),
            (layer.moe_config, "is_lora_enabled", True),
            (layer.moe_config, "ep_size", 2),
            (method, "tp_size", 2),
            (method, "use_expert_weight_list", True),
            (self.probe, "return_value", False),
        ):
            with self.subTest(field=name), patch.object(obj, name, value, create=True):
                with patch.object(w4a8.logger, "warning_once") as warn:
                    self.assertIsNone(method._select_cann17_gmm1(layer))
                    warn.assert_called_once()
                with patch.object(method, "_gmm1_backend", "cann17"), self.assertRaises(RuntimeError):
                    method._select_cann17_gmm1(layer)

    def test_per_model_fusion_isolation_and_mrv2_owner(self):
        for enabled in (False, True):
            enable_fusion_gmmswigluquant.cache_clear()
            self.run_mlp(*self.load("custom18", not enabled))
            self.assertEqual(enable_fusion_gmmswigluquant(), not enabled)
            self.ops.reset_mock()
            self.run_mlp(*self.load("auto", enabled))
            calls = (self.probe, self.cann, self.ops.gmm, self.ops.swiglu, self.ops.quant)
            self.assertEqual([op.call_count for op in calls], [1, 1, 1, 0, 0] if enabled else [0, 0, 2, 1, 1])
        self.ops.reset_mock()
        with self.assertRaises(RuntimeError):
            self.load("cann17", False)
        draft = NS(model_config=model("Qwen4ExpMTP", "qwen4_exp"))
        with mrv2_draft_routing_context(draft), patch.object(w4a8, "draft_megamoe_requires_mxfp", return_value=False):
            self.run_mlp(*self.load())
        self.ops.grouped_matmul_swiglu_quant_v2.assert_called_once()
        self.probe.assert_not_called()
        self.run_mlp(*self.load())
        self.cann.assert_called_once()

    def test_apply_moe_mlp_dispatch_contract(self):
        for source in (w4a8.ASCEND_QUANTIZATION_METHOD, w4a8.COMPRESSED_TENSORS_METHOD):
            method, layer = self.load(source=source)
            for kind, groups in ((1, [0, 0]), (0, [1, 3]), (1, [1, 2])):
                with self.subTest(source=source, groups=groups):
                    self.cann.reset_mock()
                    self.run_mlp(method, layer, kind, groups)
                    args, kwargs = self.cann.call_args
                    torch.testing.assert_close(args[7], torch.tensor([1, 2] if any(groups) else groups))
                    self.assertEqual(kwargs, {"group_list_type": 1})
                    self.assertIs(args[3][0], layer.w13_scale_bias)
                    w2 = self.ops.gmm.call_args.kwargs
                    self.assertIs(w2["x"][0], self.cann.return_value[0])
                    self.assertIs(w2["per_token_scale"][0], self.cann.return_value[1])
                    self.assertIs(w2["weight"][0], layer.w2_weight)
