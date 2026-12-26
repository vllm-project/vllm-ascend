# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import mrv2_draft_routing_context
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.fused_moe.moe_utils import enable_fusion_gmmswigluquant
from vllm_ascend.quantization.methods.w4a8 import w4a8


def _model(architecture="Qwen4MoeForConditionalGeneration", kind="qwen4_moe", dims=(2048, 512, 256)):
    k, intermediate, experts = dims
    text = SimpleNamespace(
        model_type=f"{kind}_text", hidden_size=k, moe_intermediate_size=intermediate, num_experts=experts
    )
    hf = SimpleNamespace(architectures=[architecture], model_type=kind, text_config=text)
    return SimpleNamespace(hf_config=hf, hf_text_config=text)


def _loaded_shard(k=16, n=64):
    return SimpleNamespace(
        activation=MoEActivation.SILU,
        moe_config=SimpleNamespace(swiglu_limit=None),
        w13_weight=torch.empty(2, k, n // 8, dtype=torch.int32),
        w13_weight_scale=torch.empty(2, n, dtype=torch.int64),
        w13_scale_bias=torch.empty(2, n, dtype=torch.float32),
    )


def _checkpoint_shard():
    layer = _loaded_shard()
    layer.w13_weight = torch.zeros(2, 32, 16, dtype=torch.int8)
    layer.w2_weight = torch.zeros(2, 8, 32, dtype=torch.int8)
    layer.w13_weight_scale = torch.ones(2, 64, 1)
    layer.w2_weight_scale = torch.ones(2, 16, 1)
    layer.w13_scale_bias = torch.ones(2, 64, 1)
    layer.w2_scale_bias = torch.zeros(2, 16, 16)
    return layer


class TestW4A8Gmm1Backend(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, VLLM_ASCEND_GMM1_BACKEND="auto"))
        self.probe = Mock(return_value=True)
        self.cann = Mock(return_value=(torch.zeros(3, 32, dtype=torch.int8), torch.ones(3)))
        self.legacy = Mock(return_value=(torch.ones(3, 32, dtype=torch.int8), torch.ones(3)))
        self.ops = SimpleNamespace(
            is_cann17_weight_nz_v2_available=self.probe,
            grouped_matmul_swiglu_quant_weight_nz_v2_cann=self.cann,
            grouped_matmul_swiglu_quant_v2=self.legacy,
        )
        stack.enter_context(patch.object(torch.ops, "_C_ascend", self.ops))
        self.format = stack.enter_context(patch.object(w4a8.torch_npu, "get_npu_format", return_value=29))
        self.config = SimpleNamespace(
            model_config=_model(),
            quant_config=Mock(quant_description={"group_size": 0}),
            parallel_config=SimpleNamespace(enable_expert_parallel=True, enable_eplb=False),
        )
        self.config.quant_config.get_name.return_value = w4a8.ASCEND_QUANTIZATION_METHOD
        stack.enter_context(patch.object(w4a8, "get_current_vllm_config", return_value=self.config))
        stack.enter_context(patch.object(w4a8, "get_mc2_group", return_value=None))
        stack.enter_context(patch.object(w4a8, "use_cann_megamoe", return_value=False))
        stack.enter_context(patch.object(w4a8, "draft_megamoe_requires_mxfp", return_value=False))
        stack.enter_context(patch.object(torch.Tensor, "npu", lambda t: t, create=True))
        self.method = w4a8.AscendW4A8DynamicFusedMoEMethod()

    def test_model_allowlist_and_forced_boundary(self):
        q38 = "Qwen4ExpForConditionalGeneration"
        dims = (2560, 640, 512)
        for model in (_model(), _model(kind="qwen4_exp"), _model(q38, "qwen4_exp", dims)):
            with self.subTest(model=model):
                k, i = model.hf_text_config.hidden_size, model.hf_text_config.moe_intermediate_size
                self.config.model_config = model
                method = w4a8.AscendW4A8DynamicFusedMoEMethod()
                self.assertIs(method._select_cann17_gmm1(_loaded_shard(k, 2 * i)), self.cann)
        self.probe.reset_mock()
        for model in (
            None,
            _model("Qwen3NextForCausalLM", "qwen3_next", dims),
            _model("Qwen4ExpMTP", "qwen4_exp", dims),
            _model(q38, "qwen4_moe", dims),
            _model(q38, "qwen4_exp", (4096, 1024, 512)),
        ):
            with self.subTest(model=model):
                self.config.model_config = model
                method = w4a8.AscendW4A8DynamicFusedMoEMethod()
                self.assertIsNone(method._select_cann17_gmm1(_loaded_shard()))
        self.probe.assert_not_called()
        self.config.model_config = _model("Qwen3NextForCausalLM", "qwen3_next", dims)
        with patch.dict(os.environ, VLLM_ASCEND_GMM1_BACKEND="cann17"):
            method = w4a8.AscendW4A8DynamicFusedMoEMethod()
            self.assertIs(method._select_cann17_gmm1(_loaded_shard()), self.cann)
            with self.assertRaisesRegex(RuntimeError, "K=15"):
                method._select_cann17_gmm1(_loaded_shard(k=15))
            self.probe.return_value = False
            with self.assertRaisesRegex(RuntimeError, "symbols unavailable"):
                method._select_cann17_gmm1(_loaded_shard())

    def _check_fallback(self, layer, reason):
        with patch.object(w4a8.logger, "warning_once") as log:
            self.assertIsNone(self.method._select_cann17_gmm1(layer))
            self.assertIn(reason, str(log.call_args))
        with patch.object(self.method, "_gmm1_backend", "cann17"), self.assertRaisesRegex(RuntimeError, reason):
            self.method._select_cann17_gmm1(layer)

    def test_missing_bindings_and_unavailable_symbols(self):
        for name in ("is_cann17_weight_nz_v2_available", "grouped_matmul_swiglu_quant_weight_nz_v2_cann"):
            with self.subTest(name=name), patch.dict(vars(self.ops)):
                delattr(self.ops, name)
                self._check_fallback(_loaded_shard(), name)
                setattr(self.ops, name, None)
                self._check_fallback(_loaded_shard(), "not callable")
        self.probe.assert_not_called()
        self.probe.return_value = False
        self._check_fallback(_loaded_shard(), "symbols unavailable")
        self.probe.side_effect = OSError("missing library")
        self._check_fallback(_loaded_shard(), "missing library")

    def test_weight_and_activation_constraints(self):
        for field, value, reason in (
            ("w13_weight", torch.empty(2, 16, 8, dtype=torch.int8), "int32"),
            ("w13_weight_scale", torch.empty(2, 64), "int64"),
            ("w13_weight_scale", torch.empty(2, 1, 64, dtype=torch.int64), "int64"),
            ("w13_scale_bias", torch.empty(2, 64, dtype=torch.bfloat16), "float32"),
            ("w13_scale_bias", torch.empty(2, 63), "float32"),
            ("w13_scale_bias", torch.empty(0), "weight_assist_matrix"),
            ("moe_config", SimpleNamespace(swiglu_limit=7.0), "swiglu_limit"),
            ("activation", MoEActivation.SITU, "SiLU"),
        ):
            with self.subTest(field=field, reason=reason):
                layer = _loaded_shard()
                setattr(layer, field, value)
                self._check_fallback(layer, reason)
        self._check_fallback(_loaded_shard(k=15), "K=15")
        self._check_fallback(_loaded_shard(n=56), "N=56")
        self.format.return_value = 2
        self._check_fallback(_loaded_shard(), "FRACTAL_NZ")
        self.probe.assert_not_called()

    def test_preserves_unfused_and_eplb_dispatch(self):
        self.method.tp_size = 2
        for k, n in ((2048, 512), (2560, 640)):
            self._check_fallback(_loaded_shard(k, n), "MoE TP=1")
        self.method.tp_size = 1
        self.method.use_expert_weight_list = True
        self._check_fallback(_loaded_shard(), "EPLB")
        self.method.use_expert_weight_list = False
        layer = _loaded_shard()
        layer.moe_config.is_lora_enabled = True
        self._check_fallback(layer, "MoE LoRA")
        layer.moe_config.is_lora_enabled = False
        layer.moe_config.ep_size = 2
        with patch.object(w4a8, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=1)):
            self._check_fallback(layer, "enable_fused_mc2=0")
        self.probe.assert_not_called()

    def test_fusion_disabled_then_enabled(self):
        self._run_two_models(False, "cann17", "auto", "custom18")

    def test_fusion_enabled_then_disabled(self):
        self._run_two_models(True, "auto", "custom18", "cann17")

    def _run_two_models(self, first_enabled, *backends):
        # Isolate tests, but keep the real shared input builder cache across model switches.
        enable_fusion_gmmswigluquant.cache_clear()
        self.addCleanup(enable_fusion_gmmswigluquant.cache_clear)
        with patch.dict(os.environ, VLLM_ASCEND_GMM1_BACKEND=""):
            self._load_and_dispatch(first_enabled, "custom18")
            for backend in backends:
                with self.subTest(backend=backend):
                    self._load_and_dispatch(not first_enabled, backend)

    def _load_and_dispatch(self, enabled, backend):
        fusion = {"fusion_ops_gmmswigluquant": enabled, "gmm1_backend": backend}
        owner = SimpleNamespace(**vars(self.config), additional_config={"ascend_fusion_config": fusion})
        active = SimpleNamespace(ascend_fusion_config=w4a8.AscendFusionConfig(**fusion))
        layer = _checkpoint_shard()
        for op in (self.cann, self.legacy, self.probe):
            op.reset_mock()
        with (
            patch.object(w4a8, "get_current_vllm_config", return_value=owner),
            patch("vllm_ascend.ascend_config.get_ascend_config", return_value=active),
            patch.object(w4a8, "dispose_tensor"),
            patch("vllm_ascend.ops.fused_moe.moe_mlp.maybe_record_event", return_value=None),
            patch.object(w4a8.torch_npu, "npu_grouped_matmul") as gmm,
            patch.object(w4a8.torch_npu, "npu_swiglu", create=True) as swiglu,
            patch.object(w4a8.torch_npu, "npu_dynamic_quant", return_value=self.cann.return_value) as quant,
        ):
            method = w4a8.AscendW4A8DynamicFusedMoEMethod()
            if not enabled and backend == "cann17":
                with self.assertRaisesRegex(RuntimeError, "fusion_ops_gmmswigluquant"):
                    method.process_weights_after_loading(layer)
                self.probe.assert_not_called()
                return
            method.process_weights_after_loading(layer)
            inputs = build_mlp_compute_input(
                fused_experts_input=SimpleNamespace(
                    layer=layer,
                    activation=layer.activation,
                    quant=MoEQuantParams(quant_type=method.quant_type),
                    weights=None,
                    need_trans=False,
                    topk_ids=None,
                    lora_context=None,
                ),
                token_dispatch_output=SimpleNamespace(
                    hidden_states=torch.zeros(3, 16, dtype=torch.int8),
                    dynamic_scale=torch.ones(3),
                    group_list=torch.tensor([1, 2]),
                    group_list_type=1,
                    topk_scales=None,
                    combine_metadata=None,
                ),
            )
            result = torch.empty(3, 16)
            gmm.side_effect = [[result]] if enabled else [[torch.empty(3, 64)], [result]]
            self.assertEqual(method.supports_fused_activation(layer.activation), enabled)
            self.assertIs(apply_moe_mlp(inputs, method)[0], result)
            use_cann = enabled and backend != "custom18"
            self.assertEqual(self.probe.call_count, int(use_cann))
            self.assertEqual(self.cann.call_count, int(use_cann))
            self.assertEqual(self.legacy.call_count, int(enabled and backend == "custom18"))
            if not enabled:
                self.assertIs(gmm.call_args_list[0].kwargs["weight"][0], layer.w13_weight)
                swiglu.assert_called_once()
                quant.assert_called_once()
            self.assertIs(gmm.call_args.kwargs["weight"][0], layer.w2_weight)

    def test_mrv2_nested_weight_load_and_capture(self):
        # The upstream current config still has the allowlisted target throughout.
        draft = SimpleNamespace(model_config=_model("Qwen4ExpMTP", "qwen4_exp", (2560, 640, 512)))
        draft_layer = _checkpoint_shard()
        with mrv2_draft_routing_context(draft):
            method = w4a8.AscendW4A8DynamicFusedMoEMethod()
            method.process_weights_after_loading(draft_layer)
            self.assertIsNone(method._cann17_gmm1)
        # Reprocessing outside the loader must retain the same owner.
        method.process_weights_after_loading(_checkpoint_shard())
        self.probe.assert_not_called()
        target_layer = _checkpoint_shard()
        self.method.process_weights_after_loading(target_layer)
        with mrv2_draft_routing_context(draft), patch.object(w4a8, "dispose_tensor"):
            for scheme, layer, op in ((method, draft_layer, self.legacy), (self.method, target_layer, self.cann)):
                inputs = SimpleNamespace(
                    hidden_states=torch.zeros(3, 16, dtype=torch.int8),
                    dynamic_scale=torch.ones(3),
                    activation=layer.activation,
                    layer=layer,
                    swiglu_limit=0.0,
                    group_list_type=1,
                    group_list=torch.tensor([1, 2]),
                )
                scheme.apply_gmm1_act_quant(inputs)
                op.assert_called_once()
                self.assertIs(op.call_args.kwargs["weight"][0], layer.w13_weight)
            self.probe.assert_called_once_with()
            # An explicit draft override bypasses only model matching.
            draft.additional_config = {"ascend_fusion_config": {"gmm1_backend": "cann17"}}
            forced = w4a8.AscendW4A8DynamicFusedMoEMethod()
            draft.additional_config = {"ascend_fusion_config": {"fusion_ops_gmmswigluquant": False}}
            unfused = w4a8.AscendW4A8DynamicFusedMoEMethod()
        self.assertFalse(unfused.supports_fused_activation(MoEActivation.SILU))
        self.assertTrue(self.method.supports_fused_activation(MoEActivation.SILU))
        forced.process_weights_after_loading(_checkpoint_shard())
        self.assertIs(forced._cann17_gmm1, self.cann)

    def test_unsupported_assist_is_decided_before_batch_size_is_known(self):
        for assist in (None, torch.ones(2, 63, 1), torch.ones(2, 64, 1, dtype=torch.float16)):
            layer = _checkpoint_shard()
            if assist is None:
                del layer.w13_scale_bias
            else:
                layer.w13_scale_bias = assist
            with self.subTest(assist=assist), patch.object(w4a8.logger, "warning_once") as log:
                self.method.process_weights_after_loading(layer)
                self.assertIsNone(self.method._cann17_gmm1)
                self.assertIn("weight_assist_matrix", str(log.call_args))
                self.assertIn("legacy operator may also reject", str(log.call_args))
                self.assertIs(getattr(layer, "w13_scale_bias", None), assist)
        with patch.dict(os.environ, VLLM_ASCEND_GMM1_BACKEND="cann17"):
            layer = _checkpoint_shard()
            layer.w13_scale_bias = None
            with self.assertRaisesRegex(RuntimeError, "weight_assist_matrix"):
                w4a8.AscendW4A8DynamicFusedMoEMethod().process_weights_after_loading(layer)
        self.probe.assert_not_called()

    def test_compressed_tensors_uses_derived_assist_at_load(self):
        layer = _checkpoint_shard()
        del layer.w13_scale_bias, layer.w2_scale_bias
        layer.w13_weight = torch.ones(2, 64, 16, dtype=torch.int8)
        layer.w2_weight = torch.ones(2, 16, 32, dtype=torch.int8)
        self.config.quant_config.get_name.return_value = w4a8.COMPRESSED_TENSORS_METHOD
        method = w4a8.AscendW4A8DynamicFusedMoEMethod()
        method.process_weights_after_loading(layer)
        torch.testing.assert_close(layer.w13_scale_bias, torch.full((2, 64), 8.0 * 16))
        self.assertIs(method._cann17_gmm1, self.cann)
        self.probe.assert_called_once_with()

    def test_load_and_repeated_mlp_dispatch(self):
        other = _model("Qwen3NextForCausalLM", "qwen3_next")
        for backend, model, limit, use_cann in (
            ("auto", _model(), 0.0, True),
            ("auto", other, 0.0, False),
            ("cann17", other, None, True),
            ("custom18", _model(), 0.0, False),
            ("auto", _model(), 7.0, False),
        ):
            with (
                self.subTest(backend=backend, model=model, limit=limit),
                patch.dict(os.environ, VLLM_ASCEND_GMM1_BACKEND=backend),
                patch.object(w4a8, "get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
            ):
                self.config.model_config = model
                self.method = w4a8.AscendW4A8DynamicFusedMoEMethod()
                self._run_mlp(use_cann, limit)

    def _run_mlp(self, use_cann, limit):
        for mock in (self.cann, self.legacy, self.probe, self.format):
            mock.reset_mock()
        layer = _checkpoint_shard()
        layer.moe_config.ep_size = 2
        layer.moe_config.swiglu_limit = limit
        self.method.process_weights_after_loading(layer)
        selected, other = (self.cann, self.legacy) if use_cann else (self.legacy, self.cann)
        inputs = SimpleNamespace(
            activation=layer.activation,
            layer=layer,
            swiglu_limit=limit or 0.0,
            quant=SimpleNamespace(is_quant=True),
            lora_context=None,
        )
        with (
            patch.dict(os.environ, VLLM_ASCEND_GMM1_BACKEND="invalid-after-load"),
            patch.object(w4a8, "dispose_tensor") as dispose,
            patch("vllm_ascend.ops.fused_moe.moe_mlp.maybe_record_event", return_value=None),
            patch.object(w4a8.torch_npu, "npu_grouped_matmul", create=True) as gmm2,
        ):
            for group_type, groups in ((1, [0, 0]), (0, [1, 3]), (1, [1, 2])):
                rows = 0 if not any(groups) else 3
                result = torch.empty(rows, 16)
                gmm2.return_value = [result]
                inputs.hidden_states = torch.zeros(rows, 16, dtype=torch.int8)
                inputs.dynamic_scale = torch.ones(rows)
                selected.return_value = (torch.empty(rows, 32, dtype=torch.int8), torch.ones(rows))
                inputs.group_list_type = group_type
                inputs.group_list = torch.tensor(groups, dtype=torch.int32)
                self.assertIs(apply_moe_mlp(inputs, self.method)[0], result)
                kwargs = selected.call_args.kwargs
                self.assertEqual(kwargs["group_list_type"], 1)
                self.assertIs(kwargs["weight"][0], layer.w13_weight)
                self.assertIs(kwargs["weight_scale"][0], layer.w13_weight_scale)
                self.assertIs(gmm2.call_args.kwargs["x"][0], selected.return_value[0])
                self.assertIs(gmm2.call_args.kwargs["per_token_scale"][0], selected.return_value[1])
                self.assertIs(gmm2.call_args.kwargs["weight"][0], layer.w2_weight)
                if use_cann:
                    torch.testing.assert_close(kwargs["group_list"], torch.tensor([1, 2] if rows else [0, 0]))
                    self.assertNotIn("swiglu_limit", kwargs)
                    self.assertEqual(kwargs["dequant_dtype"], 0)
                    self.assertIsNone(kwargs["tuning_config"])
                    self.assertIs(kwargs["weight_assist_matrix"][0], layer.w13_scale_bias)
                else:
                    self.assertEqual(kwargs["swiglu_limit"], limit)
            self.assertEqual(dispose.call_count, 3)
            self.assertEqual(gmm2.call_count, 3)
        self.assertEqual(self.probe.call_count, int(use_cann))
        self.assertEqual(self.format.call_count, int(use_cann))
        self.assertEqual(selected.call_count, 3)
        other.assert_not_called()
