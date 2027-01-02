# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for ModelSlim W2A8 experts, grouped FFN and MoE routing."""

import importlib.util
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import Mock, patch

import torch

import vllm_ascend.quantization.methods.w2a8.w2a8 as w2a8
from vllm_ascend import ascend_forward_context as context
from vllm_ascend.ascend_forward_context import MoECommType as Comm
from vllm_ascend.device.hardware import AscendDeviceType as Device
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import moe_mlp
from vllm_ascend.ops.fused_moe import token_dispatcher as dispatch
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput, build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput as Router
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoETokenDispatchInput as DispatchInput,
)
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoETokenDispatchOutput as DispatchOutput,
)
from vllm_ascend.quantization.configs import modelslim_config as slim
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod as Adapter
from vllm_ascend.quantization.methods import base, registry
from vllm_ascend.quantization.methods.w2a8.w2a8 import (
    AscendW2A8FusedMoEMethod as Method,
)
from vllm_ascend.quantization.quant_type import QuantType as Quant
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg as ScaleAlg

PREFIX = "model.layers.0.mlp.experts"
W2, W4 = "W2A8", "W4A8_MXFP"
PAIRS = ((W2, W2), (W2, W4), (W4, W4))
OP_NAME = "flashinfer::mixed_quant_group_matmul_activation_quant_down"
SCHEMA = (
    f"{OP_NAME}(Tensor x, Tensor gate_up_weight, Tensor gate_up_weight_scale, "
    "Tensor down_weight, Tensor down_weight_scale, Tensor x_scale, Tensor group_list, "
    "Tensor is_gate_up_weight_w4, Tensor is_down_weight_w4, Tensor? gate_up_weight_table=None, "
    'Tensor? down_weight_table=None, str activation_type="swiglu", int group_list_type=1, '
    "*, str? backend=None, str? kernel_id=None) -> Tensor"
)


def _checkpoint(gate, down):
    for shard, precision, byte in (("w1", gate, 1), ("w3", gate, 3), ("w2", down, 2)):
        if precision == W2:
            yield shard, "packed_indices", torch.full((2, 4, 16, 8), byte, dtype=torch.uint8)
            yield shard, "codebooks", torch.full((2, 2, 16, 2), byte + 8, dtype=torch.uint8).view(torch.float8_e4m3fn)
            yield shard, "out_dim_scale", torch.full((64,), 0x3F800000, dtype=torch.int64).view(torch.uint64)
        else:
            yield shard, "weight", torch.full((64, 32), byte * 0x11, dtype=torch.uint8)
            yield shard, "weight_scale", torch.full((64, 2), byte + 120, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def _description(*pairs, num_layers=1):
    desc = {"model_quant_type": W2, "group_size": 32}
    for expert, (gate, down) in enumerate(pairs):
        for shard, precision in (("w1", gate), ("w3", gate), ("w2", down)):
            for field in ("packed_indices", "codebooks", "out_dim_scale") if precision == W2 else ("weight", "scale"):
                for layer in range(num_layers):
                    desc[f"layers.{layer}.ffn.experts.{expert}.{shard}.{field}"] = precision
    return desc


def _config(count=1, hidden=64):
    hf = NS(model_type="deepseek_v4", n_routed_experts=count, num_hidden_layers=1, hidden_size=hidden)
    hf.moe_intermediate_size, hf.num_experts_per_tok, hf.hidden_act, hf.o_lora_rank = 64, 1, "silu", 64
    pc = dict(enable_eplb=False, expert_placement_strategy="linear", enable_expert_parallel=True)
    pc.update(tensor_parallel_size=2, data_parallel_size=1, world_size_across_dp=2, pipeline_parallel_size=1)
    pc.update(prefill_context_parallel_size=1, enable_fault_tolerance=False)
    cfg = NS(model_config=NS(hf_config=hf, hf_text_config=hf), parallel_config=NS(**pc), lora_config=None)
    cfg.attention_config, cfg.speculative_config = NS(backend=None), None
    cfg.quant_config = slim.AscendModelSlimConfig({"model_quant_type": W2})
    cfg.scheduler_config = NS(max_num_batched_tokens=17)
    return cfg


def _stub(test, module, **values):
    mocks = patch.multiple(module, **{name: Mock(return_value=value) for name, value in values.items()})
    mocks.start()
    test.addCleanup(mocks.stop)


class TestW2A8Layout(unittest.TestCase):
    def test_precision_pairs_and_geometry(self):
        spec = w2a8.build_w2a8_layer_spec(_description(*PAIRS), 0, _config(3).model_config.hf_config)
        self.assertEqual(spec.quant_types["gate_up"], {0: "w2", 1: "w2", 2: "mxfp4"})
        self.assertEqual(spec.quant_types["down"], {0: "w2", 1: "mxfp4", 2: "mxfp4"})
        missing = _description((W2, W4))
        del missing["layers.0.ffn.experts.0.w2.scale"]
        for desc in (_description((W4, W2)), missing):
            self.assertRaises(ValueError, w2a8.build_w2a8_layer_spec, desc, 0, _config().model_config.hf_config)
        bad = w2a8.W2A8ProjectionSpec(128, 96)
        self.assertRaisesRegex(ValueError, "K64", w2a8.validate_full_ffn_geometry, bad, spec.specs["down"])

    def test_mxfp4_zn_and_scales(self):
        src, expected = torch.zeros(64, 16, dtype=torch.uint8), torch.zeros(2, 2, 16, 16, dtype=torch.uint8)
        src[0, 0], src[1, 0], src[32, 8], src[33, 8] = 0x81, 0xF2, 0xC7, 0x65
        expected[0, 0, :2, 0], expected[1, 1, :2, 0] = torch.tensor([0x21, 0xF8]), torch.tensor([0x57, 0x6C])
        torch.testing.assert_close(w2a8.pack_mxfp4_zn(src), expected)
        spec = w2a8.W2A8ProjectionSpec(64, 64)
        scales = torch.full((64,), 0x3F800001, dtype=torch.int64).view(torch.uint64)
        self.assertRaises(ValueError, w2a8.convert_expert_tensor, "out_dim_scale", scales, spec, "w2")
        nan = torch.full((64, 2), 255, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        self.assertRaisesRegex(ValueError, "NaN", w2a8.convert_expert_tensor, "weight_scale", nan, spec, "mxfp4")

    def test_bitmap_interleave_and_activation(self):
        bits = w2a8.pack_precision_bitmap([False] * 31 + [True, True], device="cpu")
        self.assertEqual((bits.dtype, bits.tolist()), (torch.uint32, [0x80000000, 1]))
        blocks = torch.arange(12).reshape(6, 2)
        torch.testing.assert_close(w2a8.interleave_gate_up_blocks(blocks), blocks[[0, 3, 1, 4, 2, 5]])
        self.assertEqual(w2a8.activation_type_for_limit(None), "swiglu")
        self.assertRaises(ValueError, w2a8.activation_type_for_limit, 5)


class TestW2A8ModelSlim(unittest.TestCase):
    def test_expert_keys(self):
        class NoScanDict(dict):
            __iter__ = keys = values = items = Mock(side_effect=AssertionError("scanned expert keys"))

        desc = _description((W2, W2), num_layers=2)
        cfg = slim.AscendModelSlimConfig({**desc, "layers.0.attn.wq_a.weight": "W8A8_MXFP8"})
        mapper = Mock(apply_dict=Mock(side_effect=lambda data: {f"mapped.{k}": v for k, v in data.items()}))
        cfg.apply_vllm_mapper(mapper)
        self.assertTrue(desc.keys().isdisjoint(mapper.apply_dict.call_args.args[0]))
        self.assertEqual({k: cfg.quant_description[k] for k in desc}, desc)
        self.assertLessEqual(len(cfg.quant_description), len(desc) + 2)
        cfg._quant_description = NoScanDict(cfg.quant_description)
        cfg._update_packed_modules_mapping("deepseek_v4")
        self.assertNotIn("experts", cfg.packed_modules_mapping)
        # Non-W2A8 hc_head_fn + weight_packed keeps chained adaptations intact.
        non_w2a8 = slim.AscendModelSlimConfig({"hc_head_fn": "FLOAT", "layers.0.attn.wq_a.weight_packed": "W8A8"})
        self.assertEqual(non_w2a8.quant_description["model.layers.0.self_attn.wq_a.weight"], "W8A8")

    def test_registry_and_placement(self):
        cfg, desc = _config(), _description((W2, W4))
        layer = NS(expert_map_manager=NS(expert_map=None), moe_config=Mock())
        _stub(self, w2a8, _require_w2a8_hardware=None, get_ascend_config=NS(mix_placement=False))
        _stub(self, slim, get_current_vllm_config=cfg, is_fused_moe_layer=True)
        for model, prefix in (("deepseek_v4", PREFIX), ("deepseek_v41", PREFIX + ".routed_experts")):
            cfg.model_config.hf_config.model_type = model
            adapter = slim.AscendModelSlimConfig(desc).get_quant_method(layer, prefix)
            assert isinstance(adapter, Adapter)
            self.assertIsInstance(adapter.quant_method, Method)
        invalid = [("llama", False, "linear"), ("deepseek_v4", True, "linear"), ("deepseek_v41", False, "round_robin")]
        for model, eplb, placement in invalid:
            cfg.model_config.hf_config.model_type = model
            cfg.parallel_config = NS(enable_eplb=eplb, expert_placement_strategy=placement)
            self.assertRaises(ValueError, Method.from_modelslim_config, desc, layer, PREFIX, cfg)
        valid = _config()
        for target, attr, val in (
            (w2a8, "get_ascend_config", Mock(return_value=NS(mix_placement=True))),
            (
                w2a8,
                "get_ascend_config",
                Mock(return_value=NS(mix_placement=False, multistream_overlap_shared_expert=True)),
            ),
            (valid, "lora_config", object()),
            (valid.model_config.hf_config, "hidden_act", "gelu"),
        ):
            with patch.object(target, attr, val):
                self.assertRaises(ValueError, Method.from_modelslim_config, desc, layer, PREFIX, valid)
        self.assertRaises(ValueError, Method.from_modelslim_config, {**desc, "group_size": 128}, layer, PREFIX, valid)

    def test_hardware_and_mc2(self):
        ascend = NS(mc2_comm_alg=None, combine_quant_mode=0, enable_fused_mc2=False)
        _stub(self, w2a8, get_ascend_config=ascend)
        for device in (Device.A2, Device.A3, Device.A5):
            for module in (base, w2a8):
                _stub(self, module, get_current_hardware_profile=get_hardware_profile(device))
            if device == Device.A5:
                w2a8._require_w2a8_hardware()
            else:
                self.assertRaises(NotImplementedError, w2a8._require_w2a8_hardware)
            if device == Device.A3:
                self.assertEqual(Method.get_allowed_moe_comm_types(_config(hidden=4096)), {Comm.ALLGATHER})
        for hidden in (960, 1024, 1025, 8192, 8256):
            allowed = Method.get_allowed_moe_comm_types(_config(hidden=hidden))
            self.assertEqual(allowed, {Comm.ALLGATHER, Comm.MC2} if hidden in (1024, 8192) else {Comm.ALLGATHER})
        cfg = _config(hidden=4096)
        for key, val in (("combine_quant_mode", 4), ("enable_fused_mc2", True), ("prefill_context_parallel_size", 2)):
            with patch.object(ascend if hasattr(ascend, key) else cfg.parallel_config, key, val):
                self.assertEqual(Method.get_allowed_moe_comm_types(cfg), {Comm.ALLGATHER})


class TestW2A8WeightLoader(unittest.TestCase):
    def _layer(self, pairs, mapping, *, ep_size=2, ep_rank=None):
        local = sum(slot >= 0 for slot in mapping)
        if ep_rank is None:
            first = next((i for i, slot in enumerate(mapping) if slot >= 0), 0)
            ep_rank = first // local if local else 0
        layer = torch.nn.Module()
        layer.moe_config = Mock(
            num_logical_experts=len(pairs), num_local_experts=local, ep_size=ep_size, ep_rank=ep_rank, swiglu_limit=10.0
        )
        layer.expert_map_manager = NS(expert_map=torch.tensor(mapping))
        _stub(self, w2a8, _require_w2a8_hardware=None, get_ascend_config=NS(mix_placement=False))
        method = Method.from_modelslim_config(_description(*pairs), layer, PREFIX, _config(len(pairs)))
        Adapter(method, layer.moe_config).create_weights(layer, local, 64, 64, torch.bfloat16, weight_loader=Mock())
        return layer, method

    def test_local_banks_and_remote_shards(self):
        for pairs, slots in (([(W4, W4), (W2, W2)], [-1, 0]), (PAIRS[::-1] + PAIRS, [-1, -1, -1, 0, 1, 2])):
            layer, method = self._layer(pairs, slots)
            params = dict(layer.named_parameters())
            empty = {name for name, p in params.items() if not p.untyped_storage().nbytes()}
            for expert, pair in enumerate(pairs):
                for shard, field, data in _checkpoint(*pair):
                    name = f"{'w2' if shard == 'w2' else 'w13'}_{field}"
                    param = params[name]
                    ok = param.weight_loader(param, data, name, shard_id=shard, expert_id=expert, return_success=True)
                    self.assertIs(ok, slots[expert] >= 0 or name in empty)
            self.assertEqual(method.validate_loaded(), set(params))
            with patch.object(w2a8, "_GroupedFullFFNOps"):
                method.process_weights_after_loading(layer)
                method.process_weights_after_loading(layer)
            self.assertFalse(any(hasattr(layer, name) for name in params))
            bank = layer.w2a8_full_ffn_bank
            for param in params.values():
                param.zero_()
            if len(slots) == 2:
                self.assertEqual(empty, {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"})
                self.assertEqual(bank["fields"]["gate_weight"].reshape(4, -1)[:, 0].tolist(), [1, 3, 1, 3])
            else:
                self.assertEqual(bank["expert_ids"], (0, 1, 2))
                self.assertEqual((bank["gate_w4"].tolist(), bank["down_w4"].tolist()), ([0b100], [0b110]))

    def test_shards_and_map(self):
        layer, method = self._layer([(W2, W2), (W4, W4)], [0, -1])
        param, data = layer.w13_packed_indices, torch.ones(4, 4, 16, 8, dtype=torch.uint8)
        param.weight_loader(param, data, shard_id="w13", expert_id=0)
        self.assertEqual(method.loaded_experts["w13_packed_indices"], {(0, "w1"), (0, "w3")})
        for expert, reason in ((0, "Duplicate"), (1, "different quantization")):
            with self.assertRaisesRegex(ValueError, reason):
                param.weight_loader(param, data[:2], shard_id="w3", expert_id=expert)
        self.assertRaisesRegex(ValueError, "expert map", self._layer, [(W2, W2)] * 4, [0, -1, 1, -1])
        self.assertRaisesRegex(ValueError, "expert map", self._layer, [(W2, W2)] * 2, [0, -1], ep_rank=1)
        self.assertRaisesRegex(ValueError, "expert map", self._layer, [(W2, W2)] * 3, [-1, -1, 0], ep_rank=1)


class TestW2A8Runtime(unittest.TestCase):
    @patch.object(w2a8, "GroupedFFNRuntime")
    def test_expert_counts_and_k32_scales(self, runtime):
        spec = w2a8.build_w2a8_layer_spec(_description(*PAIRS), 0, _config(3).model_config.hf_config)
        fields = {f"{p}_{k}": object() for p in ("gate", "down") for k in ("weight", "row_scale", "table")}
        bank = dict(fields=fields, gate_w4=object(), down_w4=object(), activation_type="swiglu_clamped")
        bank.update(expert_ids=(0, 1, 2))
        layer = NS(moe_config=NS(num_local_experts=3), w2a8_anchor=torch.empty(0), w2a8_full_ffn_bank=bank)
        weights = w2a8.W2A8ExpertWeights(layer, spec, _test_ops=w2a8._GroupedFullFFNOps("npu:0"))
        x, scales = torch.empty(3, 64, dtype=torch.float8_e4m3fn), torch.ones(3, 2, dtype=torch.uint8)
        counts = torch.tensor([1, 0, 2], dtype=torch.int64)
        out = weights.apply(x[:0], counts * 0, dynamic_scale=scales[:0])
        self.assertEqual((out.shape, out.dtype), ((0, 64), torch.bfloat16))
        self.assertRaises(ValueError, weights.apply, x, counts, dynamic_scale=None)
        runtime.return_value.assert_not_called()
        actual_out = weights.apply(x, counts, dynamic_scale=scales)
        self.assertIs(actual_out, runtime.return_value.return_value)
        view, actual = runtime.return_value.call_args.args[5:7]
        self.assertIs(actual, counts)
        self.assertEqual((view.shape, view.dtype), ((3, 1, 2), torch.float8_e8m0fnu))
        self.assertEqual(view.data_ptr(), scales.data_ptr())
        runtime.return_value.assert_called_once()

    def test_lazy_import(self):
        spec = w2a8.__spec__
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        _stub(self, registry, register_scheme=lambda cls: cls)
        with patch.dict(sys.modules, {spec.name: module, "flashinfer": None}):
            spec.loader.exec_module(module)
        self.assertEqual(module.OPERATOR_NAME, OP_NAME)

    def test_operator_contract(self):
        fake = Mock(npu=NS(device=Mock(return_value=nullcontext())))
        find = fake._C._dispatch_find_schema_or_throw
        find.return_value.schema.return_value = SCHEMA
        find.side_effect = RuntimeError("not registered")
        with patch.object(importlib, "import_module") as load:
            load.return_value.ensure_registered.side_effect = lambda: setattr(find, "side_effect", None)
            self.assertIs(w2a8.load_grouped_operator(fake), load.return_value)
            find.assert_called_once_with(OP_NAME, "")
            runner = w2a8.GroupedFFNRuntime(fake, "npu:3")
            load.side_effect = ModuleNotFoundError("flashinfer")
            self.assertRaisesRegex(RuntimeError, r"flashinfer\.aclnn\._ops", w2a8.load_grouped_operator, fake)
        op = fake.ops.flashinfer.mixed_quant_group_matmul_activation_quant_down
        args = tuple(object() for _ in range(9))
        kwargs = dict(gate_up_weight_table=object(), down_weight_table=object(), activation_type="swiglu_clamped")
        kwargs.update(group_list_type=0, backend="aclnn", kernel_id="test_kernel")
        self.assertIs(runner(*args, **kwargs), op.return_value)
        op.assert_called_once_with(*args, **kwargs)
        find.return_value.schema.return_value = SCHEMA.replace("int group_list_type=1", "int group_list_type=0")
        self.assertRaisesRegex(RuntimeError, "schema mismatch", w2a8.verify_registered_operator, fake)
        find.return_value.schema.return_value = SCHEMA
        for missing in ("Meta", "PrivateUse1"):
            fake._C._dispatch_has_kernel_for_dispatch_key.side_effect = lambda name, key, miss=missing: key != miss
            self.assertRaisesRegex(RuntimeError, missing, w2a8.verify_registered_operator, fake)


class TestW2A8MoEIntegration(unittest.TestCase):
    def setUp(self):
        self.cfg = _config(hidden=4096)
        ascend = NS(mc2_comm_alg=None, combine_quant_mode=0, enable_fused_mc2=False)
        for module in (context, w2a8, dispatch):
            _stub(self, module, get_current_hardware_profile=get_hardware_profile(Device.A5), get_ascend_config=ascend)
        _stub(self, context, is_moe_model=True, get_mc2_tokens_capacity=512, get_ep_group=NS(world_size=2))
        _stub(self, context, is_drafter_moe_model=True, is_deepgemm_mega_moe_requested=False)
        _stub(self, context, requires_per_route_post_gemm2=False)

    def _inputs(self, kind, n, hidden=4096, mapping=None):
        r = Router(expert_map=mapping, global_redundant_expert_num=0, mc2_mask=None, apply_router_weight_on_input=False)
        x = torch.empty(1, hidden, dtype=torch.bfloat16).expand(n, -1)
        ids, q = torch.zeros(n, 1, dtype=torch.int32), MoEQuantParams(quant_type=kind)
        return DispatchInput(hidden_states=x, topk_ids=ids, topk_weights=torch.ones(n, 1), routing=r, quant=q)

    @patch("torch_npu.npu_moe_distribute_combine_v2", create=True)
    @patch("torch_npu.npu_moe_distribute_dispatch_v2", create=True)
    def test_mc2_dispatch_and_combine(self, send, combine):
        group = NS(device_group=Mock(), rank_in_group=0, world_size=2)
        _stub(self, torch.distributed, get_rank=0)
        _stub(self, dispatch, get_mc2_group=group, get_current_vllm_config=self.cfg, get_standard_mc2_capacity=128)
        _stub(self, dispatch, get_ascend_config=NS(get_mc2_comm_alg=lambda: "", combine_quant_mode=0))
        _stub(self, dispatch, should_skip_allreduce_across_dp_group=False, get_dynamic_mx_quant_scale_alg=ScaleAlg.CEIL)
        inputs = self._inputs(Quant.W2A8MXFP, 3, 1024, torch.tensor([0, 1, -1, -1]))
        counts = torch.tensor([1, 2], dtype=torch.int64)
        ep_counts = torch.tensor([1, 2], dtype=torch.int32)
        states = torch.empty(3, 1024, dtype=torch.float8_e4m3fn)
        send.return_value = (
            states,
            torch.empty(3, 32, dtype=torch.uint8),
            torch.arange(3),
            counts,
            ep_counts,
            ep_counts,
            None,
        )
        mc2 = dispatch.TokenDispatcherWithMC2(top_k=1, num_experts=4)
        dispatched = mc2.token_dispatch(inputs)
        self.assertEqual((dispatched.group_list_type, dispatched.group_list.dtype), (1, torch.int64))
        mc2.token_combine(inputs.hidden_states, dispatched.combine_metadata)
        args = send.call_args.kwargs
        self.assertEqual((args["expert_token_nums_type"], args["quant_mode"], args["y_dtype"]), (1, 4, states.dtype))
        self.assertEqual(combine.call_args.kwargs["comm_quant_mode"], 0)

    @patch.object(dispatch.DeviceOperator, "npu_moe_init_routing")
    def test_quant_params_and_allgather_threshold(self, route):
        _stub(self, dispatch, get_dynamic_mx_quant_scale_alg=ScaleAlg.MAX_EXPONENT)
        gather = dispatch.TokenDispatcherWithAllGather(top_k=1, num_local_experts=2)
        for kind, modes in (
            (Quant.W2A8MXFP, (3, 3)),
            (Quant.W4A4MXFP, (-1, 9)),
            (Quant.W8A8MXFP, ()),
            (Quant.NONE, ()),
        ):
            q = MoEQuantParams(quant_type=kind)
            self.assertEqual((q.is_mxfp, q.dispatch_with_quant), (kind != Quant.NONE, kind != Quant.NONE))
            self.assertEqual(
                dispatch._get_expert_token_nums_type(self._inputs(kind, 1)),
                dispatch.EXPERT_TOKEN_NUMS_TYPE_COUNT
                if kind == Quant.W2A8MXFP
                else dispatch.EXPERT_TOKEN_NUMS_TYPE_CUMSUM,
            )
            for n, mode in enumerate(modes, 1023):
                inp = self._inputs(kind, n)
                counts = torch.tensor([n, 0], dtype=torch.int32)
                route.return_value = inp.hidden_states, torch.arange(n), counts, torch.empty(n, 128, dtype=torch.uint8)
                dispatched = gather.token_dispatch(inp)
                self.assertEqual(route.call_args.kwargs["quant_mode"], mode)
                self.assertEqual((dispatched.group_list_type, dispatched.group_list.dtype), (1, torch.int64))

    def test_apply_populates_mxfp_params(self):
        method = object.__new__(Method)
        captured: dict[str, Any] = {}
        layer = NS(
            ascend_expert_map=None,
            global_redundant_expert_num=0,
            ascend_mc2_mask=None,
            apply_router_weight_on_input=False,
            ascend_pertoken_scale=None,
            activation="silu",
            moe_config=NS(swiglu_limit=10.0),
        )
        comm = NS(
            fused_experts=lambda *, fused_experts_input, quant_method: captured.setdefault("in", fused_experts_input)
        )
        with patch.object(w2a8, "_EXTRA_CTX", NS(moe_comm_method=comm)):
            method.apply(
                layer, torch.empty(2, 64, dtype=torch.bfloat16), torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32)
            )
        fused_in = captured["in"]
        self.assertTrue(fused_in.quant.is_mxfp and fused_in.quant.mxfp is not None)
        self.assertIsNone(fused_in.quant.comm_quant_mode)
        out = DispatchOutput(
            hidden_states=torch.empty(2, 64, dtype=torch.float8_e4m3fn),
            dynamic_scale=torch.empty(2, 2, dtype=torch.uint8),
            group_list=torch.tensor([1, 1], dtype=torch.int64),
            group_list_type=1,
            combine_metadata=None,
        )
        self.assertFalse(
            build_mlp_compute_input(fused_experts_input=fused_in, token_dispatch_output=out, use_fusion_ops=True).fusion
        )

    def test_fused_mlp_event(self):
        method, q = object.__new__(Method), MoEQuantParams(quant_type=Quant.W2A8MXFP)
        expected = torch.empty(3, 64)
        x = Mock(
            spec_set=MoEMlpComputeInput,
            layer=NS(w2a8_weights=Mock(apply=Mock(return_value=expected))),
            activation="silu",
            quant=q,
            lora_context=None,
            group_list_type=1,
            swiglu_limit=10,
        )
        out, event = moe_mlp.apply_moe_mlp(x, method)
        self.assertIs(out, expected)
        self.assertIsNone(event)

    def test_mc2_selection_and_mask(self):
        cfg = self.cfg
        for n in (cast(Any, None), 0, 1, 512, 513):
            self.assertEqual(context.select_moe_comm_method(n, cfg), Comm.MC2 if n in (1, 512) else Comm.ALLGATHER)
        for name, value in (("enable_expert_parallel", False), ("prefill_context_parallel_size", 2)):
            with patch.object(cfg.parallel_config, name, value):
                self.assertEqual(context.select_moe_comm_method(1, cfg), Comm.ALLGATHER)
        with patch.object(context, "requires_per_route_post_gemm2", return_value=True):
            self.assertEqual(context.select_moe_comm_method(1, cfg), Comm.ALLGATHER)
        with patch.object(context, "_reserved_mc2_mask", None):
            context.set_mc2_mask(cfg, "cpu")
            torch.testing.assert_close(context.get_mc2_mask(), torch.zeros(18, dtype=torch.bool))
