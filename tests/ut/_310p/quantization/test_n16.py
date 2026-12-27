# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend._310p.quantization.n16 import Direct, Geometry, Shards, require_ops, validate


class Ops:
    def __init__(self):
        self.calls = []

    @staticmethod
    def pack(t):
        assert 0 < len(t) <= 128
        return (t,)

    swiglu_pack = pack

    def matmul(self, x, w, scale, offset, sums, bounds):
        assert bounds[-1] == len(x)
        self.calls.append((w, len(x), bounds[0].item()))
        return x + w


class Check(unittest.TestCase):
    def setUp(self):
        self.data = {}
        self.shapes = (("gate_up_proj", 16, 256), ("down_proj", 16, 256))
        for p, _, _ in self.shapes:
            # 0xf2 -> -1 and +2 per byte, group sum +64.
            self.data[p + ".weight"] = torch.full((1, 16, 128), -14, dtype=torch.int8)
            for field, v in (("scale", 1), ("offset", 0), ("sum", 64)):
                self.data[p + ".weight_" + field] = torch.full((1, 16, 2), v, dtype=torch.half)
        self.ops = Ops()
        self.d = Direct(((1, 0, 0, 0), (2, 0, 0, 0)), self.ops)

    def test_adapter_abi(self):
        lib = torch.library.Library("n16_test_adapter", "DEF")
        self.addCleanup(lib._destroy)
        ops = torch.ops.n16_test_adapter
        lib.define("pack(Tensor x) -> (Tensor, Tensor, Tensor, Tensor)")
        with self.assertRaisesRegex(RuntimeError, "no NPU implementation"):
            require_ops(ops)
        lib.impl("pack", lambda x: (x, x, x, x), "PrivateUse1")
        lib.define("swiglu_pack(Tensor gate_up) -> (Tensor, Tensor, Tensor, Tensor)")
        lib.impl("swiglu_pack", lambda x: (x, x, x, x), "PrivateUse1")
        lib.define(
            "matmul(Tensor low, Tensor high, Tensor activation_scale, Tensor activation_sum, "
            "Tensor codes, Tensor scale, Tensor offset, Tensor weight_sum, Tensor group_ends) -> Tensor"
        )
        lib.impl("matmul", lambda *args: args[0], "PrivateUse1")
        require_ops(ops)
        lib.define("wrong_pack(Tensor x) -> Tensor")
        lib.define(
            "wrong_matmul(Tensor high, Tensor low, Tensor activation_scale, Tensor activation_sum, "
            "Tensor codes, Tensor scale, Tensor offset, Tensor weight_sum, Tensor group_ends) -> Tensor"
        )
        for key in ("pack", "matmul"):
            with (
                self.subTest(key=key),
                patch.object(ops, key, getattr(ops, "wrong_" + key)),
                self.assertRaisesRegex(RuntimeError, "incompatible direct INT4 schema"),
            ):
                require_ops(ops)

    def test_modelslim(self):
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        from vllm_ascend._310p.fused_moe.fused_moe import AscendUnquantizedFusedMoEMethod310
        from vllm_ascend._310p.quantization import modelslim_config as config
        from vllm_ascend._310p.quantization.methods import n16_g128 as scheme

        prefix = "model.layers.0.mlp.experts"
        layer = MagicMock(spec=RoutedExperts)
        layer.moe_config = MagicMock()
        current = NS(
            model_config=NS(hf_config=NS(model_type="qwen3_moe"), enforce_eager=True),
            compilation_config=NS(cudagraph_mode=config.CUDAGraphMode.NONE),
            parallel_config=NS(distributed_executor_backend="uni", world_size=1, data_parallel_size=1),
        )

        def select(desc):
            cfg = config.AscendModelSlimConfig310(desc)
            cfg.packed_modules_mapping = {}
            return cfg.get_quant_method(layer, prefix)

        direct = {prefix + ".weight": scheme.N16_FORMAT}
        with (
            patch.object(config, "get_current_vllm_config", return_value=current),
            patch.object(config.vllm_envs, "VLLM_ENABLE_V1_MULTIPROCESSING", False),
        ):
            for owner, attr, value in (
                (current.model_config, "enforce_eager", False),
                (current.compilation_config, "cudagraph_mode", config.CUDAGraphMode.FULL),
                (config.vllm_envs, "VLLM_ENABLE_V1_MULTIPROCESSING", True),
                (current.parallel_config, "distributed_executor_backend", "mp"),
                (current.parallel_config, "world_size", 2),
                (current.parallel_config, "data_parallel_size", 2),
            ):
                with self.subTest(attr=attr), patch.object(owner, attr, value):
                    with self.assertRaisesRegex(ValueError, "single in-process"):
                        select(direct)
                    self.assertIsInstance(select({prefix + ".weight": "FLOAT"}), AscendUnquantizedFusedMoEMethod310)
            with self.assertRaisesRegex(ValueError, "single"):
                select({prefix + ".down_proj.weight": scheme.N16_FORMAT})
            with patch.object(torch.ops, "qwen36_int4", torch.ops.n16_test_unloaded):
                self.assertIsInstance(select({prefix + ".weight": "FLOAT"}), AscendUnquantizedFusedMoEMethod310)
                with self.assertRaisesRegex(RuntimeError, "direct INT4 unavailable: .*providing pack"):
                    select(direct)
            with patch.object(scheme, "require_ops"):
                method = select(direct)
        module = torch.nn.Module()
        module.moe_config = NS(
            tp_size=1, ep_size=1, experts_per_token=8, is_act_and_mul=True, num_experts=1, num_logical_experts=1
        )
        for field, value in (
            ("tp_size", 2),
            ("ep_size", 2),
            ("experts_per_token", 4),
            ("is_act_and_mul", False),
            ("num_logical_experts", 2),
        ):
            with self.subTest(field=field), patch.object(module.moe_config, field, value):
                with self.assertRaisesRegex(ValueError, "N16 requires"):
                    method.create_weights(module, 256, 2048, 512, torch.half)
                self.assertIsNone(method.quant_method.shards)
                self.assertFalse(list(module.parameters()))
        for width, dtype in ((1024, torch.half), (2048, torch.bfloat16)):
            with self.subTest(width=width, dtype=dtype), self.assertRaisesRegex(ValueError, "geometry"):
                method.create_weights(module, 256, width, 512, dtype)
            self.assertIsNone(method.quant_method.shards)
            self.assertFalse(list(module.parameters()))
        with patch.object(scheme, "SUPPORTED", Geometry(1, 128, 128)):
            method.create_weights(module, 1, 128, 128, torch.half, weight_loader=None)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                method.process_weights_after_loading(module)
            for name, param in module.named_parameters():
                for shard in ("w1", "w3") if name.startswith("w13") else ("w2",):
                    value = 1 if name.endswith("scale") else 0
                    t = torch.full_like(param[0, :128], value)
                    self.assertTrue(param.weight_loader(param, t, prefix + "." + name, shard, 0, return_success=True))
            method.process_weights_after_loading(module)
            self.assertTrue(method.quant_method.ready)
            self.assertIsNone(method.quant_method.shards)
            self.assertTrue((module.w13_weight_scale == 1).all())
            with self.assertRaisesRegex(RuntimeError, "closed"):
                param.weight_loader(param, t, name, shard, 0)

    def test_shards(self):
        shards = Shards(Geometry(1, 256, 128))
        for name, t in shards.data.items():
            t.zero_()
        sample = torch.zeros((128, 128), dtype=torch.int8)
        shards.put("w13_weight", "w3", 0, sample)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            shards.put("w13_weight", "w3", 0, sample)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            shards.finish()
        for shard, expert, t in [
            ("w2", 0, sample),
            ("w1", -1, sample),
            ("w1", 0, sample.half()),
            ("w1", 0, sample[:1]),
        ]:
            with self.assertRaises(ValueError):
                shards.put("w13_weight", shard, expert, t)

    def test_complete(self):
        shards = Shards(Geometry(1, 128, 128))
        for part, shard, val in [("w13", "w3", 2), ("w2", "w2", 3), ("w13", "w1", 1)]:
            shards.put(part + "_weight", shard, 0, torch.full((128, 64), val, dtype=torch.int8))
            for suffix, value in [("scale", 1), ("sum", val * 64), ("offset", 0)]:
                shards.put(part + "_weight_" + suffix, shard, 0, torch.full((128, 1), value, dtype=torch.half))
        up, down = shards.finish()
        self.assertEqual(up[0][0, :, 0].tolist(), [1] * 128 + [2] * 128)
        self.assertTrue((down[0] == 3).all())

    def test_wrong_geometry(self):
        with self.assertRaises(ValueError):
            validate(self.data, self.shapes, 256)
        del self.data["down_proj.weight"]
        with self.assertRaises(ValueError):
            validate(self.data, self.shapes, 1)

    def test_packed_channel_scales(self):
        scale = self.data["gate_up_proj.weight_scale"]
        channels = torch.arange(1, 17, dtype=torch.half)
        # Two G128 groups, each containing the same 16 distinct channel scales.
        scale.copy_(channels.repeat(2).view_as(scale))
        validate(self.data, self.shapes, 1)
        mismatch = scale.clone()
        mismatch.flatten()[16 + 7] += 1
        unpacked = channels.repeat_interleave(2).view_as(scale)
        for bad in (mismatch, unpacked):
            with self.subTest(scale=bad), self.assertRaisesRegex(ValueError, "constant channel scales"):
                scale.copy_(bad)
                validate(self.data, self.shapes, 1)

    def test_invalid_scale(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "unsupported metadata"):
                self.data["down_proj.weight_scale"].fill_(value)
                validate(self.data, self.shapes, 1)

    def test_metadata(self):
        for field, bad in (
            ("weight", 2),
            ("weight_scale", 2),
            ("weight_offset", 1),
            ("weight_sum", 0),
        ):
            d = dict(self.data)
            key = "gate_up_proj." + field
            d[key] = d[key].clone()
            d[key][0, 0, 0] = bad
            with self.assertRaises(ValueError):
                validate(d, self.shapes, 1)

    def mlp(self, n, typ):
        g = torch.zeros(256, dtype=torch.int32)
        g[0], g[2] = n // 2, n - n // 2
        return NS(
            hidden_states=torch.zeros(n, 2048, dtype=torch.half),
            group_list_type=typ,
            group_list=g if typ else g.cumsum(0),
            dynamic_scale=None,
            quant=NS(is_quant=True),
            lora_context=None,
            activation="silu",
        )

    def test_direct(self):
        for typ in (0, 1):
            for n in (0, 1, 4095, 4096, 5121):
                self.ops.calls.clear()
                m = self.mlp(n, typ)
                y = self.d.apply_gmm2(m, *self.d.apply_gmm1_act_quant(m))
                self.assertEqual(tuple(y.shape), (n, 2048))
                self.assertTrue((y == 3).all())
                if n == 5121:
                    self.assertEqual(self.ops.calls, [(1, 5120, 2560), (1, 1, 0), (2, 5120, 2560), (2, 1, 0)])

    def test_no_retry(self):
        with patch.object(self.ops, "matmul", side_effect=RuntimeError("launch")) as f:
            with self.assertRaisesRegex(RuntimeError, "launch"):
                self.d.apply_gmm1_act_quant(self.mlp(1, 1))
            self.assertEqual(f.call_count, 1)

    def test_bad_groups(self):
        with self.assertRaises(ValueError):
            self.d.apply_gmm1_act_quant(self.mlp(1, 2))
        m = self.mlp(4, 0)
        m.group_list[1] = -1
        with self.assertRaises(ValueError):
            self.d.apply_gmm1_act_quant(m)
