# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file
from vllm.config import LoadConfig
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported, RoutedExperts
from vllm.model_executor.model_loader import DefaultModelLoader, get_model_loader_cls
from vllm.model_executor.models.utils import WeightsMapper

from vllm_ascend.device_allocator import checkpoint_experts as experts
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.configs.modelslim_config import _make_modelslim_moe_weight_loader


def make_layer(slots):
    layer = Mock(
        spec=AscendRoutedExperts,
        moe_config=SimpleNamespace(num_logical_experts=4),
        ascend_expert_map=torch.tensor(slots) if slots is not None else None,
        local_num_experts=2 if slots is not None else 4,
        mix_placement=False,
        shared_expert_online_loader=None,
        expert_map_manager=SimpleNamespace(num_fused_shared_experts=0),
        _static_logical_to_local_slot=None,
    )
    return SimpleNamespace(routed_experts=layer)


class TestCheckpointExperts(TestCase):
    def test_placement_requires_dense_unique_slots_and_agreement(self):
        first = make_layer([1, -1, 0, -1])
        model = SimpleNamespace(
            num_routed_experts=4,
            num_logical_experts=4,
            num_physical_experts=4,
            num_redundant_experts=0,
            moe_layers=[first],
        )
        self.assertEqual(experts._local_experts(model), (2, 0))
        for slots in ([0, -1, 1, -1], [1, 1, 0, -1], [-1, -1, 0, -1], [1, 0], [2, -1, 1, -1]):
            with self.subTest(slots=slots):
                model.moe_layers = [first, make_layer(slots)]
                self.assertIsNone(experts._local_experts(model))
        model.moe_layers = [make_layer(None)]
        self.assertEqual(experts._local_experts(model), (0, 1, 2, 3))
        for key, value in (
            ("mix_placement", True),
            ("_static_logical_to_local_slot", {}),
            ("expert_substitution", object()),
        ):
            with self.subTest(key=key), patch.object(model.moe_layers[0].routed_experts, key, value, create=True):
                self.assertIsNone(experts._local_experts(model))

    def test_e8m0_scales_skip_strided_batch_copy_but_keep_ep_filter(self):
        weights = [(str(i), torch.empty((4, 2), dtype=torch.float8_e8m0fnu)) for i in range(3)]
        stats = {"skipped": 0, "batches": 0}
        output = list(experts._batch_experts(weights, lambda name: (("scale", "w1"), int(name)), (2, 0), stats))
        self.assertEqual(stats, {"skipped": 1, "batches": 0})
        self.assertEqual([name for name, _ in output], ["0", "2"])
        self.assertIs(output[0][1], weights[0][1])
        self.assertIs(output[1][1], weights[2][1])

    def test_scale_batches_follow_model_mapping_and_bound_loader(self):
        runner = make_layer([1, -1, 0, -1])
        layer = runner.routed_experts
        layer.weight_loader = _make_modelslim_moe_weight_loader(RoutedExperts.weight_loader.__get__(layer))
        params = {}
        for field in ("weight_scale", "weight_offset", "scale_bias", "input_scale", "weight", "global_scale"):
            p = torch.nn.Parameter(torch.empty(2, 4, 1))
            p.quant_method = FusedMoeWeightScaleSupported.GROUP.value
            p.weight_loader = layer.weight_loader
            params["blocks.red.mixer.w13_" + field] = p
        model = SimpleNamespace(
            num_routed_experts=4,
            moe_layers=[runner],
            hf_to_vllm_mapper=WeightsMapper(orig_to_new_prefix={"archive.": "blocks.red."}),
            get_expert_mapping=lambda: [
                ("mixer.w13_", f"router.{i}.{proj}.", i, shard)
                for i in range(4)
                for proj, shard in [("left", "w1"), ("right", "w3")]
            ],
            named_parameters=params.items,
        )
        local = (2, 0)
        resolve = experts._scale_targets(model, local)
        self.assertIsNotNone(resolve)
        for field in ("weight_scale", "weight_offset", "scale_bias"):
            with self.subTest(field=field):
                source = [
                    (f"archive.router.{i}.{proj}.{field}", torch.full((2, 1), i))
                    for i in (0, 1, 2)
                    for proj in ("left", "right")
                ]
                stats = {"skipped": 0, "batches": 0}
                output = dict(experts._batch_experts(source, resolve, local, stats))
                self.assertEqual(stats, {"skipped": 2, "batches": 2})
                for proj in ("left", "right"):
                    self.assertEqual(output[f"archive.router.2.{proj}.{field}"].flatten().tolist(), [2, 2, 0, 0])
        for key in (
            "router.1.left.input_scale",
            "router.1.left.global_scale",
            "shared.1.left.weight_scale",
            "router.1.left.weight",
        ):
            self.assertIsNone(resolve("archive." + key))
        params["blocks.red.mixer.w13_weight_scale"].weight_loader = Mock()
        self.assertIsNone(experts._scale_targets(model, local)("archive.router.1.left.weight_scale"))

        def per_expert_only(self, *args):
            raise AssertionError("Not a full-projection loader")

        per_expert_only.supports_moe_loading = True
        layer.weight_loader = _make_modelslim_moe_weight_loader(per_expert_only.__get__(layer))
        for p in params.values():
            p.weight_loader = layer.weight_loader
        self.assertIsNone(experts._scale_targets(model, local))

    def test_partial_inconsistent_and_large_groups_remain_per_expert(self):
        for limit, tensors in (
            (64, [torch.zeros(1, 1)]),
            (64, [torch.zeros(1, 1), torch.ones(2, 1)]),
            (64, [torch.ones(1, 1), torch.ones(1, 1).int()]),
            (4, [torch.ones(1, 1), torch.ones(1, 1)]),
        ):
            with self.subTest(tensors=tensors, limit=limit), patch.object(experts, "_MAX_BATCH_BYTES", limit):
                weights = [(str(i), t) for i, t in enumerate(tensors)]
                result = dict(experts._batch_experts(weights, lambda n: ("key", int(n)), (1, 0), {}))
                for name, tensor in weights:
                    self.assertIs(result[name], tensor)

    @patch.object(experts, "_MAX_PENDING_BYTES", 8)
    def test_interleaved_shards_resume_batching_after_overflow(self):
        weights = [
            (name, torch.full((1, 1), i, dtype=torch.float32)) for i, name in enumerate(("a0", "b0", "b1", "a1"))
        ]
        stats = {"skipped": 0, "batches": 0}
        values = dict(experts._batch_experts(weights, lambda n: ((n[0], "w1"), int(n[1])), (0, 1), stats))
        self.assertIs(values["a0"], weights[0][1])
        self.assertIs(values["a1"], weights[-1][1])
        self.assertEqual(values["b0"].flatten().tolist(), [1, 2])
        self.assertNotIn("b1", values)

    def test_only_threaded_moe_wake_selects_a_private_loader(self):
        for fmt, moe, eplb, threaded in [
            ("auto", True, False, True),
            ("safetensors", True, False, True),
            ("auto", False, False, True),
            ("auto", True, True, True),
            ("auto", True, False, False),
            ("dummy", True, False, True),
        ]:
            with self.subTest(fmt=fmt, moe=moe, eplb=eplb, threaded=threaded):
                load = LoadConfig(load_format=fmt, model_loader_extra_config={"enable_multithread_load": threaded})
                config = SimpleNamespace(
                    load_config=load,
                    model_config=SimpleNamespace(is_moe=moe),
                    parallel_config=SimpleNamespace(enable_eplb=eplb),
                )
                experts.select_expert_loader(config)
                if moe and threaded and not eplb and fmt != "dummy":
                    self.assertIs(get_model_loader_cls(load), experts.CheckpointExpertLoader)
                    experts.CheckpointExpertLoader(load)
                    self.assertIs(get_model_loader_cls(load), DefaultModelLoader)
                self.assertEqual(load.load_format, fmt)

    @patch.object(experts, "get_mixture_of_experts_model", side_effect=lambda model: model)
    def test_reads_fresh_safetensors_without_requiring_metadata_mapping(self, _):
        extra = {"enable_multithread_load": True, "num_threads": 2}
        config = LoadConfig(load_format="safetensors", model_loader_extra_config=extra)
        model = SimpleNamespace(
            num_routed_experts=4,
            num_logical_experts=4,
            num_physical_experts=4,
            num_redundant_experts=0,
            moe_layers=[make_layer([1, -1, 0, -1])],
        )
        with TemporaryDirectory() as directory:
            source = SimpleNamespace(model=directory, revision=None)
            for value in (1, 2):
                weights = {f"other.experts.{i}.matrix.weight": torch.full((4, 2), value + i) for i in range(4)}
                weights["other.experts.1.matrix.input_scale"] = torch.ones(1)
                weights["other.shared_experts.matrix.weight"] = torch.ones(1)
                save_file(weights, str(Path(directory) / "model.safetensors"))
                loader = experts.CheckpointExpertLoader(config)
                loaded = dict(loader.get_all_weights(source, model))
                self.assertEqual(
                    set(loaded), set(weights) - {"other.experts.1.matrix.weight", "other.experts.3.matrix.weight"}
                )
                self.assertTrue(
                    torch.equal(loaded["other.experts.2.matrix.weight"], weights["other.experts.2.matrix.weight"])
                )
                self.assertTrue(config.model_loader_extra_config["enable_multithread_load"])
                self.assertIsNone(config.safetensors_load_strategy)
                model.moe_layers.append(make_layer([0, 1, -1, -1]))
                self.assertEqual(set(dict(loader.get_all_weights(source, model))), set(weights))
                model.moe_layers.pop()
