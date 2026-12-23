# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.load import LoadConfig
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.model_loader.reload.direct import record_checkpoint_layout, track_loaded_params
from vllm.model_executor.model_loader.reload.layerwise import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from tests.ut.worker.test_worker_v2 import WeightUpdateTestBase
from vllm_ascend.distributed.weight_transfer.hccl_engine import HCCLWeightTransferEngine
from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import NPUIPCWeightTransferEngine
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod, AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8 import fp8_block
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DSDynamicLinearMethod,
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.weight_reload import (
    check_layerwise_checkpoint_reload,
    require_repacked_mxfp8_weights,
    validate_quantized_weight_reload,
)
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD


def _linear_model(*, bias=True):
    model = torch.nn.Linear(2, 2)
    model.proj = torch.nn.Linear(2, 2, bias=bias)
    model.proj.weight_scale = torch.nn.Parameter(torch.ones(2, 1))
    model.proj.quant_method = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    return model


def _validate(model, *patterns, is_draft=False):
    config = SimpleNamespace(sleep_preserve_parameter_names=list(patterns))
    validate_quantized_weight_reload(model, config, is_draft=is_draft)


class TestQuantizedWeightReload(TestBase):
    def test_direct_mxfp8_preservation(self):
        model = _linear_model()
        model._ckpt_param_names = frozenset(dict(model.named_parameters()))

        for pattern in ("proj.weight", "*.weight_scale"):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "Direct reload cannot preserve"):
                _validate(model, pattern)
        with self.assertRaisesRegex(ValueError, r"draft\.proj\.weight"):
            _validate(model, "draft.proj.weight*", is_draft=True)

        # Unquantized weights, bias and draft-only rules do not block the target.
        _validate(model, "weight")
        _validate(model, "proj.bias")
        _validate(model, "draft.*")

    def test_direct_deepseek_mxfp8_preservation(self):
        model = _linear_model(bias=False)
        scheme = object.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
        model.proj.quant_method = AscendLinearMethod(scheme)
        model._ckpt_param_names = frozenset(dict(model.named_parameters()))

        for projection, quant_method, param, allowed in (
            ("wq_b", ASCEND_QUANTIZATION_METHOD, "weight", True),
            ("wq_b", ASCEND_QUANTIZATION_METHOD, "weight_scale", True),
            ("wq_b", "fp8", "weight", True),
            ("wq_b", "fp8", "weight_scale", False),
            ("wo_a", ASCEND_QUANTIZATION_METHOD, "weight", False),
            ("wo_b", ASCEND_QUANTIZATION_METHOD, "weight_scale", False),
        ):
            with self.subTest(projection=projection, quant_method=quant_method, param=param):
                model.proj.prefix = f"model.layers.0.attn.{projection}"
                scheme.quant_method = quant_method
                if allowed:
                    _validate(model, f"proj.{param}")
                else:
                    with self.assertRaisesRegex(ValueError, "cannot preserve MXFP8 parameter"):
                        _validate(model, f"proj.{param}")

    def test_direct_lora_checkpoint_names_and_aliases(self):
        model = _linear_model()
        model.proj.tied = model.proj.weight
        model.other = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        model._ckpt_param_names = frozenset(dict(model.named_parameters(remove_duplicate=False)))
        for name in ("proj", "other"):
            wrapper = BaseLayerWithLoRA()
            wrapper.base_layer = getattr(model, name)
            setattr(model, name, wrapper)

        for pattern, is_draft in (("proj.weight*", False), ("proj.tied", False), ("draft.proj.weight_scale", True)):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "Direct reload cannot preserve"):
                _validate(model, pattern, is_draft=is_draft)
        _validate(model, "draft.proj.weight*")

        rules = ["proj.weight*", "proj.tied"]
        config = SimpleNamespace(sleep_preserve_parameter_names=rules)
        with require_repacked_mxfp8_weights(model, config):
            self.assertEqual(config.sleep_preserve_parameter_names, [])
        self.assertIs(config.sleep_preserve_parameter_names, rules)

        # A mixed glob must keep the BF16 exemption under the name seen by the loader.
        model.proj = model.proj.base_layer
        config.sleep_preserve_parameter_names = ["*.weight*"]
        with require_repacked_mxfp8_weights(model, config):
            self.assertIn("other.weight", config.sleep_preserve_parameter_names)
            self.assertNotIn("proj.weight", config.sleep_preserve_parameter_names)
            self.assertNotIn("proj.weight_scale", config.sleep_preserve_parameter_names)

    def test_layerwise_mxfp8_preservation(self):
        model = _linear_model()
        # Preserving both weights still leaves the bias to be loaded.
        for pattern in ("proj.weight", "proj.weight_scale", "proj.weight*"):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "Layerwise reload cannot preserve"):
                _validate(model, pattern)
        with self.assertRaisesRegex(ValueError, r"draft\.proj\.weight_scale"):
            _validate(model, "draft.proj.weight_scale", is_draft=True)
        _validate(model, "draft.proj.weight_scale")
        _validate(model, "draft.proj.bias", is_draft=True)
        _validate(model, "proj.*")

        without_bias = _linear_model(bias=False)
        _validate(without_bias)
        _validate(without_bias, "proj.weight*")

    def test_layerwise_mxfp8_moe_preservation(self):
        model = torch.nn.Module()
        model.experts = torch.nn.Module()
        experts = model.experts
        experts.quant_method = object.__new__(AscendFusedMoEMethod)
        experts.quant_method.quant_method = object.__new__(AscendW8A8MXFP8DynamicFusedMoEMethod)
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            experts.register_parameter(name, torch.nn.Parameter(torch.ones(1)))

        with self.assertRaisesRegex(ValueError, "Layerwise reload cannot preserve"):
            _validate(model, "experts.w13_*")
        _validate(model, "experts.*")


class TestMXFP8WeightReload(WeightUpdateTestBase):
    def _make_mxfp8_worker(self, *, direct=True, is_draft=False):
        worker, draft = self._make_worker()
        model = draft if is_draft else worker.get_model()
        model.proj = torch.nn.Linear(2, 2)
        model.proj.weight_scale = torch.nn.Parameter(torch.ones(2, 1))
        scheme = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
        model.proj.quant_method = AscendLinearMethod(scheme)
        if direct:
            # vLLM records the chosen mode at cold start, including for auto.
            model._ckpt_param_names = frozenset(dict(model.named_parameters()))
        return worker

    def test_preserved_mxfp8_preflight(self):
        for pattern, direct, is_draft in (
            ("proj.weight", True, False),
            ("draft.proj.weight_scale", False, True),
        ):
            with self.subTest(pattern=pattern):
                worker = self._make_mxfp8_worker(direct=direct, is_draft=is_draft)
                worker.model_config.sleep_preserve_parameter_names = [pattern]
                start = worker.start_draft_weight_update if is_draft else worker.start_weight_update
                model = worker.get_draft_model() if is_draft else worker.get_model()
                before = {name: (p.data_ptr(), p.detach().clone()) for name, p in model.proj.named_parameters()}

                with self.assertRaisesRegex(ValueError, "cannot preserve MXFP8 parameter"):
                    start()
                worker.weight_transfer_engine.start_weight_update.assert_not_called()
                self.assertFalse(worker._weight_update_active)
                self.assertFalse(worker._incomplete_weight_updates)
                for name, param in model.proj.named_parameters():
                    ptr, value = before[name]
                    self.assertEqual(param.data_ptr(), ptr)
                    torch.testing.assert_close(param, value)

                worker.model_config.sleep_preserve_parameter_names = []
                start()
                worker.weight_transfer_engine.start_weight_update.assert_called_once_with()

    def test_preserved_mxfp8_checkpoint_iterator_preflight(self):
        worker = self._make_mxfp8_worker()
        worker.model_config.sleep_preserve_parameter_names = ["proj.weight*"]
        worker.model_runner.reload_weights = MagicMock()
        worker._refresh_after_weight_update = MagicMock()
        full = list(worker.get_model().named_parameters())
        partial = [(name, value) for name, value in full if not name.startswith("proj.weight")]

        with self.assertRaisesRegex(ValueError, "cannot preserve MXFP8 parameter"):
            worker.reload_weights(weights_iterator=partial)
        with self.assertRaisesRegex(ValueError, "cannot preserve MXFP8 parameter"):
            worker.reload_weights((), None, True)
        worker.model_runner.reload_weights.assert_not_called()

        worker.reload_weights(partial, None, False)
        worker.model_runner.reload_weights.assert_called_once_with(
            weights_iterator=partial, weights_path=None, is_checkpoint_format=False
        )

        worker.reload_weights()
        worker.model_runner.reload_weights.assert_called_with(
            weights_iterator=None, weights_path=None, is_checkpoint_format=True
        )

        worker.model_config.sleep_preserve_parameter_names = []
        worker.reload_weights(weights_iterator=full)
        worker.model_runner.reload_weights.assert_called_with(
            weights_iterator=full, weights_path=None, is_checkpoint_format=True
        )

    def _make_mxfp8_reload_worker(self, *, direct, two_layers=False):
        # Use the real loader and record the checkpoint layout before cold-start processing.
        worker = self._make_mxfp8_worker(direct=False)
        model = worker.get_model()
        layer = model.proj
        layer.prefix = "proj"
        layer.quant_method.quant_method.group_size = 32
        layer.skip_weight_nz_conversion = True
        layer.weight = torch.nn.Parameter(torch.ones(8, 128).to(torch.float8_e4m3fn), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.full((8, 4), 117, dtype=torch.uint8), requires_grad=False)
        layer.bias = torch.nn.Parameter(torch.ones(8), requires_grad=False)
        if two_layers:
            model.other = deepcopy(layer)
            model.other.prefix = "other"

        def load_weights(items):
            loaded = set()
            for name, tensor in items:
                param = model.get_parameter(name)
                getattr(param, "weight_loader", default_weight_loader)(param, tensor)
                loaded.add(name)
            return loaded

        model.load_weights = load_weights
        if direct:
            # The same glob covers an unrelated tensor that can stay frozen.
            layer.weight_other = torch.nn.Parameter(torch.ones(1))
            track_loaded_params(model)
        else:
            record_metadata_for_reloading(model)
        checkpoint = dict(model.state_dict())
        model.load_weights(checkpoint.items())
        if direct:
            record_checkpoint_layout(model)
        layer.quant_method.process_weights_after_loading(layer)
        if two_layers:
            model.other.quant_method.process_weights_after_loading(model.other)

        worker.model_config.quantization = "ascend"
        worker.model_config.word_embeddings_untied_by_checkpoint = False
        worker.vllm_config.model_config = worker.model_config
        worker.vllm_config.load_config = LoadConfig(load_format="pt", device="cpu", use_tqdm_on_load=False)
        worker.vllm_config.lora_config = None
        worker.speculative_config = worker.vllm_config.speculative_config = None
        runner = worker.model_runner
        runner.vllm_config = worker.vllm_config
        runner.reload_weights = GPUModelRunner.reload_weights.__get__(runner)
        runner.reset_encoder_cache = MagicMock()
        runner.reset_mm_cache = MagicMock()
        worker._refresh_after_weight_update = MagicMock()

        checkpoint["proj.weight"] = (torch.arange(1024).reshape(8, 128) % 17 + 1).to(torch.float8_e4m3fn)
        checkpoint["proj.weight_scale"] = torch.arange(100, 132, dtype=torch.uint8).reshape(8, 4)
        checkpoint["proj.bias"] = torch.full((8,), 3.0)
        return worker, layer, checkpoint

    @torch.no_grad()
    def test_mxfp8_direct_disk_reload_requires_repacked_parameters(self):
        for omitted in (
            (),
            ("proj.weight_other",),
            ("proj.weight",),
            ("proj.weight_scale",),
            ("proj.weight", "proj.weight_scale"),
        ):
            with self.subTest(omitted=omitted), TemporaryDirectory() as directory:
                worker, layer, checkpoint = self._make_mxfp8_reload_worker(direct=True)
                pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
                patterns = ["proj.weight*"]
                worker.model_config.sleep_preserve_parameter_names = patterns
                weight, scale = checkpoint["proj.weight"], checkpoint["proj.weight_scale"]
                for name in omitted:
                    del checkpoint[name]
                torch.save(checkpoint, Path(directory) / "model.pt")

                if {"proj.weight", "proj.weight_scale"}.intersection(omitted):
                    with self.assertRaisesRegex(RuntimeError, "direct reload: the update did not load") as error:
                        worker.reload_weights(weights_path=directory)
                    for name in omitted:
                        self.assertIn(repr(name), str(error.exception))
                    worker._refresh_after_weight_update.assert_not_called()
                    self.assertTrue(layer._already_called_process_weights_after_loading)
                    self.assertEqual(layer.weight.shape, weight.shape)
                else:
                    worker.reload_weights(weights_path=directory)
                    torch.testing.assert_close(layer.weight.float(), weight.t().float())
                    torch.testing.assert_close(layer.weight_scale, scale.reshape(8, 2, 2).transpose(0, 1))
                    self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
                    self.assertEqual(layer.weight_other.item(), 1)
                self.assertIs(worker.model_config.sleep_preserve_parameter_names, patterns)

    @torch.no_grad()
    def test_mxfp8_layerwise_reload_checks_delivered_weights(self):
        def reload(worker, payload, directory):
            if directory is None:
                worker.reload_weights(weights_iterator=iter(payload.items()))
            else:
                torch.save(payload, Path(directory) / "model.pt")
                worker.reload_weights(weights_path=directory)

        for source, pattern, omitted, reject in (
            ("iterator", None, ("proj.weight_scale",), True),
            ("iterator", None, ("proj.weight",), True),
            ("disk", "proj.weight_scale", ("proj.weight_scale",), True),
            ("disk", "proj.weight", ("proj.weight",), True),
            ("disk", "proj.weight*", ("proj.weight", "proj.weight_scale"), True),
            ("disk", "proj.bias", ("proj.bias",), False),
            ("disk", "proj.*", ("proj.weight", "proj.weight_scale", "proj.bias"), False),
        ):
            with self.subTest(source=source, omitted=omitted), TemporaryDirectory() as directory:
                worker, layer, checkpoint = self._make_mxfp8_reload_worker(direct=False)
                worker.model_config.sleep_preserve_parameter_names = [pattern] if pattern else []
                pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
                old_weight, old_scale = layer.weight.float().clone(), layer.weight_scale.clone()

                path = directory if source == "disk" else None
                payload = {key: value for key, value in checkpoint.items() if key not in omitted}
                if reject:
                    with self.assertRaisesRegex(ValueError, "Layerwise reload.*missing") as error:
                        reload(worker, payload, path)
                    for name in omitted:
                        self.assertIn(repr(name), str(error.exception))
                    worker._refresh_after_weight_update.assert_not_called()
                    torch.testing.assert_close(layer.weight.float(), old_weight)
                    torch.testing.assert_close(layer.weight_scale, old_scale)
                    self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
                    # A complete retry must succeed with the same preservation rules.
                    payload = checkpoint
                reload(worker, payload, path)
                worker._refresh_after_weight_update.assert_called_once_with()
                self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
                if pattern == "proj.*":
                    torch.testing.assert_close(layer.weight.float(), old_weight)
                    torch.testing.assert_close(layer.weight_scale, old_scale)
                else:
                    torch.testing.assert_close(layer.weight.float(), checkpoint["proj.weight"].t().float())
                    torch.testing.assert_close(
                        layer.weight_scale, checkpoint["proj.weight_scale"].reshape(8, 2, 2).transpose(0, 1)
                    )
                if "proj.bias" in omitted:
                    torch.testing.assert_close(layer.bias, torch.ones(8))

    @torch.no_grad()
    def test_layerwise_transfer_rejects_missing_mxfp8_fields(self):
        for engine_cls in (HCCLWeightTransferEngine, NPUIPCWeightTransferEngine):
            with self.subTest(engine=engine_cls.__name__):
                self._check_layerwise_transfer_retry(engine_cls)

    def _check_layerwise_transfer_retry(self, engine_cls):
        worker, _, checkpoint = self._make_mxfp8_reload_worker(direct=False, two_layers=True)
        config = worker.vllm_config
        model = worker.get_model()
        engine = engine_cls(config.weight_transfer_config, config, torch.device("cpu"), model)
        worker.weight_transfer_engine = engine
        ipc = isinstance(engine, NPUIPCWeightTransferEngine)
        if ipc:
            engine._packed_importer = MagicMock()
        for field in ("weight", "weight_scale", "bias"):
            checkpoint[f"other.{field}"] = checkpoint[f"proj.{field}"].clone()
        original = {
            name: (param.data_ptr(), param.float().clone())
            for name, param in model.named_parameters()
            if name in ("proj.weight", "proj.weight_scale", "other.weight", "other.weight_scale")
        }

        def send(name):
            tensor = checkpoint[name]
            chunk = {
                "names": [name],
                "dtype_names": [str(tensor.dtype).removeprefix("torch.")],
                "shapes": [list(tensor.shape)],
            }
            if ipc:
                chunk["ipc_handles"] = [{}]
            worker.update_weights(chunk)

        def receive(info):
            model.load_weights((name, checkpoint[name]) for name in info.names)

        # Only replace transport and device operations. Keep both engine hooks real.
        with (
            patch.object(engine, "receive_weights", side_effect=receive),
            patch.object(torch, "npu", create=True),
            patch("torch.accelerator.synchronize"),
            patch("torch.accelerator.empty_cache"),
        ):
            worker.start_weight_update()
            send("other.weight_scale")
            send("proj.weight")
            send("proj.weight")  # Reaches the element threshold while other is still buffered.
            with self.assertRaisesRegex(ValueError, "missing MXFP8 parameters") as error:
                worker.finish_weight_update()
            self.assertIn("'proj.weight_scale'", str(error.exception))
            self.assertIn("'other.weight'", str(error.exception))
            self.assertFalse(worker._weight_update_active)
            self.assertTrue(worker.has_incomplete_weight_update())
            for name, (ptr, value) in original.items():
                param = model.get_parameter(name)
                self.assertEqual(param.data_ptr(), ptr)
                torch.testing.assert_close(param.float(), value)
            if ipc:
                engine._packed_importer.close.assert_called_once_with()

            # The scale buffered in the failed round must not satisfy this one.
            worker.start_weight_update()
            for name in checkpoint:
                if name != "other.weight_scale":
                    send(name)
            with self.assertRaisesRegex(ValueError, "missing MXFP8 parameters") as error:
                worker.finish_weight_update()
            self.assertIn("'other.weight_scale'", str(error.exception))
            self.assertNotIn("'proj.weight_scale'", str(error.exception))
            self.assertNotIn("'other.weight'", str(error.exception))
            self.assertTrue(worker.has_incomplete_weight_update())
            worker._refresh_after_weight_update.assert_not_called()
            worker.model_runner.on_target_weights_replaced.assert_not_called()

            checkpoint["other.weight_scale"] = torch.arange(110, 142, dtype=torch.uint8).reshape(8, 4)
            worker.start_weight_update()
            for name in checkpoint:
                send(name)
            worker.finish_weight_update()

        self.assertFalse(worker.has_incomplete_weight_update())
        worker._refresh_after_weight_update.assert_called_once_with()
        for name, (ptr, _) in original.items():
            param = model.get_parameter(name)
            self.assertEqual(param.data_ptr(), ptr)
            expected = checkpoint[name]
            if name.endswith("weight_scale"):
                expected = expected.reshape(8, 2, 2).transpose(0, 1)
            else:
                expected = expected.t()
            torch.testing.assert_close(param.float(), expected.float())
        if ipc:
            self.assertEqual(engine._packed_importer.close.call_count, 3)


class TestFP8WeightReload(TestBase):
    @torch.no_grad()
    def test_layerwise_reload_requires_original_block_fp8_fields(self):
        config = create_mock_vllm_config()
        mxfp8 = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
        mxfp8.group_size = 32
        mxfp8.dynamic_mx_quant_scale_alg = 0
        with (
            patch.object(fp8_block, "get_current_vllm_config", return_value=config),
            patch.object(fp8_block, "AscendW8A8MXFP8DynamicLinearMethod", return_value=mxfp8),
        ):
            scheme = fp8_block.AscendFp8BlockLinearMethod((4, 32))

        model = torch.nn.Module()
        model.proj = torch.nn.Module()
        layer = model.proj
        layer.prefix = "proj"
        layer.skip_weight_nz_conversion = True
        layer.quant_method = AscendLinearMethod(scheme)
        weight = torch.ones(8, 64).to(torch.float8_e4m3fn)
        scale_inv = torch.ones(2, 2, dtype=torch.float32)
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(scale_inv, requires_grad=False)
        record_metadata_for_reloading(model)

        def reload(fields):
            with check_layerwise_checkpoint_reload():
                initialize_layerwise_reload(model)
                for name, value in fields.items():
                    param = getattr(layer, name)
                    param.weight_loader(param, value)
                finalize_layerwise_reload(model, config.model_config)

        with patch.object(fp8_block, "_mx_quantize") as quantize:
            quantize.return_value = (
                weight.clone(),
                torch.ones(8, 2, dtype=torch.uint8),
            )
            layer.quant_method.process_weights_after_loading(layer)
            pointers = (layer.weight.data_ptr(), layer.weight_scale.data_ptr())
            payload = {
                "weight": torch.full_like(weight.float(), 2).to(weight.dtype),
                "weight_scale_inv": torch.full_like(scale_inv, 3),
            }
            for omitted in payload:
                with self.subTest(omitted=omitted):
                    with self.assertRaisesRegex(ValueError, "cannot preserve MXFP8 parameter"):
                        _validate(model, f"proj.{omitted}")
                    with patch.object(fp8_block, "resolve_block_scales") as resolve:
                        with self.assertRaisesRegex(ValueError, "missing MXFP8 parameters") as error:
                            reload({k: v for k, v in payload.items() if k != omitted})
                        resolve.assert_not_called()
                    self.assertIn(repr(f"proj.{omitted}"), str(error.exception))
                    self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)

            # The runtime scale is derived locally and must never be requested from the checkpoint.
            _validate(model, "proj.weight_scale")
            quantize.return_value = (payload["weight"], torch.full((8, 2), 4, dtype=torch.uint8))
            reload(payload)
            torch.testing.assert_close(quantize.call_args.args[0], torch.full_like(weight, 6, dtype=scheme.model_dtype))
            torch.testing.assert_close(layer.weight.float(), payload["weight"].t().float())
            torch.testing.assert_close(layer.weight_scale, torch.full_like(layer.weight_scale, 4))
            self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)
