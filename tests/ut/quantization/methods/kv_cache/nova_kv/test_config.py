# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import sys
import unittest
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE, is_nova_kv
from vllm_ascend.quantization.methods.kv_cache.nova_kv import config as nova_config
from vllm_ascend.quantization.methods.kv_cache.nova_kv.artifact import open_artifact, weight_identity
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks


class TestNovaKVConfig(unittest.TestCase):
    def setUp(self):
        self.tilelang = SimpleNamespace(HAS_TILELANG=True)
        self.profile = SimpleNamespace(supports=lambda cap: True)
        for context in (
            patch.dict(sys.modules, {"vllm_ascend.ops.tilelang": self.tilelang}),
            patch.object(nova_config, "get_current_hardware_profile", return_value=self.profile),
        ):
            context.start()
            self.addCleanup(context.stop)

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tensor_file = self.root / "optional/nova_kv/nova_kv.safetensors"
        self.manifest = self.tensor_file.parent / "artifact_manifest.json"
        self.tensor_file.parent.mkdir(parents=True)
        self.registration = {
            "manifest": self.manifest.relative_to(self.root).as_posix(),
            "tensors": self.tensor_file.relative_to(self.root).as_posix(),
        }
        self.prefix = "layers.1.self_attn.nova_kv."
        self.tensors = {
            self.prefix + "key_mean": torch.full((2, 256), 0.10001),
            self.prefix + "key_transform": torch.zeros(2, 256, 256),
            self.prefix + "key_inverse": torch.ones(2, 256, 256),
            self.prefix + "value_transform": torch.full((2, 256, 256), 1.0001),
            self.prefix + "key_codebooks": torch.ones(2, 64, 256, 4, dtype=torch.float16),
            self.prefix + "value_codebooks": torch.zeros(2, 64, 256, 4, dtype=torch.float16),
        }
        save_file(self.tensors, self.tensor_file)
        (self.root / "config.json").write_bytes(b"{}")
        (self.root / "model.safetensors").write_bytes(b"weights")
        self._write_manifest()
        self.config = SimpleNamespace(
            quant_config=None,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                model=str(self.root),
                hf_text_config=SimpleNamespace(
                    model_type="qwen3_5_text", num_hidden_layers=2, layer_types=["linear_attention", "full_attention"]
                ),
                get_head_size=lambda: 256,
                get_total_num_kv_heads=lambda: 2,
                get_num_attention_heads=lambda p: 12,
                get_num_kv_heads=lambda p: 2,
                max_model_len=91024,
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="NONE")),
            cache_config=SimpleNamespace(
                cache_dtype=NOVA_KV_CACHE_DTYPE, kv_cache_dtype_skip_layers=[], sliding_window_cache_dtype=None
            ),
            speculative_config=None,
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1
            ),
        )

    def _reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            nova_config.validate_nova_kv(self.config)

    def _write_manifest(self, **fields):
        info = {
            "layout_id": "gqa_dual",
            "tensor_sha256": hashlib.sha256(self.tensor_file.read_bytes()).hexdigest(),
            "model_config_sha256": hashlib.sha256(b"{}").hexdigest(),
            "weight_identity": weight_identity(self.root),
            **fields,
        }
        self.manifest.write_text(json.dumps(info), encoding="utf-8")

    def test_other_cache_dtypes_preserve_draft_settings(self):
        config = self.config
        config.model_config = None
        config.speculative_config = SimpleNamespace(method="mtp", kv_cache_dtype=None)
        for dtype in ("auto", "bfloat16", "turboquant_4bit_nc"):
            with self.subTest(dtype=dtype):
                config.cache_config.cache_dtype = dtype
                self.assertFalse(is_nova_kv(config))
                nova_config.validate_nova_kv(config)
                draft = copy(config)
                with draft_config_context():
                    nova_config.validate_nova_kv(draft)
                self.assertIs(draft.cache_config, config.cache_config)
                self.assertEqual(config.cache_config.cache_dtype, dtype)
                self.assertIsNone(config.speculative_config.kv_cache_dtype)

    def test_decode_capture_uses_resolved_buckets(self):
        # V2-only runtimes need no legacy runner flag or hard-coded scheduler limits.
        config = self.config
        config.scheduler_config = SimpleNamespace(async_scheduling=True, max_num_seqs=65, max_num_batched_tokens=16384)
        config.model_config.max_model_len = 262145
        config.additional_config = {"enable_flashcomm1": True}
        compilation = config.compilation_config
        compilation.cudagraph_capture_sizes = [1, 64]
        nova_config.validate_nova_kv(config)
        self.assertEqual(nova_config.decode_capture_sizes(config), ())
        compilation.cudagraph_mode.name = "FULL_DECODE_ONLY"
        nova_config.validate_nova_kv(config)
        self.assertEqual(nova_config.decode_capture_sizes(config), (1, 64))
        compilation.decode_cudagraph_capture_request_sizes = [1, 4, 32]
        nova_config.validate_nova_kv(config)
        self.assertEqual(nova_config.decode_capture_sizes(config), (1, 4, 32))

    def test_incompatible_model_or_cache(self):
        model = self.config.model_config
        for owner, field, value, reason in (
            (model, "dtype", torch.float16, "BF16 model"),
            (model.hf_text_config, "model_type", "qwen3_5_moe_text", "qwen3_5_text"),
            (model, "get_num_attention_heads", lambda p: 14, "query heads"),
            (model, "model", str(self.root / "missing"), "local model"),
            (self.config.cache_config, "kv_cache_dtype_skip_layers", ["1"], "skipped"),
        ):
            with self.subTest(field=field), patch.object(owner, field, value):
                self._reject(reason)

    def test_missing_hardware_or_operators(self):
        with patch.object(self.profile, "supports", return_value=False):
            self._reject("Ascend 950")
        with patch.object(self.tilelang, "HAS_TILELANG", False):
            self._reject("Ascend TileLang")

    def test_no_second_attention_quantizer(self):
        for flag in ("enable_c8_quant", "enable_fa_quant", "enable_qfa_int8_quant", "enable_hif8_c8_quant"):
            with self.subTest(flag=flag):
                self.config.quant_config = SimpleNamespace(**{flag: True})
                self._reject("another attention quantizer")

    def test_modelslim_cannot_fall_back_to_bf16_fingerprint(self):
        self.config.model_config.quantization = "ascend"
        (self.root / "model.safetensors").write_bytes(b"weights")
        self._reject("quant_model_description.json")

    def test_checkpoint_has_kv_recipe(self):
        for field, recipe in (
            ("kv_cache_type", "C8"),
            ("model.layers.1.self_attn.quant_type", "QK_INT8_DYNAMIC_V_INT8"),
        ):
            with self.subTest(field=field):
                description = {"q_proj.weight": "W8A8_DYNAMIC", field: recipe}
                (self.root / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")
                self._reject("KV/FA quantization recipe")

    def test_require_matching_quantized_weights(self):
        self.config.model_config.quantization = "ascend"
        weights = self.root / "model.safetensors"
        recipe = self.root / "quant_model_description.json"
        optional = {
            "nova_kv": self.registration,
            "quarot": {"rotation_map": {"global_rotation": "optional/quarot.safetensors"}},
        }
        for method in ("W8A8", "W8A8_DYNAMIC"):
            with self.subTest(method=method):
                self.manifest.unlink(missing_ok=True)
                description = {"q_proj.weight": method, "optional": optional}
                raw = json.dumps(description).encode()
                recipe.write_bytes(raw)
                weights.write_bytes(b"quantized")
                self._reject("manifest")
                self._write_manifest()
                nova_config.validate_nova_kv(self.config)
                self.assertEqual(weight_identity(self.root)["recipe_sha256"], hashlib.sha256(raw).hexdigest())
                recipe.write_bytes(raw + b"\n")
                self._reject("weight identity")
                recipe.write_bytes(raw)
                weights.write_bytes(b"different")
                self._reject("weight identity")

    def test_modelslim_requires_registered_paths(self):
        recipe = self.root / "quant_model_description.json"
        for optional in (
            None,
            [],
            {},
            {"nova_kv": {"manifest": self.registration["manifest"]}},
            {"nova_kv": dict(self.registration, tensors="/tmp/nova_kv.safetensors")},
            {"nova_kv": dict(self.registration, manifest="optional/../nova_kv/artifact_manifest.json")},
            {"nova_kv": dict(self.registration, extra="unexpected")},
        ):
            with self.subTest(optional=optional):
                description: dict = {"q_proj.weight": "W8A8"}
                if optional is not None:
                    description["optional"] = optional
                recipe.write_bytes(json.dumps(description).encode())
                self._write_manifest()  # Match even the incorrect recipe to isolate registration validation.
                self._reject("optional.nova_kv")
        recipe.write_bytes(b'{"q_proj.weight":"W8A8","optional":{"nova_kv":{},"nova_kv":{}}}')
        self._reject("Duplicate quant_model_description.json field")

    def test_no_fallback_to_legacy_location(self):
        self.tensor_file.parent.rename(self.root / "nova_kv")
        self._reject("optional/nova_kv/artifact_manifest.json")

    def test_worker_reads_safetensors_and_rejects_invalid_keys(self):
        prefix = self.prefix
        tensors = self.tensors
        with open_artifact(self.config.model_config) as reader:
            books = GQACodebooks.from_global_tensors(reader.layer(1), "cpu", 1, 2, 1, total_heads=2)
        self.assertTrue(torch.equal(books.value.transform, tensors[prefix + "value_transform"][1:]))
        self.assertTrue(torch.equal(books.key.mean, tensors[prefix + "key_mean"][1:]))
        self.assertEqual(books.key.centers.min(), 1)
        self.assertEqual(books.value.centers.max(), 0)
        del books
        key = prefix + "key_codebooks"
        missing = {k: v for k, v in tensors.items() if k != key}
        for name, invalid in (
            ("missing", missing),
            ("extra", {**tensors, prefix + "packed": torch.ones(1)}),
            ("legacy", {**missing, prefix + "codebooks": tensors[key]}),
            ("layer", {**missing, key.replace("layers.1.", "layers.01."): tensors[key]}),
        ):
            with self.subTest(name=name):
                save_file(invalid, self.tensor_file)
                self._write_manifest()
                with self.assertRaisesRegex(ValueError, "keys mismatch"), open_artifact(self.config.model_config):
                    self.fail("Invalid NOVA-KV tensors reached the worker")

    def test_bf16_manifest_binds_weight_samples(self):
        weights = self.root / "model.safetensors"
        weights.write_bytes(bytes(256 * 1024))
        self._write_manifest()
        nova_config.validate_nova_kv(self.config)
        with weights.open("r+b") as stream:
            stream.seek(128 * 1024)
            stream.write(b"x")
        self._reject("weight identity")

    def test_reject_missing_or_incompatible_manifest(self):
        valid = json.loads(self.manifest.read_bytes())
        self.manifest.unlink()
        self._reject("manifest")
        for field in valid:
            with self.subTest(missing=field):
                incomplete = {k: v for k, v in valid.items() if k != field}
                self.manifest.write_text(json.dumps(incomplete), encoding="utf-8")
                self._reject("manifest")
        for extra in ({"format_version": 3}, {"layers": {}}, {"tensor_file": "../model.safetensors"}):
            with self.subTest(extra=extra):
                self._write_manifest(**extra)
                self._reject("manifest")
        self._write_manifest(layout_id="gqa_dual_v2")
        self._reject("layout_id")
        self.manifest.write_text('{"layout_id":"gqa_dual","layout_id":"gqa_dual"}', encoding="utf-8")
        self._reject("Duplicate NOVA-KV manifest field")

    def test_reject_unexpected_tensor_files(self):
        extra = self.tensor_file.parent / "other.safetensors"
        extra.write_bytes(b"unexpected")
        self._reject("exactly one tensor file")
        extra.unlink()
        legacy = self.tensor_file.parent / "layer_01.pt"
        legacy.write_bytes(b"untrusted")
        self._reject("legacy")
        self.tensor_file.unlink()
        self._reject("legacy")

    def test_manifest_checks_tensor_digest_and_config(self):
        self._write_manifest()
        nova_config.validate_nova_kv(self.config)
        self.tensor_file.write_bytes(b"changed")
        self._reject("nova_kv.safetensors")
        (self.root / "config.json").write_bytes(b"changed")
        self._reject("config.json")

    def test_full_attention_layer_coverage(self):
        text = self.config.model_config.hf_text_config
        text.layer_types = None
        text.full_attention_interval = 2
        text.num_hidden_layers = 4
        self._reject("full-attention layers")

    def test_mtp_keeps_target_cache_independent(self):
        config = self.config
        for dtype in (None, "auto", "bfloat16"):
            with self.subTest(dtype=dtype):
                config.speculative_config = SimpleNamespace(
                    method="mtp", num_speculative_tokens=3, kv_cache_dtype=dtype
                )
                nova_config.validate_nova_kv(config)
                self.assertEqual(config.speculative_config.kv_cache_dtype, "bfloat16")
                draft = copy(config)
                with draft_config_context():
                    nova_config.validate_nova_kv(draft)
                self.assertTrue(is_nova_kv(config))
                self.assertEqual(draft.cache_config.cache_dtype, "bfloat16")
                self.assertIsNot(draft.cache_config, config.cache_config)

    def test_mtp_capture_sizes(self):
        config = self.config
        config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=3, kv_cache_dtype=None)
        nova_config.validate_nova_kv(config)
        self.assertEqual(nova_config.verification_width(config), 4)
        compilation = config.compilation_config
        compilation.cudagraph_mode.name = "FULL_DECODE_ONLY"
        compilation.cudagraph_capture_sizes = [1, 4, 5, 16]
        self.assertEqual(nova_config.decode_capture_sizes(config), (1, 2, 4))
        compilation.decode_cudagraph_capture_request_sizes = []
        self.assertEqual(nova_config.decode_capture_sizes(config), ())

    def test_incompatible_speculative_decoding(self):
        for field, value, reason in (
            ("kv_cache_dtype", "int8", "speculative decoding"),
            ("method", "ngram", "speculative decoding"),
            ("enable_adaptive_verification", True, "fixed-width"),
            ("num_speculative_tokens_per_batch_size", [(1, 4, 2)], "fixed-width"),
            ("prefill_skip_draft_verification", True, "fixed-width"),
            ("use_multi_module_mtp", lambda: True, "single Qwen MTP"),
        ):
            with self.subTest(field=field):
                spec = SimpleNamespace(method="mtp", num_speculative_tokens=3, kv_cache_dtype=None)
                setattr(spec, field, value)
                self.config.speculative_config = spec
                self._reject(reason)
                self.assertEqual(spec.kv_cache_dtype, value if field == "kv_cache_dtype" else None)
