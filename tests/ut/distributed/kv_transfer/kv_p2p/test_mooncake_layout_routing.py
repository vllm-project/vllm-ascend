# SPDX-License-Identifier: Apache-2.0
"""Unit tests for model-aware Mooncake KV layout routing."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

LAYOUT_MODULE_PATH = (
    Path(__file__).resolve().parents[5]
    / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_pd_heterogeneous/mooncake_layout.py"
)
LAYOUT_SPEC = importlib.util.spec_from_file_location("test_mooncake_layout", LAYOUT_MODULE_PATH)
assert LAYOUT_SPEC is not None and LAYOUT_SPEC.loader is not None
LAYOUT_MODULE = importlib.util.module_from_spec(LAYOUT_SPEC)
sys.modules[LAYOUT_SPEC.name] = LAYOUT_MODULE
LAYOUT_SPEC.loader.exec_module(LAYOUT_MODULE)

DSV4_FP8_PACKED = LAYOUT_MODULE.DEEPSEEK_V4_FLASH_FP8_PACKED
DSV4_INT8_BF16 = LAYOUT_MODULE.DEEPSEEK_V4_FLASH_INT8_BF16
LEGACY_DSA_INT8_BF16 = LAYOUT_MODULE.LEGACY_DSA_INT8_BF16
build_layout_kind = LAYOUT_MODULE.build_layout_kind
resolve_metadata_route = LAYOUT_MODULE.resolve_metadata_route
resolve_transfer_route = LAYOUT_MODULE.resolve_transfer_route


def _config(
    model_type: str,
    *,
    compress_ratios: bool = False,
    num_experts: int | None = None,
    text_model_type: str | None = None,
) -> SimpleNamespace:
    hf_config = SimpleNamespace(model_type=model_type)
    if compress_ratios:
        hf_config.compress_ratios = [1]
    if num_experts is not None:
        hf_config.n_routed_experts = num_experts
    hf_text_config = SimpleNamespace(model_type=text_model_type or model_type)
    if num_experts is not None:
        hf_text_config.n_routed_experts = num_experts
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config, hf_text_config=hf_text_config))


def _layout(dtype: str) -> SimpleNamespace:
    return SimpleNamespace(dtype=dtype)


class TestMooncakeLayoutRouting(unittest.TestCase):
    def test_layout_kind_includes_model_schema_and_encoding(self):
        cases = [
            ("deepseek_v4", ["torch.int8", "torch.bfloat16", "torch.float32"], DSV4_INT8_BF16),
            ("deepseek_v4", ["torch.float8_e4m3fn", "torch.float32"], DSV4_FP8_PACKED),
            ("glm5_next", ["torch.float8_e4m3fn"], "glm5_next.kda.fp8_e4m3fn.v1"),
            ("qwen3", ["torch.bfloat16"], "qwen3.generic.bf16.v1"),
        ]
        for model_type, dtypes, expected in cases:
            with self.subTest(model_type=model_type, dtypes=dtypes):
                config = _config(
                    model_type,
                    compress_ratios=model_type == "deepseek_v4",
                    num_experts=256 if model_type == "deepseek_v4" else None,
                )
                self.assertEqual(build_layout_kind(config, [_layout(dtype) for dtype in dtypes]), expected)

        pro_config = _config("deepseek_v4", compress_ratios=True, num_experts=384)
        self.assertEqual(
            build_layout_kind(pro_config, [_layout("torch.bfloat16")]),
            "deepseek_v4_pro.dsa.bf16.v1",
        )
        v41_config = _config("deepseek_v4", text_model_type="deepseek_v4.1_text", compress_ratios=True)
        self.assertEqual(
            build_layout_kind(v41_config, [_layout("torch.bfloat16")]),
            "deepseek_v41.dsa.bf16.v1",
        )

    def test_dsv4_converter_requires_both_peers_to_enable_heterogeneous_transfer(self):
        rejected = resolve_transfer_route(
            DSV4_INT8_BF16,
            DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
        )
        self.assertEqual(rejected.mode, "heterogeneous")
        self.assertEqual(rejected.converter_key, "deepseek_v4_flash.dsa.int8_bf16-to-fp8_packed.v1")

        for source_enabled, target_enabled in ((False, True), (True, False), (False, False)):
            with self.subTest(source_enabled=source_enabled, target_enabled=target_enabled):
                rejected = resolve_transfer_route(
                    DSV4_INT8_BF16,
                    DSV4_FP8_PACKED,
                    source_heterogeneous_enabled=source_enabled,
                    target_heterogeneous_enabled=target_enabled,
                )
                self.assertEqual(rejected.mode, "unsupported")

    def test_identical_layout_always_selects_homogeneous_dma(self):
        for source_enabled, target_enabled in ((False, False), (True, True), (True, False), (False, True)):
            with self.subTest(source_enabled=source_enabled, target_enabled=target_enabled):
                route = resolve_transfer_route(
                    DSV4_FP8_PACKED,
                    DSV4_FP8_PACKED,
                    source_heterogeneous_enabled=source_enabled,
                    target_heterogeneous_enabled=target_enabled,
                )
                self.assertEqual(route.mode, "homogeneous")
                self.assertIsNone(route.converter_key)

    def test_producer_and_consumer_independently_resolve_the_same_route(self):
        producer_route = resolve_metadata_route(
            DSV4_INT8_BF16,
            DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
            source_metadata_version=3,
            target_metadata_version=3,
        )
        consumer_route = resolve_metadata_route(
            DSV4_INT8_BF16,
            DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
            source_metadata_version=3,
            target_metadata_version=3,
        )
        self.assertEqual(producer_route, consumer_route)

    def test_other_models_do_not_match_dsv4_converter_by_dtype_alone(self):
        route = resolve_transfer_route(
            "glm5_next.kda.int8_bf16.v1",
            "glm5_next.kda.fp8_packed.v1",
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
        )
        self.assertEqual(route.mode, "unsupported")
        self.assertIn("no registered", route.reason)

        reverse_route = resolve_transfer_route(
            DSV4_FP8_PACKED,
            DSV4_INT8_BF16,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
        )
        self.assertEqual(reverse_route.mode, "unsupported")

        pro_to_flash = resolve_transfer_route(
            "deepseek_v4_pro.dsa.int8_bf16.v1",
            DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
        )
        self.assertEqual(pro_to_flash.mode, "unsupported")

    def test_legacy_layout_alias_is_scoped_to_deepseek_profile(self):
        route = resolve_transfer_route(
            LEGACY_DSA_INT8_BF16,
            DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
        )
        self.assertEqual(route.mode, "heterogeneous")

        generic_route = resolve_transfer_route(
            LEGACY_DSA_INT8_BF16,
            "glm5_next.kda.fp8_packed.v1",
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
        )
        self.assertEqual(generic_route.mode, "unsupported")

    def test_heterogeneous_route_requires_both_versioned_peer_descriptions(self):
        route = resolve_metadata_route(
            DSV4_INT8_BF16,
            DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True,
            target_heterogeneous_enabled=True,
            source_metadata_version=3,
            target_metadata_version=2,
        )
        self.assertEqual(route.mode, "unsupported")
        self.assertIn("metadata version 3", route.reason)


if __name__ == "__main__":
    unittest.main()
