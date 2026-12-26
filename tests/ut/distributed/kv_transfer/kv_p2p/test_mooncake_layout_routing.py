# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for cache-layout providers and transfer-route selection."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[5]
PD_HETEROGENEOUS = ROOT / "vllm_ascend/distributed/kv_transfer/pd_heterogeneous"
TEST_PACKAGE = "_layout_compatibility_provider_test"
PD_PACKAGE = f"{TEST_PACKAGE}.pd_heterogeneous"


def _ensure_package(name: str, path: Path) -> None:
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def _load_module(name: str, path: Path, *, package: bool = False):
    locations = [str(path.parent)] if package else None
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=locations
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ensure_package(TEST_PACKAGE, PD_HETEROGENEOUS.parent)
_ensure_package(PD_PACKAGE, PD_HETEROGENEOUS)
LAYOUT_MODULE = _load_module(f"{PD_PACKAGE}.layout_compatibility", PD_HETEROGENEOUS / "layout_compatibility.py")
_load_module(f"{PD_PACKAGE}.cache_schema", PD_HETEROGENEOUS / "cache_schema.py")
PROVIDERS = _load_module(f"{PD_PACKAGE}.cache_schemas", PD_HETEROGENEOUS / "cache_schemas/__init__.py", package=True)
# `cache_schemas/__init__.py` uses absolute imports, so the real module may have
# been registered instead of the synthetic package name. Load it explicitly to
# keep the provider constants available regardless of import style.
DEEPSEEK = sys.modules.get(f"{PD_PACKAGE}.cache_schemas.deepseek_v4") or _load_module(
    f"{PD_PACKAGE}.cache_schemas.deepseek_v4",
    PD_HETEROGENEOUS / "cache_schemas/deepseek_v4.py",
)

DSV4_FP8_PACKED = DEEPSEEK.DEEPSEEK_V4_FLASH_FP8_PACKED
DSV4_INT8_BF16 = DEEPSEEK.DEEPSEEK_V4_FLASH_INT8_BF16
LEGACY_DSA_INT8_BF16 = DEEPSEEK.LEGACY_DSA_INT8_BF16
BUILTIN_REGISTRY = PROVIDERS.BUILTIN_CACHE_LAYOUT_REGISTRY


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


def _layout(dtype: str, **kwargs) -> SimpleNamespace:
    return SimpleNamespace(dtype=dtype, **kwargs)


def _layout_kind(config, dtypes):
    descriptor = PROVIDERS.resolve_cache_layout(
        config, [_layout(dtype) for dtype in dtypes], PROVIDERS.CACHE_LAYOUT_PLUGINS
    )
    return LAYOUT_MODULE.build_layout_kind(descriptor)


class TestMooncakeLayoutRouting(unittest.TestCase):
    def test_existing_wire_ids_remain_stable(self):
        cases = [
            ("deepseek_v4", ["torch.int8", "torch.bfloat16", "torch.float32"], DSV4_INT8_BF16, 256),
            ("deepseek_v4", ["torch.float8_e4m3fn", "torch.float32"], DSV4_FP8_PACKED, 256),
            ("glm5_next", ["torch.float8_e4m3fn"], "glm5_next.kda.fp8_e4m3fn.v1", None),
            ("qwen3", ["torch.bfloat16"], "qwen3.generic.bf16.v1", None),
        ]
        for model_type, dtypes, expected, experts in cases:
            with self.subTest(model_type=model_type):
                config = _config(model_type, compress_ratios=model_type == "deepseek_v4", num_experts=experts)
                self.assertEqual(_layout_kind(config, dtypes), expected)

    def test_deepseek_aliases_and_expert_profiles_remain_stable(self):
        self.assertEqual(
            _layout_kind(_config("deepseek_v4_flash"), ["torch.bfloat16"]),
            "deepseek_v4_flash.dsa.bf16.v1",
        )
        self.assertEqual(_layout_kind(_config("deepseek_v4_pro"), ["torch.bfloat16"]), "deepseek_v4_pro.dsa.bf16.v1")
        for text_model_type in ("deepseek_v4.1_text", "deepseek_v41_text"):
            with self.subTest(text_model_type=text_model_type):
                config = _config("deepseek_v4", text_model_type=text_model_type, compress_ratios=True)
                self.assertEqual(_layout_kind(config, ["torch.bfloat16"]), "deepseek_v41.dsa.bf16.v1")

    def test_group_descriptions_are_stable_and_do_not_include_addresses(self):
        config = _config("qwen3")
        first = _layout("torch.bfloat16", name="key", shape=[2, 4], stride=[4, 1], group_ids=[0], address=123)
        second = _layout("torch.bfloat16", name="key", shape=[2, 4], stride=[4, 1], group_ids=[0], address=999)
        descriptor = PROVIDERS.resolve_cache_layout(config, [first], PROVIDERS.CACHE_LAYOUT_PLUGINS)
        other = PROVIDERS.resolve_cache_layout(config, [second], PROVIDERS.CACHE_LAYOUT_PLUGINS)
        self.assertEqual(descriptor.groups, other.groups)
        self.assertEqual(descriptor.groups[0].group_id, "0")

    def test_converter_routes_are_directional_and_explicit(self):
        route = LAYOUT_MODULE.resolve_transfer_route(
            DSV4_INT8_BF16, DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True, target_heterogeneous_enabled=True,
            registry=BUILTIN_REGISTRY,
        )
        self.assertEqual(route.mode, "heterogeneous")
        self.assertEqual(route.converter_key, "deepseek_v4_flash.dsa.int8_bf16-to-fp8_packed.v1")
        for source, target in (
            ("glm5_next.kda.int8_bf16.v1", "glm5_next.kda.fp8_packed.v1"),
            (DSV4_FP8_PACKED, DSV4_INT8_BF16),
            ("deepseek_v4_pro.dsa.int8_bf16.v1", DSV4_FP8_PACKED),
        ):
            with self.subTest(source=source, target=target):
                route = LAYOUT_MODULE.resolve_transfer_route(
                    source, target, source_heterogeneous_enabled=True,
                    target_heterogeneous_enabled=True, registry=BUILTIN_REGISTRY,
                )
                self.assertEqual(route.mode, "unsupported")

    def test_legacy_aliases_are_scoped_and_homogeneous_path_is_preserved(self):
        route = LAYOUT_MODULE.resolve_transfer_route(
            LEGACY_DSA_INT8_BF16, DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True, target_heterogeneous_enabled=True,
            registry=BUILTIN_REGISTRY,
        )
        self.assertEqual(route.mode, "heterogeneous")
        unrelated = LAYOUT_MODULE.resolve_transfer_route(
            LEGACY_DSA_INT8_BF16, "glm5_next.kda.fp8_packed.v1",
            source_heterogeneous_enabled=True, target_heterogeneous_enabled=True,
            registry=BUILTIN_REGISTRY,
        )
        self.assertEqual(unrelated.mode, "unsupported")
        same = LAYOUT_MODULE.resolve_transfer_route(
            DSV4_FP8_PACKED, DSV4_FP8_PACKED,
            source_heterogeneous_enabled=False, target_heterogeneous_enabled=False,
            registry=BUILTIN_REGISTRY,
        )
        self.assertEqual(same.mode, "homogeneous")

    def test_metadata_version_gate_remains_unchanged(self):
        route = LAYOUT_MODULE.resolve_metadata_route(
            DSV4_INT8_BF16, DSV4_FP8_PACKED,
            source_heterogeneous_enabled=True, target_heterogeneous_enabled=True,
            source_metadata_version=3, target_metadata_version=2,
            registry=BUILTIN_REGISTRY,
        )
        self.assertEqual(route.mode, "unsupported")
        self.assertIn("metadata version 3", route.reason)

    def test_provider_conflicts_fail_and_generic_is_the_only_fallback(self):
        base = PROVIDERS.CacheLayoutPlugin
        class FirstProvider(base):
            def matches(self, config): return True
            def model_family(self, config): return "first"
            def cache_schema(self, config, family): return "first"
        class SecondProvider(FirstProvider):
            pass
        with self.assertRaises(PROVIDERS.CacheLayoutProviderConflictError):
            PROVIDERS.resolve_cache_layout(
                _config("unknown"),
                [],
                (
                    FirstProvider(),
                    SecondProvider(),
                    PROVIDERS.GenericCacheLayoutPlugin(),
                ),
            )
        fallback = PROVIDERS.resolve_cache_layout(
            _config("qwen3"),
            [_layout("torch.bfloat16")],
            (PROVIDERS.GenericCacheLayoutPlugin(),),
        )
        self.assertEqual(fallback.model_family, "qwen3")

    def test_frozen_registry_rejects_mutation(self):
        with self.assertRaises(RuntimeError):
            BUILTIN_REGISTRY.register_converter_route("source", "target", "converter")
        with self.assertRaises(TypeError):
            BUILTIN_REGISTRY._converter_routes[("source", "target")] = "converter"


if __name__ == "__main__":
    unittest.main()
