# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the DeepSeek-V4.1 A5 mqsmla attention TP capability gate."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from vllm.config import DeviceConfig, KVTransferConfig
from vllm.config import VllmConfig as _VllmConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend.ascend_config import (
    AscendConfig,
    SparseKVOffloadConfig,
    clear_ascend_config,
    init_ascend_config,
)
from vllm_ascend.attention import dsa_v41
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.models.config import validate_model_constraints
from vllm_ascend.models.deepseek_v41 import mqsmla_fast_path as gate


def _make_vllm_config(
    *,
    model_type: str = "deepseek_v41_text",
    num_heads: int = 64,
    tp: int = 8,
    dp: int = 1,
    pp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    kv_transfer: Any = None,
    lora: Any = None,
    attention_backend: Any = None,
    engram_layer_ids: list[int] | None = None,
    additional_config: dict[str, Any] | None = None,
) -> _VllmConfig:
    config = _VllmConfig(device_config=DeviceConfig(device="cpu"))
    architecture = "DeepseekV41ForCausalLM" if model_type.startswith("deepseek_v41") else "Qwen3MoeForCausalLM"
    config.model_config = SimpleNamespace(
        architecture=architecture,
        is_moe=True,
        is_deepseek_mla=True,
        use_mla=True,
        enforce_eager=True,
        architectures=[],
        hf_config=SimpleNamespace(
            model_type=model_type,
            text_config=SimpleNamespace(model_type=model_type, num_attention_heads=num_heads),
        ),
        hf_text_config=SimpleNamespace(
            model_type=model_type,
            num_attention_heads=num_heads,
            engram_layer_ids=engram_layer_ids,
        ),
        enable_sleep_mode=False,
        get_total_num_kv_heads=lambda: 0,
        get_num_experts=lambda: 0,
        get_hidden_size=lambda: 0,
    )
    parallel = config.parallel_config
    parallel.tensor_parallel_size = tp
    parallel.data_parallel_size = dp
    parallel.pipeline_parallel_size = pp
    parallel.prefill_context_parallel_size = pcp
    parallel.decode_context_parallel_size = dcp
    parallel.enable_expert_parallel = True
    config.additional_config = dict(additional_config or {})
    config.kv_transfer_config = kv_transfer
    config.lora_config = lora
    if attention_backend is not None:
        config.attention_config.backend = attention_backend
    return config


def _ascend_config() -> AscendConfig:
    ascend_cls: Any = AscendConfig
    return ascend_cls(sparse_kv_offload_config=SparseKVOffloadConfig())


class TestDSV41MqsmlaFastPath(unittest.TestCase):
    def test_capability_gate_accepts_supported_tp_deployments(self):
        mooncake_decode_bench = KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer",
            kv_connector_extra_config={"local_decode_benchmark": True},
        )
        with patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True):
            for tp_size, expected_heads, kv_transfer in [
                (2, 32, None),
                (4, 16, None),
                (8, 8, None),
                (8, 8, mooncake_decode_bench),
            ]:
                with self.subTest(tp_size=tp_size, has_kv_transfer=kv_transfer is not None):
                    config = _make_vllm_config(tp=tp_size, num_heads=64, kv_transfer=kv_transfer)
                    self.assertTrue(gate.is_dsv41_model_config(config))
                    self.assertEqual(gate.get_local_q_heads(config), expected_heads)
                    self.assertEqual(gate.dsv41_mqsmla_tp_unsupported(config), [])
                    self.assertTrue(gate.ensure_dsv41_mqsmla_tp_config(config))

    def test_capability_gate_lists_all_unsupported_reasons(self):
        with patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=False):
            config = _make_vllm_config(
                model_type="qwen3_moe",
                num_heads=64,
                tp=3,
                dp=2,
                pp=2,
                pcp=2,
                dcp=2,
                attention_backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41,
                lora=SimpleNamespace(max_loras=1),
            )
            reasons = gate.dsv41_mqsmla_tp_unsupported(config)
            joined = "; ".join(reasons)
            for fragment in (
                "DeepSeek-V4.1",
                "DSV41_PACKED_CACHE",
                "attention_config.backend must be None",
                "local attention Q heads must be in 1..64",
                "data_parallel_size must be 1",
                "pipeline_parallel_size must be 1",
                "prefill_context_parallel_size must be 1",
                "decode_context_parallel_size must be 1",
                "lora_config must be None",
            ):
                self.assertIn(fragment, joined)

    def test_validate_model_constraints_auto_admits_supported_tp(self):
        mooncake_decode_bench = KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer",
            kv_connector_extra_config={"local_decode_benchmark": True},
        )
        with patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True):
            for tp_size, kv_transfer in [(4, None), (8, None), (8, mooncake_decode_bench)]:
                with self.subTest(tp_size=tp_size, has_kv_transfer=kv_transfer is not None):
                    config = _make_vllm_config(tp=tp_size, dp=1, kv_transfer=kv_transfer)
                    ascend_cfg = _ascend_config().derive_and_validate(config)
                    self.assertIsInstance(ascend_cfg, AscendConfig)
                    validate_model_constraints(config, ascend_cfg)

                    try:
                        derived_init = init_ascend_config(config)
                        self.assertIsInstance(derived_init, AscendConfig)
                        validate_model_constraints(config, derived_init)
                    finally:
                        clear_ascend_config()

    def test_validate_model_constraints_rejects_unvalidated_a5_mqsmla_tp_combinations(self):
        cases: list[tuple[str, dict[str, Any], str]] = [
            ("non_divisor_tp", {"tp": 3, "dp": 1}, "local attention Q heads must be in 1..64"),
            ("dp_gt_1", {"tp": 4, "dp": 2}, "data_parallel_size must be 1"),
            ("pp_gt_1", {"tp": 4, "pp": 2}, "pipeline_parallel_size must be 1"),
            ("pcp_gt_1", {"tp": 8, "pcp": 2}, "prefill_context_parallel_size must be 1"),
            ("dcp_gt_1", {"tp": 8, "dcp": 2}, "decode_context_parallel_size must be 1"),
            ("lora", {"tp": 8, "lora": SimpleNamespace(max_loras=1)}, "lora_config"),
        ]
        for name, cfg_kwargs, expected_msg in cases:
            with (
                self.subTest(case=name),
                patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True),
            ):
                config = _make_vllm_config(**cfg_kwargs)
                with self.assertRaisesRegex(ValueError, expected_msg):
                    validate_model_constraints(config, _ascend_config())

    def test_validate_model_constraints_allows_non_a5_tp_and_alternative_backends(self):
        non_a5_cases: list[tuple[str, dict[str, Any]]] = [
            ("dsv41_tp1", {"model_type": "deepseek_v41_text", "tp": 1, "dp": 8}),
            ("other_model_tp8", {"model_type": "qwen3_moe", "tp": 8, "dp": 1}),
            ("a3_dp4_tp4", {"model_type": "deepseek_v41_text", "tp": 4, "dp": 4}),
            ("a2_dp2_tp8", {"model_type": "deepseek_v41_text", "tp": 8, "dp": 2}),
            ("a3_a2_dp2_tp2_pcp4", {"model_type": "deepseek_v41_text", "tp": 2, "dp": 2, "pcp": 4}),
            (
                "non_a5_tp8_kv_transfer",
                {
                    "model_type": "deepseek_v41_text",
                    "tp": 8,
                    "dp": 2,
                    "kv_transfer": KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer"),
                },
            ),
        ]
        for name, cfg_kwargs in non_a5_cases:
            with (
                self.subTest(case=name),
                patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=False),
            ):
                config = _make_vllm_config(**cfg_kwargs)
                self.assertFalse(gate.ensure_dsv41_mqsmla_tp_config(config))
                validate_model_constraints(config, _ascend_config())

        # Even on A5, selecting another attention backend bypasses the mqsmla gate.
        with patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True):
            config = _make_vllm_config(
                tp=8,
                dp=2,
                attention_backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41,
            )
            self.assertFalse(gate.ensure_dsv41_mqsmla_tp_config(config))
            validate_model_constraints(config, _ascend_config())

    def test_hardware_support_reads_hardware_profile_capability(self):
        class FakeProfile:
            def __init__(self, supported: bool):
                self._supported = supported

            def supports(self, cap: HardwareCapability) -> bool:
                return cap is HardwareCapability.DSV41_PACKED_CACHE and self._supported

        with patch(
            "vllm_ascend.models.deepseek_v41.cache_config.get_current_hardware_profile",
            return_value=FakeProfile(True),
        ):
            self.assertTrue(gate.hardware_supports_dsv41_packed_cache())
        with patch(
            "vllm_ascend.models.deepseek_v41.cache_config.get_current_hardware_profile",
            return_value=FakeProfile(False),
        ):
            self.assertFalse(gate.hardware_supports_dsv41_packed_cache())

    def test_draft_config_resolves_target_model_for_capability_gate(self):
        target = SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            hf_text_config=SimpleNamespace(model_type="deepseek_v41_text", num_attention_heads=64),
        )
        draft = SimpleNamespace(
            architecture="DSparkDraft",
            hf_config=SimpleNamespace(model_type="dspark"),
            hf_text_config=SimpleNamespace(model_type="dspark", num_attention_heads=8),
        )
        config = _make_vllm_config(tp=8, num_heads=64)
        config.model_config = draft
        config.speculative_config = SimpleNamespace(
            draft_model_config=draft,
            target_model_config=target,
        )
        self.assertIs(gate.resolve_target_model_config(config), target)
        self.assertTrue(gate.is_dsv41_model_config(config))
        self.assertEqual(gate.get_local_q_heads(config), 8)

    def test_a5_smla_runtime_gate(self):
        cases: list[tuple[int, bool, type[Exception] | None, str | None]] = [
            (1, True, None, None),
            (8, True, None, None),
            (16, True, None, None),
            (32, True, None, None),
            (64, True, None, None),
            (64, False, None, None),
            (16, False, RuntimeError, "packed-cache A5 backend"),
            (8, False, RuntimeError, "packed-cache A5 backend"),
            (0, True, ValueError, r"supports local Q heads in 1\.\.64"),
            (65, True, ValueError, r"supports local Q heads in 1\.\.64"),
        ]
        for local_heads, packed, exc_type, match in cases:
            with self.subTest(local_heads=local_heads, packed=packed):
                if exc_type is None:
                    gate.validate_a5_smla_runtime_gate(
                        local_q_heads=local_heads,
                        uses_a5_packed_cache=packed,
                    )
                else:
                    assert match is not None
                    with self.assertRaisesRegex(exc_type, match):
                        gate.validate_a5_smla_runtime_gate(
                            local_q_heads=local_heads,
                            uses_a5_packed_cache=packed,
                        )

    def test_metadata_builder_admits_tp1_tp4_and_tp8_plans(self):
        for tp_size, expected_heads in [(1, 64), (4, 16), (8, 8)]:
            with self.subTest(tp_size=tp_size):
                builder = dsa_v41.AscendDSAV41AttentionMetadataBuilder.__new__(
                    dsa_v41.AscendDSAV41AttentionMetadataBuilder
                )
                builder.vllm_config = SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(model_type="deepseek_v41"),
                        hf_text_config=SimpleNamespace(
                            model_type="deepseek_v41_text",
                            num_attention_heads=64,
                            head_dim=512,
                            index_topk=512,
                        ),
                    ),
                    parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
                )
                builder._device_metadata_in_graph = False
                builder._uses_a5_packed_cache = True
                builder._a5_smla_metadata = object()
                builder._a5_smla_length_rows = object()
                builder._a5_num_heads = expected_heads
                builder._window_size = 128
                req = SimpleNamespace(cache_kind="swa", compress_ratio=0, num_actual_tokens=1)
                # Stops right after the head gate at the next uninitialized cache attribute.
                with self.assertRaisesRegex(AttributeError, "common_v41_smla_metadata"):
                    builder._build_smla_metadata(SimpleNamespace(), req, max_ori_seq_len=1)


class TestDSV41EngramOverlapTpGuard(unittest.TestCase):
    def test_tp_gt_1_auto_disables_engram_overlap_for_dsv41(self):
        config = _make_vllm_config(tp=8, dp=1, engram_layer_ids=[1, 14])
        with (
            patch(
                "vllm_ascend.ascend_config.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
            patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True),
            patch("vllm_ascend.ascend_config.logger.warning") as mock_warn,
        ):
            try:
                ascend_cfg = init_ascend_config(config)
                self.assertFalse(ascend_cfg.multistream_engram_overlap)
                mock_warn.assert_called_once()
                self.assertIn("multistream_engram_overlap", mock_warn.call_args.args[0])
            finally:
                clear_ascend_config()

    def test_tp1_keeps_a5_default_engram_overlap(self):
        config = _make_vllm_config(tp=1, dp=8, engram_layer_ids=[1, 14])
        with patch(
            "vllm_ascend.ascend_config.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ):
            try:
                ascend_cfg = init_ascend_config(config)
                self.assertTrue(ascend_cfg.multistream_engram_overlap)
            finally:
                clear_ascend_config()

    def test_explicit_engram_overlap_override_is_respected(self):
        config = _make_vllm_config(
            tp=8,
            dp=1,
            engram_layer_ids=[1, 14],
            additional_config={"multistream_engram_overlap": True},
        )
        with (
            patch(
                "vllm_ascend.ascend_config.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType.A5),
            ),
            patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True),
        ):
            try:
                ascend_cfg = init_ascend_config(config)
                self.assertTrue(ascend_cfg.multistream_engram_overlap)
            finally:
                clear_ascend_config()

    def test_non_engram_or_other_model_keeps_a5_default_engram_overlap(self):
        for model_type, engram_layers in [
            ("deepseek_v41_text", None),
            ("qwen3_moe", [1, 14]),
        ]:
            with self.subTest(model_type=model_type, engram_layers=engram_layers):
                config = _make_vllm_config(
                    model_type=model_type,
                    tp=8,
                    dp=1,
                    engram_layer_ids=engram_layers,
                )
                with (
                    patch(
                        "vllm_ascend.ascend_config.get_current_hardware_profile",
                        return_value=get_hardware_profile(AscendDeviceType.A5),
                    ),
                    patch.object(gate, "hardware_supports_dsv41_packed_cache", return_value=True),
                ):
                    try:
                        ascend_cfg = init_ascend_config(config)
                        self.assertTrue(ascend_cfg.multistream_engram_overlap)
                    finally:
                        clear_ascend_config()
