# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RFC #21732: mode resolution for ``--kv-cache-dtype int8``.

The same flag must cover the existing static C8 path (checkpoint carries
recipe-calibrated scales), the QFA INT8-GQA path (checkpoint declares
``QK_INT8_DYNAMIC_V_INT8`` per layer) and the dynamic path (plain checkpoint,
K/V quantized at runtime). Resolution is data-driven and must not depend on any
new switch, environment variable, or checkpoint regeneration.
"""

from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.utils import resolve_kv_cache_int8_mode


def _cfg(cache_dtype="auto", enable_c8_quant=False, enable_qfa_int8_quant=False, has_quant_config=True):
    quant_config = (
        SimpleNamespace(
            enable_c8_quant=enable_c8_quant,
            enable_qfa_int8_quant=enable_qfa_int8_quant,
        )
        if has_quant_config
        else None
    )
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        quant_config=quant_config,
    )


def test_non_int8_resolves_to_none():
    assert resolve_kv_cache_int8_mode(_cfg("auto")) is None
    assert resolve_kv_cache_int8_mode(_cfg("fp8")) is None
    assert resolve_kv_cache_int8_mode(_cfg("mxfp8")) is None
    assert resolve_kv_cache_int8_mode(_cfg("bfloat16")) is None


def test_int8_with_recipe_scales_is_static():
    assert resolve_kv_cache_int8_mode(_cfg("int8", enable_c8_quant=True)) == "static"


def test_int8_with_qfa_quant_type_is_qfa_int8():
    assert resolve_kv_cache_int8_mode(_cfg("int8", enable_qfa_int8_quant=True)) == "qfa_int8"


def test_c8_scales_take_precedence_over_qfa_quant_type():
    # A checkpoint cannot legitimately declare both recipes; if it does, the
    # byte-for-byte static C8 path is the conservative winner.
    assert resolve_kv_cache_int8_mode(_cfg("int8", enable_c8_quant=True, enable_qfa_int8_quant=True)) == "static"


def test_int8_plain_checkpoint_is_dynamic():
    # No quant config at all (vanilla bf16 checkpoint).
    assert resolve_kv_cache_int8_mode(_cfg("int8", has_quant_config=False)) == "dynamic"
    # Quant config present but neither C8 nor QFA INT8 enabled by the recipe.
    assert resolve_kv_cache_int8_mode(_cfg("int8")) == "dynamic"


def test_static_mode_logs_deprecation_notice():
    # RFC #28249 deprecates the legacy INT8 C8 path; resolving to it must tell
    # the user what to migrate to, without changing the runtime behavior.
    with patch("vllm_ascend.utils.logger") as mock_logger:
        assert resolve_kv_cache_int8_mode(_cfg("int8", enable_c8_quant=True)) == "static"
    mock_logger.warning_once.assert_called_once()
    message = mock_logger.warning_once.call_args[0][0]
    assert "28249" in message
    assert "QK_INT8_DYNAMIC_V_INT8" in message


def test_supported_modes_do_not_warn():
    with patch("vllm_ascend.utils.logger") as mock_logger:
        assert resolve_kv_cache_int8_mode(_cfg("int8", enable_qfa_int8_quant=True)) == "qfa_int8"
        assert resolve_kv_cache_int8_mode(_cfg("int8")) == "dynamic"
        assert resolve_kv_cache_int8_mode(_cfg("bfloat16")) is None
    mock_logger.warning_once.assert_not_called()


def test_partially_constructed_config_is_tolerated():
    # Mirrors the SimpleNamespace configs used across the unit tests.
    assert resolve_kv_cache_int8_mode(SimpleNamespace(quant_config=None)) is None
    assert resolve_kv_cache_int8_mode(SimpleNamespace()) is None
