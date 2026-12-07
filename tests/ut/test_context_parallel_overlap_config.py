# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real typed parsing for the opt-in context-parallel overlap configuration."""

from dataclasses import fields

import pytest
from pydantic import TypeAdapter

from vllm_ascend.ascend_config import AscendConfig, ContextParallelOverlapConfig


def test_pooling_overlap_defaults_to_disabled():
    assert ContextParallelOverlapConfig().compressor_pooling is False


@pytest.mark.parametrize(
    "value,expected", [(True, True), (False, False), ("true", True), ("false", False), (1, True), (0, False)]
)
def test_pooling_overlap_uses_standard_boolean_parsing(value, expected):
    result = TypeAdapter(ContextParallelOverlapConfig).validate_python({"compressor_pooling": value})
    assert result.compressor_pooling is expected


@pytest.mark.parametrize("value", [None, "not-a-bool", {}, [], 2])
def test_pooling_overlap_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        TypeAdapter(ContextParallelOverlapConfig).validate_python({"compressor_pooling": value})


def test_pooling_overlap_rejects_unknown_fields():
    with pytest.raises(ValueError):
        TypeAdapter(ContextParallelOverlapConfig).validate_python({"compressor_pooling": True, "typo": True})


def test_ascend_config_has_independent_typed_default_factory():
    field = next(field for field in fields(AscendConfig) if field.name == "context_parallel_overlap_config")
    first, second = field.default_factory(), field.default_factory()
    assert isinstance(first, ContextParallelOverlapConfig)
    assert first is not second
    assert first.compressor_pooling is False
    assert second.compressor_pooling is False


def test_pooling_overlap_configuration_is_immutable():
    config = ContextParallelOverlapConfig()
    with pytest.raises(AttributeError):
        config.compressor_pooling = True
