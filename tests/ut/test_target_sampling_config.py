# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import TypeAdapter, ValidationError

from vllm_ascend.ascend_config import RejectionSamplerConfig


def test_fused_target_sampling_is_disabled_by_default():
    assert RejectionSamplerConfig().enable_fused_target_sampling is False


@pytest.mark.parametrize("enabled", [False, True, "false", "true"])
def test_fused_target_sampling_uses_typed_configuration(enabled):
    config = TypeAdapter(RejectionSamplerConfig).validate_python({"enable_fused_target_sampling": enabled})
    assert config.enable_fused_target_sampling is (enabled is True or enabled == "true")


@pytest.mark.parametrize("invalid", ["sometimes", [], {}])
def test_fused_target_sampling_rejects_invalid_values(invalid):
    with pytest.raises(ValidationError, match="enable_fused_target_sampling"):
        RejectionSamplerConfig(enable_fused_target_sampling=invalid)
