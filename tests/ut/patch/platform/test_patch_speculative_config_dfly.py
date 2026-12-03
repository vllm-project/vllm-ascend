# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
from vllm.config.speculative import SpeculativeConfig

import vllm_ascend.patch.platform.patch_speculative_config  # noqa: F401


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("DFlyGlm53DraftModel", "DFlyGlm53DraftModel"),
        ("Glm5NextForCausalLM", "Glm5NextMTPModel"),
    ],
)
def test_glm5next_draft_architecture_preserves_standalone_dfly(architecture, expected):
    class Config(SimpleNamespace):
        def update(self, values):
            vars(self).update(values)

    config = Config(
        model_type="glm5_next_text",
        architectures=[architecture],
        num_nextn_predict_layers=1,
    )

    patched = SpeculativeConfig.hf_config_override(config)

    assert patched.architectures == [expected]
