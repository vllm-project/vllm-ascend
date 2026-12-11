# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.nn as nn
from vllm.compilation.decorators import _should_ignore_torch_compile
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM

from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM, _compile_non_glm_mtp


@pytest.mark.parametrize("model_type,expected", [("glm_moe_dsa", False), ("deepseek_v3", True)])
def test_mtp_compilation_is_disabled_only_for_glm(model_type, expected):
    target = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
    config = SimpleNamespace(model_config=target, speculative_config=SimpleNamespace(target_model_config=target))
    assert _compile_non_glm_mtp(config) is expected


def test_glm_backbone_ignores_inherited_torch_compilation():
    assert _should_ignore_torch_compile(AscendGlmMoeDsaForCausalLM.model_cls)
    assert not _should_ignore_torch_compile(GlmMoeDsaForCausalLM.model_cls)


@pytest.mark.parametrize("pp_size,local_layers", [(1, 75), (2, 39), (2, 36), (2, 0), (3, 24)])
def test_eplb_layer_count_matches_local_weights_only_for_v2_pp(pp_size, local_layers):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    original_count = 75 if local_layers else 0

    def init(self, *, vllm_config, prefix):
        nn.Module.__init__(self)
        assert vllm_config is config
        assert prefix == "target"
        self.num_moe_layers = original_count
        self.moe_layers = [object() for _ in range(local_layers)]

    with patch.object(GlmMoeDsaForCausalLM, "__init__", init):
        model = AscendGlmMoeDsaForCausalLM(vllm_config=config, prefix="target")

    expected = local_layers if pp_size > 1 else original_count
    assert model.num_moe_layers == expected
    assert len(model.moe_layers) == local_layers
