# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.nn as nn
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM

from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM


@pytest.mark.parametrize(
    "cache_dtype,topk,expected", [("int8", 1024, 1024), ("auto", 1024, None), ("int8", None, None)]
)
def test_glm_declares_pcp_split_for_int8_kv(cache_dtype, topk, expected):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )

    def init(self, *, vllm_config, prefix):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(index_topk=topk)

    with patch.object(GlmMoeDsaForCausalLM, "__init__", init):
        model = AscendGlmMoeDsaForCausalLM(vllm_config=config)
    assert model.pcp_capped_attention_split == expected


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
