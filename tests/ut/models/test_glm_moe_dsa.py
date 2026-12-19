# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch.nn as nn
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP, AscendGlmMoeDsaForCausalLM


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


@pytest.mark.parametrize("step,expected_layer", [(0, "75"), (1, "76"), (2, "75")])
def test_mtp_local_argmax_uses_step_head_and_normalized_input(step, expected_layer):
    layers = {key: SimpleNamespace(shared_head=Mock()) for key in ("75", "76")}
    processor = Mock()
    model = SimpleNamespace(mtp_start_layer_idx=75, num_mtp_layers=2, layers=layers, logits_processor=processor)
    hidden_states = object()

    tokens = AscendDeepSeekMTP.get_top_tokens(SimpleNamespace(model=model), hidden_states, step)

    head = layers[expected_layer].shared_head
    head.assert_called_once_with(hidden_states)
    processor.get_top_tokens.assert_called_once_with(head.head, head.return_value)
    assert tokens is processor.get_top_tokens.return_value
