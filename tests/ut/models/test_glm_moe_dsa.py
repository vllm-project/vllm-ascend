# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from vllm.config import ParallelConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP, AscendGlmMoeDsaForCausalLM
from vllm_ascend.utils import adapt_patch, vllm_version_is


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="Per-group TP sizes require vLLM main")
@pytest.mark.parametrize("q_tp", [None, 1, 2])
def test_sfa_dcp_preserves_only_explicit_q_proj_sizes(q_tp):
    from vllm.config import ParallelGroup

    parallel = ParallelConfig(tensor_parallel_size=2, decode_context_parallel_size=2)
    if q_tp is not None:
        parallel.tensor_parallel_group_sizes[ParallelGroup.Q_PROJ] = q_tp
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        lora_config=None,
    )
    MODELS_CONFIG_MAP["GlmMoeDsaForCausalLM"].verify_and_update_config(config)
    assert parallel.dcp_comm_backend == "a2a"
    assert parallel.tensor_parallel_group_sizes.get(ParallelGroup.Q_PROJ) == q_tp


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


@pytest.mark.parametrize("num_redundant_experts", [0, 1], ids=["local-primary", "local-replica"])
def test_mtp_loads_local_expert_weight(num_redundant_experts):
    adapt_patch()
    draft = AscendDeepSeekMTP.__new__(AscendDeepSeekMTP)
    nn.Module.__init__(draft)
    draft.config = SimpleNamespace(
        model_type="glm_moe_dsa", n_routed_experts=1, num_hidden_layers=3, num_nextn_predict_layers=1
    )
    draft.num_redundant_experts = num_redundant_experts
    draft.fused_shared_expert_layers = set()
    draft.quant_config = None
    draft.model = nn.Module()
    draft.model.mtp_start_layer_idx = 3
    layer = nn.Module()
    draft.model.layers = nn.ModuleDict({"3": layer})
    layer.mtp_block = nn.Module()
    layer.mtp_block.mlp = nn.Module()
    layer.mtp_block.mlp.experts = nn.Module()
    routed = layer.mtp_block.mlp.experts.routed_experts = nn.Module()
    routed.w2_weight = nn.Parameter(torch.full((2,), -1.0), requires_grad=False)

    # With a replica, the primary is remote and this rank owns physical slot 1.
    local_slot = 1 if num_redundant_experts else 0
    attempted_slots = []

    def write_local(param, value, name, *, shard_id, expert_id, return_success):
        assert return_success and shard_id == "w2"
        attempted_slots.append(expert_id)
        if expert_id != local_slot:
            return False
        param.copy_(value)
        return True

    routed.w2_weight.weight_loader = write_local
    weight = torch.tensor([5.0, 7.0])
    loaded = draft.load_weights([("model.layers.3.mlp.experts.0.down_proj.weight", weight)])
    assert attempted_slots == list(range(local_slot + 1))
    assert loaded == {"model.layers.3.mtp_block.mlp.experts.routed_experts.w2_weight"}
    torch.testing.assert_close(routed.w2_weight, weight)
