# SPDX-License-Identifier: Apache-2.0
"""Transaction completeness on a real, small CPU fused Step5 projection.

No NPU forward pass or full model is needed.
"""

import pytest
import torch
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.step5.nvidia.model import Step5FusedQKVIndexerLinear

from vllm_ascend.models.step5.model import AscendStep5ForCausalLM


@pytest.fixture
def target(tmp_path):
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=(tmp_path / "gloo").as_uri(),
        backend="gloo",
    )
    initialize_model_parallel(tensor_model_parallel_size=1, backend="gloo")
    try:
        with set_current_vllm_config(VllmConfig()), torch.device("cpu"):
            layer = Step5FusedQKVIndexerLinear(
                8,
                2,
                2,
                1,
                indexer_q_output_size=4,
                indexer_kv_output_size=2,
                gate_output_size=2,
                proxy_dim=2,
                index_tp_size=1,
                params_dtype=torch.float32,
            )

            class Target(nn.Module):
                begin_checkpoint_weight_update = AscendStep5ForCausalLM.begin_checkpoint_weight_update
                validate_checkpoint_weight_update = AscendStep5ForCausalLM.validate_checkpoint_weight_update

                def __init__(self):
                    super().__init__()
                    self.model = nn.Module()
                    self.model.projection = layer

            yield Target()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def load_shards(target, *, omitted=(), value=1.0):
    layer = target.model.projection
    rows = {"q": 4, "k": 2, "v": 2, "index_q": 4, "index_k": 2, "index_z": 2, "index_g": 2}
    for shard, size in rows.items():
        if shard not in omitted:
            layer.weight_loader_v2(layer.weight, torch.full((size, 8), value), shard)


@pytest.mark.parametrize("omitted", ["q", "k", "v", "index_q", "index_k", "index_z", "index_g"])
def test_direct_finish_rejects_an_incomplete_fused_projection(target, omitted):
    target.begin_checkpoint_weight_update()
    load_shards(target, omitted=(omitted,))
    with pytest.raises(ValueError, match="missing shards"):
        target.validate_checkpoint_weight_update()


def test_direct_finish_accepts_separate_chunks_and_preserves_storage(target):
    weight = target.model.projection.weight
    address = weight.data_ptr()
    for value in (1.0, 2.0, 1.0):
        target.begin_checkpoint_weight_update()
        load_shards(target, value=value)
        target.validate_checkpoint_weight_update()
        assert weight.data_ptr() == address
        torch.testing.assert_close(weight, torch.full_like(weight, value), rtol=0, atol=0)


def test_aborted_round_cannot_supply_shards_to_the_next_round(target):
    target.begin_checkpoint_weight_update()
    load_shards(target, omitted=("q",))
    # Simulate transfer interruption before FINISH, then start a repair round.
    target.begin_checkpoint_weight_update()
    load_shards(target, omitted=("index_z",))
    with pytest.raises(ValueError, match="index_z"):
        target.validate_checkpoint_weight_update()
    target.begin_checkpoint_weight_update()
    load_shards(target, value=3.0)
    target.validate_checkpoint_weight_update()
    torch.testing.assert_close(target.model.projection.weight, torch.full_like(target.model.projection.weight, 3.0))
