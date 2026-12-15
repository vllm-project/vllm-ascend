# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise Mistral Large 4 expert, tensor and pipeline parallelism on two NPUs.

Verify each layout and compare logprobs across runs with the same sharding.
Dummy weights differ across layouts.
"""

import pytest
from vllm.config import VllmConfig

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.one_card.test_mistral_large4 import (
    CONFIG,
    SHARING_LAYERS,
    MistralLarge4Worker,
    _check_replay,
    _write_model,
)

WORLD_SIZE = 2
NUM_EXPERTS = CONFIG["n_routed_experts"]


class MistralLarge4ParallelWorker(MistralLarge4Worker):
    """The one-card checks, plus what the parallel layout did to the MoE."""

    vllm_config: VllmConfig  # Supplied by the worker extension host at runtime.

    def check_expert_parallel_shards(self) -> bool:
        assert self.check_mistral_large4_paths()
        model = self.model_runner.model
        use_sp = self.vllm_config.parallel_config.use_sequence_parallel_moe
        for layer in model.model.layers:
            runner = getattr(layer.mlp, "experts", None)
            if runner is not None:
                assert runner.moe_config.is_sequence_parallel == use_sp
                assert runner.moe_config.sp_size == (WORLD_SIZE if use_sp else 1)
                assert layer.self_attn.o_proj.reduce_results is not use_sp
        experts = self._routed_experts()
        # Expert parallelism shards the experts; each rank owns half.
        assert experts.moe_config.ep_size == WORLD_SIZE, experts.moe_config.ep_size
        local = experts.routed_experts.local_num_experts
        assert local == NUM_EXPERTS // WORLD_SIZE, local
        return True

    def check_tensor_parallel_does_not_shard_experts(self) -> bool:
        assert self.check_mistral_large4_paths()
        experts = self._routed_experts()
        # With expert parallelism off every rank holds every expert, and the
        # MoE is sharded along the intermediate size instead.
        assert experts.moe_config.ep_size == 1, experts.moe_config.ep_size
        assert experts.routed_experts.local_num_experts == NUM_EXPERTS
        assert self.model_runner.model.num_local_physical_experts == experts.routed_experts.local_num_experts
        return True

    def check_pipeline_layout(self) -> bool:
        from vllm.distributed import get_pp_group

        expected = (range(0, 3), range(3, 8))[get_pp_group().rank_in_group]
        assert self._local_layer_indices() == expected
        return self.check_mistral_large4_paths()

    def _routed_experts(self):
        model = self.model_runner.model
        for layer in model.model.layers:
            experts = getattr(layer.mlp, "experts", None)
            if experts is not None:
                return experts
        raise AssertionError("no MoE layer found in the reduced model")


def _run(tmp_path, enable_expert_parallel: bool, check: str, enable_flashcomm1: bool = False, pp_size: int = 1):
    model = tmp_path / "model"
    _write_model(model)
    with VllmRunner(
        str(model),
        load_format="dummy",
        config_format="mistral",
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MistralLarge4ParallelWorker",
        dtype="bfloat16",
        tensor_parallel_size=WORLD_SIZE // pp_size,
        pipeline_parallel_size=pp_size,
        enable_expert_parallel=enable_expert_parallel,
        additional_config={"enable_flashcomm1": enable_flashcomm1},
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
        # Bound the eager owner-cache snapshots on the smaller PP stages.
        kv_cache_memory_bytes=512 * 1024**2 if pp_size > 1 else None,
        seed=0,
    ) as runner:
        assert runner.model.collective_rpc(check) == [True] * WORLD_SIZE
        _check_replay(runner, [[], SHARING_LAYERS] if pp_size > 1 else None)


@wait_until_npu_memory_free()
@pytest.mark.parametrize("enable_flashcomm1", [False, True])
def test_mistral_large4_expert_parallel_shards_and_replays(tmp_path, enable_flashcomm1):
    """FlashComm switches activations to SP while EP continues to shard experts."""
    _run(
        tmp_path,
        enable_expert_parallel=True,
        check="check_expert_parallel_shards",
        enable_flashcomm1=enable_flashcomm1,
    )


@wait_until_npu_memory_free()
def test_mistral_large4_tensor_parallel_keeps_every_expert_and_replays(tmp_path):
    """With EP disabled each TP rank keeps every expert."""
    _run(tmp_path, enable_expert_parallel=False, check="check_tensor_parallel_does_not_shard_experts")


@wait_until_npu_memory_free()
def test_mistral_large4_pipeline_preserves_shared_kv(tmp_path, monkeypatch):
    """Keep owner 3 and borrower 7 on the last stage, mirroring the full 35/37 split."""
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "3,5")
    assert SHARING_LAYERS == [7]
    _run(tmp_path, enable_expert_parallel=False, check="check_pipeline_layout", pp_size=2)
