# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify expert layout, communication and deterministic generation under TP2 with and without EP."""

from typing import Any, cast

import pytest

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.one_card.test_muse_spark import (
    NUM_LAYERS,
    TEXT_CONFIG,
    _assert_replay_matches,
    _generate,
    _write_model,
)
from vllm_ascend.models import _upstream_has_module

pytestmark = pytest.mark.skipif(
    not _upstream_has_module("vllm.models.muse_spark.amd.model"),
    reason="vLLM without Muse Spark",
)

TENSOR_PARALLEL_SIZE = 2
# MC2 dispatch requires an expert hidden size of at least 1024.
EP_TEXT_CONFIG = TEXT_CONFIG | {
    "moe_hidden_size": 1024,
    "moe_intermediate_size": 1024,
    "mlp_layer_types": ["sparse"] * NUM_LAYERS,
}
# TEXT_CONFIG is the on-disk config dict, so its values are untyped.
NUM_EXPERTS = cast(int, TEXT_CONFIG["num_local_experts"])
EXPERTS_PER_RANK = NUM_EXPERTS // TENSOR_PARALLEL_SIZE
# The comm selector is a function of the token count, so ask it about a batch
# the size of the decodes this test actually runs.
DECODE_TOKENS = 2


class MuseSparkExpertParallelWorker:
    """Read-only checks of how the MoE is laid out on this rank."""

    model_runner: Any  # Supplied by the worker extension host at runtime.
    vllm_config: Any

    def check_muse_spark_expert_parallel(self) -> str:
        from vllm_ascend.ascend_forward_context import select_moe_comm_method
        from vllm_ascend.models.muse_spark import AscendMuseSparkMoE

        assert self.model_runner.model.model.token_shard_min_tokens == 0
        moes = [module for module in self.model_runner.model.modules() if isinstance(module, AscendMuseSparkMoE)]
        assert moes, "no Muse Spark MoE layer on this rank"
        for moe in moes:
            assert moe.use_ep
            assert moe.ep_size == TENSOR_PARALLEL_SIZE
            assert moe.n_physical_experts == NUM_EXPERTS
            assert moe.n_local_physical_experts == EXPERTS_PER_RANK
            assert moe.physical_expert_end - moe.physical_expert_start == EXPERTS_PER_RANK
            # The norm has to be reachable; the MLP stage raises without it.
            assert moe.experts.routed_experts.quant_method.post_expert_norm_fn is not None

        comm = select_moe_comm_method(num_tokens=DECODE_TOKENS, vllm_config=self.vllm_config)
        return comm.name


@wait_until_npu_memory_free()
def test_muse_spark_expert_parallel_shards_and_replays(tmp_path):
    model = tmp_path / "model"
    _write_model(model, EP_TEXT_CONFIG)
    with VllmRunner(
        str(model),
        load_format="dummy",
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MuseSparkExpertParallelWorker",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        enable_expert_parallel=True,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
        seed=0,
    ) as runner:
        comm_methods = runner.model.collective_rpc("check_muse_spark_expert_parallel")
        # Two 512-token prompts reach upstream's default token-sharding threshold.
        baseline = _generate(runner, prompt_length=512)
        replay = _generate(runner, prompt_length=512)

    assert len(comm_methods) == TENSOR_PARALLEL_SIZE
    assert len(set(comm_methods)) == 1, f"ranks disagree on the MoE comm method: {comm_methods}"
    # FUSED_MC2 would bypass the per-route norm.
    assert comm_methods[0] in {"MC2", "ALLGATHER"}, f"unexpected MoE comm method {comm_methods[0]}"
    print(f"MoE comm method under EP=2: {comm_methods[0]}")

    _assert_replay_matches(baseline, replay)


class MuseSparkTensorParallelWorker:
    """Read-only checks of the MoE layout under plain tensor parallelism."""

    model_runner: Any  # Supplied by the worker extension host at runtime.
    vllm_config: Any

    def check_muse_spark_tensor_parallel(self) -> str:
        from vllm_ascend.ascend_forward_context import select_moe_comm_method
        from vllm_ascend.models.muse_spark import AscendMuseSparkMoE, AscendMuseSparkMoERunner

        moes = [module for module in self.model_runner.model.modules() if isinstance(module, AscendMuseSparkMoE)]
        assert moes, "no Muse Spark MoE layer on this rank"
        for moe in moes:
            assert not moe.use_ep
            assert moe.n_local_physical_experts == NUM_EXPERTS
            # Every rank holds a slice of each expert's intermediate size, so
            # its rows are partial sums that must be summed before the norm.
            assert moe.experts.moe_config.moe_parallel_config.tp_size == TENSOR_PARALLEL_SIZE
            assert moe.experts.routed_experts.quant_method.pre_norm_all_reduce
            assert type(moe.experts) is AscendMuseSparkMoERunner

        comm = select_moe_comm_method(num_tokens=DECODE_TOKENS, vllm_config=self.vllm_config)
        return comm.name


@wait_until_npu_memory_free()
def test_muse_spark_tensor_parallel_sums_rows_before_the_norm_and_replays(tmp_path):
    model = tmp_path / "model"
    _write_model(model)
    with VllmRunner(
        str(model),
        load_format="dummy",
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MuseSparkTensorParallelWorker",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=2,
        max_num_batched_tokens=1024,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
        seed=0,
    ) as runner:
        comm_methods = runner.model.collective_rpc("check_muse_spark_tensor_parallel")
        baseline = _generate(runner)
        replay = _generate(runner)

    # Without expert parallelism the selector always takes ALLGATHER, the
    # path whose rows line up across TP ranks.
    assert comm_methods == ["ALLGATHER"] * TENSOR_PARALLEL_SIZE, f"unexpected MoE comm methods {comm_methods}"

    _assert_replay_matches(baseline, replay)
