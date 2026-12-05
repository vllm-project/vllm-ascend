# SPDX-License-Identifier: Apache-2.0

import pytest
from vllm.config import ParallelConfig, replace

from vllm_ascend.patch.worker import patch_dspark


def _upstream_helper(parallel_config, tensor_parallel_size):
    """Mirror the upstream helper while it still drops the DP index."""
    return replace(
        parallel_config,
        pipeline_parallel_size=1,
        tensor_parallel_size=tensor_parallel_size,
        enable_eplb=False,
        eplb_config=replace(parallel_config.eplb_config, num_redundant_experts=0),
        enable_elastic_ep=False,
    )


def _replica_config(index):
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=1,
        data_parallel_rank=0,
    )
    # ``reconfigure_for_independent_dp_rank()`` keeps the true replica index
    # while the torch process-group rank is reset to 0.
    parallel_config.data_parallel_index = index
    return parallel_config


def test_registered_on_dspark_utils():
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils

    if patch_dspark._original_get_dspark_parallel_config is None:
        pytest.skip("installed vLLM has no _get_dspark_parallel_config")
    assert dspark_utils._get_dspark_parallel_config is patch_dspark._restore_dp_index_dspark_parallel_config


@pytest.mark.parametrize("index", [0, 1])
def test_wrapper_restores_index_after_real_replace(monkeypatch, index):
    monkeypatch.setattr(
        patch_dspark,
        "_original_get_dspark_parallel_config",
        _upstream_helper,
    )
    parallel_config = _replica_config(index)

    draft = patch_dspark._restore_dp_index_dspark_parallel_config(parallel_config, 2)

    assert draft.tensor_parallel_size == 2
    assert draft.data_parallel_rank == 0
    assert draft.data_parallel_index == index
    # The wrapper restores the returned draft config, not the input.
    assert parallel_config.data_parallel_index == index


def test_wrapper_is_noop_when_upstream_preserves_index(monkeypatch):
    def fixed_helper(parallel_config, tensor_parallel_size):
        draft = _upstream_helper(parallel_config, tensor_parallel_size)
        # Simulate #66667 / #62062: the original already preserves the field.
        draft.data_parallel_index = parallel_config.data_parallel_index
        return draft

    monkeypatch.setattr(
        patch_dspark,
        "_original_get_dspark_parallel_config",
        fixed_helper,
    )

    draft = patch_dspark._restore_dp_index_dspark_parallel_config(_replica_config(index=1), 2)

    assert draft.data_parallel_index == 1


def test_wrapper_forwards_keyword_arguments(monkeypatch):
    seen = {}

    def helper(parallel_config, **kwargs):
        seen.update(kwargs)
        return _upstream_helper(parallel_config, kwargs["tensor_parallel_size"])

    monkeypatch.setattr(
        patch_dspark,
        "_original_get_dspark_parallel_config",
        helper,
    )

    draft = patch_dspark._restore_dp_index_dspark_parallel_config(
        _replica_config(index=1),
        tensor_parallel_size=2,
    )

    assert seen == {"tensor_parallel_size": 2}
    assert draft.data_parallel_index == 1


def test_kimi_physical_topology_still_restores_index(monkeypatch):
    if not hasattr(patch_dspark, "replace_dspark_config"):
        pytest.skip("Kimi topology patch is not present in this branch")
    physical = ParallelConfig(
        tensor_parallel_size=2,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=2,
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=1,
        data_parallel_rank=0,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=2,
    )
    parallel_config.data_parallel_index = 1

    def kimi_helper(pc, tensor_parallel_size):
        return patch_dspark.replace_dspark_config(
            pc,
            pipeline_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
            enable_eplb=False,
            eplb_config=replace(pc.eplb_config, num_redundant_experts=0),
            enable_elastic_ep=False,
        )

    monkeypatch.setattr(
        patch_dspark,
        "_original_get_dspark_parallel_config",
        kimi_helper,
    )
    token = patch_dspark._DSPARK_PHYSICAL_PARALLEL_CONFIG.set(physical)
    try:
        draft = patch_dspark._restore_dp_index_dspark_parallel_config(parallel_config, 2)
    finally:
        patch_dspark._DSPARK_PHYSICAL_PARALLEL_CONFIG.reset(token)

    assert draft.prefill_context_parallel_size == 1
    assert draft.data_parallel_index == 1


def test_dp_index_guard_for_future_vllm():
    """Fail a future baseline bump that renames the helper without fixing it."""
    parallel_config = _replica_config(index=1)
    replaced = replace(
        parallel_config,
        pipeline_parallel_size=1,
        tensor_parallel_size=2,
    )
    protected = replaced.data_parallel_index == 1 or patch_dspark._original_get_dspark_parallel_config is not None
    assert protected, (
        "upstream renamed _get_dspark_parallel_config while replace() still "
        "drops data_parallel_index; update the DSpark patch seam"
    )
