# SPDX-License-Identifier: Apache-2.0
"""Count completed expert dispatch, recurrent prefill and index selection calls on each worker."""

import pytest

from tests.e2e.batch_invariant.schedule import assert_schedule_invariance
from tests.e2e.batch_invariant.test_qwen4 import CONFIG, assert_deferred_layers, assert_gdn_and_moe_bindings


class BatchInvariantEagerProbe:
    def start_bi_eager_probe(self):
        from contextlib import ExitStack
        from unittest.mock import patch

        from vllm.distributed import get_ep_group

        from vllm_ascend.attention.batch_invariant import gdn
        from vllm_ascend.ops.batch_invariant import lightning_indexer
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAll2AllV

        assert get_ep_group().world_size > 1
        assert_deferred_layers(self)
        assert_gdn_and_moe_bindings(self.vllm_config, "ALLTOALL")
        self._bi_counts = {"alltoall": 0, "prefill": 0, "indexer_prefill": 0}
        self._bi_stack = ExitStack()

        def count(owner, name, key):
            original = getattr(owner, name)

            def observed(*args, **kwargs):
                result = original(*args, **kwargs)
                self._bi_counts[key] += 1
                return result

            self._bi_stack.enter_context(patch.object(owner, name, observed))

        try:
            count(TokenDispatcherWithAll2AllV, "token_dispatch", "alltoall")
            count(gdn, "_prefill_suffix", "prefill")
            count(lightning_indexer, "select_prefill", "indexer_prefill")
        except BaseException:
            self._bi_stack.close()
            raise

    def finish_bi_eager_probe(self):
        self._bi_stack.close()
        return self._bi_counts


@pytest.mark.e2e_model("Qwen/Qwen4-35B-A3B")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs,chunked_prefill",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager",
)
@pytest.mark.model(
    **{
        **CONFIG,
        "extra_kwargs": {
            **CONFIG["extra_kwargs"],
            "enable_expert_parallel": True,
            "worker_extension_cls": f"{__name__}.BatchInvariantEagerProbe",
        },
    }
)
def test_qwen4_ep_eager(vllm_runner):
    llm = vllm_runner.model
    llm.collective_rpc("start_bi_eager_probe")
    try:
        assert_schedule_invariance(vllm_runner, "mixed_prefill")
        assert_schedule_invariance(vllm_runner, "prefill_decode")
    finally:
        counts = llm.collective_rpc("finish_bi_eager_probe")
    print("Completed operations per worker", counts)
    assert len(counts) == 4
    for row in counts:
        assert row["alltoall"] > 0 and row["prefill"] > 0 and row["indexer_prefill"] > 0, counts
