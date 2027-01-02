# SPDX-License-Identifier: Apache-2.0
"""Qwen4 batch invariance on the four-card Ascend 950 runner."""

from unittest.mock import patch

import pytest

from tests.e2e.batch_invariant.schedule import assert_bitwise_batch_invariance, assert_schedule_invariance
from tests.e2e.common.rlhf.batch_invariant.common import model_kwargs

MODEL = "Qwen/Qwen4-35B-A3B"
CONFIG = model_kwargs(MODEL)
CONFIG.update(enable_prefix_caching=True, max_num_seqs=32, compilation_config={})
CONFIG["extra_kwargs"].update(
    enforce_eager=True,
    async_scheduling=False,
    enable_chunked_prefill=True,
    max_num_batched_tokens=4096,
    disable_log_stats=False,
    seed=0,
)


@pytest.mark.e2e_model("Qwen/Qwen4-35B-A3B")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs,prefix_caching,chunked_prefill",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager",
)
@pytest.mark.model(**CONFIG)
@pytest.mark.parametrize(
    "scenario", ["batch_size", "prefill_decode", "chunked_prefill", "mixed_prefill", "prefix_cache", "preemption"]
)
def test_qwen4_batch_invariance(vllm_runner, scenario):
    if scenario == "batch_size":
        assert_bitwise_batch_invariance(vllm_runner)
    elif scenario == "prefix_cache":
        for length in (None, 4096, 4130):
            assert_schedule_invariance(vllm_runner, scenario, prompt_length=length)
    else:
        assert_schedule_invariance(vllm_runner, scenario)


SPLIT_CONFIG = {
    **CONFIG,
    "max_num_seqs": 2,
    "enable_prefix_caching": False,
    "extra_kwargs": {
        **CONFIG["extra_kwargs"],
        "max_num_batched_tokens": 512,
        "enable_logging_iteration_details": True,
    },
}


@pytest.mark.e2e_model("Qwen/Qwen4-35B-A3B")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs,chunked_prefill",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager",
)
@pytest.mark.model(**SPLIT_CONFIG)
def test_qwen4_gdn_one_token_tail(vllm_runner):
    """Verify the actual schedule as well as the sampled IDs and logprob bits."""
    engine = vllm_runner.model.llm_engine
    get_output = engine.engine_core.get_output
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    sizes = []

    def record_output():
        output = get_output()
        if output.scheduler_stats is not None:
            for record in output.scheduler_stats.iteration_records:
                if not record.is_dummy:
                    sizes.append(record.num_ctx_tokens + record.num_generation_tokens)
        return output

    with patch.object(engine.engine_core, "get_output", record_output):
        for length in (65, 129, 193):
            sizes.clear()
            assert_schedule_invariance(vllm_runner, "one_token_tail", prompt_length=length)
            # The isolated request decodes alone. The two full iterations
            # then leave exactly one prompt token and one companion decode.
            assert sizes and sizes[0] == length, (length, sizes)
            assert budget in sizes, (length, sizes)
            start = sizes.index(budget)
            assert sizes[start : start + 3] == [budget, budget, 2], (length, sizes)


def assert_gdn_and_moe_bindings(config, expected_route):
    """Check the instantiated GDN layers and the route selected for both token counts."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    from vllm_ascend import ascend_forward_context as context
    from vllm_ascend.attention.batch_invariant.gdn import prefill_core
    from vllm_ascend.attention.gdn import AscendGDNFusedAttentionBackend
    from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method

    layers = config.compilation_config.static_forward_context.values()
    gdns = [layer for layer in layers if isinstance(layer, QwenGatedDeltaNetAttention)]
    assert gdns and all(type(layer)._forward_core is prefill_core for layer in gdns)
    if hasattr(QwenGatedDeltaNetAttention, "get_prefill_chunk_alignment"):
        assert all(layer.get_prefill_chunk_alignment() == 1 for layer in gdns)
    assert all(layer.get_attn_backend() is AscendGDNFusedAttentionBackend for layer in gdns)
    for tokens in (1, 256):
        route = context.select_moe_comm_method(tokens, config)
        assert route is context.MoECommType[expected_route]
        assert get_moe_comm_method(route) is not None


def assert_deferred_layers(worker):
    """Check constructed layers, not just the aliases left after model loading."""
    from vllm_ascend.attention.batch_invariant.ple import BatchInvariantPLELayer, build_ple
    from vllm_ascend.attention.batch_invariant.qsa import BatchInvariantQSAAttention
    from vllm_ascend.models.qwen4_exp import hc_fused, model, qsa
    from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
    from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine

    decoder = model.upstream_model
    assert decoder.Qwen4ExpQSAAttention is BatchInvariantQSAAttention
    assert decoder.Qwen4ExpPLELayer is build_ple
    assert decoder.GatedResidual is model.upstream_hc.GatedResidual is hc_fused.GatedResidual
    assert model.upstream_hc.hc_combine is _fallback_hc_combine
    assert qsa.qsa_gbsa_attention is batch_invariant_gbsa
    layers = list(worker.model_runner.get_model().modules())
    assert not any(isinstance(layer, hc_fused.AscendTextGatedResidual) for layer in layers)
    for cls in (BatchInvariantQSAAttention, BatchInvariantPLELayer, hc_fused.GatedResidual):
        assert any(isinstance(layer, cls) for layer in layers), cls.__name__


class BatchInvariantGraphProbe:
    """Count completed replays on the actual workers, including every EP rank."""

    def start_bi_probe(self):
        from vllm.distributed import get_ep_group

        assert_deferred_layers(self)
        assert_gdn_and_moe_bindings(self.vllm_config, "ALLGATHER")
        self._bi_replays = 0
        self._bi_managers = []
        for name, manager in vars(self.model_runner).items():
            if name.endswith("cudagraph_manager") and manager is not None and hasattr(manager, "run_fullgraph"):
                run = manager.run_fullgraph
                self._bi_managers.append((manager, run))

                def replay(*args, _run=run, **kwargs):
                    result = _run(*args, **kwargs)
                    self._bi_replays += 1
                    return result

                manager.run_fullgraph = replay
        return get_ep_group().world_size

    def finish_bi_probe(self):
        for manager, run in self._bi_managers:
            manager.run_fullgraph = run
        self._bi_managers.clear()
        return self._bi_replays


EP_GRAPH_CONFIG = {
    **CONFIG,
    "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
    "extra_kwargs": {
        **CONFIG["extra_kwargs"],
        "enable_expert_parallel": True,
        "enforce_eager": False,
        "worker_extension_cls": f"{__name__}.BatchInvariantGraphProbe",
    },
}


@pytest.mark.e2e_model("Qwen/Qwen4-35B-A3B")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs,chunked_prefill",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@pytest.mark.model(**EP_GRAPH_CONFIG)
def test_qwen4_ep_decode_replay(vllm_runner):
    llm = vllm_runner.model
    sizes = llm.collective_rpc("start_bi_probe")
    try:
        assert len(sizes) == 4 and all(size > 1 for size in sizes), sizes
        assert_schedule_invariance(vllm_runner, "mixed_prefill")
        assert_schedule_invariance(vllm_runner, "prefill_decode")
    finally:
        replays = llm.collective_rpc("finish_bi_probe")
    print("Completed graph replays per worker", replays)
    assert len(replays) == len(sizes) and all(count > 0 for count in replays), replays
