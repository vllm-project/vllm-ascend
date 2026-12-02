# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Greedy accuracy across the layer-13 PP boundary with DSpark and PCP on A5."""

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter

from tests.e2e.conftest import VllmRunner

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
PREFILL_CHUNK = 256


class PipelineWorker:
    def decoder_layer_range(self):
        decoder = self.model_runner.get_model().language_model.model
        return decoder.start_layer, decoder.end_layer


def _accuracy_cases():
    # Retrieve from three different parts of a multi-chunk prefill, out of order.
    lockers = "\n".join(f"Locker {i:03d}: {10000 + (7919 * i) % 90000}" for i in range(96))
    return [
        ("Ali has $21 and receives half of $100. How many dollars does he have? Reply with just the number.", "71"),
        ("A baker makes 8 trays of 12 rolls and sells 37 rolls. How many are left? Reply with just the number.", "59"),
        (
            f"{lockers}\nGive the codes for lockers 079, 003 and 047, in that order. "
            "Reply only with the three codes separated by commas.",
            "95601,33757,22193",
        ),
    ]


def _counter(metrics, name):
    return sum(metric.value for metric in metrics if isinstance(metric, Counter) and metric.name == name)


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="dspark,dsa_pcp,chunked_prefill",
    parallel="PP,PCP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="MXFP",
    graph_mode="full_decode_only",
)
def test_deepseek_v41_pp_dspark_accuracy(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "13,27")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "CCU_SCHED")
    monkeypatch.setenv("HCCL_BUFFSIZE", "1600")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    cases = _accuracy_cases()
    with VllmRunner(
        MODEL,
        tensor_parallel_size=1,
        pipeline_parallel_size=2,
        prefill_context_parallel_size=2,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        max_model_len=4096,
        max_num_batched_tokens=PREFILL_CHUNK,
        max_num_seqs=1,
        gpu_memory_utilization=0.95,
        block_size=128,
        tokenizer_mode="deepseek_v41",
        quantization="deepseek_v4_fp8",
        engram_config={"cpu_offload": True, "dp_shared_memory": True},
        limit_mm_per_prompt={"image": 1},
        swa_bounded_replay=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        speculative_config={"method": "dspark", "num_speculative_tokens": 5},
        additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
        disable_log_stats=False,
        worker_extension_cls=f"{__name__}.PipelineWorker",
    ) as runner:
        llm = runner.model
        ranges = llm.collective_rpc("decoder_layer_range")
        assert sorted(map(tuple, ranges)) == [(0, 13), (0, 13), (13, 40), (13, 40)]
        before = llm.get_metrics()
        outputs = llm.chat(
            [[{"role": "user", "content": prompt}] for prompt, _ in cases],
            sampling_params=SamplingParams(temperature=0, max_tokens=64),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        after = llm.get_metrics()
        assert len(outputs[-1].prompt_token_ids) > PREFILL_CHUNK
        for (_, expected), request in zip(cases, outputs, strict=True):
            answer = request.outputs[0].text
            assert [part.strip() for part in answer.split(",")] == expected.split(","), answer

        for name in ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_accepted_tokens"):
            delta = _counter(after, name) - _counter(before, name)
            assert delta > 0, f"{name} did not increase during the accuracy requests"
