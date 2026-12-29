# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepSeek V4.1 Flash accuracy across a shared KV boundary with PCP2, PP2 and DSpark."""

from typing import Any

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
PREFILL_CHUNK = 256


class PipelineWorker:
    model_runner: Any  # Provided by the vLLM worker hosting this extension.

    def decoder_layer_range(self) -> tuple[int, int]:
        decoder = self.model_runner.get_model().language_model.model
        return decoder.start_layer, decoder.end_layer


def _accuracy_cases() -> list[tuple[str, str]]:
    # Query the end, beginning and middle of a multi-chunk prompt in that order.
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


def _counter(metrics, name: str) -> int:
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
@wait_until_npu_memory_free(target_free_percentage=0.95)
def test_deepseek_v41_pp_dspark_accuracy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Layer 19 consumes layer 14's long KV and top-k results across the PP boundary.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "19,21")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "AI_CPU")
    monkeypatch.setenv("HCCL_BUFFSIZE", "1600")
    monkeypatch.setenv("HCCL_ALGO", "AllGather:Sole{level0=Mesh};ReduceScatter:Sole{level0=Mesh}")
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    cases = _accuracy_cases()
    with VllmRunner(
        MODEL,
        tensor_parallel_size=1,
        pipeline_parallel_size=2,
        prefill_context_parallel_size=2,
        enable_expert_parallel=True,
        enable_ep_weight_filter=True,
        enable_prefix_caching=False,
        distributed_executor_backend="mp",
        max_model_len=4096,
        max_num_batched_tokens=PREFILL_CHUNK,
        max_num_seqs=1,
        gpu_memory_utilization=0.95,
        block_size=128,
        tokenizer_mode="deepseek_v41",
        quantization="deepseek_v4_fp8",
        engram_config={"cpu_offload": True, "dp_shared_memory": True},
        limit_mm_per_prompt={"image": 0},
        swa_bounded_replay=False,
        # The synthetic V2 decode warmup stalls with PCP2/PP2 and DSpark on A5.
        # Keep graph capture and exercise speculative decoding on real requests.
        kernel_config={"enable_jit_warmup": False},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        speculative_config={"method": "dspark", "num_speculative_tokens": 5},
        additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
        disable_log_stats=False,
        worker_extension_cls=f"{__name__}.PipelineWorker",
    ) as runner:
        llm = runner.model
        ranges = llm.collective_rpc("decoder_layer_range")
        assert sorted(map(tuple, ranges)) == [(0, 19), (0, 19), (19, 40), (19, 40)]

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
            assert _counter(after, name) > _counter(before, name), f"{name} did not increase during generation"
