import json
import statistics
import time
from functools import partial

import huggingface_hub
import torch
from modelscope import snapshot_download  # type: ignore[import-untyped]
from transformers import AutoModelForSequenceClassification

from tests.e2e.conftest import (
    HfRunner,
    VllmRunner,
    cleanup_dist_env_and_memory,
    wait_until_npu_memory_free,
)
from vllm_ascend.utils import vllm_version_is


@wait_until_npu_memory_free(target_free_percentage=0.7)
def test_qwen_pooling_classify_correctness(monkeypatch) -> None:
    model_name = snapshot_download(
        "Howeee/Qwen2.5-1.5B-apeach",
        local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
    )

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is what",
    ]

    with HfRunner(model_name, dtype="float32", auto_cls=AutoModelForSequenceClassification) as hf_runner:
        hf_outputs = hf_runner.classify(prompts)
    cleanup_dist_env_and_memory()

    make_runner = partial(VllmRunner, model_name, runner="pooling", max_model_len=None, cudagraph_capture_sizes=[4])
    if vllm_version_is("0.34.0"):
        # The release lane uses the native Qwen2 decoder. Keep its original case.
        with make_runner() as vllm_runner:
            release_outputs = vllm_runner.classify(prompts)
        for hf_output, vllm_output in zip(hf_outputs, release_outputs, strict=True):
            assert torch.allclose(torch.tensor(hf_output), torch.tensor(vllm_output), 1e-2)
        return

    # Give each variant a fresh engine/graph. Repeated prompts must execute
    # the model during every timed batch, including after warmup.
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    worker_module = "tests.e2e.pull_request.one_card.pooling.qwen_norm_worker"
    workers = ["DefaultWorker", "NormOnlyWorker", "FusedWorker"]
    failed_outputs = 0
    device_identity = None
    for round_id, order in enumerate((workers, workers[::-1]), start=1):
        for worker in order:
            with make_runner(worker_cls=f"{worker_module}.{worker}", enable_prefix_caching=False) as vllm_runner:
                (info,) = vllm_runner.model.collective_rpc("diagnostic_info")
                device = tuple(info[key] for key in ("host", "chip", "device", "visible"))
                if device_identity is None:
                    device_identity = device
                assert device == device_identity
                print("QWEN_NORM_SETUP", json.dumps(info), flush=True)
                for _ in range(5):
                    vllm_runner.classify(prompts)
                times_ms = []
                batches = []
                for _ in range(30):
                    start = time.perf_counter()
                    outputs = vllm_runner.classify(prompts)
                    times_ms.append((time.perf_counter() - start) * 1000)
                    batches.append(outputs)
            # Compare outside the timing region. Keep measuring after a numerical
            # failure so one failed arm does not hide the other two.
            failures_by_prompt = [0] * len(prompts)
            examples = {}
            for batch in batches:
                for index, (hf_output, vllm_output) in enumerate(zip(hf_outputs, batch, strict=True)):
                    if not torch.allclose(torch.tensor(hf_output), torch.tensor(vllm_output), 1e-2):
                        failures_by_prompt[index] += 1
                        examples.setdefault(prompts[index], vllm_output)
            failed_outputs += sum(failures_by_prompt)
            summary = {
                **info,
                "round": round_id,
                "median_ms": statistics.median(times_ms),
                "samples_ms": times_ms,
                "hf": hf_outputs,
                "first_batch": batches[0],
                "failures_by_prompt": dict(zip(prompts, failures_by_prompt, strict=True)),
                "first_failing_probs": examples,
            }
            print("QWEN_NORM_RESULT", json.dumps(summary), flush=True)

    assert failed_outputs == 0, f"{failed_outputs} outputs failed the original allclose check; see QWEN_NORM_RESULT"
