# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production single-ExternalEvent layer-load protocol on NPU.

The consumer queues both waits before the producer records either completion.
This is the ordering needed to remove the layerwise host completion wait.
"""

import multiprocessing
import threading

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.load_completion import LayerLoadCompletion


def _run_two_layer_event_pipeline(result_queue: multiprocessing.Queue) -> None:
    torch.npu.set_device(0)
    compute_stream = torch.npu.current_stream()
    load_stream = torch.npu.Stream()
    load_done = torch.npu.ExternalEvent()
    kv = torch.zeros(2, device="npu", dtype=torch.int32)
    observed = torch.empty_like(kv)
    torch.npu.synchronize()

    results = []
    for step in range(3):
        completions = [LayerLoadCompletion(load_done, load_stream, AttentionLoadGate()) for _ in range(2)]
        # Queue the entire forward before starting the load thread. Neither
        # layer hook may block the host waiting for a GET or an event record.
        for layer, completion in enumerate(completions):
            completion.wait()
            observed[layer].copy_(kv[layer])

        def load(completions=completions, step=step):
            torch.npu.set_device(0)
            for layer, completion in enumerate(completions):
                with torch.npu.stream(load_stream):
                    kv[layer].fill_(step * 2 + layer + 1)
                completion.record()
                assert completion.load_gate.wait()

        producer = threading.Thread(target=load)
        producer.start()
        compute_stream.synchronize()
        producer.join()
        results.append(observed.cpu().tolist())
    result_queue.put(results)


def test_one_external_event_for_two_pending_layer_loads() -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")

    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_two_layer_event_pipeline, args=(result_queue,))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("two pending waits on one ExternalEvent did not complete")

    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == [[1, 2], [3, 4], [5, 6]]
