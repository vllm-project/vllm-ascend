# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production per-layer ExternalEvent pool on NPU.

Queue multiple waits before any producer record, and reuse the same layer
signals across steps. Also cover record submission before the consumer wait.
"""

import multiprocessing
import threading

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.load_completion import LayerLoadSignalPool

NUM_STEPS = 32
THREAD_TIMEOUT_SECONDS = 30
PROCESS_TIMEOUT_SECONDS = 120


def _run_layer_event_pipeline(result_queue: multiprocessing.Queue, num_layers: int, producer_first: bool) -> None:
    torch.npu.set_device(0)
    compute_stream = torch.npu.current_stream()
    signals = LayerLoadSignalPool(num_layers)
    kv = torch.zeros(num_layers, device="npu", dtype=torch.int32)
    observed = torch.empty_like(kv)
    torch.npu.synchronize()

    results = []
    for step in range(NUM_STEPS):
        completions = [signals.create_completion(layer, AttentionLoadGate()) for layer in range(num_layers)]
        first_recorded = threading.Event()

        def load(completions=completions, step=step, first_recorded=first_recorded):
            torch.npu.set_device(0)
            for layer, completion in enumerate(completions):
                with torch.npu.stream(completion.producer_stream):
                    kv[layer].fill_(step * num_layers + layer + 1)
                completion.record()
                if layer == 0:
                    first_recorded.set()
                assert completion.load_gate.wait(timeout=THREAD_TIMEOUT_SECONDS)

        producer = threading.Thread(target=load)
        if producer_first:
            producer.start()
            assert first_recorded.wait(timeout=THREAD_TIMEOUT_SECONDS)
        # Neither layer hook may block the host waiting for a GET or record.
        # This must also work when every consumer runs before the producer.
        for layer, completion in enumerate(completions):
            completion.wait()
            observed[layer].copy_(kv[layer])
        if not producer_first:
            producer.start()
        compute_stream.synchronize()
        producer.join(timeout=THREAD_TIMEOUT_SECONDS)
        assert not producer.is_alive()
        results.append(observed.cpu().tolist())
    result_queue.put(results)


@pytest.mark.parametrize("num_layers", [2, 4])
@pytest.mark.parametrize("producer_first", [False, True])
def test_independent_external_events_for_pending_layer_loads(num_layers: int, producer_first: bool) -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")

    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_layer_event_pipeline, args=(result_queue, num_layers, producer_first))
    process.start()
    process.join(timeout=PROCESS_TIMEOUT_SECONDS)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("pending layer completion waits did not complete")

    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == [
        [step * num_layers + layer + 1 for layer in range(num_layers)] for step in range(NUM_STEPS)
    ]
