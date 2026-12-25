# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from typing import Any

import huggingface_hub
import msgspec
import msgspec.msgpack
import numpy as np
import pytest
import torch
import zmq
from huggingface_hub import snapshot_download as hf_snapshot_download
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVEventsConfig, KVTransferConfig
from vllm.distributed.kv_events import BlockStored, KVEventBatch
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, DevicePointers, TransferResult
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import SingleDirectionNPUOffloadingHandler
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("store", [True, False], ids=["npu_to_cpu", "cpu_to_npu"])
def test_partial_cpu_offload_copy(monkeypatch, store):
    assert enable_custom_op()
    page_bytes = 4096
    host = torch.empty((3, page_bytes), dtype=torch.int8, pin_memory=True)
    device = torch.empty_like(host, device="npu")
    source, destination = (device, host) if store else (host, device)
    source.zero_()
    source[0].fill_(1)
    source[2].fill_(1)
    destination.zero_()
    torch.npu.synchronize()
    handler = SingleDirectionNPUOffloadingHandler(
        [device], [host], 1, [[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_bytes)]], npu_to_cpu=store
    )
    # Use non-contiguous blocks [0, 2] so DMA coalescing preserves two copy descriptors.
    pointers = DevicePointers(
        ptrs=np.array([device[0].data_ptr(), device[2].data_ptr()], dtype=np.uint64),
        sizes=np.full(2, page_bytes, dtype=np.uint64),
        group_block_counts=(2,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    blocks = CPULoadStoreSpec([0, 2])
    src, dst = (pointers, blocks) if store else (blocks, pointers)
    swap = torch.ops._C_ascend.swap_blocks_batch

    def partial_copy(src_ptrs, dst_ptrs, sizes, direction):
        assert len(src_ptrs) == 2
        swap(src_ptrs[:1], dst_ptrs[:1], sizes[:1], direction)
        raise RuntimeError("injected failure after first copy")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(torch.ops._C_ascend, "swap_blocks_batch", partial_copy)
            assert handler.transfer_async(1, src, dst)
        torch.npu.synchronize()
        assert handler.get_finished() == [TransferResult(job_id=1, success=False)]
        assert destination[0].cpu().eq(1).all()
        assert destination[1].cpu().eq(0).all()
        assert destination[2].cpu().eq(0).all()

        assert handler.transfer_async(2, src, dst)
        handler.wait({2})
        (result,) = handler.get_finished()
        assert result.job_id == 2 and result.success
        assert torch.equal(host, device.cpu())
    finally:
        handler.shutdown()


class MockSubscriber:
    """Helper class to receive and verify published events"""

    def __init__(
        self,
        endpoint: str,
        topic: str,
    ):
        self.ctx = zmq.Context.instance()  # type: ignore
        self.topic_bytes = topic.encode("utf-8")

        # Set up subscriber socket
        self.sub = self.ctx.socket(zmq.SUB)  # type: ignore
        self.sub.setsockopt(zmq.SUBSCRIBE, self.topic_bytes)  # type: ignore
        self.sub.connect(endpoint)

        self.decoder: msgspec.msgpack.Decoder[KVEventBatch] = msgspec.msgpack.Decoder(type=KVEventBatch)

    def get_new_cpu_stored_events(self) -> list[BlockStored]:
        cpu_stored_events: list[BlockStored] = []

        poller = zmq.Poller()  # type: ignore
        poller.register(self.sub, zmq.POLLIN)  # type: ignore

        timeout = 1000  # 1 second
        while True:
            events = dict(poller.poll(timeout))

            if events.get(self.sub) != zmq.POLLIN:  # type: ignore
                return cpu_stored_events

            topic_bytes, _, payload = self.sub.recv_multipart()

            assert topic_bytes == self.topic_bytes

            event_batch = self.decoder.decode(payload)
            assert isinstance(event_batch, KVEventBatch)
            for event in event_batch.events:
                if isinstance(event, BlockStored) and event.medium == "CPU":
                    cpu_stored_events.append(event)
                    timeout = 100

    def close(self):
        """Clean up resources"""
        self.sub.close()


def _latency_test(
    llm: LLM,
    subscriber: MockSubscriber,
    require_cpu_speedup: bool,
) -> None:
    sampling_params = SamplingParams(max_tokens=1)

    num_times_cpu_better_than_cold = 0
    num_tests = 10
    total_cold_time = 0.0
    total_gpu_hit_time = 0.0
    total_cpu_hit_time = 0.0
    prompt_token_ids = [0] * 10001
    for i in range(num_tests):
        prompt_token_ids[0] = i
        prompts = [TokensPrompt(prompt_token_ids=prompt_token_ids)]

        # run generation - this should trigger saving KV cache
        start_time = time.perf_counter()
        llm.generate(prompts, sampling_params, use_tqdm=False)
        cold_time = time.perf_counter() - start_time
        total_cold_time += cold_time

        # run generation again - should hit the GPU prefix cache
        start_time = time.perf_counter()
        llm.generate(prompts, sampling_params, use_tqdm=False)
        gpu_hit_time = time.perf_counter() - start_time
        total_gpu_hit_time += gpu_hit_time

        # reset prefix cache to avoid GPU hit.
        llm.reset_prefix_cache()

        assert subscriber.get_new_cpu_stored_events()

        # run generation again - this should trigger loading from CPU
        start_time = time.perf_counter()
        llm.generate(prompts, sampling_params, use_tqdm=False)
        cpu_hit_time = time.perf_counter() - start_time
        total_cpu_hit_time += cpu_hit_time

        if cpu_hit_time < cold_time:
            num_times_cpu_better_than_cold += 1

    print("Average times:")
    print(f"    Cold: {total_cold_time * 1000 / num_tests:.2f}ms")
    print(f"    GPU hit: {total_gpu_hit_time * 1000 / num_tests:.2f}ms")
    print(f"    CPU hit: {total_cpu_hit_time * 1000 / num_tests:.2f}ms")

    if require_cpu_speedup:
        assert num_times_cpu_better_than_cold >= 0.8 * num_tests


def _accuracy_test(llm: LLM, subscriber: MockSubscriber) -> None:
    sampling_params = SamplingParams(max_tokens=5, temperature=0)
    vllm_config = llm.llm_engine.vllm_config
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    cpu_block_size = extra_config.get("block_size")
    if cpu_block_size is None:
        cpu_block_size = extra_config["blocks_per_chunk"] * vllm_config.cache_config.block_size

    subscriber.get_new_cpu_stored_events()

    # Build a prompt containing one complete offload chunk plus a tail token.
    # vLLM keeps the final prompt token for computation, so this shape ensures
    # that the second generation restores a complete chunk from CPU.
    tokenizer = llm.get_tokenizer()
    prompt_token_ids = list(tokenizer.encode("Let's count to 10. One, two, three, four,"))
    num_padding_tokens = (1 - len(prompt_token_ids)) % cpu_block_size
    prompt_token_ids = [0] * num_padding_tokens + prompt_token_ids
    prompts = [TokensPrompt(prompt_token_ids=prompt_token_ids)]

    cold_output = llm.generate(prompts, sampling_params, use_tqdm=False)[0]
    assert len(cold_output.prompt_token_ids) % cpu_block_size == 1
    assert subscriber.get_new_cpu_stored_events()

    llm.reset_prefix_cache()
    cpu_output = llm.generate(prompts, sampling_params, use_tqdm=False)[0]

    assert cpu_output.outputs[0].token_ids == cold_output.outputs[0].token_ids


@pytest.mark.parametrize("enable_tiering", [False, True])
def test_cpu_offloading(tmp_path, enable_tiering: bool) -> None:
    """
    Tests the native CPU-only and multi-tier offloading specs.
    """

    # configure OffloadingConnector (spec_name=CPUOffloadingSpec by default)
    extra_config: dict[str, Any] = {
        # Keep CI host-memory and pinned-memory pressure bounded. The original
        # CPU-only test already exercised eviction with a 1 GiB tier, which is
        # also sufficient for validating the filesystem tiering path.
        "cpu_bytes_to_use": 1 << 30,
        # Match the established CPU-offloading workload. With the default
        # 16-token GPU blocks this batches eight blocks into each CPU chunk,
        # reducing scheduler and tier-manager overhead for long prompts.
        "block_size": 128,
        "spec_name": ("TieringOffloadingSpec" if enable_tiering else "CPUOffloadingSpec"),
    }
    if enable_tiering:
        extra_config["secondary_tiers"] = [
            {
                "type": "fs",
                "root_dir": str(tmp_path / "native_kv_offload"),
            }
        ]

    kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )

    # The publisher binds tcp://*:port, so let ZMQ itself allocate the port
    # on all interfaces: a loopback-only probe could hand back a port that
    # is already held on the node's other addresses, and the publisher bind
    # would fail later.
    with zmq.Context() as probe_ctx, probe_ctx.socket(zmq.PUB) as probe:  # type: ignore[attr-defined]
        probe.bind("tcp://*:0")
        port = int(probe.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1])  # type: ignore[attr-defined]

    events_endpoint = f"tcp://*:{port}"
    kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=events_endpoint,
        topic="test",
    )

    llm = LLM(
        model="Qwen/Qwen3-0.6B",
        gpu_memory_utilization=0.5,
        kv_events_config=kv_events_config,
        kv_transfer_config=kv_transfer_config,
    )

    events_endpoint = events_endpoint.replace("*", "127.0.0.1")
    subscriber = MockSubscriber(events_endpoint, topic=kv_events_config.topic)

    try:
        # Tiering must use a shared mmap so the scheduler can move chunks to
        # secondary tiers. Ascend cannot pin an arbitrary mmap, so only the
        # CPU-only spec has the pinned-memory performance guarantee measured
        # by this assertion. Both specs still execute the same load workload.
        _latency_test(llm, subscriber, require_cpu_speedup=not enable_tiering)
        _accuracy_test(llm, subscriber)
    finally:
        subscriber.close()
        del llm


def test_hybrid_cpu_offload_restores_greedy_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    blocks_per_chunk = 8
    # Ascend attention uses 128-token kernel blocks. Require multiple per page.
    manager_block_size = 256
    model_path = hf_snapshot_download(
        "Qwen/Qwen3.5-0.8B",
        local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
    )
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=True,
        block_size=manager_block_size,
        max_model_len=16384,
        gpu_memory_utilization=0.5,
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "cpu_bytes_to_use": 1 << 30,
                            "blocks_per_chunk": blocks_per_chunk,
                            "spec_name": "CPUOffloadingSpec",
                        },
                    }
                ]
            },
        ),
    )
    try:
        vllm_config = llm.llm_engine.vllm_config
        assert vllm_config.cache_config.block_size >= manager_block_size
        chunk_tokens = vllm_config.cache_config.block_size * blocks_per_chunk
        prompt = TokensPrompt(prompt_token_ids=[42] * (chunk_tokens + 1))
        sampling = SamplingParams(max_tokens=8, temperature=0)
        cold = llm.generate(prompt, sampling, use_tqdm=False)[0]

        # Drain asynchronous stores and clear only the device prefix cache.
        deadline = time.monotonic() + 60
        while not llm.reset_prefix_cache(reset_connector=False):
            assert time.monotonic() < deadline, "KV stores did not complete"
            llm.generate(TokensPrompt(prompt_token_ids=[1, 2]), SamplingParams(max_tokens=1), use_tqdm=False)

        reloaded = llm.generate(prompt, sampling, use_tqdm=False)[0]
        assert reloaded.num_cached_tokens == chunk_tokens
        assert reloaded.outputs[0].token_ids == cold.outputs[0].token_ids
    finally:
        del llm
