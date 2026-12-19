# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.index_copy_descriptors import (
    build_index_copy_destinations,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.mooncake_host_pool import MooncakeHostPool
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(("key_width", "rope_width"), [(512, 64), (5, 3)])
@pytest.mark.parametrize("slot_replays", [((2, -1), (1, -1)), ((3, 4), (-1, 2))])
@torch.inference_mode()
def test_mooncake_index_copy_two_layer_graph_replay(
    key_width: int, rope_width: int, slot_replays: tuple[tuple[int, int], tuple[int, int]]
) -> None:
    capacity, rows = 4, 2
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.tp_rank = 0
    manager.use_fused_overlap = True
    manager.layer_name_to_offload_id = {"layer.0": 0, "layer.1": 1}
    manager.current_kv_by_layer = {}
    manager._host_kv_allocator = object.__new__(MooncakeHostPool)
    manager.token_size_bytes_k = key_width * torch.bfloat16.itemsize
    manager.token_size_bytes_v = rope_width * torch.bfloat16.itemsize
    manager.max_d2h_index_copy_tokens = rows
    manager.d2h_dst_idx_npu = torch.empty(rows, dtype=torch.int64, device="npu")
    manager.fused_index_copy_descriptor_builder = build_index_copy_destinations
    manager.current_kv_save_stream = torch.npu.Stream()
    manager._mooncake_writeback_raw_views = {}

    slots = torch.tensor(slot_replays[0], dtype=torch.int64, device="npu")
    layers = []
    # Device buffers isolate index generation and captured writes from the
    # shared-segment allocator. Each physical buffer includes one private sink.
    for layer in range(2):
        physical_k = torch.full((capacity + 1, key_width), -10 - layer, dtype=torch.bfloat16, device="npu")
        physical_v = torch.full((capacity + 1, rope_width), -20 - layer, dtype=torch.bfloat16, device="npu")
        host_k, host_v = physical_k[:-1], physical_v[:-1]
        manager._mooncake_writeback_raw_views[host_k.data_ptr()] = physical_k.view(torch.int8)
        manager._mooncake_writeback_raw_views[host_v.data_ptr()] = physical_v.view(torch.int8)
        source_k = torch.arange(rows * key_width, dtype=torch.float32).reshape(rows, key_width).to(torch.bfloat16)
        source_v = torch.arange(rows * rope_width, dtype=torch.float32).reshape(rows, rope_width).to(torch.bfloat16)
        source_k += 20 * layer + 1
        source_v += 20 * layer + 101
        layers.append((physical_k, physical_v, host_k, host_v, source_k.to("npu"), source_v.to("npu")))
    initial = [(k.cpu(), v.cpu(), current_k.cpu(), current_v.cpu()) for k, v, _, _, current_k, current_v in layers]

    def forward() -> None:
        for layer, (_, _, host_k, host_v, current_k, current_v) in enumerate(layers):
            manager.offload_new_kv(
                f"layer.{layer}", slots, host_k, host_v, None, None, current_k, current_v, capturing=True
            )
        manager.wait_for_current_kv_writeback(capturing=True)

    stream, graph = torch.npu.Stream(), torch.npu.NPUGraph()
    stream.wait_stream(torch.npu.current_stream())
    try:
        with torch.npu.stream(stream):
            forward()
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            forward()
        for step, slot_values in enumerate(slot_replays):
            expected = []
            with torch.npu.stream(stream):
                slots.copy_(torch.tensor(slot_values, dtype=torch.int64, device="npu"))
                for buffers, originals in zip(layers, initial):
                    physical_k, physical_v, _, _, current_k, current_v = buffers
                    initial_k, initial_v, source_k, source_v = originals
                    physical_k.copy_(initial_k)
                    physical_v.copy_(initial_v)
                    replay_k, replay_v = source_k + step * 10, source_v + step * 10
                    current_k.copy_(replay_k)
                    current_v.copy_(replay_v)
                    expected_k, expected_v = initial_k.clone(), initial_v.clone()
                    for row, slot in enumerate(slot_values):
                        destination = slot if 0 <= slot < capacity else capacity
                        expected_k[destination].copy_(replay_k[row])
                        expected_v[destination].copy_(replay_v[row])
                    expected.append((expected_k, expected_v))
                graph.replay()
            torch.npu.synchronize()
            expected_destinations = torch.tensor(
                [slot if 0 <= slot < capacity else capacity for slot in slot_values], dtype=torch.int64
            )
            torch.testing.assert_close(manager.d2h_dst_idx_npu.cpu(), expected_destinations, rtol=0, atol=0)
            for buffers, (expected_k, expected_v) in zip(layers, expected):
                # Comparing every physical row checks both layers' untouched
                # rows (especially row 0), valid writes, and the private sinks.
                torch.testing.assert_close(buffers[0].cpu(), expected_k, rtol=0, atol=0)
                torch.testing.assert_close(buffers[1].cpu(), expected_v, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        graph.reset()
