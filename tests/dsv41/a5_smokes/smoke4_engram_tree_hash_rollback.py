# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture slotless tree hash + accepted lookback on an auxiliary NPU stream."""

from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from smoke1_qli_qm5 import i32

from vllm_ascend.models.deepseek_v41.engram.hash_state import AscendNgramHashState


def main():
    state = AscendNgramHashState.__new__(AscendNgramHashState)
    torch.nn.Module.__init__(state)
    state.swa_cache_module = SimpleNamespace(block_size=128)
    state.token_map = torch.arange(256, dtype=torch.int32, device="npu")
    state.multipliers = i32([[1, 17, 257]]).long()
    state.primes = i32([[[1009], [1013]]]).long()
    state.offsets = i32([[[0], [0]]]).long()
    state.pad_id = 0
    parents = i32([[0, 0, 1, 2]])
    ids = i32([10, 11, 12, 13, 14])
    positions = i32([2, 3, 3, 4, 4]).long()
    count = i32([5])
    starts = i32([0, 5])
    accepted = i32([3, 1]).long()
    lookback = i32([[8, 7]])
    mask = torch.empty_like(ids, dtype=torch.bool)
    nodes = i32([4])
    config = SimpleNamespace(multistream_engram_overlap=True)
    aux = torch.npu.Stream() if config.multistream_engram_overlap else torch.npu.current_stream()

    def step():
        hashed = state(
            ids,
            positions,
            starts,
            None,
            lookback,
            None,
            tree_parents=parents,
            tree_num_nodes=nodes,
            valid_token_count=count,
            mask_out=mask,
        )
        lookback.copy_(ids.index_select(0, accepted).view(1, 2))
        return hashed

    aux.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(aux):
        for _ in range(3):
            step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=aux):
        result = step()
    history = [8, 7]
    lookback.copy_(i32([history]))
    for values, edges, valid, keep in [
        ([10, 11, 12, 13, 14], [0, 0, 1, 2], 5, [3, 1]),
        ([20, 21, 22, 23, 24], [0, 0, 2, 1], 4, [3, 2]),
    ]:
        ids.copy_(i32(values))
        parents.copy_(i32([edges]))
        count.fill_(valid)
        accepted.copy_(i32(keep))
        aux.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(aux):
            graph.replay()
        torch.npu.current_stream().wait_stream(aux)
        expected = []
        for j, token in enumerate(values):
            path = [token]
            while j:
                j = edges[j - 1]
                path.append(values[j])
            a, b, c = (path + history)[:3]
            expected.append([[(a ^ (17 * b)) % 1009, (a ^ (17 * b) ^ (257 * c)) % 1013]])
        assert result[:valid].cpu().tolist() == expected[:valid]
        assert mask.cpu().tolist() == [i < valid for i in range(5)]
        history = [values[i] for i in keep]
        assert lookback.cpu().tolist() == [history]
    print("PASS changed parents, count, accepted branch and slotless history across two replays")


if __name__ == "__main__":
    main()
