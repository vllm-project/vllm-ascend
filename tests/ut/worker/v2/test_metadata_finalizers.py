# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.worker.v2.attn_utils import build_attn_metadata


@pytest.mark.parametrize("capture", [False, True])
def test_finalize_shared_work_before_step_preparation(capture):
    completed = []

    class Batch:
        def __init__(self):
            self.outputs = []

        def finalize(self):
            completed.append(self)
            for output in self.outputs:
                output.fill_(len(self.outputs))

    class Producer:
        def build(self, _, common):
            return self.build_for_cudagraph_capture(common)

        def build_for_cudagraph_capture(self, common):
            batch = common.step_finalizers.get_or_create(Batch)
            output = torch.zeros(1)
            batch.outputs.append(output)
            return output

    class Consumer(Producer):
        def prepare_step_metadata(self, metadata, *_):
            # Both independent cache groups have contributed and the shared
            # batch has populated both outputs before the first consumer runs.
            assert [metadata[name].item() for name in ("first", "second")] == [2, 2]

    groups = [
        [AttentionGroup(AttentionBackend, [name], None, i, metadata_builders=[builder])]
        for i, (name, builder) in enumerate((("first", Consumer()), ("second", Producer())))
    ]
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    registries = []
    for _ in range(2):
        build_attn_metadata(
            attn_groups=groups,
            num_reqs=1,
            num_tokens=1,
            query_start_loc_gpu=offsets,
            query_start_loc_cpu=offsets,
            max_query_len=1,
            seq_lens=offsets[1:],
            max_seq_len=1,
            block_tables=[offsets[None], offsets[None]],
            slot_mappings=torch.zeros(2, 1, dtype=torch.int64),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[None, None]),
            for_cudagraph_capture=capture,
            skip_ring_state_update=False,
            common_metadata_callback=lambda i, common: registries.append(common.step_finalizers),
        )

    assert len(completed) == 2
    assert completed[0] is not completed[1]
    assert registries[0] is registries[1]
    assert registries[2] is registries[3]
    assert registries[0] is not registries[2]
    assert all(registry.get_or_create(Batch) is None for registry in registries)
