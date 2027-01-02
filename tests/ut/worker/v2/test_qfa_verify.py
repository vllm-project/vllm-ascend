# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_ascend.worker.v2.qfa_verify import (
    AscendC8MXFPAttentionBackend,
    AscendC8MXFPMetadataBuilder,
    AscendMetadata,
    QFAVerifyStep,
)


def test_verify_templates_share_only_request_data():
    offsets = torch.tensor([0, 2])
    lengths = torch.tensor([20])
    builder = object.__new__(AscendC8MXFPMetadataBuilder)
    builder.vllm_config = object()
    builder.decode_threshold = 2
    builder.speculative_config = SimpleNamespace(speculator_config=SimpleNamespace(parallel_drafting=True))
    first, second = Mock(), Mock()
    for group in (first, second):
        group.backend = AscendC8MXFPAttentionBackend
        group.get_metadata_builder.return_value = builder

    assert QFAVerifyStep.create([[first]], [], offsets, lengths, reuse=True, full_graph=True) is None
    step = QFAVerifyStep({id(first), id(second)}, offsets, lengths, True, {})
    common = SimpleNamespace(
        query_start_loc=offsets,
        seq_lens=lengths,
        block_table_tensor=torch.tensor([[3]]),
        slot_mapping=torch.tensor([4, 5]),
        num_actual_tokens=2,
        causal=True,
        is_prefilling=None,
    )
    template = object.__new__(AscendMetadata)
    template.num_prefills = 0
    template.seq_lens = template.seq_lens_gpu = lengths
    template.query_start_loc_gpu = offsets
    template.block_tables = common.block_table_tensor
    template.slot_mapping = common.slot_mapping
    template.seq_lens_list = [20]
    template.actual_seq_lengths_q = [2]
    template.qfa_metadata_cache = {"local": 1}
    first.build_metadata.return_value = template
    capture = QFAVerifyStep.create([[first], [second]], [], offsets, lengths, reuse=False, full_graph=True)
    assert not capture.can_reuse(first, common, {})
    assert capture.plans is not step.plans
    assert step.can_reuse(first, common, {})
    assert not step.can_reuse(first, common, {"custom": True})
    step.attach(first, step.build(first, builder, common))
    common.slot_mapping = torch.tensor([8, 9])
    common.block_table_tensor = torch.tensor([[6]])
    second.map_to_kernel_block_table.return_value = common.block_table_tensor
    follower = step.build(second, builder, common)
    step.attach(second, follower)
    second.build_metadata.assert_not_called()
    assert follower.qfa_metadata_cache["verify_plans"] is template.qfa_metadata_cache["verify_plans"]
    assert "local" not in follower.qfa_metadata_cache
    assert follower.block_tables is common.block_table_tensor
    assert follower.slot_mapping.tolist() == [8, 9]
    assert follower.seq_lens_list is not template.seq_lens_list
    assert follower.actual_seq_lengths_q is not template.actual_seq_lengths_q
    common.seq_lens = lengths.clone()
    assert not step.can_reuse(second, common, {})
