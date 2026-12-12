# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression for the block-table shape used by padded GQA draft graphs."""

from types import SimpleNamespace

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


def test_gqa_draft_block_table_matches_padded_batch():
    speculator = object.__new__(AscendTargetDependentARSpeculator)
    speculator.draft_attn_layer_names = {"draft"}
    speculator.model_state = SimpleNamespace(attn_metadata={"draft": SimpleNamespace(block_tables=[[0]])})
    padded_table = [[0], [1], [2], [3]]
    speculator._draft_decode_attn_metadata = {"draft": SimpleNamespace(block_tables=padded_table)}

    (metadata,) = speculator.build_draft_attn_metadatas(4, 4, is_draft_model_prefill=False)
    assert metadata["draft"].block_tables is padded_table
