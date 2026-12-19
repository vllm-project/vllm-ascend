# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tests.ut.ops.test_gdn_attn_builder import (
    BatchSpec,
    _make_builder,
    create_common_attn_metadata,
)


@pytest.mark.parametrize("non_spec_count", [1, 2])
def test_mixed_spec_non_spec_decode_uses_new_rgdr_contract(non_spec_count):
    spec_count = 8
    batch_size = spec_count + non_spec_count
    query_lens = [8] * spec_count + [1] * non_spec_count
    common = create_common_attn_metadata(
        BatchSpec([64] * batch_size, query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=7,
    )
    accepted = torch.tensor(
        list(range(1, spec_count + 1)) + [99] * non_spec_count,
        dtype=torch.int32,
    )
    drafts = torch.tensor(
        [7] * spec_count + [-1] * non_spec_count,
        dtype=torch.int32,
    )

    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=drafts,
        num_actual_reqs=batch_size,
    )

    assert metadata.num_spec_decodes == spec_count
    assert metadata.num_spec_decode_tokens == 64
    assert metadata.num_decodes == 0
    assert metadata.num_prefills == non_spec_count
    assert metadata.num_prefill_tokens == non_spec_count

    # The spec RGDR must see only spec rows under the [B + 1], [B] ABI.
    spec_decode_metadata = metadata.spec_decode_metadata
    assert spec_decode_metadata is not None
    assert spec_decode_metadata.actual_seq_lengths.tolist() == [0] + [8] * spec_count
    assert metadata.spec_query_start_loc.tolist() == list(range(0, 65, 8))
    assert metadata.num_accepted_tokens.tolist() == list(range(1, spec_count + 1))
    assert metadata.spec_state_indices_tensor.shape[0] == spec_count

    # Ordinary one-token rows must take the non-spec prefill path.
    assert metadata.non_spec_decode_metadata is None
    assert metadata.non_spec_prefill_metadata is not None
    assert metadata.non_spec_query_start_loc.tolist() == list(range(non_spec_count + 1))
    assert metadata.non_spec_state_indices_tensor.shape == (non_spec_count,)
    assert metadata.non_spec_token_indx.tolist() == list(range(64, 64 + non_spec_count))
    assert metadata.spec_token_indx.tolist() == list(range(64))
