# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PR coverage reuses the canonical nightly operator references."""

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_hy4_native_operators import (  # noqa: F401
    pytestmark,
    test_c8_qk_and_compaction_match_independent_page_reference,
    test_c8_writer_preserves_bytes_and_unselected_slots,
    test_first_ihc_handles_padding_tokens_and_strided_hidden,
    test_ihc_decode_fusions_match_fp32_rounding_reference,
    test_paged_indexer_metadata_matches_causal_reference,
    test_rope_packing_preserves_projection_views,
    test_vocab_and_local_expert_masks_match_shard_boundaries,
)
