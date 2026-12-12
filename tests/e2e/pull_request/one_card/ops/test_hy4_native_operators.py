# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PR coverage reuses the canonical nightly operator references."""

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_hy4_native_operators import (  # noqa: F401
    pytestmark,
    test_decode_ihc_graph_replays_changed_inputs_with_stable_outputs,
    test_first_ihc_handles_padding_tokens_and_strided_hidden,
    test_ihc_decode_fusions_match_fp32_rounding_reference,
    test_model_fp32_head_matches_original_projection,
    test_model_owned_clamped_quantization,
    test_precise_decode_mean_matches_single_row_reductions,
    test_prefill_positions_match_text_and_multiaxis_tables,
    test_target_embedding_preserves_padding_and_strided_outputs,
    test_vocab_and_local_expert_masks_match_shard_boundaries,
)
