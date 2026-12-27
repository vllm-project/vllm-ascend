# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 construction components (not yet a runnable model)."""

# DSpark drafts use a separate SWA cache without bounded replay.
BOUNDED_REPLAY_ARCHITECTURES = frozenset({"DeepseekV41ForCausalLM", "DeepseekV41ForConditionalGeneration"})
