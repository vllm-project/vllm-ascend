# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Each layout maps the backend attribute to the projection slot on the model.
MLA_PROJECTION_LAYOUTS = (
    (None, {"q_proj": "q_proj", "kv_a_proj_with_mqa": "kv_a_proj_with_mqa", "o_proj": "o_proj"}),
    (8, {"q_proj": "q_b_proj", "fused_qkv_a_proj": "fused_qkv_a_proj", "o_proj": "o_proj", "g_proj": "g_proj"}),
)
