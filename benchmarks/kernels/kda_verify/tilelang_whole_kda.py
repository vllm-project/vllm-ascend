# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for the original three-buffer benchmark."""

from vllm_ascend.ops.tilelang.kda_legacy import whole_program as whole_program

if __package__:
    from .replay.three_buffer import WholeKDA as WholeKDA
else:
    from replay.three_buffer import WholeKDA as WholeKDA
