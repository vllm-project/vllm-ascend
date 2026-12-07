# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expose the shared single-card operator cases to the A2 PR CI partition."""

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton import (
    test_pcp_c2_pool_phases as cases,
)

pytestmark = cases.pytestmark
test_disjoint_phases_do_not_read_pending_gather_or_modify_ring = (
    cases.test_disjoint_phases_do_not_read_pending_gather_or_modify_ring
)
test_split_pooling_graph_replay_observes_new_device_controls = (
    cases.test_split_pooling_graph_replay_observes_new_device_controls
)
