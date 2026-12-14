# mypy: disable-error-code="annotation-unchecked, arg-type, attr-defined, method-assign"
# SPDX-License-Identifier: Apache-2.0
"""A dense EAGLE draft must not inherit the target's EPLB redundant experts.

``ParallelConfig`` rejects a non-zero ``num_redundant_experts`` once ``enable_eplb``
is off, so ``AscendEagleSpeculator._create_draft_vllm_config`` has to zero the count
when it turns EPLB off for the draft.
"""

# The EPLB target config fixture is shared with the MTP/PCP speculator tests. Importing
# it is what makes it available to the test below; the lint rule cannot see that.
from tests.ut.worker.test_mtp_pcp_speculator_v2 import eplb_worker_config  # noqa: F401
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator

AUTO_SELECTED_ATTR = "_vllm_ascend_eplb_auto_selected"


def test_draft_config_zeroes_redundant_experts(eplb_worker_config):  # noqa: F811
    """The draft turns EPLB off and zeroes the count; the target is left untouched."""
    target_eplb = eplb_worker_config.parallel_config.eplb_config
    target_eplb.num_redundant_experts = 16
    speculator = object.__new__(AscendEagleSpeculator)
    speculator.vllm_config = eplb_worker_config
    speculator.draft_model_config = eplb_worker_config.speculative_config.draft_model_config

    draft = speculator._create_draft_vllm_config().parallel_config

    assert draft.enable_expert_parallel is False
    assert draft.enable_eplb is False
    assert draft.eplb_config.num_redundant_experts == 0
    assert AUTO_SELECTED_ATTR not in vars(draft.eplb_config)
    assert target_eplb.num_redundant_experts == 16
