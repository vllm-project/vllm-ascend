# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the copied scheduler output helpers.

Pins the iteration-details forwarding contract and the version-gated
mamba checkpoint handling, including the deferred release of copy/checkpoint
blocks at ``sched_step_seq + 1``.
"""

import unittest
from unittest.mock import MagicMock, patch

from vllm_ascend.core import scheduler_output


def _scheduler(*, copies=None, retained=None, checkpoints=None, checkpoint_blocks=None):
    scheduler = MagicMock()
    scheduler.sched_step_seq = 5
    scheduler.kv_cache_manager.take_kv_cache_block_copies.return_value = (copies, retained)
    scheduler.kv_cache_manager.take_mamba_prefill_checkpoints.return_value = (checkpoints, checkpoint_blocks)
    return scheduler


class TestMakeCachedRequestData(unittest.TestCase):
    def test_forwards_every_argument_and_iteration_details(self):
        scheduler = MagicMock()
        running = ["req-1"]
        num_tokens = {"req-1": 4}
        spec_tokens = {"req-1": [1, 2]}
        blocks = {"req-1": MagicMock()}
        details = MagicMock()

        result = scheduler_output.make_cached_request_data(
            scheduler, running, num_tokens, spec_tokens, blocks, iteration_details=details
        )

        scheduler._make_cached_request_data.assert_called_once_with(
            running, num_tokens, spec_tokens, blocks, iteration_details=details
        )
        self.assertIs(result, scheduler._make_cached_request_data.return_value)

    def test_iteration_details_defaults_to_none(self):
        scheduler = MagicMock()
        scheduler_output.make_cached_request_data(scheduler, [], {}, {}, {})
        _, kwargs = scheduler._make_cached_request_data.call_args
        self.assertIsNone(kwargs["iteration_details"])


class TestTakeStepCacheOperations(unittest.TestCase):
    def test_release_branch_reports_copies_only(self):
        copies, retained = [MagicMock()], [MagicMock(), MagicMock()]
        scheduler = _scheduler(copies=copies, retained=retained)

        with patch.object(scheduler_output, "vllm_version_is", return_value=True) as version_is:
            metadata = scheduler_output.take_step_cache_operations(scheduler)

        version_is.assert_called_once_with("0.35.0")
        # The mamba checkpoint path is skipped on this vLLM version.
        scheduler.kv_cache_manager.take_mamba_prefill_checkpoints.assert_not_called()
        self.assertEqual(metadata, {"kv_cache_block_copies": copies})
        self.assertNotIn("mamba_prefill_checkpoints", metadata)
        scheduler._free_cow_retained_blocks.assert_called_once_with(retained, 6)

    def test_empty_copies_become_none(self):
        scheduler = _scheduler(copies=[], retained=[])
        with patch.object(scheduler_output, "vllm_version_is", return_value=True):
            metadata = scheduler_output.take_step_cache_operations(scheduler)
        self.assertEqual(metadata, {"kv_cache_block_copies": None})
        scheduler._free_cow_retained_blocks.assert_not_called()

    def test_other_versions_merge_mamba_checkpoint_blocks(self):
        copies = [MagicMock()]
        retained = [MagicMock()]
        checkpoints = [MagicMock()]
        checkpoint_blocks = [MagicMock(), MagicMock()]
        scheduler = _scheduler(
            copies=copies, retained=retained, checkpoints=checkpoints, checkpoint_blocks=checkpoint_blocks
        )

        with patch.object(scheduler_output, "vllm_version_is", return_value=False):
            metadata = scheduler_output.take_step_cache_operations(scheduler)

        scheduler.kv_cache_manager.take_mamba_prefill_checkpoints.assert_called_once_with()
        self.assertEqual(metadata["kv_cache_block_copies"], copies)
        self.assertEqual(metadata["mamba_prefill_checkpoints"], checkpoints)
        # Retained covers both copy blocks and checkpoint blocks.
        scheduler._free_cow_retained_blocks.assert_called_once_with(retained + checkpoint_blocks, 6)

    def test_empty_checkpoints_become_none_without_release(self):
        scheduler = _scheduler(copies=None, retained=[], checkpoints=[], checkpoint_blocks=[])
        with patch.object(scheduler_output, "vllm_version_is", return_value=False):
            metadata = scheduler_output.take_step_cache_operations(scheduler)
        self.assertEqual(
            metadata,
            {"kv_cache_block_copies": None, "mamba_prefill_checkpoints": None},
        )
        scheduler._free_cow_retained_blocks.assert_not_called()


if __name__ == "__main__":
    unittest.main()