# SPDX-License-Identifier: Apache-2.0
"""Single-node Flash PD state snapshots must be fresh for both decode ranks."""

import unittest
from tempfile import TemporaryDirectory

from tests.e2e.common.glm53flash_pd_checks import check_state_pulls, read_state_records, write_state_records


def shard(rank):
    return {
        "local_size": 1,
        "remote_size": 2,
        "remote_rank": rank,
        "replicated": False,
        "targets": [
            dict(request="r", layer="kda", cache=0, block=0, local=100, remote=200, local_bytes=8, remote_bytes=4)
        ],
        "ranges": [(100 + 4 * rank, 200, 4)],
    }


class TestFlashPDRecords(unittest.TestCase):
    def test_independent_writers_preserve_shard_checks(self):
        copies = [shard(0), shard(1)]
        with TemporaryDirectory() as directory:
            write_state_records(directory, 1, copies)
            write_state_records(directory, 0, copies)
            self.assertEqual([s["bytes_checked"] for s in check_state_pulls(read_state_records(directory))], [8, 8])

            write_state_records(directory, 0, copies)
            write_state_records(directory, 1, copies[:1])
            with self.assertRaisesRegex(AssertionError, "Both producer head shards required"):
                check_state_pulls(read_state_records(directory))

    def test_previous_snapshot_cannot_mask_missing_rank(self):
        with TemporaryDirectory() as directory:
            for rank in (0, 1):
                write_state_records(directory, rank, [shard(rank)])
            read_state_records(directory)
            write_state_records(directory, 0, [shard(0)])
            with self.assertRaises(FileExistsError):
                write_state_records(directory, 0, [shard(1)])
            with self.assertRaises(FileNotFoundError):
                read_state_records(directory)
