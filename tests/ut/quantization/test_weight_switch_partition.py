# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for weight-switch partition validation and composition.

The switching runtime itself is covered by test_weight_switch.py; these
tests pin the rank/window guards of the config and load-partition value
objects and the nested-group shard composition used by PCP checkpoints.
"""

import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

from vllm_ascend.weight_switch.linear import (
    WeightLoadPartition,
    WeightSwitchConfig,
    WeightSwitchRepeatSpec,
    WeightSwitchState,
)


class TestWeightSwitchConfigValidation(unittest.TestCase):
    def test_rejects_invalid_world_size_and_rank(self):
        for world_size, rank in ((0, 0), (-2, 0), (2, -1), (2, 2), (1, 1)):
            with self.subTest(world_size=world_size, rank=rank):
                with self.assertRaisesRegex(ValueError, r"0 <= rank < world_size"):
                    WeightSwitchConfig(group=object(), world_size=world_size, rank=rank)

    def test_accepts_every_rank_in_the_window(self):
        for rank in range(4):
            config = WeightSwitchConfig(group=object(), world_size=4, rank=rank, shard_axis="output")
            self.assertEqual(config.rank, rank)
            self.assertEqual(config.shard_axis, "output")

    def test_from_group_reads_group_geometry(self):
        group = SimpleNamespace(world_size=8, rank_in_group=3)
        config = WeightSwitchConfig.from_group(group, shard_axis="input")
        self.assertIs(config.group, group)
        self.assertEqual((config.world_size, config.rank), (8, 3))
        self.assertEqual(config.shard_axis, "input")

    def test_config_is_a_frozen_value_object(self):
        group = object()
        first = WeightSwitchConfig(group=group, world_size=2, rank=0)
        second = WeightSwitchConfig(group=group, world_size=2, rank=0)
        self.assertEqual(first, second)
        with self.assertRaises(FrozenInstanceError):
            first.rank = 1


class TestWeightLoadPartition(unittest.TestCase):
    def test_rejects_invalid_partitions(self):
        for world_size, rank in ((0, 0), (3, 3), (2, -1), (-1, 0)):
            with self.subTest(world_size=world_size, rank=rank):
                with self.assertRaisesRegex(ValueError, r"0 <= rank < world_size"):
                    WeightLoadPartition(world_size=world_size, rank=rank)

    def test_from_nested_groups_composes_outer_then_inner(self):
        outer = SimpleNamespace(world_size=2, rank_in_group=1)
        inner = SimpleNamespace(world_size=4, rank_in_group=2)
        partition = WeightLoadPartition.from_nested_groups(outer, inner)
        # Composite rank = outer_rank * inner_world_size + inner_rank.
        self.assertEqual((partition.world_size, partition.rank), (8, 6))

    def test_from_nested_groups_covers_every_composite_rank(self):
        seen = set()
        for outer_rank in range(2):
            for inner_rank in range(4):
                partition = WeightLoadPartition.from_nested_groups(
                    SimpleNamespace(world_size=2, rank_in_group=outer_rank),
                    SimpleNamespace(world_size=4, rank_in_group=inner_rank),
                )
                self.assertEqual(partition.world_size, 8)
                self.assertEqual(partition.rank, outer_rank * 4 + inner_rank)
                seen.add(partition.rank)
        # Every composite rank is distinct and within the window.
        self.assertEqual(seen, set(range(8)))


class TestRepeatAndStateDefaults(unittest.TestCase):
    def test_repeat_spec_defaults_to_the_first_dim(self):
        spec = WeightSwitchRepeatSpec(attr_name="bias")
        self.assertEqual(spec.attr_name, "bias")
        self.assertEqual(spec.repeat_dim, 0)
        explicit = WeightSwitchRepeatSpec("scale", repeat_dim=1)
        self.assertEqual(explicit.repeat_dim, 1)

    def test_state_starts_with_independent_empty_collections(self):
        state = WeightSwitchState()
        self.assertEqual(state.gather_parts, {})
        self.assertEqual(state.repeat_parts, {})
        self.assertEqual(state.handles, [])
        # Each instance owns fresh containers (no shared mutable defaults).
        other = WeightSwitchState()
        state.handles.append(object())
        self.assertEqual(other.handles, [])


if __name__ == "__main__":
    unittest.main()