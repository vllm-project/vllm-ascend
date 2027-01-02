# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the stateless HCCL process-group helpers.

The rendezvous and backend construction are replaced with recording mocks;
these tests pin the argument validation order, the TCP URI formatting for
IPv4/IPv6 endpoints, the HCCL option handling and the _world bookkeeping of
both init and destroy.
"""

import unittest
from datetime import timedelta
from unittest.mock import MagicMock, patch

import torch
import torch_npu

from vllm_ascend.model_loader.netloader.executor import netloader_pg as nlpg


class _FakeWorld:
    def __init__(self):
        self.pg_group_ranks = {}
        self.pg_map = {}
        self.pg_names = {}
        self.pg_backend_config = {}
        self.pg_coalesce_state = {}


def _init_env(world=None, *, hccl=True, rendezvous_result=None):
    """Patch every external collaborator of stateless_init_process_group."""
    store = MagicMock()
    if rendezvous_result is None:
        rendezvous_result = (store, 0, 2)

    def fake_rendezvous(init_method, rank, world_size, timeout=None):
        fake_rendezvous.calls.append((init_method, rank, world_size, timeout))
        yield rendezvous_result

    fake_rendezvous.calls = []
    return {
        "is_hccl_available": MagicMock(return_value=hccl),
        "rendezvous": fake_rendezvous,
        "Backend": MagicMock(),
        "BackendConfig": MagicMock(),
        "PrefixStore": MagicMock(),
        "ProcessGroup": MagicMock(),
        "ProcessGroupHCCL": MagicMock(),
        "_register_process_group": MagicMock(),
        "_world": world if world is not None else _FakeWorld(),
        "store": store,
    }


class TestStatelessInitValidation(unittest.TestCase):
    def _call(self, **kwargs):
        args = dict(host="127.0.0.1", port=1234, world_size=2, rank=0)
        args.update(kwargs)
        return nlpg.stateless_init_process_group(**args)

    def test_rejects_non_positive_world_size(self):
        for bad in (0, -1):
            with self.subTest(world_size=bad):
                with self.assertRaisesRegex(RuntimeError, "world_size must be positive"):
                    self._call(world_size=bad)

    def test_rejects_rank_outside_window(self):
        for rank in (-1, 2, 99):
            with self.subTest(rank=rank):
                with self.assertRaisesRegex(RuntimeError, "rank should be a number"):
                    self._call(rank=rank)

    def test_rejects_missing_hccl(self):
        env = _init_env(hccl=False)
        with patch.multiple(nlpg, **{k: v for k, v in env.items() if k != "store"}):
            with self.assertRaisesRegex(RuntimeError, "HCCL is not available"):
                self._call()

    def test_rejects_non_timedelta_timeout(self):
        with self.assertRaisesRegex(TypeError, "datetime.timedelta"):
            self._call(timeout=30)

    def test_rejects_duplicate_group_name(self):
        world = _FakeWorld()
        world.pg_names[MagicMock()] = "dup-group"
        env = _init_env(world=world)
        with patch.multiple(nlpg, **{k: v for k, v in env.items() if k != "store"}):
            with self.assertRaisesRegex(ValueError, "already been created"):
                self._call(group_name="dup-group")


class TestStatelessInitSuccess(unittest.TestCase):
    def _run(self, env, **kwargs):
        args = dict(host="127.0.0.1", port=1234, world_size=2, rank=1, group_name="grp")
        args.update(kwargs)
        with patch.multiple(nlpg, **{k: v for k, v in env.items() if k != "store"}):
            return nlpg.stateless_init_process_group(**args)

    def test_ipv4_endpoint_and_world_bookkeeping(self):
        env = _init_env()
        pg = self._run(env, timeout=timedelta(seconds=30))
        self.assertIs(pg, env["ProcessGroup"].return_value)
        # The rendezvous receives a plain tcp:// IPv4 URI and the caller rank.
        init_method, rank, world_size, timeout = env["rendezvous"].calls[0]
        self.assertEqual(init_method, "tcp://127.0.0.1:1234")
        self.assertEqual((rank, world_size), (1, 2))
        self.assertEqual(timeout, timedelta(seconds=30))
        env["store"].set_timeout.assert_called_once_with(timedelta(seconds=30))
        # The prefix store namespaces the group inside the rendezvous store.
        prefix = env["PrefixStore"].call_args[0][0]
        self.assertEqual(prefix, "tcp://127.0.0.1:1234/grp/")
        env["ProcessGroup"].return_value._set_default_backend.assert_called_once()
        env["ProcessGroup"].return_value._set_group_name.assert_called_once_with("grp")
        env["ProcessGroup"].return_value._set_group_desc.assert_called_once_with("undefined")
        env["ProcessGroup"].return_value._register_backend.assert_called_once_with(
            torch.device("npu"), env["ProcessGroup"].BackendType.CUSTOM, env["ProcessGroupHCCL"].return_value
        )
        env["_register_process_group"].assert_called_once_with("grp", pg)
        world = env["_world"]
        self.assertEqual(world.pg_group_ranks[pg], {0: 0, 1: 1})
        self.assertEqual(world.pg_names[pg], "grp")
        self.assertIn(pg, world.pg_map)
        self.assertIn(pg, world.pg_backend_config)

    def test_ipv6_endpoint_is_bracketed(self):
        env = _init_env()
        self._run(env, host="::1", port=29500)
        init_method = env["rendezvous"].calls[0][0]
        self.assertEqual(init_method, "tcp://[::1]:29500")

    def test_non_address_host_falls_back_to_plain_uri(self):
        env = _init_env()
        self._run(env, host="not-an-ip")
        self.assertEqual(env["rendezvous"].calls[0][0], "tcp://not-an-ip:1234")

    def test_default_options_get_group_metadata(self):
        env = _init_env()
        self._run(env, group_name="meta-grp")
        hccl = env["ProcessGroupHCCL"]
        options = hccl.call_args[0][3]
        self.assertFalse(options.is_high_priority_stream)
        self.assertEqual(options.group_id, "tcp://127.0.0.1:1234/meta-grp/")
        self.assertEqual(options.global_ranks_in_group, [])
        self.assertEqual(options._timeout, nlpg._DEFAULT_PG_TIMEOUT)
        hccl.return_value._set_sequence_number_for_group.assert_called_once_with()

    def test_explicit_hccl_options_instance_is_kept(self):
        class FakeOptions:
            pass

        options = FakeOptions()
        with patch.object(torch_npu._C._distributed_c10d.ProcessGroupHCCL, "Options", FakeOptions, create=True):
            env = _init_env()
            self._run(env, pg_options=options)
        # A valid Options instance is reused instead of being replaced.
        self.assertIs(env["ProcessGroupHCCL"].call_args[0][3], options)
        self.assertEqual(options.group_id, "tcp://127.0.0.1:1234/grp/")

    def test_foreign_options_object_is_replaced(self):
        class FakeOptions:
            pass

        with patch.object(torch_npu._C._distributed_c10d.ProcessGroupHCCL, "Options", FakeOptions, create=True):
            env = _init_env()
            self._run(env, pg_options=object())
        # Anything that is not an Options instance is discarded.
        self.assertIsInstance(env["ProcessGroupHCCL"].call_args[0][3], FakeOptions)


class TestDestroyStatelessProcessGroup(unittest.TestCase):
    def _pg(self):
        return MagicMock(group_name="grp")

    def test_clears_world_state_and_unregisters(self):
        pg = self._pg()
        world = _FakeWorld()
        world.pg_group_ranks[pg] = {0: 0}
        world.pg_map[pg] = ("backend", "store")
        world.pg_names[pg] = "grp"
        world.pg_backend_config[pg] = "config"
        unregister = MagicMock()
        with patch.object(nlpg, "_world", world), patch.object(nlpg, "_unregister_process_group", unregister):
            nlpg.destroy_stateless_process_group(pg)
        pg.shutdown.assert_called_once_with()
        unregister.assert_called_once_with("grp")
        self.assertEqual(world.pg_group_ranks, {})
        self.assertEqual(world.pg_map, {})
        self.assertEqual(world.pg_names, {})
        self.assertEqual(world.pg_backend_config, {})

    def test_coalesce_state_is_warned_and_dropped(self):
        pg = self._pg()
        world = _FakeWorld()
        world.pg_coalesce_state[pg] = ["pending"]
        logger = MagicMock()
        with patch.object(nlpg, "_world", world), patch.object(nlpg, "_unregister_process_group"), patch.object(
            nlpg, "logger", logger
        ):
            nlpg.destroy_stateless_process_group(pg)
        logger.warning.assert_called_once()
        self.assertIn("coalesced collectives", logger.warning.call_args[0][0])
        self.assertEqual(world.pg_coalesce_state, {})

    def test_manual_gc_runs_collect(self):
        pg = self._pg()
        collect = MagicMock()
        with patch.object(nlpg, "_world", _FakeWorld()), patch.object(nlpg, "_unregister_process_group"), patch.object(
            nlpg.gc, "collect", collect
        ):
            nlpg.destroy_stateless_process_group(pg, manual_gc=True)
        collect.assert_called_once_with()
        # The default path skips the explicit collection.
        with patch.object(nlpg, "_world", _FakeWorld()), patch.object(nlpg, "_unregister_process_group"), patch.object(
            nlpg.gc, "collect"
        ) as skipped:
            nlpg.destroy_stateless_process_group(pg)
        skipped.assert_not_called()


if __name__ == "__main__":
    unittest.main()